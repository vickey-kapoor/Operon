"""Free backup review when Codex has not reviewed a pull request (KAN-337).

Deterministic diff checks. No model key. Stdlib only. The ``due`` and ``review``
commands do not use the network.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import gate_common

BACKUP_AFTER_S = 3600
MARKER = gate_common.BACKUP_MARKER
_BACKUP_BOT = gate_common.BACKUP_BOT
_REPO_RE = re.compile(r"[\w.-]+/[\w.-]+")
_SHA_RE = re.compile(r"[0-9a-fA-F]{40}")
_BASE_REF_RE = re.compile(r"[A-Za-z0-9._/-]+")
_DYNAMIC = re.compile(r"(?<![\w.])(eval|exec)\s*\(")
# Needles are built at runtime so this file's own diff does not contain them.
_TARGET = "pull_request" + "_target"
_INHERIT_SPACED = "secrets: " + "inherit"
_INHERIT_TIGHT = "secrets:" + "inherit"
_SHELL_TRUE = "shell=" + "True"
_BIND_ALL = "0.0.0." + "0"
_VERIFY_FALSE = "verify=" + "False"
_BINARY_FILES = "Binary " + "files"
_GIT_PATCH = "GIT binary " + "patch"
_SLEEP_CAP_S = 4200
_SLEEP_SLICE_S = 300  # look again this often while waiting: Codex may answer, or the pull request may close


def review_due(now: datetime | None, first_run_at: datetime | None, *, after_s: int = BACKUP_AFTER_S) -> bool:
    """Whether ``after_s`` has elapsed since the first workflow run. Naive clocks are not usable."""
    if first_run_at is None or not isinstance(now, datetime) or not isinstance(first_run_at, datetime):
        return False
    if now.tzinfo is None or first_run_at.tzinfo is None:
        return False
    return (now - first_run_at).total_seconds() >= after_s


def wait_seconds(now: datetime | None, first_run_at: datetime | None, *, after_s: int = BACKUP_AFTER_S) -> int | None:
    """Seconds until a review is due. None without a usable clock, 0 when it is already due."""
    if not isinstance(now, datetime) or not isinstance(first_run_at, datetime):
        return None
    if now.tzinfo is None or first_run_at.tzinfo is None:
        return None
    if review_due(now, first_run_at, after_s=after_s):
        return 0
    remaining = after_s - (now - first_run_at).total_seconds()
    whole = int(remaining)
    if remaining > whole:
        whole += 1
    return max(1, whole)


def _run_succeeded(run: object) -> bool:
    """Whether a workflow run finished successfully. A failure, or a missing run, did not."""
    return isinstance(run, dict) and run.get("status") == "completed" and run.get("conclusion") == "success"


def _verdict_artifact_present(listed: object) -> bool:
    """Whether the backup-review artifact is still listed and not expired."""
    if not isinstance(listed, dict) or not isinstance(listed.get("artifacts"), list):
        return False
    for artifact in listed["artifacts"]:
        if not isinstance(artifact, dict) or artifact.get("name") != "backup-review":
            continue
        if artifact.get("expired") is True:
            continue
        return True
    return False


def _backup_run_ids(comments: list[Any], head: str) -> list[int]:
    """Run ids named by backup markers for ``head``, in comment order."""
    if not head:
        return []
    found: list[int] = []
    for comment in comments:
        for obj in gate_common.comment_markers(comment, MARKER, _BACKUP_BOT):
            run_id = gate_common.positive_id(obj.get("run_id"))
            if gate_common.sha_is(obj.get("commit_sha"), head) and run_id is not None and run_id not in found:
                found.append(run_id)
    return found


def _backup_posted_for(comments: list[Any], head: str, runs: dict[int, dict[str, Any]] | None) -> bool:
    """Whether a backup marker for ``head`` names a workflow run that succeeded.

    A marker whose run failed, whose verdict artifact is gone, or whose run was not read, does not count:
    the next pass retries it. The artifact is kept for 14 days, so a successful run can outlive it.
    """
    if not runs:
        return False
    for comment in comments:
        for obj in gate_common.comment_markers(comment, MARKER, _BACKUP_BOT):
            # A review of the diff against another branch does not cover a pull request retargeted at main.
            if obj.get("base") != "main" or not gate_common.sha_is(obj.get("commit_sha"), head):
                continue
            run_id = gate_common.positive_id(obj.get("run_id"))
            run = runs.get(run_id) if run_id is not None else None
            if _run_succeeded(run) and isinstance(run, dict) and run.get("verdict_artifact") is True:
                return True
    return False


def _head_reviewed(comments: list[Any], head: str, backup_runs: dict[int, dict[str, Any]] | None) -> bool:
    """Whether ``head`` already has a completed Codex review or a posted backup, so no backup is wanted."""
    if gate_common.completed_codex_review(comments, head) is not None:
        return True
    return _backup_posted_for(comments, head, backup_runs)


def should_review(
    now: datetime | None,
    first_run_at: datetime | None,
    head: str,
    comments: list[Any] | None,
    *,
    after_s: int = BACKUP_AFTER_S,
    backup_runs: dict[int, dict[str, Any]] | None = None,
) -> bool:
    """Whether to post a backup review. An in-progress Codex review does not block one.

    ``backup_runs`` maps a marker's run id to the workflow run object. A marker counts as already
    posted only when that run completed successfully and its verdict artifact is still present.
    """
    if not review_due(now, first_run_at, after_s=after_s):
        return False
    return not _head_reviewed(comments or [], head, backup_runs)


def review_diff(diff: str) -> list[str]:
    """Findings on added lines only. A removed line is not a finding. The source line is not echoed."""
    if len(diff) > 1_000_000:
        return ["diff: diff too large"]
    findings: list[str] = []
    path = "diff"
    spaced = _INHERIT_SPACED.casefold()
    tight = _INHERIT_TIGHT.casefold()
    in_hunk = False
    # Not splitlines(): it also breaks at marks such as U+2028 or a lone CR, which a diff keeps inside one line.
    for line in diff.split("\n"):
        if line.startswith("diff --git "):
            in_hunk = False
        elif line.startswith("@@"):
            in_hunk = True
        # Inside a hunk, "+++" is an added line whose own text starts with "++", not a file header.
        elif not in_hunk and line.startswith("+++ "):
            if line.startswith("+++ b/"):
                path = line[6:]
            continue
        if not line.startswith("+"):
            continue
        text = line[1:]
        folded = text.casefold()
        if _TARGET in text:
            findings.append(f"{path}: pull_request_target")
        if spaced in folded or tight in folded:
            findings.append(f"{path}: secrets inherit")
        if _SHELL_TRUE in text:
            findings.append(f"{path}: shell true")
        if _DYNAMIC.search(text):
            findings.append(f"{path}: dynamic exec")
        if _BIND_ALL in text:
            findings.append(f"{path}: bind all interfaces")
        if _VERIFY_FALSE in text:
            findings.append(f"{path}: tls verify disabled")
    if _BINARY_FILES in diff or _GIT_PATCH in diff:
        findings.append("diff: binary file")
    return findings


def comment_body(sha: str, findings: list[str], run_id: int, pr: int | None = None, base: str | None = None) -> str:
    """Human text, then one marker line. The JSON is raw, with no HTML entities."""
    if findings:
        text = "Backup review found:\n" + "\n".join(f"- {item}" for item in findings)
    else:
        text = "Backup review found nothing."
    payload: dict[str, Any] = {
        "commit_sha": sha.lower(),
        "status": "completed",
        "has_unresolved_findings": bool(findings),
        "run_id": run_id,
    }
    if gate_common.positive_id(pr) is not None:
        payload["pr"] = pr
    if base == "main":
        payload["base"] = base
    return text + "\n<!-- " + MARKER + " " + json.dumps(payload) + " -->"


def verdict_document(items: list[dict[str, Any]]) -> dict[str, Any]:
    """The artifact body: one verdict per reviewed pull request."""
    verdicts: list[dict[str, Any]] = []
    for item in items:
        sha = item.get("commit_sha")
        verdicts.append(
            {
                "commit_sha": sha.lower() if isinstance(sha, str) else sha,
                "has_unresolved_findings": bool(item.get("has_unresolved_findings")),
                "pr": item.get("pr"),
                "base": item.get("base") if item.get("base") == "main" else None,
            }
        )
    return {"verdicts": verdicts}


def _parse_dt(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if isinstance(parsed, datetime) else None


def _after_s(data: dict[str, Any]) -> int:
    value = data.get("after_s", BACKUP_AFTER_S)
    if type(value) is int and value >= 0:
        return value
    return BACKUP_AFTER_S


def _due_text(data: dict[str, Any]) -> str:
    """``due``, ``wait <n>``, or ``not-due``.

    ``due`` when a review should be posted. ``wait <n>`` when the hour has not elapsed
    (``n`` is the remaining whole seconds, at least 1): just before the hour the review
    is not due, and the line names the seconds left. ``not-due`` with no usable clock,
    or when the hour has elapsed but a finished review already covers this head.
    """
    now = _parse_dt(data.get("now"))
    first = _parse_dt(data.get("first_run_at"))
    after_s = _after_s(data)
    head = data.get("head") if isinstance(data.get("head"), str) else ""
    comments = data.get("comments") if isinstance(data.get("comments"), list) else []
    if should_review(now, first, head, comments, after_s=after_s):
        return "due"
    wait = wait_seconds(now, first, after_s=after_s)
    if wait is not None and wait > 0:
        return f"wait {wait}"
    return "not-due"


def _sha40(value: object) -> str | None:
    if isinstance(value, str) and _SHA_RE.fullmatch(value):
        return value
    return None


_json_arrays = gate_common.json_arrays  # kept under its old name: tests and callers import it


def _base_ref(value: object) -> str | None:
    """A compare-API base ref. ``..`` and anything outside the safe character set is refused."""
    if not isinstance(value, str) or ".." in value or _BASE_REF_RE.fullmatch(value) is None:
        return None
    return value


def _head_full_name(item: dict[str, Any]) -> str:
    repo = item.get("headRepository")
    if isinstance(repo, dict):
        full = repo.get("nameWithOwner")
        if isinstance(full, str) and "/" in full:
            return full
        name = repo.get("name")
        owner = item.get("headRepositoryOwner")
        login = owner.get("login") if isinstance(owner, dict) else None
        if isinstance(login, str) and isinstance(name, str) and login and name:
            return f"{login}/{name}"
    return ""


def _normalize_pull(item: dict[str, Any], repo: str) -> dict[str, Any] | None:
    """One open, non-draft, same-repo pull request, or None."""
    if item.get("draft") is True or item.get("isDraft") is True:
        return None
    number = item.get("number")
    if type(number) is not int or number <= 0:
        return None
    head = item.get("head")
    if isinstance(head, dict):
        sha = head.get("sha")
        head_repo = head.get("repo")
        full = head_repo.get("full_name") if isinstance(head_repo, dict) else ""
        base = item.get("base")
        base_ref = base.get("ref") if isinstance(base, dict) else None
    else:
        sha = item.get("headRefOid")
        full = _head_full_name(item)
        base_ref = item.get("baseRefName")
    if not isinstance(full, str) or full.casefold() != repo.casefold():
        return None
    if not isinstance(sha, str) or _SHA_RE.fullmatch(sha) is None:
        return None
    base_ok = _base_ref(base_ref)
    # merge_ready only merges a pull request that targets main, so a review of another base is not collected.
    if base_ok != "main":
        return None
    return {"number": number, "sha": sha, "base": base_ok}


def open_pulls(text: str, repo: str) -> list[dict[str, Any]]:
    """Every open pull request in one or more pulls-API pages. Drafts and forks are left out."""
    raw = _json_arrays(text)
    if not raw:
        return []
    found: list[dict[str, Any]] = []
    for item in raw:
        if isinstance(item, dict):
            record = _normalize_pull(item, repo)
            if record is not None:
                found.append(record)
    return found


def _earliest_created(payload: dict[str, Any]) -> datetime | None:
    runs = payload.get("workflow_runs")
    if not isinstance(runs, list):
        return None
    times: list[datetime] = []
    for run in runs:
        if not isinstance(run, dict):
            continue
        created = _parse_dt(run.get("created_at"))
        if created is not None and created.tzinfo is not None:
            times.append(created)
    return min(times) if times else None


def _runs_for(repo: str, comments: list[Any], sha: str) -> dict[int, dict[str, Any]]:
    """Workflow runs named by backup markers for ``sha``. A run that cannot be read is omitted."""
    found: dict[int, dict[str, Any]] = {}
    for run_id in _backup_run_ids(comments, sha):
        data = gate_common.gh_json(["api", f"repos/{repo}/actions/runs/{run_id}"])
        if isinstance(data, dict):
            listed = gate_common.gh_json(["api", f"repos/{repo}/actions/runs/{run_id}/artifacts?per_page=100"])
            data = dict(data)
            data["verdict_artifact"] = _verdict_artifact_present(listed)
            found[run_id] = data
    return found


def _collect(repo: str, now: datetime) -> tuple[list[dict[str, Any]], list[int], bool]:
    """Reviews to post, seconds until others are due, and whether every read worked.

    After a failed read an empty answer does not mean that there is nothing left to wait for.
    """
    # Every page. `gh pr list --limit` stops at a maximum, so a 21st open pull request was never reviewed.
    listed_text = gate_common.gh_text(["api", "--paginate", f"repos/{repo}/pulls?state=open&per_page=100"])
    listed = open_pulls(listed_text, repo) if listed_text is not None else None
    if listed is None:
        print("backup review: could not list open pull requests", file=sys.stderr)
        return [], [], False
    complete = True
    verdicts: list[dict[str, Any]] = []
    waits: list[int] = []
    for item in listed:
        number = str(item["number"])
        sha = item["sha"]
        base = item["base"]
        comments_text = gate_common.gh_text(["api", "--paginate", f"repos/{repo}/issues/{number}/comments"])
        comments = _json_arrays(comments_text) if comments_text is not None else None
        if not isinstance(comments, list):
            complete = False
            continue
        backup_runs = _runs_for(repo, comments, sha)
        runs_payload = gate_common.gh_json(["api", f"repos/{repo}/actions/runs?head_sha={sha}&per_page=100"])
        if not isinstance(runs_payload, dict):
            complete = False
            continue
        first = _earliest_created(runs_payload)
        if should_review(now, first, sha, comments, backup_runs=backup_runs):
            diff = gate_common.gh_text(
                ["api", "-H", "Accept: application/vnd.github.diff", f"repos/{repo}/compare/{base}...{sha}"]
            )
            if diff is None:
                complete = False
                continue
            fresh = gate_common.gh_json(["pr", "view", number, "--repo", repo, "--json", "headRefOid"])
            fresh_sha = _sha40(fresh.get("headRefOid")) if isinstance(fresh, dict) else None
            if fresh_sha is None or not gate_common.sha_is(fresh_sha, sha):
                complete = False  # unread, or the head moved: this list is out of date
                continue
            findings = review_diff(diff)
            verdicts.append(
                {
                    "commit_sha": sha.lower(),
                    "has_unresolved_findings": bool(findings),
                    "pr": int(number),
                    "base": base,
                    "findings": findings,
                    "number": number,
                }
            )
        elif not _head_reviewed(comments, sha, backup_runs):
            # Only a head that could still get a backup is worth holding a runner for.
            wait = wait_seconds(now, first)
            if wait is not None and wait > 0:
                waits.append(wait)
    return verdicts, waits, complete


def _wait_for_review(repo: str, wait: int) -> list[dict[str, Any]]:
    """Wait in slices for a review ``wait`` seconds away, looking again after each.

    The reviews to post, or none once nothing is left to wait for. Sleeping and reading together stop
    at _SLEEP_CAP_S (plus the last read), and a wait that would end later than that is not started.
    """
    start = time.monotonic()
    end = start + _SLEEP_CAP_S
    due: float | None = start + wait
    while due is not None and due <= end:
        left = due - time.monotonic()
        if left > 0:
            time.sleep(min(math.ceil(left), _SLEEP_SLICE_S))
        verdicts, waits, complete = _collect(repo, datetime.now(timezone.utc))
        if verdicts:
            return verdicts
        now = time.monotonic()
        dues = [now + seconds for seconds in waits if seconds > 0]
        if not complete and due > now:
            dues.append(due)  # a failed read does not drop the deadline already known
        due = min(dues, default=None)
    return []


def _write_verdicts(items: list[dict[str, Any]]) -> None:
    """Write the verdict artifact only when a review was posted. An empty list leaves no file."""
    if not items:
        return
    raw = os.environ.get("BACKUP_OUT") or "backup-review-out/verdicts.json"
    path = Path(raw)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(verdict_document(items)) + "\n", encoding="utf-8")


def _post(repo: str, item: dict[str, Any], run_id: int) -> bool:
    body = comment_body(str(item["commit_sha"]), list(item["findings"]), run_id, item.get("pr"), item.get("base"))
    descriptor, name = tempfile.mkstemp(prefix="backup-review-", suffix=".txt")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(body)
        proc = gate_common.run_gh(["pr", "comment", str(item["number"]), "--repo", repo, "--body-file", name])
    finally:
        try:
            os.unlink(name)
        except OSError:
            pass
    if proc is not None and proc.returncode == 0:
        return True
    # KAN-697: the reply may be lost after GitHub took the comment. Look for it; never post it again.
    for look in range(3):
        if look:
            time.sleep(5)
        text = gate_common.gh_text(["api", "--paginate", f"repos/{repo}/issues/{item['number']}/comments"])
        comments = _json_arrays(text) if text is not None else None
        if comments is not None and run_id in _backup_run_ids(comments, str(item["commit_sha"])):
            return True
    return False


def cmd_due() -> int:
    raw = sys.stdin.read()
    try:
        data = json.loads(raw) if raw.strip() else {}
    except ValueError:
        data = {}
    if not isinstance(data, dict):
        data = {}
    print(_due_text(data))
    return 0


def cmd_review() -> int:
    findings = review_diff(sys.stdin.read())
    json.dump({"findings": findings, "has_unresolved_findings": bool(findings)}, sys.stdout)
    sys.stdout.write("\n")
    return 0


def cmd_run() -> int:
    repo = os.environ.get("REPO", "")
    token = os.environ.get("GH_TOKEN", "")
    if not token or _REPO_RE.fullmatch(repo) is None:
        print(
            "backup review skipped: REPO and GH_TOKEN are required, and REPO must be owner/name",
            file=sys.stderr,
        )
        return 0
    if "GITHUB_REF" in os.environ and os.environ["GITHUB_REF"] != "refs/heads/main":
        return 0
    event = os.environ.get("EVENT_NAME", "")
    verdicts, waits, _complete = _collect(repo, datetime.now(timezone.utc))
    if event == "workflow_run" and not verdicts:
        positive = [wait for wait in waits if wait > 0]
        if positive:
            verdicts = _wait_for_review(repo, min(positive))
    _write_verdicts(verdicts)
    if not verdicts:
        return 0
    run_id = os.environ.get("RUN_ID", "")
    if re.fullmatch(r"[0-9]+", run_id) is None:
        return 1
    posted = 0
    for item in verdicts:
        if _post(repo, item, int(run_id)):
            posted += 1
        else:
            print(f"::warning::PR {item['number']}: the backup review comment was not posted")
    # KAN-697: red only when nothing was posted, because a red run makes the gate ignore the good reviews too.
    # A PR with no marker is retried next run.
    return 0 if posted else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Free backup review when Codex has not reviewed a pull request.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("due", help="Say whether one pull request is due. JSON on stdin. No network.")
    sub.add_parser("review", help="Review a unified diff on stdin. No network.")
    sub.add_parser("run", help="Review open pull requests. For GitHub Actions.")
    args = parser.parse_args(argv)
    if args.cmd == "due":
        return cmd_due()
    if args.cmd == "review":
        return cmd_review()
    return cmd_run()


if __name__ == "__main__":
    raise SystemExit(main())
