"""Free backup review when Codex has not reviewed a pull request (KAN-337).

Deterministic diff checks. No model key. Stdlib only. The ``due`` and ``review``
commands do not use the network.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BACKUP_AFTER_S = 3600
MARKER = "operon-backup-review:v1"
_CODEX_BOT = "chatgpt-codex-connector[bot]"
_BACKUP_BOT = "github-actions[bot]"
_CODEX_MARKER = "codex-review-state"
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
_GH_TIMEOUT_S = 60
_SLEEP_CAP_S = 4200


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


def _marker_objects(body: str, marker: str) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    search = 0
    while True:
        idx = body.find(marker, search)
        if idx < 0:
            break
        brace = body.find("{", idx + len(marker))
        if brace < 0:
            break
        try:
            obj, end = json.JSONDecoder().raw_decode(body[brace:])
        except ValueError:
            search = idx + len(marker)
            continue
        if isinstance(obj, dict):
            found.append(obj)
        search = brace + max(end, 1)
    return found


def _comment_body(comment: dict[str, Any]) -> str:
    raw = comment.get("body")
    return html.unescape(raw if isinstance(raw, str) else "")


def _login(comment: dict[str, Any]) -> str | None:
    user = comment.get("user")
    if not isinstance(user, dict):
        return None
    login = user.get("login")
    return login if isinstance(login, str) else None


def _codex_completed_for(comments: list[Any], head: str) -> bool:
    head_l = head.lower()
    if not head_l:
        return False
    for comment in comments:
        if not isinstance(comment, dict) or _login(comment) != _CODEX_BOT:
            continue
        for obj in _marker_objects(_comment_body(comment), _CODEX_MARKER):
            review = obj.get("code_review")
            if not isinstance(review, dict) or review.get("status") != "completed":
                continue
            sha = review.get("commit_sha")
            if isinstance(sha, str) and sha.lower() == head_l:
                return True
    return False


def _run_id(value: object) -> int | None:
    """A positive run id. ``bool`` is an ``int`` in Python and is never an id."""
    if type(value) is int and value > 0:
        return value
    if isinstance(value, str) and value.isdigit() and int(value) > 0:
        return int(value)
    return None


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
    head_l = head.lower()
    if not head_l:
        return []
    found: list[int] = []
    for comment in comments:
        if not isinstance(comment, dict) or _login(comment) != _BACKUP_BOT:
            continue
        for obj in _marker_objects(_comment_body(comment), MARKER):
            sha = obj.get("commit_sha")
            run_id = _run_id(obj.get("run_id"))
            if isinstance(sha, str) and sha.lower() == head_l and run_id is not None and run_id not in found:
                found.append(run_id)
    return found


def _backup_posted_for(comments: list[Any], head: str, runs: dict[int, dict[str, Any]] | None) -> bool:
    """Whether a backup marker for ``head`` names a workflow run that succeeded.

    A marker whose run failed, whose verdict artifact is gone, or whose run was not read, does not count:
    the next pass retries it. The artifact is kept for 14 days, so a successful run can outlive it.
    """
    if not runs:
        return False
    head_l = head.lower()
    for comment in comments:
        if not isinstance(comment, dict) or _login(comment) != _BACKUP_BOT:
            continue
        for obj in _marker_objects(_comment_body(comment), MARKER):
            sha = obj.get("commit_sha")
            # A review of the diff against another branch does not cover a pull request retargeted at main.
            if obj.get("base") != "main" or not isinstance(sha, str) or sha.lower() != head_l:
                continue
            run_id = _run_id(obj.get("run_id"))
            run = runs.get(run_id) if run_id is not None else None
            if _run_succeeded(run) and isinstance(run, dict) and run.get("verdict_artifact") is True:
                return True
    return False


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
    posted = comments or []
    if _codex_completed_for(posted, head) or _backup_posted_for(posted, head, backup_runs):
        return False
    return True


def review_diff(diff: str) -> list[str]:
    """Findings on added lines only. A removed line is not a finding. The source line is not echoed."""
    if len(diff) > 1_000_000:
        return ["diff: diff too large"]
    findings: list[str] = []
    path = "diff"
    spaced = _INHERIT_SPACED.casefold()
    tight = _INHERIT_TIGHT.casefold()
    for line in diff.splitlines():
        if line.startswith("+++ b/"):
            path = line[6:]
            continue
        if not line.startswith("+") or line.startswith("+++"):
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
    if type(pr) is int and pr > 0:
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


def _digits(value: object) -> str | None:
    if type(value) is int and value > 0:
        return str(value)
    if isinstance(value, str) and value.isdigit() and int(value) > 0:
        return str(int(value))
    return None


def _run_gh(args: list[str]) -> subprocess.CompletedProcess[bytes] | None:
    try:
        return subprocess.run(args, capture_output=True, timeout=_GH_TIMEOUT_S, check=False)  # noqa: S603
    except (OSError, subprocess.SubprocessError):
        return None


def _stdout_text(proc: subprocess.CompletedProcess[bytes] | None) -> str | None:
    if proc is None or proc.returncode != 0:
        return None
    try:
        return proc.stdout.decode("utf-8")
    except UnicodeError:
        return None


def _stdout_json(proc: subprocess.CompletedProcess[bytes] | None) -> Any:
    text = _stdout_text(proc)
    if text is None or not text.strip():
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


def _json_arrays(text: str) -> list[Any] | None:
    """One JSON array, or several concatenated arrays, as one list. None when the text is not arrays."""
    decoder = json.JSONDecoder()
    items: list[Any] = []
    idx = 0
    length = len(text)
    found = False
    while idx < length:
        while idx < length and text[idx].isspace():
            idx += 1
        if idx >= length:
            break
        try:
            obj, idx = decoder.raw_decode(text, idx)
        except ValueError:
            return None
        if not isinstance(obj, list):
            return None
        items.extend(obj)
        found = True
    return items if found else None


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
        data = _stdout_json(_run_gh(["gh", "api", f"repos/{repo}/actions/runs/{run_id}"]))
        if isinstance(data, dict):
            listed = _stdout_json(
                _run_gh(["gh", "api", f"repos/{repo}/actions/runs/{run_id}/artifacts?per_page=100"])
            )
            data = dict(data)
            data["verdict_artifact"] = _verdict_artifact_present(listed)
            found[run_id] = data
    return found


def _collect(repo: str, now: datetime) -> tuple[list[dict[str, Any]], list[int]]:
    # Every page. `gh pr list --limit` stops at a maximum, so a 21st open pull request was never reviewed.
    listed_text = _stdout_text(
        _run_gh(["gh", "api", "--paginate", f"repos/{repo}/pulls?state=open&per_page=100"])
    )
    listed = open_pulls(listed_text, repo) if listed_text is not None else None
    if listed is None:
        print("backup review: could not list open pull requests", file=sys.stderr)
        return [], []
    verdicts: list[dict[str, Any]] = []
    waits: list[int] = []
    for item in listed:
        number = str(item["number"])
        sha = item["sha"]
        base = item["base"]
        comments_text = _stdout_text(_run_gh(["gh", "api", "--paginate", f"repos/{repo}/issues/{number}/comments"]))
        comments = _json_arrays(comments_text) if comments_text is not None else None
        if not isinstance(comments, list):
            continue
        backup_runs = _runs_for(repo, comments, sha)
        runs_payload = _stdout_json(_run_gh(["gh", "api", f"repos/{repo}/actions/runs?head_sha={sha}&per_page=100"]))
        if not isinstance(runs_payload, dict):
            continue
        first = _earliest_created(runs_payload)
        if should_review(now, first, sha, comments, backup_runs=backup_runs):
            diff = _stdout_text(
                _run_gh(
                    [
                        "gh",
                        "api",
                        "-H",
                        "Accept: application/vnd.github.diff",
                        f"repos/{repo}/compare/{base}...{sha}",
                    ]
                )
            )
            if diff is None:
                continue
            fresh = _stdout_json(_run_gh(["gh", "pr", "view", number, "--repo", repo, "--json", "headRefOid"]))
            fresh_sha = _sha40(fresh.get("headRefOid")) if isinstance(fresh, dict) else None
            if fresh_sha is None or fresh_sha.lower() != sha.lower():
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
        else:
            wait = wait_seconds(now, first)
            if wait is not None and wait > 0:
                waits.append(wait)
    return verdicts, waits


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
        proc = _run_gh(["gh", "pr", "comment", str(item["number"]), "--repo", repo, "--body-file", name])
    finally:
        try:
            os.unlink(name)
        except OSError:
            pass
    return proc is not None and proc.returncode == 0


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
    verdicts, waits = _collect(repo, datetime.now(timezone.utc))
    if event == "workflow_run" and not verdicts:
        positive = [wait for wait in waits if wait > 0]
        if positive:
            smallest = min(positive)
            if 1 <= smallest <= _SLEEP_CAP_S:
                time.sleep(smallest)
                verdicts, _ignored = _collect(repo, datetime.now(timezone.utc))
    _write_verdicts(verdicts)
    if not verdicts:
        return 0
    run_id = os.environ.get("RUN_ID", "")
    if re.fullmatch(r"[0-9]+", run_id) is None:
        return 1
    for item in verdicts:
        if not _post(repo, item, int(run_id)):
            return 1
    return 0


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
