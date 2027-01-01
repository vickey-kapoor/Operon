"""Free backup review (KAN-337). Offline: no network, no GitHub."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.ci.conftest import load_script

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
WF = ROOT / ".github" / "workflows" / "backup-review.yml"


gate = load_script("pr_gate")
br = load_script("backup_review")

HEAD = "a" * 40
OTHER = "b" * 40
NOW = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
DUE_AT = NOW - timedelta(seconds=br.BACKUP_AFTER_S)


def test_marker_and_hour_match_the_gate() -> None:
    assert br.MARKER == gate.BACKUP_MARKER
    assert br.BACKUP_AFTER_S == 3600


def test_review_due_at_the_hour_boundary() -> None:
    assert br.review_due(NOW, NOW - timedelta(seconds=br.BACKUP_AFTER_S - 1)) is False
    assert br.review_due(NOW, NOW - timedelta(seconds=br.BACKUP_AFTER_S)) is True
    assert br.review_due(NOW, NOW - timedelta(seconds=br.BACKUP_AFTER_S + 1)) is True


def test_review_due_needs_an_aware_clock() -> None:
    assert br.review_due(NOW, None) is False
    assert br.review_due(NOW.replace(tzinfo=None), DUE_AT) is False
    assert br.review_due(NOW, DUE_AT.replace(tzinfo=None)) is False


def test_wait_seconds_none_without_a_clock_zero_when_due_and_the_remainder_before() -> None:
    assert br.wait_seconds(NOW, None) is None
    assert br.wait_seconds(NOW.replace(tzinfo=None), DUE_AT) is None
    assert br.wait_seconds(NOW, DUE_AT) == 0
    assert br.wait_seconds(NOW, NOW - timedelta(seconds=br.BACKUP_AFTER_S - 1)) == 1
    assert br.wait_seconds(NOW, NOW - timedelta(seconds=br.BACKUP_AFTER_S - 10)) == 10


def _codex(sha: str, status: str = "completed", unresolved: bool = False) -> dict[str, Any]:
    state = {"commit_sha": sha, "status": status, "has_unresolved_findings": unresolved}
    return {
        "user": {"login": "chatgpt-codex-connector[bot]"},
        "body": "<!-- codex-review-state:v1 " + json.dumps({"code_review": state}) + " -->",
    }


def _backup(sha: str, base: str = "main") -> dict[str, Any]:
    payload = {
        "commit_sha": sha,
        "status": "completed",
        "has_unresolved_findings": False,
        "run_id": 1,
        "base": base,
    }
    return {"user": {"login": "github-actions[bot]"}, "body": "<!-- " + br.MARKER + " " + json.dumps(payload) + " -->"}


def test_should_review_stops_for_a_completed_codex_review_of_this_head() -> None:
    assert br.should_review(NOW, DUE_AT, HEAD, [_codex(HEAD, unresolved=False)]) is False
    assert br.should_review(NOW, DUE_AT, HEAD, [_codex(HEAD, unresolved=True)]) is False


def test_should_review_allows_another_sha_and_an_in_progress_codex_review() -> None:
    assert br.should_review(NOW, DUE_AT, HEAD, [_codex(OTHER)]) is True
    assert br.should_review(NOW, DUE_AT, HEAD, [_codex(HEAD, status="in_progress")]) is True


def _kept_run() -> dict[str, Any]:
    return {"status": "completed", "conclusion": "success", "verdict_artifact": True}


def test_should_review_stops_when_a_backup_marker_names_this_head() -> None:
    runs = {1: _kept_run()}
    assert br.should_review(NOW, DUE_AT, HEAD, [_backup(HEAD)], backup_runs=runs) is False
    assert br.should_review(NOW, DUE_AT, HEAD, [_backup(OTHER)], backup_runs=runs) is True


def test_a_successful_run_whose_verdict_artifact_is_gone_is_retried() -> None:
    """The workflow keeps the verdict artifact for 14 days. After it expires, the head is reviewed again."""
    expired = {1: {"status": "completed", "conclusion": "success", "verdict_artifact": False}}
    assert br.should_review(NOW, DUE_AT, HEAD, [_backup(HEAD)], backup_runs=expired) is True
    assert br._verdict_artifact_present({"artifacts": [{"name": "backup-review", "expired": True}]}) is False
    assert br._verdict_artifact_present({"artifacts": [{"name": "backup-review", "expired": False}]}) is True


def test_a_review_against_another_base_does_not_count_after_retarget() -> None:
    """A clean review of the diff against a feature branch does not cover the same head retargeted at main."""
    runs = {1: _kept_run()}
    assert br.should_review(NOW, DUE_AT, HEAD, [_backup(HEAD, base="feature")], backup_runs=runs) is True


def test_a_failed_backup_run_is_not_reviewed_and_is_retried() -> None:
    """A marker whose workflow failed does not count. The next pass reviews that head again."""
    failed = {1: {"status": "completed", "conclusion": "failure"}}
    assert br.should_review(NOW, DUE_AT, HEAD, [_backup(HEAD)], backup_runs=failed) is True
    assert br.should_review(NOW, DUE_AT, HEAD, [_backup(HEAD)], backup_runs={}) is True
    assert br.should_review(NOW, DUE_AT, HEAD, [_backup(HEAD)]) is True


def test_should_review_is_false_before_the_hour() -> None:
    early = NOW - timedelta(seconds=br.BACKUP_AFTER_S - 1)
    assert br.should_review(NOW, early, HEAD, []) is False


def _added(path: str, line: str) -> str:
    return f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -0,0 +1 @@\n+{line}\n"


def test_review_diff_flags_pull_request_target() -> None:
    assert br.review_diff(_added("ci.yml", "  pull_request_target:")) == ["ci.yml: pull_request_target"]


def test_review_diff_flags_secrets_inherit() -> None:
    assert "a.yml: secrets inherit" in br.review_diff(_added("a.yml", "    secrets: inherit"))
    assert "a.yml: secrets inherit" in br.review_diff(_added("a.yml", "SECRETS:INHERIT"))


def test_review_diff_flags_shell_true() -> None:
    assert br.review_diff(_added("a.py", "subprocess.run(cmd, shell=True)")) == ["a.py: shell true"]
    assert br.review_diff(_added("a.py", "subprocess.run(cmd, shell=true)")) == []


def test_review_diff_flags_dynamic_exec() -> None:
    assert br.review_diff(_added("a.py", "eval(code)")) == ["a.py: dynamic exec"]
    assert br.review_diff(_added("a.py", "exec(code)")) == ["a.py: dynamic exec"]
    assert br.review_diff(_added("a.py", "model.eval(code)")) == []


def test_review_diff_flags_bind_all_interfaces() -> None:
    assert br.review_diff(_added("a.py", 'host = "0.0.0.0"')) == ["a.py: bind all interfaces"]


def test_review_diff_flags_tls_verify_disabled() -> None:
    assert br.review_diff(_added("a.py", "requests.get(url, verify=False)")) == ["a.py: tls verify disabled"]


def test_review_diff_ignores_a_removed_pull_request_target_line() -> None:
    diff = """diff --git a/ci.yml b/ci.yml
--- a/ci.yml
+++ b/ci.yml
@@ -1 +0,0 @@
-  pull_request_target:
"""
    assert br.review_diff(diff) == []


def test_review_diff_a_small_python_change_is_clean() -> None:
    diff = """diff --git a/src/operon/foo.py b/src/operon/foo.py
--- a/src/operon/foo.py
+++ b/src/operon/foo.py
@@ -1,2 +1,2 @@
-def old():
-    return 1
+def greet():
+    return 2
"""
    assert br.review_diff(diff) == []


@pytest.mark.parametrize("mark", ["\u2028", "\u2029", "\x85", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\r"])
def test_review_diff_reads_an_added_line_past_an_odd_line_mark(mark: str) -> None:
    line = f"x = 1{mark}subprocess.run(cmd, shell=True)"
    assert br.review_diff(_added("a.py", line)) == ["a.py: shell true"]


def test_review_diff_does_not_take_text_after_an_odd_line_mark_as_an_added_line() -> None:
    diff = "+++ b/a.py\n@@ -1,2 +1,2 @@\n x = 1\u2028+subprocess.run(cmd, shell=True)\n-a\n+b\n"
    assert br.review_diff(diff) == []


@pytest.mark.parametrize("line", ["++eval(code)", "++ eval(code)", "++ b/eval(code)", "++\teval(code)"])
def test_review_diff_reads_an_added_line_that_starts_with_two_plus_signs(line: str) -> None:
    assert br.review_diff(_added("a.py", line)) == ["a.py: dynamic exec"]


def test_review_diff_an_added_line_that_looks_like_a_header_does_not_rename_the_file() -> None:
    assert br.review_diff(_added("a.py", "++ b/other.py") + "+eval(code)\n") == ["a.py: dynamic exec"]


def test_review_diff_still_reads_each_file_header_after_a_hunk() -> None:
    """A header's own path is not scanned, and the next file's findings carry its own name."""
    diff = _added("a.py", "++x") + _added("eval(1).py", "x = 1") + _added("b.py", "eval(code)")
    assert br.review_diff(diff) == ["b.py: dynamic exec"]


def test_review_diff_flags_a_binary_patch() -> None:
    assert "diff: binary file" in br.review_diff("diff --git a/a.bin b/a.bin\nGIT binary patch\n")
    assert br.review_diff("Binary files a/a.png and b/a.png differ\n") == ["diff: binary file"]


def test_review_diff_a_huge_diff_is_only_too_large() -> None:
    prefix = "+subprocess.run(cmd, shell=True)\n"
    diff = prefix + ("x" * (1_000_001 - len(prefix)))
    assert len(diff) == 1_000_001
    assert br.review_diff(diff) == ["diff: diff too large"]


def _run_for(sha: str, unresolved: bool, run_id: int = 42) -> dict[str, Any]:
    return {
        "id": run_id,
        "path": gate.BACKUP_WORKFLOW,
        "event": "workflow_dispatch",
        "head_branch": "main",
        "status": "completed",
        "conclusion": "success",
        "verdicts": [{"commit_sha": sha, "has_unresolved_findings": unresolved, "pr": 3, "base": "main"}],
    }


@pytest.mark.parametrize("findings", [[], ["a.py: shell true"]])
def test_comment_body_round_trips_through_the_gate(findings: list[str]) -> None:
    body = br.comment_body(HEAD, findings, 42)
    comment = {"user": {"login": gate.BACKUP_BOT}, "body": body}
    verdict, problem = gate.backup_verdict([comment], HEAD, [_run_for(HEAD, bool(findings))], 3)
    assert problem is None
    assert verdict == {"commit_sha": HEAD, "has_unresolved_findings": bool(findings), "run_id": 42}


def _cli(cmd: str, stdin: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [PY, str(ROOT / "scripts" / "backup_review.py"), cmd],
        input=stdin,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def _due_payload(elapsed: int | None) -> str:
    first = datetime(2026, 1, 1, tzinfo=timezone.utc)
    now = first + timedelta(seconds=0 if elapsed is None else elapsed)
    return json.dumps(
        {
            "now": now.isoformat(),
            "first_run_at": None if elapsed is None else first.isoformat(),
            "head": HEAD,
            "comments": [],
        }
    )


def test_cli_due_and_review_use_stdin_and_no_network() -> None:
    """Not due just before the hour, due at the hour.

    With a usable clock one second early the line is ``wait 1`` (seconds left).
    At the hour it is ``due``. With no clock it is ``not-due``.
    """
    before = _cli("due", _due_payload(br.BACKUP_AFTER_S - 1))
    at = _cli("due", _due_payload(br.BACKUP_AFTER_S))
    missing = _cli("due", _due_payload(None))
    assert before.returncode == 0 and before.stdout.strip() == "wait 1"
    assert at.returncode == 0 and at.stdout.strip() == "due"
    assert missing.returncode == 0 and missing.stdout.strip() == "not-due"
    reviewed = _cli("review", _added("a.py", "subprocess.run(cmd, shell=True)"))
    assert reviewed.returncode == 0
    payload = json.loads(reviewed.stdout)
    assert payload["has_unresolved_findings"] is True
    assert "a.py: shell true" in payload["findings"]


def test_an_empty_verdict_list_does_not_create_the_artifact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "verdicts.json"
    monkeypatch.setenv("BACKUP_OUT", str(out))
    br._write_verdicts([])
    assert not out.exists()
    br._write_verdicts([{"commit_sha": HEAD, "has_unresolved_findings": False, "pr": 1}])
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["verdicts"][0]["commit_sha"] == HEAD


def _run_with_collects(
    monkeypatch: pytest.MonkeyPatch, event: str, answers: list[tuple[list[dict[str, Any]], list[int]]]
) -> tuple[list[float], list[list[dict[str, Any]]]]:
    slept: list[float] = []
    written: list[list[dict[str, Any]]] = []
    calls = iter(answers)
    monkeypatch.setattr(br.time, "sleep", lambda seconds: slept.append(seconds))
    monkeypatch.setenv("REPO", "o/r")
    monkeypatch.setenv("GH_TOKEN", "t")
    monkeypatch.setenv("EVENT_NAME", event)
    monkeypatch.delenv("GITHUB_REF", raising=False)
    monkeypatch.setattr(br, "_collect", lambda repo, now: (*next(calls), True))
    monkeypatch.setattr(br, "_write_verdicts", written.append)
    assert br.cmd_run() == 0
    return slept, written


def test_a_workflow_run_waits_for_the_smallest_pending_review_then_collects_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A silent Codex must not delay the review by a throttled schedule: the run waits the hour out itself."""
    slept, written = _run_with_collects(monkeypatch, "workflow_run", [([], [900, 30, 0]), ([], [])])
    assert slept == [30]
    assert written == [[]]


def test_a_workflow_run_does_not_wait_when_a_review_is_already_due(monkeypatch: pytest.MonkeyPatch) -> None:
    slept, _written = _run_with_collects(monkeypatch, "workflow_run", [([], [])])
    assert slept == []


def test_a_workflow_run_does_not_wait_longer_than_the_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    slept, _written = _run_with_collects(monkeypatch, "workflow_run", [([], [br._SLEEP_CAP_S + 1])])
    assert slept == []
    assert br._SLEEP_CAP_S == 4200


def test_a_schedule_or_dispatch_run_never_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    for event in ("schedule", "workflow_dispatch"):
        slept, _written = _run_with_collects(monkeypatch, event, [([], [30])])
        assert slept == [], event


def _pull(number: int, *, draft: bool = False, full: str = "o/r", base: str = "main") -> dict[str, Any]:
    return {
        "number": number,
        "draft": draft,
        "head": {"sha": "a" * 40, "repo": {"full_name": full}},
        "base": {"ref": base},
    }


def test_open_pulls_reads_every_page_past_the_first_twenty() -> None:
    """Two pulls-API pages are one list. The 21st pull request is not dropped, and a draft and a fork are."""
    first = [_pull(n) for n in range(1, 21)]
    second = [_pull(21), _pull(22, draft=True), _pull(23, full="other/repo"), _pull(24, base="feature")]
    text = json.dumps(first) + json.dumps(second)
    numbers = [item["number"] for item in br.open_pulls(text, "o/r")]
    assert numbers == list(range(1, 22))
    assert 21 in numbers
    assert 24 not in numbers


def test_concatenated_comment_pages_are_one_list() -> None:
    text = '[{"id": 1}]' + '[{"id": 2}, {"id": 3}]'
    assert br._json_arrays(text) == [{"id": 1}, {"id": 2}, {"id": 3}]


def test_a_base_ref_with_dotdot_or_odd_characters_is_refused() -> None:
    assert br._base_ref("main") == "main"
    assert br._base_ref("feature/name") == "feature/name"
    assert br._base_ref("a..b") is None
    assert br._base_ref("has space") is None


def test_fetch_backup_runs_reads_the_matching_artifact() -> None:
    body = br.comment_body(HEAD, [], 9)
    comment = {"user": {"login": gate.BACKUP_BOT}, "body": body}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr(
            "verdicts.json",
            json.dumps({"verdicts": [{"commit_sha": HEAD, "has_unresolved_findings": False, "pr": 3}]}),
        )
    blob = buf.getvalue()

    def fetch(endpoint: str) -> dict[str, Any] | None:
        if endpoint == "repos/o/r/actions/runs/9":
            return {
                "id": 9,
                "path": gate.BACKUP_WORKFLOW,
                "event": "schedule",
                "head_branch": "main",
                "status": "completed",
                "conclusion": "success",
            }
        if endpoint == "repos/o/r/actions/runs/9/artifacts?per_page=100":
            return {"artifacts": [{"name": "other", "id": 1}, {"name": "backup-review", "id": 4}]}
        return None

    def fetch_zip(endpoint: str) -> bytes | None:
        assert endpoint == "repos/o/r/actions/artifacts/4/zip"
        return blob

    runs = gate.fetch_backup_runs("o/r", [comment], fetch=fetch, fetch_zip=fetch_zip)
    assert runs == [
        {
            "id": 9,
            "path": gate.BACKUP_WORKFLOW,
            "event": "schedule",
            "head_branch": "main",
            "status": "completed",
            "conclusion": "success",
            "verdicts": [{"commit_sha": HEAD, "has_unresolved_findings": False, "pr": 3}],
        }
    ]
    assert gate.fetch_backup_runs("not a repo", [comment], fetch=fetch, fetch_zip=fetch_zip) == []
    bad = {"user": {"login": gate.BACKUP_BOT}, "body": "<!-- " + br.MARKER + ' {"run_id": true} -->'}
    assert gate.fetch_backup_runs("o/r", [bad], fetch=fetch, fetch_zip=fetch_zip) == []


def test_backup_review_workflow_exists_and_is_not_free() -> None:
    assert WF.is_file()
    path = ".github/workflows/backup-review.yml"
    assert path not in gate.WORKFLOWS_FREE
    assert gate.classify([gate.ChangedFile(path, "added")], False)[0] == "needs-vickey"


def test_backup_review_cancels_an_older_run() -> None:
    """Check completions cancel each other. A schedule does not cancel the run waiting out the hour."""
    doc = yaml.safe_load(WF.read_text(encoding="utf-8"))
    concurrency = doc["concurrency"]
    assert concurrency["cancel-in-progress"] is True
    group = concurrency["group"]
    assert group == "${{ github.event_name == 'workflow_run' && 'backup-review-checks' || 'backup-review-timer' }}"
    assert "github.event_name" in group and "workflow_run" in group


def test_backup_review_workflow_shape() -> None:
    text = WF.read_text(encoding="utf-8")
    assert "pull_request_target" not in text.replace("never pull_request_target", "")
    assert "secrets." not in text
    assert "self-hosted" not in text
    assert "jit-runner" not in text
    doc = yaml.safe_load(text)
    on = doc[True]
    assert set(on) == {"workflow_run", "schedule", "workflow_dispatch"}
    assert on["workflow_run"]["workflows"] == ["Check code (tests, lint, types)", "Security", "Red test"]
    assert on["workflow_run"]["types"] == ["completed"]
    assert [item["cron"] for item in on["schedule"]] == ["*/30 * * * *"]
    assert doc["permissions"] == {}
    job = doc["jobs"]["review"]
    assert job["timeout-minutes"] == 75  # the one-hour wait of a workflow_run plus the review itself
    assert str(job["if"]).startswith("github.ref == 'refs/heads/main'")
    assert job["permissions"] == {"contents": "read", "pull-requests": "write", "actions": "read"}
    checkout = next(step for step in job["steps"] if "checkout" in step.get("uses", ""))
    assert checkout["uses"].startswith("actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1")
    assert checkout["with"]["persist-credentials"] is False
    assert checkout["with"]["ref"] == "${{ github.event.repository.default_branch }}"
    upload = next(step for step in job["steps"] if "upload-artifact" in step.get("uses", ""))
    assert upload["uses"].startswith("actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9")
    assert upload["with"]["name"] == "backup-review"
    run = next(step for step in job["steps"] if step.get("run"))
    assert run["run"] == "python3 scripts/backup_review.py run"
    assert run["env"]["EVENT_NAME"] == "${{ github.event_name }}"


# --- the real _collect: a wait only when a backup could come of it (KAN-528) ---------------------------------


def _collect_with(monkeypatch: pytest.MonkeyPatch, *pulls: list[dict[str, Any]]) -> tuple[list[Any], list[int]]:
    """``_collect`` over one pull request per comment list (numbers 1, 2, ...), each first run 10*n minutes old."""
    shas = [chr(ord("a") + index) * 40 for index in range(len(pulls))]
    listed = [{**_pull(number), "head": {"sha": sha, "repo": {"full_name": "o/r"}}}
              for number, sha in enumerate(shas, start=1)]

    def gh_text(args: list[str]) -> str:
        endpoint = args[-1]
        if endpoint.endswith("/comments"):
            return json.dumps(pulls[int(endpoint.split("/")[-2]) - 1])
        assert endpoint == "repos/o/r/pulls?state=open&per_page=100", endpoint
        return json.dumps(listed)

    def gh_json(args: list[str]) -> Any:
        endpoint = args[1]
        if "head_sha=" in endpoint:
            number = shas.index(endpoint.split("head_sha=")[1].split("&")[0]) + 1
            return {"workflow_runs": [{"created_at": (NOW - timedelta(minutes=10 * number)).isoformat()}]}
        if endpoint == "repos/o/r/actions/runs/1":
            return {"status": "completed", "conclusion": "success"}
        assert endpoint == "repos/o/r/actions/runs/1/artifacts?per_page=100", endpoint
        return {"artifacts": [{"name": "backup-review"}]}

    monkeypatch.setattr(br.gate_common, "gh_text", gh_text)
    monkeypatch.setattr(br.gate_common, "gh_json", gh_json)
    return br._collect("o/r", NOW)[:2]


def test_no_wait_for_a_head_codex_already_reviewed(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _collect_with(monkeypatch, [_codex(HEAD)]) == ([], [])


def test_no_wait_for_a_head_that_already_has_a_backup(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _collect_with(monkeypatch, [_backup(HEAD)]) == ([], [])


@pytest.mark.parametrize("comments", [[], [_codex(HEAD, status="in_progress")], [_codex(OTHER)]])
def test_an_unreviewed_head_waits_out_the_rest_of_the_hour(
    monkeypatch: pytest.MonkeyPatch, comments: list[dict[str, Any]]
) -> None:
    assert _collect_with(monkeypatch, comments) == ([], [br.BACKUP_AFTER_S - 600])


def test_only_the_unreviewed_pull_request_adds_a_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _collect_with(monkeypatch, [_codex(HEAD)], []) == ([], [br.BACKUP_AFTER_S - 1200])


# --- the wait is sliced, so it ends when Codex answers (KAN-528) ---------------------------------------------


class _Clock:
    """Stands in for ``time`` in the script: a sleep only moves the clock."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


DONE = [{"number": "1"}]


def _wait_run(
    monkeypatch: pytest.MonkeyPatch, answer: Any
) -> tuple[_Clock, list[tuple[float, list[dict[str, Any]]]]]:
    """``cmd_run`` with ``answer(elapsed)`` as ``_collect``. Returns the clock and what was posted, and when."""
    clock = _Clock()
    posted: list[tuple[float, list[dict[str, Any]]]] = []
    reads: list[float] = []

    def collect(repo: str, now: datetime) -> Any:
        reads.append(clock.now)
        assert len(reads) < 100, "the wait never ends"
        return answer(clock.now - 1000)

    monkeypatch.setattr(br, "time", clock)
    monkeypatch.setattr(br, "_collect", collect)
    monkeypatch.setattr(br, "_write_verdicts", lambda items: items and posted.append((clock.now - 1000, items)))
    monkeypatch.setattr(br, "_post", lambda repo, item, run_id: True)
    monkeypatch.setenv("REPO", "o/r")
    monkeypatch.setenv("GH_TOKEN", "t")
    monkeypatch.setenv("RUN_ID", "5")
    monkeypatch.setenv("EVENT_NAME", "workflow_run")
    monkeypatch.delenv("GITHUB_REF", raising=False)
    assert br.cmd_run() == 0
    return clock, posted


def _due_at_the_hour(elapsed: float) -> Any:
    return ([], [int(3600 - elapsed)], True) if elapsed < 3600 else (DONE, [], True)


def test_the_wait_ends_in_the_slice_where_codex_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    clock, posted = _wait_run(monkeypatch, lambda t: ([], [int(3600 - t)] if t < 700 else [], True))
    assert clock.slept == [300, 300, 300] and posted == []


def test_an_unanswered_head_is_still_reviewed_at_the_hour(monkeypatch: pytest.MonkeyPatch) -> None:
    clock, posted = _wait_run(monkeypatch, _due_at_the_hour)
    assert posted == [(3600, DONE)] and sum(clock.slept) == 3600
    assert max(clock.slept) == br._SLEEP_SLICE_S == 300


def test_a_failed_read_during_the_wait_does_not_end_it(monkeypatch: pytest.MonkeyPatch) -> None:
    def answer(elapsed: float) -> Any:
        if 300 <= elapsed <= 900:
            return [], [], False
        return _due_at_the_hour(elapsed)

    _clock, posted = _wait_run(monkeypatch, answer)
    assert posted == [(3600, DONE)]


def test_a_failed_read_keeps_the_known_deadline_over_a_later_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """The unreadable pull request is due first, and another one reads fine with a longer wait."""
    def answer(elapsed: float) -> Any:
        if elapsed == 0:
            return [], [450, 3000], True
        return (DONE, [], True) if elapsed >= 450 else ([], [int(3000 - elapsed)], False)

    _clock, posted = _wait_run(monkeypatch, answer)
    assert posted == [(450, DONE)]


def test_reads_that_keep_failing_stop_at_the_known_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    clock, posted = _wait_run(monkeypatch, lambda t: ([], [3600], True) if t == 0 else ([], [], False))
    assert sum(clock.slept) == 3600 and posted == []


def test_new_waits_never_carry_the_total_past_the_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """A new head keeps arriving, each with its own wait. Sleeping and reading together stay under the cap."""
    clock = _Clock()
    monkeypatch.setattr(br, "time", clock)

    def collect(repo: str, now: datetime) -> Any:
        clock.now += 100  # the reads themselves take time
        assert clock.now < 100_000, "the wait never ends"
        return [], [900], True

    monkeypatch.setattr(br, "_collect", collect)
    assert br._wait_for_review("o/r", 900) == []
    assert clock.now - 1000 <= br._SLEEP_CAP_S + 100


@pytest.mark.parametrize("broken", ["list", "comments", "runs", "diff", "head", "moved", None])
def test_collect_says_when_a_read_failed(monkeypatch: pytest.MonkeyPatch, broken: str | None) -> None:
    def gh_text(args: list[str]) -> str | None:
        endpoint = args[-1]
        if endpoint.endswith("/comments"):
            return None if broken == "comments" else "[]"
        if "/compare/" in endpoint:
            return None if broken == "diff" else ""
        return None if broken == "list" else json.dumps([_pull(1)])

    def gh_json(args: list[str]) -> Any:
        if args[0] == "pr":
            return None if broken == "head" else {"headRefOid": OTHER if broken == "moved" else HEAD}
        if broken == "runs":
            return None
        return {"workflow_runs": [{"created_at": DUE_AT.isoformat()}]}

    monkeypatch.setattr(br.gate_common, "gh_text", gh_text)
    monkeypatch.setattr(br.gate_common, "gh_json", gh_json)
    verdicts, waits, complete = br._collect("o/r", NOW)
    assert complete is (broken is None) and waits == []
    assert bool(verdicts) is (broken is None)


def _posting_run(
    monkeypatch: pytest.MonkeyPatch, prs: tuple[int, ...], lost: int, seen_on_look: int | None
) -> tuple[int, list[str], list[float], int]:
    """``cmd_run`` over ``prs`` where the post to ``lost`` gets no reply. Returns rc, posts, sleeps and looks."""
    posts: list[str] = []
    looks: list[str] = []
    slept: list[float] = []
    verdicts = [{"number": str(n), "pr": n, "commit_sha": HEAD, "findings": [], "base": "main"} for n in prs]

    def run_gh(args: list[str]) -> Any:
        posts.append(args[2])
        return None if args[2] == str(lost) else subprocess.CompletedProcess(args, 0)

    def gh_text(args: list[str]) -> str:
        assert args == ["api", "--paginate", f"repos/o/r/issues/{lost}/comments"]
        looks.append(args[-1])
        if seen_on_look is None or len(looks) < seen_on_look:
            return "[]"
        comment = {"user": {"login": br._BACKUP_BOT}, "body": br.comment_body(HEAD, [], 5, lost, "main")}
        return "[]\n" + json.dumps([comment])

    monkeypatch.setattr(br.gate_common, "run_gh", run_gh)
    monkeypatch.setattr(br.gate_common, "gh_text", gh_text)
    monkeypatch.setattr(br.time, "sleep", slept.append)
    monkeypatch.setattr(br, "_collect", lambda repo, now: (verdicts, [], True))
    monkeypatch.setattr(br, "_write_verdicts", lambda items: None)
    monkeypatch.setenv("REPO", "o/r")
    monkeypatch.setenv("GH_TOKEN", "t")
    monkeypatch.setenv("RUN_ID", "5")
    monkeypatch.setenv("EVENT_NAME", "schedule")
    monkeypatch.delenv("GITHUB_REF", raising=False)
    return br.cmd_run(), posts, slept, len(looks)


@pytest.mark.parametrize("look", [1, 3])
def test_a_lost_post_reply_is_looked_for_and_never_posted_twice(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], look: int
) -> None:
    rc, posts, slept, looks = _posting_run(monkeypatch, (1, 2, 3), lost=2, seen_on_look=look)
    assert (rc, posts, looks) == (0, ["1", "2", "3"], look)
    assert slept == [5] * (look - 1)
    assert "::warning::" not in capsys.readouterr().out


def test_a_post_that_is_not_found_warns_and_the_others_still_post(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rc, posts, slept, looks = _posting_run(monkeypatch, (1, 2, 3), lost=2, seen_on_look=None)
    assert (rc, posts, looks, slept) == (0, ["1", "2", "3"], 3, [5, 5])
    assert "::warning::PR 2: " in capsys.readouterr().out


def test_a_run_that_posted_nothing_ends_red(monkeypatch: pytest.MonkeyPatch) -> None:
    rc, posts, _slept, looks = _posting_run(monkeypatch, (2,), lost=2, seen_on_look=None)
    assert (rc, posts, looks) == (1, ["2"], 3)
