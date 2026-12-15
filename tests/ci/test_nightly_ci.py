"""KAN-228: the free CI jobs run on main every night, and one issue tracks a failing night. Fully offline.

KAN-304: every run on main reports (the run the PR gate starts after a merge, and a push to main), not only
the nightly; the report script runs against a stub `gh` on PATH.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
TEXT = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
CI: dict[str, Any] = yaml.safe_load(TEXT)
TRIGGERS: dict[str, Any] = CI.get("on") or CI[True]  # YAML 1.1 reads a bare `on` as True
JOBS: dict[str, Any] = CI["jobs"]
REPORT: dict[str, Any] = JOBS.get("nightly-report", {})


def test_schedule_runs_at_2_23_utc_and_can_be_started_by_hand() -> None:
    assert TRIGGERS["schedule"] == [{"cron": "23 2 * * *"}]
    assert "workflow_dispatch" in TRIGGERS


def test_report_job_needs_every_other_job() -> None:
    others = set(JOBS) - {"nightly-report"}
    assert others and set(REPORT["needs"]) == others
    assert "pull_request" not in REPORT["if"]


def _report_runs(event: str, ref: str = "refs/heads/main", cancelled: bool = False) -> bool:
    """Evaluate the report job's `if:` for one run (the few operators it uses, nothing else)."""
    cond = " ".join(REPORT["if"].split())
    expr = (
        cond.replace("!cancelled()", "(not CANCELLED)")
        .replace("&&", " and ")
        .replace("||", " or ")
        .replace("github.event_name", "EVENT")
        .replace("github.ref", "REF")
    )
    # Fails closed: anything else (!=, contains(), github.ref_name, ...) needs this helper extended first.
    assert re.fullmatch(r"[\sA-Za-z_()'=/.-]+", expr), f"if: uses something _report_runs does not model: {expr}"
    return bool(eval(expr, {"__builtins__": {}}, {"EVENT": event, "REF": ref, "CANCELLED": cancelled}))


def test_every_run_on_main_reports_not_only_the_nightly() -> None:
    """KAN-304: the gate's post-merge run (workflow_dispatch) and a push to main open the issue too."""
    for event in ("schedule", "workflow_dispatch", "push"):
        assert _report_runs(event), event


def test_no_report_off_main_on_a_pull_request_or_when_cancelled() -> None:
    assert not _report_runs("pull_request", ref="refs/pull/1/merge")
    assert not _report_runs("workflow_dispatch", ref="refs/heads/some-branch")
    assert not _report_runs("push", ref="refs/heads/master")
    # A run on main cancelled by a newer one (same concurrency group) must not open an issue.
    assert not _report_runs("workflow_dispatch", cancelled=True)
    assert "always()" not in REPORT["if"]


def test_reports_run_one_at_a_time_so_two_cannot_open_two_issues() -> None:
    # Per commit: only a run on main's head reports, so the race is between runs on one commit, and a report
    # waiting in the queue can never be replaced by an older commit's report (which would skip).
    assert REPORT["concurrency"] == {"group": "ci-nightly-report-${{ github.sha }}", "cancel-in-progress": False}


def test_report_job_only_writes_issues() -> None:
    assert REPORT["permissions"] == {"contents": "read", "issues": "write"}
    assert CI["permissions"] == {"contents": "read"}
    assert all("permissions" not in j for n, j in JOBS.items() if n != "nightly-report")


def test_job_names_are_unique_so_no_required_check_is_shadowed() -> None:
    names = [j.get("name", n) for n, j in JOBS.items()]
    assert len(set(names)) == len(names)
    assert REPORT["name"] == "Nightly report"


def test_no_secret_but_the_github_token() -> None:
    assert "secrets." not in TEXT
    assert "pull_request_target" not in TEXT
    assert REPORT["env"]["GH_TOKEN"] == "${{ github.token }}"


def test_report_script_has_no_template_expressions() -> None:
    for step in REPORT["steps"]:
        assert "${{" not in step.get("run", "")


def test_report_script_opens_comments_and_closes() -> None:
    run = "\n".join(s.get("run", "") for s in REPORT["steps"])
    assert "Tests failed on main" in run and "nightly-failure" in run
    for verb in ("create", "comment", "close"):
        assert re.search(rf"gh issue {verb}", run), verb


def test_nightly_run_is_not_cancelled_by_a_push() -> None:
    assert "schedule" in CI["concurrency"]["group"]


def test_manual_run_has_its_own_group() -> None:
    """A manual run must not cancel the scheduled nightly, and the nightly must not cancel it."""
    group = CI["concurrency"]["group"]
    assert "'nightly-dispatch-{0}'" in group and "'nightly'" in group
    assert group.index("'nightly'") < group.index("workflow_dispatch")


def test_manual_run_on_another_branch_cannot_cancel_mains_post_merge_run() -> None:
    """KAN-304: a cancelled post-merge run reports nothing, so a dispatch elsewhere must not share its group."""
    group = CI["concurrency"]["group"]
    assert "format('nightly-dispatch-{0}', github.ref)" in group


def test_issue_close_is_one_loud_call() -> None:
    run = "\n".join(s.get("run", "") for s in REPORT["steps"])
    closes = [line for line in run.splitlines() if "gh issue close" in line]
    assert len(closes) == 1
    assert '--comment "$(cat comment.md)"' in closes[0]
    assert "comment-file" not in closes[0] and "||" not in closes[0] and "2>/dev/null" not in closes[0]


needs_bash = pytest.mark.skipif(
    # Windows: "bash" can resolve to WSL's launcher with no distro installed; the script only runs on
    # GitHub's Linux runners anyway.
    os.name == "nt" or shutil.which("bash") is None,
    reason="needs a Linux bash",
)

STUB_GH = """#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$STUB_LOG"
case "$1 $2" in
  "api repos/"*) printf '%s\\n' "$STUB_MAIN_SHA" ;;
  "issue list") printf '%s' "$STUB_OPEN" ;;
esac
"""


def _run_report(tmp_path: Path, results: str, main_sha: str, open_issues: str = "") -> list[str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True)
    gh = bin_dir / "gh"
    gh.write_text(STUB_GH, encoding="utf-8")
    gh.chmod(0o755)
    log = tmp_path / "gh.log"
    log.write_text("", encoding="utf-8")
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "STUB_LOG": str(log),
        "STUB_MAIN_SHA": main_sha,
        "STUB_OPEN": open_issues,
        "GH_TOKEN": "stub",
        "REPO": "owner/repo",
        "RUN_URL": "https://example.invalid/run/1",
        "RESULTS": results,
        "EVENT": "workflow_dispatch",
        "RUN_SHA": "abc123",
    }
    script = "\n".join(s.get("run", "") for s in REPORT["steps"])
    subprocess.run(["bash", "-c", script], cwd=tmp_path, env=env, check=True, timeout=30)
    return log.read_text(encoding="utf-8").splitlines()


@needs_bash
def test_red_run_on_mains_head_opens_the_issue(tmp_path: Path) -> None:
    calls = _run_report(tmp_path, "success failure success", main_sha="abc123")
    creates = [c for c in calls if c.startswith("issue create")]
    assert len(creates) == 1 and "Tests failed on main" in creates[0]
    body = (tmp_path / "body.md").read_text(encoding="utf-8")
    assert "Started by: workflow_dispatch" in body and "Commit: abc123" in body


@needs_bash
def test_green_run_on_mains_head_closes_the_open_issue(tmp_path: Path) -> None:
    calls = _run_report(tmp_path, "success success", main_sha="abc123", open_issues="7\n")
    assert any(c.startswith("issue close 7") for c in calls)
    assert not any(c.startswith(("issue create", "issue comment")) for c in calls)


@needs_bash
def test_run_on_an_older_commit_leaves_the_issue_alone(tmp_path: Path) -> None:
    """A late run on an older commit must not close (or open) the issue for main's newer head."""
    for results in ("success success", "failure success"):
        calls = _run_report(tmp_path / results.replace(" ", "-"), results, main_sha="def456", open_issues="7\n")
        assert calls and all(c.startswith("api ") for c in calls), calls


@needs_bash
def test_a_skipped_job_is_not_a_failure(tmp_path: Path) -> None:
    """KAN-310: a skipped job (an unmet if) must not open a false "Tests failed on main" issue."""
    calls = _run_report(tmp_path, "success skipped success", main_sha="abc123", open_issues="7\n")
    assert not any(c.startswith(("issue create", "issue comment")) for c in calls), calls


@needs_bash
def test_a_skipped_job_alone_never_closes_the_issue(tmp_path: Path) -> None:
    """A skipped job is not a failure (KAN-310) but not a pass either: the open issue stays."""
    calls = _run_report(tmp_path, "success skipped", main_sha="abc123", open_issues="7\n")
    assert not any(c.startswith(("issue create", "issue comment", "issue close")) for c in calls), calls


@needs_bash
def test_an_unknown_result_counts_as_failed(tmp_path: Path) -> None:
    calls = _run_report(tmp_path, "success surprise", main_sha="abc123")
    assert sum(c.startswith("issue create") for c in calls) == 1


@needs_bash
@pytest.mark.parametrize("bad", ["failure", "cancelled"])
def test_failure_and_cancelled_still_count_as_failed(tmp_path: Path, bad: str) -> None:
    calls = _run_report(tmp_path, f"success {bad} skipped", main_sha="abc123")
    assert sum(c.startswith("issue create") for c in calls) == 1
