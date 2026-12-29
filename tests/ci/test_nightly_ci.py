"""KAN-228: the free CI jobs run on main every night, and one issue tracks a failing night. Fully offline.

KAN-304: every run on main reports (the run the PR gate starts after a merge, and a push to main), not only
the nightly; the report script runs against a stub `gh` on PATH.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.ci.conftest import load_script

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
    # actions: read is for downloading the scorecards (KAN-247); still no write but issues.
    # checks: read is for the dropped Mac job's annotation.
    assert REPORT["permissions"] == {"contents": "read", "issues": "write", "actions": "read", "checks": "read"}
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
case "$*" in
  *"filter=all"*) jq -r "${@: -1}" "${STUB_ALL_JOBS:-$STUB_JOBS}" ;;
  *"/jobs?"*) [ -z "${STUB_FAIL_JOBS:-}" ] || exit 1; jq -r "${@: -1}" "$STUB_JOBS" ;;
  *"/check-runs/${STUB_OTHER_ID:-none}/annotations"*) printf 'Canceling since a newer request\\n' ;;
  *"/annotations"*) [ -z "${STUB_FAIL_NOTES:-}" ] || exit 1; printf '%s\\n' "$STUB_NOTES" ;;
  "api repos/"*) printf '%s\\n' "$STUB_MAIN_SHA" ;;
  "issue list"*) printf '%s' "$STUB_OPEN" ;;
esac
"""


def _run_report(tmp_path: Path, results: str, main_sha: str, open_issues: str = "", **extra: str) -> list[str]:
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
        "RUN_ID": "1",
        "RUN_ATTEMPT": "1",
        "MAC_RESULT": "success",
        "ROOM_RESULT": "success",
        "MAC_MAX_ATTEMPTS": REPORT["env"]["MAC_MAX_ATTEMPTS"],
        **extra,
    }
    # Only the failure-issue step: the free score steps (KAN-247) run on a schedule only and have their own tests.
    script = "\n".join(s.get("run", "") for s in REPORT["steps"] if "if" not in s)
    done = subprocess.run(["bash", "-c", script], cwd=tmp_path, env=env, check=True, timeout=30,
                          capture_output=True, text=True)
    (tmp_path / "stdout.txt").write_text(done.stdout, encoding="utf-8")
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


# ---------- a Mac job GitHub dropped for want of a free Mac ----------

needs_jq = pytest.mark.skipif(shutil.which("jq") is None, reason="the stub gh runs the real filter through jq")
MAC_NAME = JOBS["test-macos"]["name"]
NOTE = "The job was not acquired by Runner of type hosted even after multiple attempts"


def _mac_report(tmp_path: Path, results: str = "success cancelled skipped", *, attempt: str = "1",
                job: dict[str, Any] | None = None, open_issues: str = "", **extra: str) -> list[str]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    mac = {"id": 55, "name": MAC_NAME, "conclusion": "cancelled", "runner_id": 0, "steps": [], **(job or {})}
    jobs = tmp_path / "jobs.json"
    jobs.write_text(json.dumps({"jobs": [{"id": 54, "name": "Lint", "conclusion": "success"}, mac]}), encoding="utf-8")
    env = {"MAC_RESULT": "cancelled", "RUN_ATTEMPT": attempt, "STUB_JOBS": str(jobs), "STUB_NOTES": NOTE, **extra}
    return _run_report(tmp_path, results, "abc123", open_issues, **env)


def _writes_to_issues(calls: list[str]) -> list[str]:
    return [c for c in calls if c.startswith(("issue create", "issue comment", "issue close"))]


@needs_bash
@needs_jq
@pytest.mark.parametrize("attempt", ["1", "2", "3"])
@pytest.mark.parametrize("result", ["abandoned", "cancelled"])  # GitHub gives needs.*.result "abandoned" for a drop
def test_a_dropped_mac_job_only_warns_while_it_will_be_re_run(tmp_path: Path, attempt: str, result: str) -> None:
    calls = _mac_report(tmp_path, f"success {result} skipped", attempt=attempt, open_issues="7\n", MAC_RESULT=result)
    assert _writes_to_issues(calls) == []
    out = (tmp_path / "stdout.txt").read_text(encoding="utf-8")
    assert f"::warning::No Mac was available for the Mac tests (attempt {attempt} of 4)" in out
    assert any(f"/runs/1/attempts/{attempt}/jobs?" in c for c in calls)


@needs_bash
@needs_jq
def test_the_last_attempt_opens_the_no_mac_issue_or_comments_on_the_open_one(tmp_path: Path) -> None:
    calls = _mac_report(tmp_path / "new", attempt="4")
    (create,) = _writes_to_issues(calls)
    assert create.startswith("issue create") and "No Mac was available for the tests on main" in create
    assert "--label nightly-failure" in create
    calls = _mac_report(tmp_path / "open", attempt="4", open_issues="7\n")
    (comment,) = _writes_to_issues(calls)
    assert comment.startswith("issue comment 7")


@needs_bash
@needs_jq
@pytest.mark.parametrize(
    "case",
    [
        {"results": "failure cancelled", "extra": {}},  # a drop and a real failure
        {"results": "failure abandoned", "extra": {"MAC_RESULT": "abandoned"}},
        {"job": {"conclusion": "failure", "runner_id": 9, "steps": [{}]}, "extra": {"MAC_RESULT": "failure"},
         "results": "success failure"},  # a real Mac failure
        {"extra": {"STUB_NOTES": "Canceling since a higher priority waiting request exists"}},
        {"job": {"runner_id": 9}, "extra": {}},
        {"job": {"steps": [{}]}, "extra": {}},
        {"job": {"name": "Test (macOS)"}, "extra": {}},
        {"extra": {"STUB_FAIL_JOBS": "1"}},
        {"extra": {"STUB_FAIL_NOTES": "1"}},
    ],
)
def test_anything_but_a_lone_drop_is_reported_as_a_failure(tmp_path: Path, case: dict[str, Any]) -> None:
    calls = _mac_report(tmp_path, case.get("results", "success cancelled"), job=case.get("job"), **case["extra"])
    (create,) = _writes_to_issues(calls)
    assert create.startswith("issue create") and "Tests failed on main" in create


@needs_bash
def test_a_cancelled_job_that_is_not_the_mac_one_is_reported_without_asking_about_macs(tmp_path: Path) -> None:
    calls = _run_report(tmp_path, "cancelled success", "abc123")
    assert not any("/jobs?" in c for c in calls)
    assert any("Tests failed on main" in c for c in calls)


ROOM_NAME = "Run room tasks (Mac)"


def _room_report(tmp_path: Path, results: str, *, mac: str = "success", room: str = "cancelled",
                 others: tuple[dict[str, Any], ...] = (), **extra: str) -> list[str]:
    """KAN-603: the second Mac job. ``mac`` and ``room`` are the two needs results; a bad one is a drop."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    dropped = {"conclusion": "cancelled", "runner_id": 0, "steps": []}
    listed = [{"id": 54, "name": "Lint", "conclusion": "success"}, {"id": 90, "name": "Nightly report", "conclusion": None}]
    listed += [{"id": 55, "name": MAC_NAME, **dropped}] if mac != "success" else []
    listed += [{"id": 56, "name": ROOM_NAME, **dropped}] if room != "success" else []
    jobs = tmp_path / "jobs.json"
    jobs.write_text(json.dumps({"jobs": [*listed, *others]}), encoding="utf-8")
    env = {"MAC_RESULT": mac, "ROOM_RESULT": room, "STUB_JOBS": str(jobs), "STUB_NOTES": NOTE, **extra}  # extra wins
    return _run_report(tmp_path, results, "abc123", "7\n", **env)


@needs_bash
@needs_jq
@pytest.mark.parametrize(
    ("results", "mac", "room"),
    [("success cancelled success", "success", "cancelled"), ("cancelled abandoned", "cancelled", "abandoned"),
     ("success cancelled", "cancelled", "success")],
)
def test_dropped_run_room_mac_job_only_warns(tmp_path: Path, results: str, mac: str, room: str) -> None:
    assert _writes_to_issues(_room_report(tmp_path, results, mac=mac, room=room)) == []
    assert "::warning::No Mac was available" in (tmp_path / "stdout.txt").read_text(encoding="utf-8")


@needs_bash
@needs_jq
def test_both_mac_jobs_dropped_on_the_last_attempt_get_the_no_mac_issue(tmp_path: Path) -> None:
    (comment,) = _writes_to_issues(
        _room_report(tmp_path, "cancelled cancelled", mac="cancelled", RUN_ATTEMPT="4"))
    assert comment.startswith("issue comment 7")
    assert "no Mac for the Mac tests" in (tmp_path / "body.md").read_text(encoding="utf-8")


@needs_bash
@needs_jq
@pytest.mark.parametrize(
    "case",
    [
        # Another leg of the matrix failed: the needs result alone cannot show it, the job list does.
        {"results": "success failure", "room": "failure",
         "others": ({"id": 57, "name": "Run room tasks (Linux)", "conclusion": "failure"},)},
        {"results": "failure cancelled", "room": "cancelled"},  # and something else in the run
        {"results": "success failure", "room": "failure", "others": (
            {"id": 56, "name": ROOM_NAME, "conclusion": "failure", "runner_id": 4, "steps": [{}]},), "listed": False},
        {"results": "success cancelled", "room": "cancelled", "extra": {"STUB_OTHER_ID": "56"}},
        {"results": "cancelled cancelled", "mac": "cancelled", "room": "cancelled", "extra": {"STUB_OTHER_ID": "56"}},
    ],
)
def test_a_run_room_failure_is_still_reported(tmp_path: Path, case: dict[str, Any]) -> None:
    room = case["room"] if case.get("listed", True) else "success"
    calls = _room_report(tmp_path, case["results"], mac=case.get("mac", "success"), room=room,
                         others=case.get("others", ()), **{"ROOM_RESULT": case["room"], **case.get("extra", {})})
    (write,) = _writes_to_issues(calls)
    assert write.startswith("issue comment 7")
    assert "Job results:" in (tmp_path / "body.md").read_text(encoding="utf-8")


@needs_bash
@needs_jq
@pytest.mark.parametrize("earlier_at", ["2026-01-01T10:00:00Z", "2026-01-01T09:00:00Z"])
def test_a_dropped_job_carried_into_a_later_attempt_still_only_warns(tmp_path: Path, earlier_at: str) -> None:
    """Attempt 2 lists the job that was not re-run as a copy with a new id and no annotations."""
    times = {"started_at": "2026-01-01T10:00:00Z", "completed_at": "2026-01-01T10:15:00Z"}
    carried = {"id": 56, "name": ROOM_NAME, "conclusion": "cancelled", "runner_id": 0, "steps": [], **times}
    every = tmp_path / "all.json"
    every.write_text(json.dumps({"jobs": [carried, {**carried, "id": 40, "started_at": earlier_at}]}), encoding="utf-8")
    calls = _room_report(tmp_path / "run", "success cancelled", room="success", others=(carried,),
                         ROOM_RESULT="cancelled", RUN_ATTEMPT="2", STUB_OTHER_ID="56", STUB_ALL_JOBS=str(every))
    same = earlier_at == times["started_at"]
    assert len(_writes_to_issues(calls)) == (0 if same else 1)


def test_the_report_names_the_room_job_the_re_run_script_names() -> None:
    script = load_script("mac_rerun")
    assert REPORT["env"]["ROOM_RESULT"] == "${{ needs.run-room-tasks.result }}"
    assert f'.name == "{script.ROOM_JOB_NAME}"' in REPORT["steps"][0]["run"]


def test_the_report_and_the_re_run_script_agree() -> None:
    script = load_script("mac_rerun")
    assert REPORT["env"]["MAC_MAX_ATTEMPTS"] == str(script.MAX_ATTEMPTS) == "4"
    assert REPORT["env"]["MAC_RESULT"] == "${{ needs.test-macos.result }}"
    assert REPORT["env"]["RUN_ATTEMPT"] == "${{ github.run_attempt }}"
    run = REPORT["steps"][0]["run"]
    assert f'.name == "{script.JOB_NAME}"' in run and script.DROPPED_NOTE in run
    assert script.JOB_NAME == MAC_NAME


# ---------- KAN-246 / KAN-247: the nightly free score ----------

FREE_STEPS = [s for s in REPORT["steps"] if "if" in s]


def test_free_score_steps_run_on_a_schedule_only_and_never_fail_the_report() -> None:
    assert len(FREE_STEPS) == 5 and len(FREE_STEPS) == len(REPORT["steps"]) - 1
    for step in FREE_STEPS:
        # Only the comment is also limited to the first attempt: a re-run Mac job re-runs this job.
        once = " && github.run_attempt == 1" if "gh issue comment" in step.get("run", "") else ""
        assert step["if"] == "github.event_name == 'schedule'" + once, step["name"]
        assert step["continue-on-error"] is True, step["name"]
    assert "if" not in REPORT["steps"][0]  # the failure issue step still runs on every report


def test_free_score_checkout_keeps_no_credentials_and_actions_are_pinned() -> None:
    checkout = next(s for s in FREE_STEPS if "checkout" in s.get("uses", ""))
    assert checkout["with"]["persist-credentials"] is False
    for job in JOBS.values():
        for step in job["steps"]:
            if "uses" in step:
                assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", step["uses"]), step["uses"]


def test_free_score_scripts_pass_values_through_env_and_read_no_secret() -> None:
    for step in FREE_STEPS:
        assert "${{" not in step.get("run", ""), step["name"]
    assert "environment:" not in TEXT


def test_the_scorecard_comes_from_the_scripted_evals_job_and_is_kept_30_days() -> None:
    steps = JOBS["evals"]["steps"]
    run = next(s["run"] for s in steps if "python -m evals" in s.get("run", ""))
    assert '--scorecard "$RUNNER_TEMP/free-scorecard.json"' in run
    upload = next(s for s in steps if s.get("with", {}).get("name") == "free-scorecard")
    assert upload["if"] == "always()" and upload["with"]["retention-days"] == 30
    assert "continue-on-error" not in upload and not any("continue-on-error" in s for s in steps)


def test_the_line_goes_to_the_summary_and_only_a_change_is_commented_on_the_free_score_issue() -> None:
    run = "\n".join(s.get("run", "") for s in FREE_STEPS)
    assert "$GITHUB_STEP_SUMMARY" in run and "evals.scorecard compare" in run
    assert "better|worse|mixed" in run  # same, no baseline and not measured post nothing
    assert '--title "Nightly free score" --label free-score' in run and "gh issue comment" in run
    label = re.search(r'gh label create free-score .*--description "([^"]*)"', run)
    assert label and len(label.group(1)) <= 100  # GitHub's limit
    names = {s.get("with", {}).get("name") for s in FREE_STEPS if "with" in s}
    assert "free-score" in names


@needs_bash
def test_the_free_score_comment_step_posts_only_for_a_change(tmp_path: Path) -> None:
    step = next(s for s in FREE_STEPS if "gh issue comment" in s.get("run", ""))
    for verdict, posts in (("worse", True), ("better", True), ("mixed", True), ("same", False), ("no_baseline", False), ("not_measured", False)):
        work = tmp_path / verdict
        (work / "bin").mkdir(parents=True)
        gh = work / "bin" / "gh"
        gh.write_text(STUB_GH + 'case "$1 $2" in "issue create") echo https://github.com/o/r/issues/9 ;; esac\n', encoding="utf-8")
        gh.chmod(0o755)
        (work / "free").mkdir()
        (work / "free" / "free-score.json").write_text(f'{{"verdict": "{verdict}"}}', encoding="utf-8")
        (work / "free" / "line.txt").write_text("Free score: x\n", encoding="utf-8")
        log = work / "gh.log"
        log.write_text("", encoding="utf-8")
        env = {**os.environ, "PATH": f"{work / 'bin'}{os.pathsep}{os.environ['PATH']}", "STUB_LOG": str(log), "STUB_OPEN": "",
               "STUB_MAIN_SHA": "", "REPO": "o/r", "RUN_URL": "https://example.invalid/run/1", "RUNNER_TEMP": str(work)}
        subprocess.run(["bash", "-c", step["run"]], cwd=work, env=env, check=True, timeout=30)
        calls = log.read_text(encoding="utf-8").splitlines()
        assert any(c.startswith("issue comment 9") for c in calls) is posts, (verdict, calls)
        assert any(c.startswith("issue create") for c in calls) is posts, (verdict, calls)


def test_the_type_check_job_also_checks_windows_code() -> None:
    """KAN-281: mypy runs once per platform, so a Windows-only constant in a conditional cannot pass on Linux alone."""
    runs = [
        step.get("run", "")
        for job in JOBS.values()
        for step in job.get("steps", [])
        if isinstance(step, dict) and "mypy" in str(step.get("run", ""))
    ]
    assert any(r.strip().endswith("mypy") for r in runs), runs
    assert any(r.strip().endswith("mypy --platform win32") for r in runs), runs
