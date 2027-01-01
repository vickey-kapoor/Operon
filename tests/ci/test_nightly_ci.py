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
    # actions: read is for downloading the scorecards (KAN-247); still no write but issues.
    assert REPORT["permissions"] == {"contents": "read", "issues": "write", "actions": "read"}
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
  "api repos/"*) printf '%s\\n' "$STUB_MAIN_SHA" ;;
  "issue list"*) printf '%s' "$STUB_OPEN" ;;
  "label create"*) exit "${STUB_LABEL_RC:-0}" ;;
  "issue close"*) [ "$3" != "${STUB_LOSE_CLOSE:-}" ] || exit 1 ;;
esac
"""


def _run_report(tmp_path: Path, results: str, main_sha: str, open_issues: str = "", rc: int = 0, **extra: str) -> list[str]:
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
        **extra,
    }
    # Only the failure-issue step: the free score steps (KAN-247) run on a schedule only and have their own tests.
    script = "\n".join(s.get("run", "") for s in REPORT["steps"] if "if" not in s)
    done = subprocess.run(["bash", "-c", script], cwd=tmp_path, env=env, check=False, timeout=30,
                          capture_output=True, text=True)
    assert done.returncode == rc, done.stderr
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
def test_a_lost_close_reply_still_closes_the_other_issues_and_ends_red(tmp_path: Path) -> None:
    calls = _run_report(tmp_path, "success success", main_sha="abc123", open_issues="7\n8\n", rc=1,
                        STUB_LOSE_CLOSE="7")
    assert [c.split()[2] for c in calls if c.startswith("issue close")] == ["7", "8"]
    assert "::warning::Closing issue 7 failed" in (tmp_path / "stdout.txt").read_text(encoding="utf-8")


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
@pytest.mark.parametrize("bad", ["failure", "cancelled", "abandoned"])
def test_failure_and_cancelled_still_count_as_failed(tmp_path: Path, bad: str) -> None:
    calls = _run_report(tmp_path, f"success {bad} skipped", main_sha="abc123")
    assert sum(c.startswith("issue create") for c in calls) == 1


# ---------- KAN-246 / KAN-247: the nightly free score ----------

FREE_STEPS = [s for s in REPORT["steps"] if "if" in s]


def test_free_score_steps_run_on_a_schedule_only_and_never_fail_the_report() -> None:
    assert len(FREE_STEPS) == 5 and len(FREE_STEPS) == len(REPORT["steps"]) - 1
    for step in FREE_STEPS:
        # Only the comment is also limited to the first attempt: a re-run failed job re-runs this job.
        once = " && github.run_attempt == 1" if "gh issue comment" in step.get("run", "") else ""
        # KAN-697: !cancelled(), so a failed issue step does not skip them.
        assert step["if"] == "github.event_name == 'schedule' && !cancelled()" + once, step["name"]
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


@needs_bash
@pytest.mark.parametrize(
    ("found_at", "list_fails", "looks", "found"),
    [(1, False, 1, True), (3, False, 3, True), (0, False, 3, False), (0, True, 3, False), (2, True, 2, True)],
    ids=["look-1", "look-3", "never", "list-fails", "list-fails-once"],
)
def test_a_lost_reply_to_the_free_score_issue_is_looked_for_and_never_created_twice(
    tmp_path: Path, found_at: int, list_fails: bool, looks: int, found: bool
) -> None:
    """KAN-678: `gh issue create` can fail after GitHub made the issue."""
    if shutil.which("jq") is None:
        pytest.skip("needs jq")
    step = next(s for s in FREE_STEPS if "gh issue comment" in s.get("run", ""))
    (tmp_path / "bin").mkdir()
    (tmp_path / "free").mkdir()
    (tmp_path / "free" / "free-score.json").write_text('{"verdict": "worse"}', encoding="utf-8")
    (tmp_path / "free" / "line.txt").write_text("Free score: x\n", encoding="utf-8")
    # The REST list runs through the step's own --jq filter, with a pull request first. `gh issue list` stays empty,
    # as a lagging search would. A failing list still prints a number, which is no answer.
    lost = (
        'case "$1 $2" in\n'
        '  "issue create") exit 1 ;;\n'
        '  "api repos/o/r/issues?labels=free-score&state=open&per_page=100")\n'
        '    look=$(grep -c "^api repos/o/r/issues?" "$STUB_LOG")\n'
        '    rc=0; issues=\'{"number": 7, "pull_request": {"url": "x"}}\'\n'
        '    if [ "$STUB_LIST_FAILS" = 1 ] && [ "$look" != "$STUB_FOUND_AT" ]; then\n'
        '      rc=1; issues=\'{"number": 8}\'\n'
        '    elif [ "$STUB_FOUND_AT" != 0 ] && [ "$look" -ge "$STUB_FOUND_AT" ]; then\n'
        '      issues="$issues, {\\"number\\": 9}"\n'
        '    fi\n'
        '    [ "$3" = --jq ] || exit 2\n'
        '    printf \'[%s]\' "$issues" | jq -r "$4"\n'
        '    exit "$rc" ;;\n'
        "esac\n"
    )
    gh = STUB_GH.replace('case "$*" in', lost + 'case "$*" in')
    for name, body in (("gh", gh), ("sleep", '#!/bin/sh\necho "$@" >> "$STUB_SLEEPS"\n')):
        (tmp_path / "bin" / name).write_text(body, encoding="utf-8")
        (tmp_path / "bin" / name).chmod(0o755)
    log = tmp_path / "gh.log"
    sleeps = tmp_path / "sleeps.log"
    sleeps.write_text("", encoding="utf-8")
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}", "STUB_LOG": str(log),
           "STUB_SLEEPS": str(sleeps), "STUB_OPEN": "", "STUB_MAIN_SHA": "", "STUB_FOUND_AT": str(found_at),
           "STUB_LIST_FAILS": "1" if list_fails else "0", "REPO": "o/r", "RUNNER_TEMP": str(tmp_path),
           "RUN_URL": "https://example.invalid/run/1"}
    done = subprocess.run(["bash", "-c", step["run"]], cwd=tmp_path, env=env, check=False, timeout=30,
                          capture_output=True, text=True)
    calls = log.read_text(encoding="utf-8").splitlines()
    assert sum(c.startswith("issue create") for c in calls) == 1
    assert sum(c.startswith("issue list") for c in calls) == 1  # only the look-up before the create
    assert sum(c.startswith("api repos/o/r/issues?") for c in calls) == looks
    assert sleeps.read_text(encoding="utf-8").splitlines() == ["5"] * (looks - 1)
    assert [c.split()[2] for c in calls if c.startswith("issue comment")] == (["9"] if found else [])
    assert done.returncode == (0 if found else 1), done.stderr
    assert "::warning::" in done.stdout


@needs_bash
def test_a_lost_label_reply_does_not_skip_the_issue_or_the_comment(tmp_path: Path) -> None:
    """KAN-678: `gh label create` can fail; the failure issue and the night's comment still go out."""
    calls = _run_report(tmp_path / "report", "success failure", main_sha="abc123", STUB_LABEL_RC="1")
    assert any(c.startswith("label create nightly-failure") for c in calls)
    assert sum(c.startswith("issue create") for c in calls) == 1, calls

    step = next(s for s in FREE_STEPS if "gh issue comment" in s.get("run", ""))
    work = tmp_path / "free-step"
    (work / "bin").mkdir(parents=True)
    gh = work / "bin" / "gh"
    gh.write_text(STUB_GH + 'case "$1 $2" in "issue create") echo https://github.com/o/r/issues/9 ;; esac\n', encoding="utf-8")
    gh.chmod(0o755)
    (work / "free").mkdir()
    (work / "free" / "free-score.json").write_text('{"verdict": "worse"}', encoding="utf-8")
    (work / "free" / "line.txt").write_text("Free score: x\n", encoding="utf-8")
    log = work / "gh.log"
    log.write_text("", encoding="utf-8")
    env = {**os.environ, "PATH": f"{work / 'bin'}{os.pathsep}{os.environ['PATH']}", "STUB_LOG": str(log), "STUB_OPEN": "",
           "STUB_MAIN_SHA": "", "STUB_LABEL_RC": "1", "REPO": "o/r", "RUN_URL": "https://example.invalid/run/1",
           "RUNNER_TEMP": str(work)}
    subprocess.run(["bash", "-c", step["run"]], cwd=work, env=env, check=True, timeout=30)
    calls = log.read_text(encoding="utf-8").splitlines()
    assert any(c.startswith("label create free-score") for c in calls)
    assert any(c.startswith("issue create") for c in calls), calls
    assert any(c.startswith("issue comment 9") for c in calls), calls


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
