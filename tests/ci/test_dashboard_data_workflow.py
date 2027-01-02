"""dashboard-data.yml no longer starts on every CI run; the nightly free score comes from a schedule. Offline."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

WF = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "dashboard-data.yml"
DOC: dict[Any, Any] = yaml.safe_load(WF.read_text(encoding="utf-8"))
ON: dict[str, Any] = DOC[True]  # PyYAML reads the key `on` as True
CI_NAME = "Check code (tests, lint, types)"
PAID_NAMES = [
    "Run Operon on test tasks (paid)",
    "Run click-accuracy test (engine)",
    "Run OSWorld test tasks (own VM)",
    "Run Online-Mind2Web web tasks (engine)",
    "Run WebArena-Verified web tasks (engine)",
    "Run WebGames browser puzzles (engine)",
    "Run VPI-Bench trick pages (engine)",
    "Run OSWorld 2.0 test tasks (own VM)",
    "Run Windows Agent Arena test tasks (own VM)",
    "Run OSWorld full list, one part (own VM)",
    "Run our sanity tasks with the real models (paid)",
    "Run the Run room with live models (paid)",
]


def test_ci_runs_no_longer_start_the_dashboard_workflow() -> None:
    assert CI_NAME not in ON["workflow_run"]["workflows"]
    assert CI_NAME not in str(DOC["jobs"]["import"]["if"])
    assert CI_NAME not in str(DOC["concurrency"])


def test_the_paid_workflows_still_start_the_import() -> None:
    assert ON["workflow_run"]["workflows"] == PAID_NAMES
    assert ON["workflow_run"]["types"] == ["completed"]


def test_two_nightly_crons_land_the_free_score_after_the_nightly_ci() -> None:
    assert [item["cron"] for item in ON["schedule"]] == ["23 4 * * *", "23 5 * * *"]
    assert set(ON) == {"workflow_run", "schedule", "workflow_dispatch"}


def test_a_schedule_never_runs_the_import_job() -> None:
    condition = str(DOC["jobs"]["import"]["if"])
    assert "github.event_name == 'workflow_dispatch'" in condition
    assert "github.event_name == 'workflow_run'" in condition
    assert "!= 'workflow_run'" not in condition
    assert "conclusion != 'skipped'" in condition and "head_repository.full_name == github.repository" in condition


def test_the_free_score_job_reads_the_newest_scheduled_ci_run_not_the_event() -> None:
    job = DOC["jobs"]["free-score"]
    assert job["if"] == "github.event_name == 'schedule'"
    text = yaml.safe_dump(job)
    assert "github.event.workflow_run" not in text
    step = next(s for s in job["steps"] if s.get("name") == "Save the scorecard and the line")
    run = step["run"]
    assert "gh run list" in run and "--workflow ci.yml" in run and "--branch main" in run
    assert "--event schedule" in run and "--status completed" in run
    assert "free-scorecard" in run and "import-scorecard" in run and "DATABASE_URL" in run


def test_the_nightly_free_score_has_its_own_concurrency_group() -> None:
    concurrency = DOC["concurrency"]
    assert concurrency["cancel-in-progress"] is False
    assert concurrency["group"] == "${{ github.event_name == 'schedule' && 'dashboard-free-score' || 'dashboard-data' }}"


def test_blob_cleanup_stays_dispatch_only() -> None:
    job = DOC["jobs"]["blob-cleanup"]
    assert "github.event_name == 'workflow_dispatch'" in job["if"]
    assert "schedule" not in job["if"]


@pytest.mark.skipif(sys.platform == "win32", reason="runs the workflow step in bash")
@pytest.mark.parametrize("screens, uploads", [("true", True), ("false", False)])
def test_a_requested_import_can_leave_the_screenshots_out(tmp_path: Path, screens: str, uploads: bool) -> None:
    """KAN-385: a missed run can be saved without uploading its pictures to a nearly full blob store."""
    assert ON["workflow_dispatch"]["inputs"]["screens"]["type"] == "boolean"
    assert ON["workflow_dispatch"]["inputs"]["screens"]["default"] is True
    step = next(s for s in DOC["jobs"]["import"]["steps"] if s.get("name") == "Import the requested runs")
    assert step["env"]["SCREENS"] == "${{ inputs.screens }}"
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "gh").write_text(
        '#!/usr/bin/env bash\n'
        'if [ "$1" = api ] && [[ "$*" == *head_repository* ]]; then echo "$GITHUB_REPOSITORY"; fi\n'
        'if [ "$1 $2" = "run view" ]; then printf "https://x/7\\tworkflow_dispatch\\tabc\\tmain\\tRun OSWorld\\n"; fi\n'
        'if [ "$1 $2" = "run download" ]; then mkdir -p "$RUNNER_TEMP/artifacts/7"; fi\n',
        encoding="utf-8",
    )
    (tools / "python3").write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$CALLS"\n', encoding="utf-8")
    for tool in tools.iterdir():
        tool.chmod(0o755)
    (tmp_path / "rt").mkdir()
    calls = tmp_path / "calls.txt"
    env = {
        "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}", "RUNNER_TEMP": str(tmp_path / "rt"), "RUN_IDS": "7",
        "GITHUB_REPOSITORY": "o/r", "BLOB_CLEANUP": "dry-run", "SCREENS": screens, "CALLS": str(calls),
        "DEFAULT_BRANCH": "main",
    }
    done = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", step["run"]], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stderr
    args = calls.read_text(encoding="utf-8").splitlines()
    assert args[:3] == ["-m", "evals.dashboard", "import"] and "--run-url" in args
    assert ("--blob" in args) is uploads and ("--blob-cleanup" in args) is uploads
    assert "" not in args


def _run_import(
    tmp_path: Path, step_name: str, branches: dict[str, str], repos: dict[str, str] | None = None
) -> tuple[list[str], list[str], str]:
    """Run an import step in bash with a fake gh and python3: (run ids downloaded, run ids imported, output)."""
    step = next(s for s in DOC["jobs"]["import"]["steps"] if s.get("name") == step_name)
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "gh").write_text(
        '#!/usr/bin/env bash\n'
        'if [ "$1" = api ] && [[ "$*" == *head_repository* ]]; then\n'
        '  id="${2##*/}"\n'
        '  if [ -f "$REPOS/$id" ]; then repo="$(cat "$REPOS/$id")"; else repo="$GITHUB_REPOSITORY"; fi\n'
        '  if [ "$repo" = error ]; then echo \'{"message":"Not Found"}\'; exit 1; fi\n'
        '  printf \'{"head_repository":{"full_name":"%s"}}\' "$repo" | jq -r "${@: -1}"\n'
        '  exit 0\n'
        'fi\n'
        'if [ "$1" = api ]; then exit 0; fi\n'
        'if [ "$1 $2" = "run view" ]; then\n'
        '  branch="$(cat "$BRANCHES/$3")"\n'
        '  jq="${@: -1}"\n'
        '  printf \'{"url":"https://x/%s","event":"workflow_dispatch","headSha":"abc","headBranch":"%s",'
        '"workflowName":"Run OSWorld test tasks"}\' "$3" "$branch" | jq -r "$jq"\n'
        'fi\n'
        'if [ "$1 $2" = "run download" ]; then echo "$3" >> "$DOWNLOADS"; mkdir -p "$RUNNER_TEMP/artifacts/$3"; fi\n',
        encoding="utf-8",
    )
    (tools / "python3").write_text('#!/usr/bin/env bash\nbasename "$4" >> "$IMPORTS"\n', encoding="utf-8")
    for tool in tools.iterdir():
        tool.chmod(0o755)
    (tmp_path / "branches").mkdir()
    for run_id, branch in branches.items():
        (tmp_path / "branches" / run_id).write_text(branch, encoding="utf-8")
    (tmp_path / "repos").mkdir()
    for run_id, repo in (repos or {}).items():
        (tmp_path / "repos" / run_id).write_text(repo, encoding="utf-8")
    (tmp_path / "rt").mkdir()
    first = next(iter(branches))
    env = {
        "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}", "RUNNER_TEMP": str(tmp_path / "rt"),
        "GITHUB_REPOSITORY": "o/r", "BLOB_CLEANUP": "dry-run", "SCREENS": "true", "DEFAULT_BRANCH": "main",
        "REPOS": str(tmp_path / "repos"), "BRANCHES": str(tmp_path / "branches"), "DOWNLOADS": str(tmp_path / "downloads"),
        "IMPORTS": str(tmp_path / "imports"), "RUN_IDS": " ".join(branches), "RUN_ID": first,
        "HEAD_BRANCH": branches[first], "RUN_URL": "u", "GIT_SHA": "abc",
    }
    done = subprocess.run(["bash", "-eo", "pipefail", "-c", step["run"]], env=env, cwd=tmp_path, capture_output=True,
                          text=True, timeout=60, check=False)
    assert done.returncode == 0, done.stdout + done.stderr

    def lines(name: str) -> list[str]:
        path = tmp_path / name
        return path.read_text(encoding="utf-8").split() if path.exists() else []

    return lines("downloads"), lines("imports"), done.stdout


def test_both_import_paths_learn_the_branch_from_env_not_the_script_text() -> None:
    steps = {s.get("name"): s for s in DOC["jobs"]["import"]["steps"]}
    finished, requested = steps["Import the finished test run"], steps["Import the requested runs"]
    assert finished["env"]["HEAD_BRANCH"] == "${{ github.event.workflow_run.head_branch }}"
    for step in (finished, requested):
        assert step["env"]["DEFAULT_BRANCH"] == "${{ github.event.repository.default_branch }}"
        assert "${{" not in step["run"]
    # The run's cost record is saved whatever branch it ran on.
    assert "BRANCH" not in str(steps["Save what the run cost"])


@pytest.mark.skipif(sys.platform == "win32" or not shutil.which("jq"), reason="runs the workflow step in bash with jq")
@pytest.mark.parametrize("branch, imported", [("main", True), ("kan-1-try", False), ("main-2", False), ("", False)])
def test_a_finished_run_is_imported_only_from_the_default_branch(tmp_path: Path, branch: str, imported: bool) -> None:
    downloads, imports, out = _run_import(tmp_path, "Import the finished test run", {"7": branch})
    assert downloads == imports == (["7"] if imported else [])
    assert ("::warning::Run 7 did not run on the default branch" in out) is not imported


@pytest.mark.skipif(sys.platform == "win32" or not shutil.which("jq"), reason="runs the workflow step in bash with jq")
def test_a_requested_import_skips_the_runs_of_other_branches(tmp_path: Path) -> None:
    downloads, imports, out = _run_import(
        tmp_path, "Import the requested runs", {"7": "kan-1-try", "8": "main", "9": "", "10": "main"}
    )
    assert downloads == imports == ["8", "10"]
    for run_id in ("7", "9"):
        assert f"::warning::Run {run_id} did not run on the default branch" in out


@pytest.mark.skipif(sys.platform == "win32" or not shutil.which("jq"), reason="runs the workflow step in bash with jq")
def test_a_requested_import_skips_a_fork_run_from_the_forks_own_main(tmp_path: Path) -> None:
    """KAN-408: a fork's branch can be named main, so the branch alone does not show the run is this repository's."""
    downloads, imports, out = _run_import(
        tmp_path, "Import the requested runs", dict.fromkeys(("7", "8", "9", "10"), "main"),
        repos={"7": "someone/r", "9": "error", "10": ""},
    )
    assert downloads == imports == ["8"]
    for run_id in ("7", "9", "10"):
        assert f"::warning::Run {run_id} is from a fork, or its head repository could not be read" in out


def test_the_sanity_workflows_name_is_the_same_wherever_it_is_followed() -> None:
    name = yaml.safe_load((WF.parent / "sanity.yml").read_text(encoding="utf-8"))["name"]
    followed = ON["workflow_run"]["workflows"]
    skipped = re.findall(r"github\.event\.workflow_run\.name != '([^']+)'", WF.read_text(encoding="utf-8"))
    assert name in followed and skipped == [name]


def test_the_wrong_step_pictures_are_by_hand_with_secrets_on_one_step_and_cleanup_waits() -> None:
    assert ON["workflow_dispatch"]["inputs"]["wrong_step_run_ids"]["default"] == ""
    job = DOC["jobs"]["wrong-step-pictures"]
    assert job["needs"] == "import"
    assert job["if"] == "always() && github.event_name == 'workflow_dispatch' && inputs.wrong_step_run_ids != ''"
    assert job["permissions"] == {"contents": "read", "actions": "read"} and "env" not in job
    holders = [step["name"] for step in job["steps"] if "secrets." in str(step)]
    assert holders == ["Save the pictures"]
    checkout, uv = job["steps"][0], job["steps"][1]
    assert checkout["with"] == {"ref": "${{ github.event.repository.default_branch }}", "persist-credentials": False}
    assert uv["uses"].startswith("astral-sh/setup-uv@") and uv["with"] == {"enable-cache": False}
    assert "wrong-step-pictures" in DOC["jobs"]["blob-cleanup"]["needs"]


@pytest.mark.skipif(sys.platform == "win32", reason="runs the workflow step in bash")
def test_one_run_that_fails_does_not_stop_the_other_pictures(tmp_path: Path) -> None:
    step = next(s for s in DOC["jobs"]["wrong-step-pictures"]["steps"] if s.get("name") == "Save the pictures")
    assert "${{" not in step["run"]
    (tmp_path / "bin").mkdir()
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    gh, python = tmp_path / "bin" / "gh", tmp_path / ".venv" / "bin" / "python"
    gh.write_text(
        '#!/usr/bin/env bash\n'
        'if [ "$1" = api ]; then\n'
        '  case "$2 $4" in\n'
        '    */8" .head_branch") echo other ;;\n'
        '    *" .head_branch") echo main ;;\n'
        '    */9" .head_repository.full_name") echo someone/r ;;\n'
        '    *) echo "$GITHUB_REPOSITORY" ;;\n'
        '  esac\n'
        'else mkdir -p "${@: -1}"; fi\n',
        encoding="utf-8",
    )
    python.write_text('#!/usr/bin/env bash\necho "${@: -1}" >> calls\n[ "${@: -1}" != 7 ]\n', encoding="utf-8")
    gh.chmod(0o755)
    python.chmod(0o755)
    env = {
        "PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}", "RUNNER_TEMP": str(tmp_path / "rt"),
        "GITHUB_REPOSITORY": "o/r", "DEFAULT_BRANCH": "main", "DATABASE_URL": "x", "BLOB_READ_WRITE_TOKEN": "y",
        "RUN_IDS": "7 8 9 1x * 10",
    }
    done = subprocess.run(["bash", "-e", "-c", step["run"]], env=env, cwd=tmp_path, capture_output=True, text=True,
                          timeout=60, check=False)
    assert done.returncode == 1, done.stdout + done.stderr
    assert (tmp_path / "calls").read_text(encoding="utf-8").split() == ["7", "10"]
    for run_id in ("7", "8", "9"):
        assert f"Run {run_id} is not" in done.stdout or f"pictures of run {run_id}" in done.stdout
    assert list((tmp_path / "rt" / "wrong-step").iterdir()) == []


def test_both_imports_download_the_windows_agent_arena_report() -> None:
    """KAN-184: a requested run and a followed run both fetch ``waa-report``."""
    downloads = [line for line in WF.read_text(encoding="utf-8").splitlines()
                 if "gh run download" in line and "'bench-*'" in line]
    assert len(downloads) == 2
    assert all("--pattern 'waa-report*'" in line for line in downloads)
