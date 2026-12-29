"""dashboard-data.yml no longer starts on every CI run; the nightly free score comes from a schedule. Offline."""

from __future__ import annotations

import os
import re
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
        'if [ "$1 $2" = "run view" ]; then printf "https://x/7\\tworkflow_dispatch\\tabc\\tRun OSWorld\\n"; fi\n'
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
    }
    done = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", step["run"]], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stderr
    args = calls.read_text(encoding="utf-8").splitlines()
    assert args[:3] == ["-m", "evals.dashboard", "import"] and "--run-url" in args
    assert ("--blob" in args) is uploads and ("--blob-cleanup" in args) is uploads
    assert "" not in args


def test_the_sanity_workflows_name_is_the_same_wherever_it_is_followed() -> None:
    name = yaml.safe_load((WF.parent / "sanity.yml").read_text(encoding="utf-8"))["name"]
    followed = ON["workflow_run"]["workflows"]
    skipped = re.findall(r"github\.event\.workflow_run\.name != '([^']+)'", WF.read_text(encoding="utf-8"))
    assert name in followed and skipped == [name]
