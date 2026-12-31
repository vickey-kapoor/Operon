"""KAN-603: the Run room tasks run on two systems on every pull request, and one report comes of them."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
CI: dict[str, Any] = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
TASKS = CI["jobs"].get("run-room-tasks", {})
REPORT = CI["jobs"].get("run-room-report", {})


def test_the_tasks_run_on_both_systems_at_once_and_one_failure_stops_no_other() -> None:
    assert TASKS["strategy"]["fail-fast"] is False
    systems = {row["system"]: row["os"] for row in TASKS["strategy"]["matrix"]["include"]}
    assert systems == {"Linux": "ubuntu-latest", "Windows": "windows-latest"}
    assert "if" not in TASKS and "needs" not in TASKS


def test_a_missing_browser_fails_and_the_results_are_kept_on_failure() -> None:
    [run] = [step for step in TASKS["steps"] if "pytest" in step.get("run", "")]
    assert "pytest tests/browser_e2e/test_run_room_tasks.py -m browser_e2e " in run["run"]
    assert run["env"]["OPERON_E2E_REQUIRE_BROWSER"] == "true"
    assert run["env"]["GEMINI_API_KEY"] == "fake-test-key"
    upload = TASKS["steps"][-1]
    assert upload["if"] == "always() && steps.docs.outputs.only != 'true'" and upload["with"]["path"] == run["env"]["OPERON_RUN_ROOM_REPORT"] + "/"


def test_the_report_is_made_when_a_system_failed() -> None:
    assert REPORT["needs"] == "run-room-tasks"
    assert REPORT["if"] == "${{ !cancelled() }}"
    text = "\n".join(step.get("run", "") for step in REPORT["steps"])
    assert "tests/run_room_report.py" in text and "uv " not in text
    assert "permissions" not in REPORT and "permissions" not in TASKS
    for job in (TASKS, REPORT):
        for step in job["steps"]:
            if "uses" in step:
                assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", step["uses"]), step["uses"]
