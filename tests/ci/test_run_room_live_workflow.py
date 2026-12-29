"""run-room-live.yml (KAN-603): paid only after Approve, one step for each turn with only its model's key. Offline."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from evals import run_room_live as live
from evals.run_costs import PAID_JOBS, run_cost_record

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW: dict[Any, Any] = yaml.safe_load(
    (ROOT / ".github" / "workflows" / "run-room-live.yml").read_text(encoding="utf-8"))
JOBS = WORKFLOW["jobs"]
needs_bash = pytest.mark.skipif(os.name == "nt" or shutil.which("bash") is None, reason="needs a Linux bash (KAN-195)")


def _turn_steps() -> list[dict]:
    return [s for s in JOBS["run"]["steps"] if " turn " in s.get("run", "")]


def test_nothing_starts_it_but_a_person() -> None:
    assert set(WORKFLOW[True]) == {"workflow_dispatch"}  # PyYAML reads the key `on` as True
    assert set(JOBS) == {"check-inputs", "dry-run", "run"}
    for name in ("check-inputs", "dry-run"):
        assert "secrets." not in json.dumps(JOBS[name]) and "environment" not in JOBS[name]
    assert JOBS["check-inputs"]["permissions"] == {} and "if" not in JOBS["check-inputs"]
    assert JOBS["run"]["environment"] == "paid-runs" and JOBS["run"]["needs"] == "check-inputs"
    # A re-run of single jobs skips check-inputs, so the paid job refuses it itself.
    assert JOBS["run"]["if"] == "${{ inputs.dry_run != 'true' && github.run_attempt == 1 }}"
    assert JOBS["dry-run"]["if"] == "${{ inputs.dry_run == 'true' }}"
    for name in ("dry-run", "run"):
        checkout = JOBS[name]["steps"][0]
        assert checkout["with"] == {"ref": "${{ github.event.repository.default_branch }}", "persist-credentials": False}


def test_one_step_for_each_turn_in_the_runners_order_with_only_its_models_key() -> None:
    steps = _turn_steps()
    assert "secrets." not in json.dumps({k: v for k, v in JOBS["run"].items() if k != "steps"})
    assert [s for s in JOBS["run"]["steps"] if "secrets." in json.dumps(s)] == steps
    for step, (task, model) in zip(steps, live.turn_order(), strict=True):
        key = live.KEY_OF[model]
        assert step["env"] == {key: "${{ secrets." + key + " }}"}, step["name"]
        assert step["if"] == "${{ !cancelled() && steps.setup.outcome == 'success' }}"
        words = step["run"].split()
        args = live.build_parser().parse_args(["0.5" if w == '"$MAX_COST_USD"' else w for w in words[5:]])
        assert (args.command, args.task, args.model, args.out) == ("turn", task, model, "runroom-out")
        assert words[-2:] == ["--total-cost-usd", '"$MAX_COST_USD"']


def test_the_least_cap_is_the_one_a_round_needs() -> None:
    least = live.ROUND_RESERVE_PER_MODEL * len(live.MODELS)
    assert f"cap >= {least:.2f}" in JOBS["check-inputs"]["steps"][0]["run"]


def test_the_cost_and_the_report_are_kept_after_a_cancel() -> None:
    steps = JOBS["run"]["steps"]
    report, scrub, upload = steps[-3:]
    assert report["if"].startswith("${{ always() && ") and "report runroom-out" in report["run"]
    assert "set -o pipefail" in report["run"]  # a page that showed something untrue fails the run
    assert scrub["if"] == "always()" and scrub["run"] == "python3 -m evals.run_room_live scrub runroom-out"
    assert upload["if"] == "${{ always() && steps.scrub.outcome == 'success' }}"
    assert upload["with"]["name"] == "runroom-report"
    assert all(path.startswith("runroom-out/") for path in upload["with"]["path"].split())


def test_the_cost_record_knows_the_paid_job() -> None:
    assert JOBS["run"]["name"] in PAID_JOBS
    job = {"name": JOBS["run"]["name"], "conclusion": "success", "status": "completed", "run_attempt": 1,
           "labels": ["ubuntu-latest"], "started_at": "2026-12-29T10:00:00Z", "completed_at": "2026-12-29T11:00:00Z",
           "steps": []}
    record = run_cost_record({"id": 1, "status": "completed", "conclusion": "success", "run_attempt": 1}, [job])
    assert record is not None and (record["paid_cells"], record["vm_cost_usd"]) == (1, 0.0)


@needs_bash
@pytest.mark.parametrize(("cap", "ok"), [
    ("0.5", True), ("0.21", True), ("0.51", False), ("0.2", False), ("0", False), ("", False), ("1e-1", False),
    ("0.5\n9", False),
])
def test_a_bad_cap_is_refused_before_the_approve(cap: str, ok: bool) -> None:
    script = JOBS["check-inputs"]["steps"][0]["run"]
    done = subprocess.run(["bash", "-e", "-c", script], env={"MAX_COST_USD": cap, "PATH": "/usr/bin:/bin"},
                          capture_output=True, text=True, timeout=30)
    assert (done.returncode == 0) is ok, done.stdout + done.stderr


@needs_bash
@pytest.mark.parametrize(("attempt", "dry", "ok"), [("1", "false", True), ("2", "false", False), ("2", "true", True)])
def test_a_paid_run_cannot_be_run_again(attempt: str, dry: str, ok: bool) -> None:
    script = next(s for s in JOBS["check-inputs"]["steps"] if s["name"] == "Refuse to run again")["run"]
    done = subprocess.run(["bash", "-e", "-c", script],
                          env={"GITHUB_RUN_ATTEMPT": attempt, "DRY_RUN": dry, "PATH": "/usr/bin:/bin"},
                          capture_output=True, text=True, timeout=30)
    assert (done.returncode == 0) is ok, done.stdout + done.stderr
