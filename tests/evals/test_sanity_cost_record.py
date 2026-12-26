"""The sanity test gets a cost record on the dashboard, and never a result (KAN-543). Offline: a made-up run."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from evals import bench_runner, sanity
from evals.dashboard import (
    DROP_POINTS,
    find_reports,
    from_another_benchmarks_artifact,
    prepare,
    report_kind,
    to_rows,
)
from evals.run_costs import PAID_JOBS, SANITY_JOB, SANITY_MODEL_STEPS, run_cost_record

ROOT = Path(__file__).resolve().parents[2]


def _report(model: str = "claude-sonnet-5-5", **over) -> dict:
    row = {**bench_runner.error_result({"domain": "sanity", "id": "typing"}, "ok", "", run_id="abc", cost_usd=0.03),
           "status": "passed", "passed": True, "score": 1.0, "error": None, "failure_cause": None,
           "usage": {"calls": 2, "unpriced_calls": 0, "calls_without_tokens": 0, "calls_without_count": 0,
                     "input_tokens": 100, "output_tokens": 10, "thoughts_tokens": 0, "cache_read_tokens": 0,
                     "cache_write_tokens": 0, "cost_usd": 0.03, "by_model": {}, "by_kind": {}}}
    return {"benchmark": sanity.SPEC.benchmark, "started_at": "20260102T030405Z", "git_sha": "a" * 40, "model": model,
            "model_id": None if model else "gemini-3.6-flash", "label": "x · Sanity test", "results": [row],
            "summary": bench_runner.summarize([row]), "tasks_planned": 5, "suite_size": 5, "complete": True,
            "budget_stop": None, **over}


@pytest.mark.parametrize("model", ["", "claude-sonnet-5-5"])
def test_a_sanity_report_is_stored_as_a_flagged_cost_and_never_a_score(tmp_path: Path, model: str) -> None:
    path = tmp_path / "sanity-report" / "gemini" / "sanity-20260102T030405.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(_report(model)), encoding="utf-8")
    assert find_reports([tmp_path]) == [path]
    assert not from_another_benchmarks_artifact(path, [tmp_path], report_kind(_report(model)))

    run, tasks = to_rows(prepare(_report(model), {}))

    assert (run["mode"], run["suite"], run["git_sha"]) == ("sanity", "sanity", "a" * 40)
    assert run["model"] == (model or "gemini-3.6-flash") and run["model_profile"] == (model or None)
    assert run["flagged"] == "sanity test: not a benchmark score" and "sanity" not in DROP_POINTS
    assert run["summary"]["cost_usd"] == 0.03 and run["summary"]["input_tokens"] == 100
    assert tasks[0]["task"] == "sanity/typing" and tasks[0]["input_tokens"] == 100


def test_the_report_of_a_model_with_no_money_left_is_stored_too(tmp_path: Path) -> None:
    args = sanity.build_parser().parse_args(["run", "--out", str(tmp_path), "--total-cost-usd", "1"])
    sanity.write_stopped_report(tmp_path, args, sanity.TASKS, 1.0, 1.0)
    [path] = tmp_path.glob("sanity-*.json")
    run, _ = to_rows(prepare(json.loads(path.read_text(encoding="utf-8")), {}))
    assert run["mode"] == "sanity" and run["summary"]["cost_usd"] == 0


def _job(steps: list[tuple[str, str]], name: str = SANITY_JOB) -> dict:
    stamp = "2026-12-20T10:00:00Z"
    return {"name": name, "conclusion": "success", "status": "completed", "run_attempt": 1, "labels": ["ubuntu-latest"],
            "started_at": stamp, "completed_at": "2026-12-20T10:20:00Z",
            "steps": [{"name": n, "conclusion": c, "started_at": stamp} for n, c in steps]}


@pytest.mark.parametrize("steps, owed", [
    ([(n, "success") for n in SANITY_MODEL_STEPS], 3),
    ([("Run Gemini", "skipped"), ("Run Claude", "failure"), ("Run GPT", "skipped")], 1),
    ([("Set up OSWorld, Operon and the desktop image", "failure"), ("Run Gemini", "skipped")], 0),
])
def test_the_sanity_job_owes_a_report_for_each_model_it_ran_and_costs_no_vm(steps, owed: int) -> None:
    record = run_cost_record({"id": 1, "status": "completed", "conclusion": "success", "run_attempt": 1}, [_job(steps)])
    assert record is not None
    assert (record["paid_cells"], record["vm_cost_usd"]) == (owed, 0.0)


def test_the_sanity_job_names_are_the_workflows_own() -> None:
    job = yaml.safe_load((ROOT / ".github" / "workflows" / "sanity.yml").read_text(encoding="utf-8"))["jobs"]["run"]
    assert job["name"] == SANITY_JOB and SANITY_JOB in PAID_JOBS
    assert set(SANITY_MODEL_STEPS) <= {s.get("name") for s in job["steps"]}


def test_results_never_shows_a_sanity_run() -> None:
    app = (ROOT / "dashboard" / "app.js").read_text(encoding="utf-8")
    assert 'const COST_ONLY_MODES = new Set(["grounding", "sanity"]);' in app
    assert 'if (COST_ONLY_MODES.has(run.mode) || run.mode === "osworldfull"' in app
