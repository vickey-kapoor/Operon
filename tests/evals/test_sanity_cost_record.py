"""The sanity test gets a cost record on the dashboard, and never a result (KAN-543). Offline: a made-up run."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from evals import bench_runner, sanity
from evals.dashboard import (
    DROP_POINTS,
    check_alerts,
    find_reports,
    from_another_benchmarks_artifact,
    prepare,
    report_kind,
    run_key,
    to_rows,
)
from evals.run_costs import (
    PAID_JOBS,
    SANITY_JOB,
    SANITY_MODEL_STEPS,
    VM_NAME,
    VM_START_JOB,
    VM_START_STEP,
    VM_STOP_JOB,
    VM_STOP_STEP,
    VM_USD_PER_HOUR,
    run_cost_record,
)
from tests.evals.test_dashboard_pages import _run, needs_node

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


def test_a_planner_run_is_stored_as_its_own_cell_with_its_planner_cost() -> None:
    report = _report("", planner="claude-sonnet-5-5")
    planned, plain = prepare(report, {}), prepare(_report(""), {})
    assert planned["config"]["planner"] == "claude-sonnet-5-5" and "planner" not in plain["config"]
    assert run_key(planned) != run_key(plain)  # the same model and start time: never one cell
    run, _ = to_rows(planned)
    assert run["harness_profile"] == "thin-planner-claude-sonnet-5-5" and run["summary"]["cost_usd"] == 0.03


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
def test_the_sanity_job_owes_a_report_for_each_model_it_ran(steps, owed: int) -> None:
    record = run_cost_record({"id": 1, "status": "completed", "conclusion": "success", "run_attempt": 1}, [_job(steps)])
    assert record is not None
    assert (record["paid_cells"], record["vm_cost_usd"]) == (owed, 0.0)


def _vm_job(name: str, step: str, at: str, until: str) -> dict:
    return {"name": f"{name} / {name}", "conclusion": "success", "status": "completed", "run_attempt": 1,
            "labels": ["ubuntu-latest"], "started_at": at, "completed_at": until,
            "steps": [{"name": step, "conclusion": "success", "started_at": at}]}


def test_the_sanity_runs_machine_time_is_recorded() -> None:
    # KAN-605: it runs on the Google Cloud VM, started and stopped by the shared workflows.
    jobs = [_vm_job(VM_START_JOB, VM_START_STEP, "2026-12-28T09:00:00Z", "2026-12-28T09:05:00Z"),
            {**_job([(n, "success") for n in SANITY_MODEL_STEPS]), "labels": ["operon-osworld-1-1-abc"],
             "started_at": "2026-12-28T09:05:00Z", "completed_at": "2026-12-28T10:55:00Z",
             "steps": [{"name": n, "conclusion": "success", "started_at": "2026-12-28T09:05:00Z"}
                       for n in SANITY_MODEL_STEPS]},
            _vm_job(VM_STOP_JOB, VM_STOP_STEP, "2026-12-28T10:55:00Z", "2026-12-28T11:00:00Z")]
    record = run_cost_record({"id": 1, "status": "completed", "conclusion": "success", "run_attempt": 1}, jobs)
    assert record is not None
    assert (record["vm"], record["vm_seconds"], record["paid_cells"]) == (VM_NAME, 7200, 3)
    assert record["vm_cost_usd"] == round(2 * VM_USD_PER_HOUR, 4)


def test_the_sanity_job_names_are_the_workflows_own() -> None:
    job = yaml.safe_load((ROOT / ".github" / "workflows" / "sanity.yml").read_text(encoding="utf-8"))["jobs"]["run"]
    assert job["name"] == SANITY_JOB and SANITY_JOB in PAID_JOBS
    assert set(SANITY_MODEL_STEPS) <= {s.get("name") for s in job["steps"]}


@needs_node
def test_a_sanity_run_is_never_a_result_and_takes_its_share_of_the_vm() -> None:
    # KAN-605: one workflow run, one machine, a report per model. A model that could start nothing used none of it.
    found = _run("""
    const url = { github_run_url: "https://github.com/o/r/actions/runs/7" };
    const flag = { flagged: "sanity test: not a benchmark score" };
    const one = (id, tasks) => run(id, "20261228T000000Z", tasks, tasks, flag, { cost_usd: 0.1, mean_seconds: tasks ? 60 : null },
      "sanity");
    loadRuns({ runs: [run("o", "20261215T000000Z", 1, 2, {}, { cost_usd: 1 }, "osworld"), one("a", 3), one("b", 1), one("c", 0)] });
    for (const r of state.vmRuns) if (r.mode === "sanity") r.config = { ...r.config, ...url };
    state.runCosts = new Map([["7", { vm: "operon-osworld (n2-standard-4)", vm_seconds: 3600, vm_cost_usd: 0.2 }]]);
    const share = (id) => runCost(state.vmRuns.find((r) => r.key === id)).vm;
    process.stdout.write(JSON.stringify([state.runs.map((r) => r.mode), share("a"), share("b"), share("c")]));""")
    assert found == [["osworld"], pytest.approx(0.15), pytest.approx(0.05), 0]


def test_a_sanity_report_saved_before_its_first_task_ended_has_no_rate() -> None:
    report = prepare(_report(results=[], summary=bench_runner.summarize([]), complete=False), {})
    assert report["summary"]["success_rate"] is None and report["summary"]["incomplete"] is True


def test_a_sanity_run_that_hits_its_cost_cap_sends_no_slack_message() -> None:
    stop = {"limit_usd": 1.0, "spent_usd": 0.9, "tasks_run": 1, "tasks_planned": 5}
    sent: list[str] = []
    assert check_alerts(None, prepare(_report(budget_stop=stop), {}), sent.append) == [] and sent == []
