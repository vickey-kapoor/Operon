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
    to_rows,
)
from evals.run_costs import PAID_JOBS, SANITY_JOB, SANITY_MODEL_STEPS, run_cost_record
from tests.evals.test_dashboard_brief import APP_JS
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

# A loaded page with one benchmark run and one sanity run; task rows are joined to them by run_key.
PAGE = """
const out = (v) => process.stdout.write(JSON.stringify(v));
loadRuns({ runs: [run("o", "20261215T000000Z", 1, 2, {}, { cost_usd: 1 }, "osworld"),
  run("s", "20261215T000000Z", 1, 2, { flagged: "sanity test: not a benchmark score" }, { cost_usd: 3 }, "sanity")] });
"""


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


@needs_node
def test_a_sanity_run_is_a_cost_and_never_a_result() -> None:
    found = _run(PAGE + """
    out([state.runs.map((r) => r.mode), state.allRuns.map((r) => r.mode),
      suiteLabel(suiteId(state.allRuns[1])), suiteColor(suiteId(state.allRuns[1])), runCost(state.allRuns[1]).vm]);""")
    assert found == [["osworld"], ["osworld", "sanity"], "Sanity test", "var(--series-17)", 0]
    style = (APP_JS.parent / "style.css").read_text(encoding="utf-8")
    assert style.count("--series-17:") == 3


@needs_node
def test_sanity_spend_is_wasted_only_on_failed_tasks_not_for_its_standing_flag() -> None:
    wasted = _run(PAGE + """
    const host = { replaceChildren: (...n) => { host.shown = n.map(text).join(" "); } };
    document.getElementById = () => host;
    state.tasks = [["s", "success", 1], ["s", "failure", 2]].map(([run_key, outcome, cost_usd], i) =>
      ({ run_key, task: `t${i}`, outcome, cost_usd }));
    renderWaste(state.allRuns);
    out(host.shown);""")
    assert "Flagged runs" not in wasted and "$2.00|50% of $4.00 spent" in wasted  # the failed task only


def test_a_sanity_report_saved_before_its_first_task_ended_has_no_rate() -> None:
    report = prepare(_report(results=[], summary=bench_runner.summarize([]), complete=False), {})
    assert report["summary"]["success_rate"] is None and report["summary"]["incomplete"] is True


def test_a_sanity_run_that_hits_its_cost_cap_sends_no_slack_message() -> None:
    stop = {"limit_usd": 1.0, "spent_usd": 0.9, "tasks_run": 1, "tasks_planned": 5}
    sent: list[str] = []
    assert check_alerts(None, prepare(_report(budget_stop=stop), {}), sent.append) == [] and sent == []
