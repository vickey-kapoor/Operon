"""KAN-608: a cost that is not known reads "cost not recorded" (printed) or NULL (dashboard), never $0."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

from evals import (
    bench_runner,
    dashboard,
    judge_check,
    live_bench,
    osworld_v2,
    run_room_live,
    sanity,
    stopped_cost,
)

NOT_RECORDED = "cost not recorded"


def _usage(cost: float | None) -> dict:
    """A task's ``usage`` as ``bench_runner.run_usage`` builds it, from one call."""
    return bench_runner.call_usage(type("Record", (), {
        "model": "some-model", "estimated_cost_usd": cost, "input_tokens": 100, "output_tokens": 5})())


def _row(cost: float | None, **more) -> dict:
    return {"domain": "d", "id": "001", "task": "t", "status": "passed", "score": 1.0, "passed": True, "steps": 2,
            "seconds": 3, "cost_usd": cost or 0.0, "usage": _usage(cost), **more}


def _stored(results: list[dict]) -> list[dict]:
    report = {"mode": "webgames", "suite": "webgames", "started_at": "20261229T000000Z", "config": {},
              "summary": {}, "results": results}
    return dashboard.to_rows(report)[1]


def test_an_unpriced_task_row_is_saved_with_no_cost():
    unpriced, partly, priced = _stored([
        _row(None, task="a"),
        {**_row(0.25, task="b"), "usage": bench_runner.merge_usage([_usage(0.25), _usage(None)])},
        _row(0.5, task="c"),
    ])
    for task in (unpriced, partly):
        assert task["cost_usd"] is None and task["result"]["cost_usd"] is None
    assert priced["cost_usd"] == priced["result"]["cost_usd"] == 0.5


def test_an_unpriced_judge_leaves_only_the_judge_cost_unknown():
    (task,) = _stored([{"task": "a", "cost_usd": 0.2, "judge_cost_usd": 0.0, "unpriced_calls": 1,
                        "judge_unpriced_calls": 1}])
    assert task["cost_usd"] == 0.2
    assert task["judge_cost_usd"] is None


def test_an_unpriced_model_bucket_is_saved_with_no_cost():
    report = {"mode": "browser", "suite": "full", "started_at": "20261229T000000Z", "results": [],
              "summary": {"tasks": 0, "cost_usd": 0.3, "unpriced_calls": 2, "unpriced_models": ["new-model"],
                          "by_model": {"new-model": {"requests": 2, "cost_usd": 0.0},
                                       "known": {"requests": 1, "cost_usd": 0.3}}}}
    summary = dashboard.prepare(report, {})["summary"]
    assert summary["by_model"]["new-model"]["cost_usd"] is None
    assert summary["by_model"]["known"]["cost_usd"] == 0.3
    assert summary["cost_usd"] == 0.3


def test_live_bench_prints_no_dollar_figure_for_an_unpriced_task_or_model(tmp_path, monkeypatch):
    step = tmp_path / "run" / "step_1"
    step.mkdir(parents=True)
    (step / "model_usage.json").write_text(json.dumps(
        {"model": "new-model", "input_tokens": 100, "output_tokens": 5, "estimated_cost_usd": None}))
    monkeypatch.setattr(live_bench, "_run_dir", lambda run_id: tmp_path / run_id)
    usage = live_bench.run_usage("run")
    result = live_bench.TaskResult(
        task="search", category="c", run_id="run", status="succeeded", outcome="success", stop_reason="-", steps=1,
        pauses=0, seconds=2, cu_steps=1, other_steps=0, judge_reason="", final_screenshot="-",
        by_model=usage["by_model"], unpriced_calls=usage["unpriced_calls"])

    text = live_bench.format_report([result], live_bench.summarize([result]), None)

    (task_line,) = [line for line in text.splitlines() if line.startswith("search ")]
    assert NOT_RECORDED in task_line and "0.0000" not in task_line
    assert f"  new-model: 1 calls, {NOT_RECORDED}" in text.splitlines()


def test_the_other_runners_print_no_dollar_figure_for_an_unpriced_row(tmp_path):
    row = _row(None, id="001", error=None, error_type=None, model_profile="gemini", page="pass",
               model_verdict="yes")
    printed = [osworld_v2.task_line(row),
               run_room_live.table({"results": [row], "summary": {"cost_usd": 0.0}, "complete": True}).split("\n")[2]]
    target = tmp_path / "report.json"
    target.write_text(json.dumps({"summary": {}, "results": [], "started_at": "20261229T000000Z"}))
    (tmp_path / "runs" / "run" / "step_1").mkdir(parents=True)
    (tmp_path / "runs" / "run" / "step_1" / "model_usage.json").write_text(json.dumps(
        {"model": "new-model", "input_tokens": 100, "estimated_cost_usd": None}))
    (tmp_path / "runs" / stopped_cost.STOPPED_NOTE).write_text(json.dumps(
        {"report": "report.json", "rows": 0, "before": [], "started": 0, "row": row}))
    printed.append(stopped_cost.keep_cost(tmp_path / "runs" / stopped_cost.STOPPED_NOTE))
    for line in printed:
        assert NOT_RECORDED in line and "$0.0" not in line


def test_no_runner_formats_a_rows_cost_itself():
    """The prints inside the run loops of bench_runner, mind2web, webgames, webarena and sanity."""
    own = re.compile(r"\$\{(?:result|row)(?:\[['\"]cost_usd|\.get\(['\"]cost_usd)")
    found = [f"{path.name}:{n}" for path in Path(sanity.__file__).parent.glob("*.py")
             for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1) if own.search(line)]
    assert found == []


def test_a_judge_call_with_no_price_is_not_recorded(tmp_path):
    screen = tmp_path / "s.png"
    screen.write_bytes(b"x")
    label = judge_check.Label(task=judge_check.TASKS[0].name, screenshot=str(screen), label=True)

    async def judge(task, path):
        return live_bench.Verdict(True, "ok", unpriced_model="new-model")

    graded = asyncio.run(judge_check.judge_labels([label], judge))

    assert graded[0].cost_usd is None
    row = judge_check.check_row(graded, judge_check.score(graded), "new-model", 1)
    assert row["cost_usd"] is None


def test_an_unpriced_judge_leaves_the_runs_judge_total_unknown():
    results = [{"task": "a", "cost_usd": 0.2, "judge_cost_usd": 0.01},
               {"task": "b", "cost_usd": 0.2, "judge_cost_usd": 0.0, "unpriced_calls": 1, "judge_unpriced_calls": 1}]
    report = {"mode": "browser", "suite": "full", "started_at": "20261229T000000Z", "results": results,
              "summary": {"tasks": 2, "cost_usd": 0.4, "judge_cost_usd": 0.01}}

    assert dashboard.prepare(report, {})["summary"]["judge_cost_usd"] is None
    assert report["summary"]["judge_cost_usd"] == 0.01  # the runner's own report keeps the known spend


def test_live_bench_prints_no_judge_total_for_an_unpriced_judge():
    result = live_bench.TaskResult(
        task="search", category="c", run_id="run", status="succeeded", outcome="success", stop_reason="-", steps=1,
        pauses=0, seconds=2, cu_steps=1, other_steps=0, judge_reason="", final_screenshot="-", cost_usd=0.2,
        unpriced_calls=1, judge_unpriced_calls=1)

    text = live_bench.format_report([result], live_bench.summarize([result]), None)

    assert f"judge {NOT_RECORDED}" in text and "judge $" not in text


def test_the_run_room_page_does_not_repeat_the_word_cost(tmp_path):
    model = next(iter(run_room_live.MODELS))
    task = run_room_live.turn_order()[0][0]
    run_room_live.write_turn(tmp_path, {**run_room_live.result_row(task, model, page="pass", verdict="yes"),
                                        "usage": _usage(None)})

    run_room_live.write_report(tmp_path)

    page = (tmp_path / "run-room-live.html").read_text(encoding="utf-8")
    assert "<p>Cost not recorded" in page and "Cost: cost" not in page
