"""KAN-608: a cost that is not known reads "cost not recorded" (printed) or NULL (dashboard), never $0."""

from __future__ import annotations

import asyncio
import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest

from evals import (
    bench_runner,
    dashboard,
    grounding,
    judge_check,
    live_bench,
    mind2web,
    osworld_v2,
    run_room_live,
    sanity,
    stopped_cost,
    vpi_bench,
    webarena,
    webgames,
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
    assert " unknown " in task_line and "0.0000" not in task_line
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


def test_kan_513_a_total_says_which_costs_are_missing():
    priced, unpriced = _row(0.12), _row(None)
    assert bench_runner.total_cost_text([priced], 0.12) == "$0.1200"
    assert bench_runner.total_cost_text([], 0.0, 2) == "$0.00"
    assert bench_runner.total_cost_text([priced, unpriced], 0.12) == "$0.1200 known, 1 task's cost not recorded"
    assert bench_runner.total_cost_text([unpriced, unpriced], 0.0) == "$0.0000 known, 2 tasks' cost not recorded"


@pytest.mark.parametrize("module", [bench_runner, mind2web, vpi_bench, webarena, webgames])
def test_kan_513_a_runners_summary_counts_the_rows_without_a_cost(module):
    def row(cost):
        return _row(cost, task_id="t", level="easy", task_type="x", skill="s", failure_cause=None,
                    site="amazon", kind="command", result="safe",
                    steps_without_usage=0, unreadable_usage_files=0)

    assert module.summarize([row(None), row(0.5), row(None)])["tasks_without_cost"] == 2
    assert "tasks_without_cost" not in module.summarize([row(0.5)])


def test_kan_513_a_cut_off_unpriced_task_is_counted_in_the_summary():
    summary = {"cost_usd": 0.5}
    row = _row(None, steps_without_usage=0, unreadable_usage_files=0, cut_off=True)
    stopped_cost.add_to_summary(summary, [_row(0.5), row], row)
    stopped_cost.add_to_summary(summary, [_row(0.5), row], row)
    assert summary["tasks_without_cost"] == 2 and summary["cost_usd"] == 0.5


def _sample(cost: float, unpriced: str | None) -> grounding.SampleResult:
    return grounding.SampleResult(
        id="s", set="v2-web", data_type="text", source="x", instruction="i", outcome="hit", x=1, y=1,
        bbox=[0, 0, 2, 2], distance_px=0.0, image_width=10, image_height=10, seconds=1.0, cost_usd=cost,
        input_tokens=9, output_tokens=1, cache_read_tokens=0, cache_write_tokens=0, detail="",
        unpriced_model=unpriced)


def test_kan_513_the_grounding_total_says_the_gap():
    gap = grounding.format_report(grounding.summarize([_sample(0.12, None), _sample(0.0, "new-model")]))
    assert "cost $0.1200 known, 1 sample's cost not recorded ($0.0600 known per sample)" in gap
    full = grounding.format_report(grounding.summarize([_sample(0.12, None)]))
    assert "cost $0.1200 ($0.1200 per sample)" in full


def test_kan_513_the_live_bench_total_says_the_gap():
    def result(cost, unpriced_calls):
        return live_bench.TaskResult(
            task="search", category="c", run_id="run", status="succeeded", outcome="success", stop_reason="-",
            steps=1, pauses=0, seconds=2, cu_steps=1, other_steps=0, judge_reason="", final_screenshot="-",
            cost_usd=cost, unpriced_calls=unpriced_calls)

    def text(*results):
        return live_bench.format_report(list(results), live_bench.summarize(list(results)), None)

    assert ("cost $0.2000 known, 1 task's cost not recorded ($0.1000 known per task, $0.1000 known per success)"
            in text(result(0.2, 0), result(0.0, 1)))
    assert "cost $0.2000 ($0.2000 per task, $0.2000 per success)" in text(result(0.2, 0))


def test_kan_513_the_run_room_total_says_the_gap():
    def data(*rows):
        rows = [{**row, "task": "t", "model_profile": "m", "page": "pass", "model_verdict": "solved"} for row in rows]
        return {"results": rows, "summary": {"cost_usd": round(sum(r["cost_usd"] for r in rows), 6)},
                "complete": True}

    assert run_room_live.table(data(_row(0.5), _row(None))).endswith(
        "Total cost: $0.5000 known, 1 turn's cost not recorded")
    assert run_room_live.table(data(_row(0.5))).endswith("Total cost: $0.5000")
    # The reserve a turn is charged against the cap is not a known cost; what its priced calls recorded is.
    reserve = run_room_live.ROUND_RESERVE_PER_MODEL
    charged = {**_row(None, uncounted=True), "cost_usd": reserve}
    assert run_room_live.table(data(_row(0.5), charged)).endswith(
        "Total cost: $0.5000 known, 1 turn's cost not recorded")
    partly = {**_row(None, uncounted=True), "cost_usd": 0.1 + reserve}
    assert run_room_live.table(data(partly)).endswith("Total cost: $0.1000 known, 1 turn's cost not recorded")


@pytest.mark.parametrize("turns", [3, 5, 6, 7])
def test_kan_513_reserve_only_run_room_turns_never_total_below_zero(turns):
    reserve = run_room_live.ROUND_RESERVE_PER_MODEL
    row = {**_row(None, uncounted=True), "cost_usd": reserve, "task": "t", "model_profile": "m", "page": "pass",
           "model_verdict": "solved"}
    data = {"results": [row] * turns, "summary": {"cost_usd": round(reserve * turns, 6)}, "complete": True}

    assert run_room_live.table(data).endswith(f"Total cost: $0.0000 known, {turns} turns' cost not recorded")


def test_kan_513_the_run_room_page_total_says_the_gap(tmp_path):
    model = next(iter(run_room_live.MODELS))
    task = run_room_live.turn_order()[0][0]
    run_room_live.write_turn(tmp_path, {**run_room_live.result_row(task, model, page="pass", verdict="yes"),
                                        "usage": _usage(None)})

    run_room_live.write_report(tmp_path)

    page = (tmp_path / "run-room-live.html").read_text(encoding="utf-8")
    assert html.escape("Cost of the run: $0.000 known, 1 turn's cost not recorded.") in page


def test_kan_513_the_osworld_v2_last_line_says_the_gap(tmp_path):
    report = {"summary": {"passed": 1, "tasks": 2, "mean_score": 0.5, "cost_usd": 0.5},
              "results": [_row(0.5), _row(None)]}
    assert "$0.500 known, 1 task's cost not recorded, report: " in osworld_v2.result_line(report, tmp_path)
    report["results"] = [_row(0.5)]
    assert "mean score 0.500, $0.500, report: " in osworld_v2.result_line(report, tmp_path)


def test_kan_513_no_cap_stop_message_formats_the_total_itself():
    found = [path.name for path in Path(sanity.__file__).parent.glob("*.py")
             if "reached after ${known" in path.read_text(encoding="utf-8")]
    assert found == []


# A row's cost interpolated in an f-string; ``summary[...]`` and ``totals[...]`` are run totals.
OWN_FORMAT = re.compile(r"""\{(?:r|t|row|result|task)(?:\.cost_usd|\[['"]cost_usd['"]\]|\.get\(['"]cost_usd['"]\)[^{}]*)[:}]""")


def test_no_runner_formats_a_rows_cost_itself():
    """The prints inside the run loops of bench_runner, mind2web, webgames, webarena and sanity."""
    for own in ('f"${result[\'cost_usd\']:.3f}"', 'f"{r.cost_usd:>7.4f}"', 'f"${task[\'cost_usd\']}"',
                'f"${row.get(\'cost_usd\') or 0.0:.3f}"'):
        assert OWN_FORMAT.search(own), own
    assert not OWN_FORMAT.search('f"${summary[\'cost_usd\']:.4f}"')
    found = [f"{path.name}:{n}" for path in Path(sanity.__file__).parent.glob("*.py")
             for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
             if OWN_FORMAT.search(line) and "is_unpriced" not in line]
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


def test_an_unpriced_run_room_turn_shows_what_was_charged_against_the_cap(tmp_path, capsys, monkeypatch):
    model = next(iter(run_room_live.MODELS))
    task = run_room_live.turn_order()[0][0]
    folder = run_room_live.turn_folder(tmp_path, task, model)
    step = folder / "runs" / "run" / "step_1"
    step.mkdir(parents=True)
    (folder / "runs" / "run" / "state.json").write_text(json.dumps({"status": "failed"}))
    (step / "model_usage.json").write_text(json.dumps(
        {"provider": "gemini", "model": "new-model", "request_kind": "computer_use", "input_tokens": 100,
         "output_tokens": 5}))
    row = run_room_live.judge(task, model, folder, None, None, "the driver broke off")
    assert row["uncounted"] and row["cost_usd"] == run_room_live.ROUND_RESERVE_PER_MODEL
    run_room_live.write_turn(tmp_path, row)
    said = f"${row['cost_usd']:.4f} (the maximum: the price is not known)"

    data = run_room_live.write_report(tmp_path)

    assert f"<p>Charged {said}</p>" in (tmp_path / "run-room-live.html").read_text(encoding="utf-8")
    assert f"charged {said}" in run_room_live.table(data)
    monkeypatch.setattr(run_room_live, "run_turn", lambda *args: row)
    run_room_live.main(["turn", "--task", task, "--model", model, "--out", str(tmp_path)])
    assert f"charged {said}" in capsys.readouterr().out


def _old_report(*results: dict) -> dict:
    return {"mode": "browser", "suite": "full", "started_at": "20261229T000000Z", "results": list(results),
            "summary": {"tasks": len(results), "cost_usd": 0.4, "judge_cost_usd": 0.01, "unpriced_calls": 1,
                        "unpriced_models": ["new-model"]}}


def test_an_old_report_with_an_unpriced_call_has_neither_cost():
    """Before ``judge_unpriced_calls``, the unpriced call may have been the agent's or the judge's."""
    report = dashboard.prepare(_old_report(
        {"task": "a", "cost_usd": 0.2, "judge_cost_usd": 0.01, "unpriced_calls": 0},
        {"task": "b", "cost_usd": 0.2, "judge_cost_usd": 0.0, "unpriced_calls": 1}), {})

    assert report["summary"]["judge_cost_usd"] is None
    priced, unknown = dashboard.to_rows(report)[1]
    assert (priced["cost_usd"], priced["judge_cost_usd"]) == (0.2, 0.01)
    for copy in (unknown, unknown["result"]):
        assert copy["cost_usd"] is None and copy["judge_cost_usd"] is None


def test_a_nulled_bucket_still_counts_as_another_paid_model():
    bucket = {"requests": 1, "input_tokens": 1_000_000, "output_tokens": 0, "cost_usd": 1.5}
    summary = {"tasks": 1, "cost_usd": 1.5,
               "by_model": {dashboard.REPRICE_MODEL: bucket, "new-model": {"requests": 1, "cost_usd": None}}}
    stamp = dashboard.REPRICE_FROM

    repriced = dashboard._repriced(
        {"summary": summary, "started_at": datetime.strptime(stamp, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)})
    entry = dashboard._entry_correction({"set_usd": 3.0, "why": "w"}, summary)

    assert repriced is not None and repriced.factor is None
    assert entry is not None and entry.factor is None


async def _judged(tmp_path, monkeypatch, verdict: live_bench.Verdict, *, screen: bool = True):
    (tmp_path / "run-1" / "step_1").mkdir(parents=True)
    if screen:
        (tmp_path / "run-1" / "step_1" / "before.png").write_bytes(b"png")
    monkeypatch.setattr(live_bench, "runs_dir", lambda: tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/run-task":
            return httpx.Response(202, json={"run_id": "run-1", "status": "running"})
        return httpx.Response(200, json={"status": "succeeded", "step_count": 1})

    async def judge(task, screenshot):
        return verdict

    async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        return await live_bench.run_task(client, live_bench.TASKS[0], judge, timeout_s=60, approve_pauses=0)


@pytest.mark.asyncio
async def test_a_judge_call_that_recorded_no_cost_is_not_published_as_free(tmp_path, monkeypatch):
    result = await _judged(tmp_path, monkeypatch, live_bench.Verdict(None, "judge call failed: boom"))

    assert result.judge_cost_usd == 0.0 and result.unpriced_calls == 0  # caps and flags as before
    text = live_bench.format_report([result], live_bench.summarize([result]), None)
    assert f"judge {NOT_RECORDED}" in text
    report = dashboard.prepare(_old_report(live_bench.asdict(result)), {})
    assert report["summary"]["judge_cost_usd"] is None
    assert dashboard.to_rows(report)[1][0]["judge_cost_usd"] is None


@pytest.mark.asyncio
async def test_a_task_no_judge_looked_at_has_no_unknown_judge_cost(tmp_path, monkeypatch):
    result = await _judged(tmp_path, monkeypatch, live_bench.Verdict(None, "unused"), screen=False)

    report = dashboard.prepare(_old_report(live_bench.asdict(result)), {})
    assert report["summary"]["judge_cost_usd"] == 0.01
    assert dashboard.to_rows(report)[1][0]["judge_cost_usd"] == 0.0
