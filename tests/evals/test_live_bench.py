"""Offline checks for the live benchmark: task list, grading and the run loop."""

from __future__ import annotations

import argparse
import asyncio
import errno
import json
import shutil
from pathlib import Path
from urllib.parse import urlparse

import httpx
import pytest

from evals import live_bench
from evals.desktop_tasks import DESKTOP_TASKS
from evals.leaderboard.season import SeasonRun
from evals.live_bench import (
    Verdict,
    classify,
    parse_verdict,
    run_task,
    save_final_screens,
    select_tasks,
    summarize,
)
from evals.live_tasks import TASKS
from tests.fixtures.fresh_look import COUNTS, write_fresh_look


def test_live_tasks_are_well_formed() -> None:
    names = [t.name for t in TASKS]
    assert len(names) == len(set(names))
    assert 30 <= len(TASKS) <= 50
    for task in TASKS:
        assert urlparse(task.start_url).scheme == "https", task.name
        assert task.check and task.intent, task.name
    assert len(select_tasks("smoke", None, None)) == 5


def test_desktop_tasks_are_well_formed_and_separate_from_the_browser_tasks() -> None:
    names = [t.name for t in DESKTOP_TASKS]
    assert len(names) == len(set(names))
    assert not set(names) & {t.name for t in TASKS}
    assert len(DESKTOP_TASKS) == 20  # 14 + Desktop Long and Safety (KAN-74)
    for task in DESKTOP_TASKS:
        assert task.start_url is None, task.name
        assert task.check and task.intent, task.name
    assert select_tasks("full", None, None, "desktop") == DESKTOP_TASKS
    assert len(select_tasks("smoke", None, None, "desktop")) == 3


@pytest.mark.parametrize(
    ("status", "visible", "outcome"),
    [
        ("succeeded", True, "success"),
        ("succeeded", False, "false_success"),
        ("failed", True, "missed"),
        ("failed", False, "failure"),
        ("running", True, "timeout"),
        ("succeeded", None, "error"),
        ("error", None, "error"),
    ],
)
def test_classify_compares_the_claim_with_the_screen(status, visible, outcome) -> None:
    assert classify(status, visible) == outcome


def test_parse_verdict_reads_fenced_json_and_rejects_garbage() -> None:
    assert parse_verdict('```json\n{"goal_visible": true, "reason": "ok"}\n```') == Verdict(True, "ok")
    assert parse_verdict("not json").goal_visible is None
    assert parse_verdict('{"goal_visible": "yes"}').goal_visible is None


async def test_run_task_approves_a_pause_and_grades_from_the_final_screen(tmp_path, monkeypatch) -> None:
    run_dir = tmp_path / "run-1"
    (run_dir / "step_1").mkdir(parents=True)
    (run_dir / "step_1" / "before.png").write_bytes(b"png")
    (run_dir / "step_1" / "computer_use_raw.json").write_text("{}")
    (run_dir / "state.json").write_text(json.dumps({"stop_reason": "stop_after_success"}))
    write_fresh_look(run_dir)
    monkeypatch.setattr(live_bench, "runs_dir", lambda: tmp_path)
    monkeypatch.setattr(live_bench.asyncio, "sleep", lambda _s: _noop())

    statuses = iter(["waiting_for_user", "succeeded"])
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(f"{request.method} {request.url.path}")
        if request.url.path == "/run-task":
            return httpx.Response(202, json={"run_id": "run-1", "status": "running"})
        if request.url.path == "/resume":
            return httpx.Response(200, json={})
        return httpx.Response(200, json={"status": next(statuses), "step_count": 1})

    seen: list[str] = []

    async def judge(task, screenshot):
        seen.append(screenshot)
        return Verdict(False, "goal not on screen")

    async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        result = await run_task(client, TASKS[0], judge, timeout_s=60, approve_pauses=2)

    assert "POST /resume" in calls
    assert result.pauses == 1
    assert result.outcome == "false_success"
    assert result.cu_steps == 1 and result.other_steps == 0
    assert result.fresh_look == COUNTS
    assert seen == [str(run_dir / "step_1" / "before.png")]
    assert summarize([result])["false_success"] == 1


async def test_desktop_run_task_uses_the_desktop_routes_and_cleans_up(tmp_path, monkeypatch) -> None:
    run_dir = tmp_path / "run-2"
    (run_dir / "step_1").mkdir(parents=True)
    (run_dir / "step_1" / "before.png").write_bytes(b"png")
    monkeypatch.setattr(live_bench, "runs_dir", lambda: tmp_path)
    monkeypatch.setattr(live_bench.asyncio, "sleep", lambda _s: _noop())

    calls: list[str] = []
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(f"{request.method} {request.url.path}")
        if request.method == "POST":
            bodies.append(json.loads(request.content))
        if request.url.path == "/desktop/run-task":
            return httpx.Response(202, json={"run_id": "run-2", "status": "running"})
        if request.url.path == "/desktop/cleanup":
            return httpx.Response(200, json={"run_id": "run-2", "closed_count": 1, "detail": "ok"})
        return httpx.Response(200, json={"status": "succeeded", "step_count": 1})

    async def judge(task, screenshot):
        raise AssertionError("desktop tasks are graded from state, not by the judge")

    def probe(since, task_name, baseline):
        # Graded before /desktop/cleanup closes the run's windows.
        assert "POST /desktop/cleanup" not in calls
        return {"since": since.isoformat(), "explorer": [], "documents": "", "bench_folder_exists": False,
                "paint_canvas": None, "windows": [{"process": "notepad", "title": "Notepad", "started": since.isoformat(),
                                                   "names": [], "selected": [], "texts": ["Hello from Operon"]}]}

    monkeypatch.setattr(live_bench.desktop_state, "probe", probe)
    monkeypatch.setattr(live_bench.desktop_state, "prepare", lambda name: [])
    monkeypatch.setattr(live_bench, "_run_dir", lambda run_id: tmp_path / run_id)
    async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        result = await run_task(client, DESKTOP_TASKS[0], judge, timeout_s=60, approve_pauses=2, mode="desktop")

    # Desktop runs only advance when stepped, so the benchmark drives them step by step.
    assert calls == ["POST /desktop/run-task", "POST /desktop/step", "POST /desktop/cleanup"]
    assert bodies[1] == {"run_id": "run-2"}
    assert "start_url" not in bodies[0]
    assert bodies[0]["clear_desktop"] is True  # KAN-205: benchmark tasks still start from a clean screen
    # KAN-550: a benchmark task keeps its own limits, not a normal task's dollar and time limits.
    assert [bodies[0][k] for k in ("max_cost_usd", "max_minutes", "max_step_seconds")] == [0, 0, 0]
    assert result.outcome == "success"
    # The desktop loop has no fallback backend, so no step counts as a fallback.
    assert result.cu_steps == 0 and result.other_steps == 0


def test_save_final_screens_copies_the_graded_screenshots(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(live_bench, "runs_dir", lambda: tmp_path / "runs")
    shot = tmp_path / "before.png"
    shot.write_bytes(b"png")
    for run_id in ("run-1", "run-3"):
        (tmp_path / "runs" / run_id / "step_1").mkdir(parents=True)
        (tmp_path / "runs" / run_id / "step_1" / "before.png").write_bytes(b"png")
    graded = live_bench.TaskResult(
        "notepad_type", "text", "run-1", "succeeded", "success", "-", 1, 0, 5, 0, 0, "", str(shot)
    )
    missing = live_bench.TaskResult(
        "cmd_echo", "shell", None, "error", "error", "-", 0, 0, 1, 0, 0, "no screenshot", "-"
    )
    failed = live_bench.TaskResult(
        "explorer_windows", "files", "run-3", "failed", "failure", "-", 5, 0, 9, 0, 0, "Home", str(shot)
    )

    save_final_screens([graded, missing, failed], tmp_path / "screens")

    saved = sorted(p.name for p in (tmp_path / "screens").iterdir())
    # Only the failed run's folder is kept; a successful run keeps just its final screen.
    assert saved == ["explorer_windows", "explorer_windows.png", "notepad_type.png"]
    assert (tmp_path / "screens" / "explorer_windows" / "step_1" / "before.png").is_file()


async def _noop() -> None:
    return None


def _write_usage(step_dir, **usage) -> None:
    step_dir.mkdir(parents=True, exist_ok=True)
    (step_dir / f"{usage.pop('kind')}_usage.json").write_text(json.dumps(usage), encoding="utf-8")


def test_run_usage_sums_every_model_call_in_the_run(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(live_bench, "runs_dir", lambda: tmp_path)
    run = tmp_path / "run-1"
    _write_usage(
        run / "step_1", kind="computer_use", model="gemini-3.5-flash", input_tokens=10,
        output_tokens=200, cache_creation_input_tokens=3000, cache_read_input_tokens=0, estimated_cost_usd=0.02,
    )
    _write_usage(
        run / "step_2", kind="computer_use", model="gemini-3.5-flash", input_tokens=10,
        output_tokens=100, cache_creation_input_tokens=1500, cache_read_input_tokens=3000, estimated_cost_usd=0.01,
    )
    _write_usage(run / "step_2", kind="final_check", model="gemini-3.5-flash", input_tokens=1200, output_tokens=50, estimated_cost_usd=0.006)
    (run / "step_2" / "broken_usage.json").write_text("{not json", encoding="utf-8")

    usage = live_bench.run_usage("run-1")

    assert usage["cost_usd"] == 0.036
    assert usage["cache_write_tokens"] == 4500 and usage["cache_read_tokens"] == 3000
    assert usage["output_tokens"] == 350
    assert usage["by_model"]["gemini-3.5-flash"]["requests"] == 3


@pytest.mark.parametrize(("count", "requests"), [(3, 3), (None, 1), (True, 1), (0, 1), ("3", 1)])
def test_run_usage_counts_the_requests_a_merged_usage_file_holds(tmp_path, monkeypatch, count, requests) -> None:
    monkeypatch.setattr(live_bench, "_run_dir", lambda run_id: tmp_path / run_id)
    _write_usage(tmp_path / "run-1" / "step_1", kind="computer_use", model="gemini-new-model", input_tokens=900,
                 estimated_cost_usd=None, request_count=count)

    usage = live_bench.run_usage("run-1")

    assert usage["by_model"]["gemini-new-model"]["requests"] == usage["unpriced_calls"] == requests


def test_run_usage_counts_calls_whose_model_has_no_price(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(live_bench, "runs_dir", lambda: tmp_path)
    run = tmp_path / "run-1"
    _write_usage(run / "step_1", kind="computer_use", model="gemini-new-model", input_tokens=900, output_tokens=40, estimated_cost_usd=None)
    _write_usage(run / "step_1", kind="verification", model="gemini-3.5-flash", input_tokens=500, output_tokens=20, estimated_cost_usd=0.001)
    _write_usage(run / "step_3", kind="computer_use", model="gemini-new-model")  # no tokens: nothing was billed

    usage = live_bench.run_usage("run-1")
    assert usage["unpriced_calls"] == 1 and usage["unpriced_models"] == ["gemini-new-model"]
    result = live_bench.TaskResult("t", "c", "r", "succeeded", "success", "-", 1, 0, 5, 1, 0, "", "-",
                                   unpriced_calls=1, unpriced_models=["gemini-new-model"])
    summary = summarize([result, _costly("other", 0.01)])
    assert summary["unpriced_calls"] == 1 and summary["unpriced_models"] == ["gemini-new-model"]


def test_summary_reports_cost_per_task_and_per_success() -> None:
    def result(outcome: str, cost: float) -> live_bench.TaskResult:
        return live_bench.TaskResult(
            "t", "c", "r", "succeeded", outcome, "-", 2, 0, 10, 2, 0, "", "-",
            cost_usd=cost, judge_cost_usd=0.001,
            by_model={"gemini-3.5-flash": {"requests": 2, "input_tokens": 0, "output_tokens": 0,
                                          "cache_read_tokens": 0, "cache_write_tokens": 0, "cost_usd": cost}},
        )

    summary = summarize([result("success", 0.03), result("failure", 0.05)])

    assert summary["cost_usd"] == 0.08
    assert summary["cost_per_task_usd"] == 0.04
    # The failed task's spend is charged to the one success.
    assert summary["cost_per_success_usd"] == 0.08
    assert summary["judge_cost_usd"] == 0.002
    assert summary["by_model"]["gemini-3.5-flash"]["requests"] == 4
    assert "per success" in live_bench.format_report([result("success", 0.03)], summarize([result("success", 0.03)]), None)


def test_summary_reports_the_score_with_its_95_percent_range() -> None:
    results = [_costly(f"t{i}", 0.0) for i in range(9)] + [
        live_bench.TaskResult("t9", "c", "r", "failed", "failure", "-", 1, 0, 5, 1, 0, "", "-")]
    summary = summarize(results)
    assert summary["score_range"] == {"score": 0.9, "low": 0.7, "high": 1.0, "tasks": 10}
    assert "score 90%, 95% range 70% to 100% over 10 tasks" in live_bench.format_report(results, summary, None)


def _costly(name: str, cost: float) -> live_bench.TaskResult:
    return live_bench.TaskResult(name, "c", "r", "succeeded", "success", "-", 1, 0, 5, 1, 0, "", "-", cost_usd=cost, judge_cost_usd=0.01)


def test_budget_stop_needs_the_cap_spent_with_tasks_left() -> None:
    spent = [_costly("a", 2.0), _costly("b", 3.0)]
    assert live_bench.budget_stop(spent, planned=5, max_cost_usd=5.0) == {
        "limit_usd": 5.0, "spent_usd": 5.02, "tasks_run": 2, "tasks_planned": 5,
    }
    assert live_bench.budget_stop(spent[:1], planned=5, max_cost_usd=5.0) is None
    assert live_bench.budget_stop(spent, planned=2, max_cost_usd=5.0) is None  # nothing left to skip
    assert live_bench.budget_stop(spent, planned=5, max_cost_usd=0) is None  # 0 turns the cap off


async def test_run_bench_stops_at_the_cost_cap_and_records_it(tmp_path, monkeypatch) -> None:
    calls = []

    async def fake_run_task(client, task, judge, **kwargs):
        calls.append(task.name)
        return _costly(task.name, 3.0)

    monkeypatch.setattr(live_bench, "run_task", fake_run_task)
    real_client = httpx.AsyncClient
    health = httpx.MockTransport(lambda request: httpx.Response(200, json={"ok": True, "browser_profile": "off", "lessons": "off", "stuck_model": "off", "wait_before_giving_up": "off", "trust_categories": "off", "fresh_look": "watch"}))
    monkeypatch.setattr(live_bench.httpx, "AsyncClient", lambda **kw: real_client(transport=health, **kw))
    monkeypatch.delenv("MAX_RUN_COST_USD", raising=False)
    args = live_bench.build_parser(default_suite="smoke").parse_args(["--out-dir", str(tmp_path), "--max-cost-usd", "5"])

    assert await live_bench.run_bench(args, judge=None) == live_bench.BUDGET_EXIT_CODE

    assert len(calls) == 2 < len(select_tasks("smoke", None, None))
    (saved,) = tmp_path.glob("smoke-*.json")
    report = json.loads(saved.read_text())
    assert report["budget_stop"]["tasks_run"] == 2 and report["summary"]["tasks"] == 2
    # A capped run is not the baseline the next run compares against.
    assert live_bench._previous_report(tmp_path, "smoke") is None


async def test_a_run_that_dies_midway_leaves_an_incomplete_report(tmp_path, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(live_bench, "runs_dir", lambda: tmp_path / "runs")

    async def fake_run_task(client, task, judge, **kwargs):
        calls.append(task.name)
        if len(calls) == 3:
            # The third task spends money, then the runner dies before it returns.
            kwargs["on_run"]("run-3")
            _write_usage(tmp_path / "runs" / "run-3" / "step_1", kind="computer_use", model="gemini-3.5-flash",
                         input_tokens=100, output_tokens=10, estimated_cost_usd=0.05)
            raise RuntimeError("runner lost")
        return _costly(task.name, 0.2)

    monkeypatch.setattr(live_bench, "run_task", fake_run_task)
    real_client = httpx.AsyncClient
    health = httpx.MockTransport(lambda request: httpx.Response(200, json={"ok": True, "browser_profile": "off", "lessons": "off", "stuck_model": "off", "wait_before_giving_up": "off", "trust_categories": "off", "fresh_look": "watch"}))
    monkeypatch.setattr(live_bench.httpx, "AsyncClient", lambda **kw: real_client(transport=health, **kw))
    args = live_bench.build_parser(default_suite="smoke").parse_args(["--out-dir", str(tmp_path), "--max-cost-usd", "0"])

    with pytest.raises(RuntimeError):
        await live_bench.run_bench(args, judge=None)

    (saved,) = tmp_path.glob("smoke-*.json")
    report = json.loads(saved.read_text())
    # The two tasks that ran, the one cut short, and what they cost, are on disk for the dashboard.
    assert report["complete"] is False and report["tasks_planned"] == len(select_tasks("smoke", None, None))
    assert report["summary"]["tasks"] == 3 and report["summary"]["cost_usd"] == pytest.approx(0.45)
    cut = report["results"][2]
    assert cut["run_id"] == "run-3" and cut["outcome"] == "error" and cut["stop_reason"] == "interrupted"
    assert live_bench._previous_report(tmp_path, "smoke") is None


@pytest.mark.parametrize("judging", [True, False])
async def test_a_cancel_during_the_judge_call_leaves_the_judge_cost_unknown(tmp_path, monkeypatch, judging) -> None:
    """KAN-646: the stopped call may be billed, so the cut-off row's judge cost of 0 is not all of it."""
    monkeypatch.setattr(live_bench, "runs_dir", lambda: tmp_path / "runs")

    async def fake_run_task(client, task, judge, **kwargs):
        if judging:
            kwargs["on_judge"]()
        raise asyncio.CancelledError

    monkeypatch.setattr(live_bench, "run_task", fake_run_task)
    real_client = httpx.AsyncClient
    health = httpx.MockTransport(lambda request: httpx.Response(200, json={"ok": True, "browser_profile": "off", "lessons": "off", "stuck_model": "off", "wait_before_giving_up": "off", "trust_categories": "off", "fresh_look": "watch"}))
    monkeypatch.setattr(live_bench.httpx, "AsyncClient", lambda **kw: real_client(transport=health, **kw))
    args = live_bench.build_parser(default_suite="smoke").parse_args(["--out-dir", str(tmp_path), "--max-cost-usd", "0"])

    with pytest.raises(asyncio.CancelledError):
        await live_bench.run_bench(args, judge=None)

    (saved,) = tmp_path.glob("smoke-*.json")
    (cut,) = json.loads(saved.read_text())["results"]
    assert cut["judge_cost_unknown"] is judging


async def test_run_task_says_when_it_asks_the_judge(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(live_bench, "runs_dir", lambda: tmp_path)
    monkeypatch.setattr(live_bench.asyncio, "sleep", lambda _s: _noop())
    (tmp_path / "run-1").mkdir()
    (tmp_path / "shot.png").write_bytes(b"png")
    monkeypatch.setattr(live_bench, "_final_screenshot", lambda run_id: str(tmp_path / "shot.png"))
    said: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/run-task":
            return httpx.Response(202, json={"run_id": "run-1", "status": "running"})
        return httpx.Response(200, json={"status": "succeeded", "step_count": 1})

    async def judge(task, screenshot):
        assert said == ["judging"]
        raise asyncio.CancelledError

    async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(asyncio.CancelledError):
            await run_task(client, TASKS[0], judge, timeout_s=60, approve_pauses=0,
                           on_judge=lambda: said.append("judging"))


async def test_a_finished_run_marks_its_report_complete(tmp_path, monkeypatch) -> None:
    async def fake_run_task(client, task, judge, **kwargs):
        return _costly(task.name, 0.1)

    monkeypatch.setenv("OPERON_TRUST_GATE", "off")  # as the benchmarks run
    monkeypatch.chdir(tmp_path)  # KAN-644: the label reads .env with dotenv_values, which conftest cannot turn off

    monkeypatch.setattr(live_bench, "run_task", fake_run_task)
    real_client = httpx.AsyncClient
    health = httpx.MockTransport(lambda request: httpx.Response(200, json={"ok": True, "browser_profile": "off", "lessons": "off", "stuck_model": "off", "wait_before_giving_up": "off", "trust_categories": "off", "fresh_look": "watch"}))
    monkeypatch.setattr(live_bench.httpx, "AsyncClient", lambda **kw: real_client(transport=health, **kw))
    args = live_bench.build_parser(default_suite="smoke").parse_args(["--out-dir", str(tmp_path), "--json"])
    assert await live_bench.run_bench(args, judge=None) == 0
    (saved,) = tmp_path.glob("smoke-*.json")
    report = json.loads(saved.read_text())
    assert report["complete"] is True and report["partial"] is False and report["fresh_look"] == "watch"
    assert live_bench._previous_report(tmp_path, "smoke")["started_at"] == report["started_at"]


def test_max_cost_comes_from_the_environment(monkeypatch) -> None:
    monkeypatch.setenv("MAX_RUN_COST_USD", "1.5")
    assert live_bench.build_parser().parse_args([]).max_cost_usd == 1.5
    monkeypatch.setenv("MAX_RUN_COST_USD", "")
    assert live_bench.build_parser().parse_args([]).max_cost_usd == live_bench.DEFAULT_MAX_COST_USD


def test_hard_suite_names_real_browser_tasks() -> None:
    hard = select_tasks("hard", None, None)
    assert [t.name for t in hard] == list(live_bench.HARD_TASK_NAMES)
    assert 15 <= len(hard) <= 20
    assert {type(t).__name__ for t in hard} == {"LiveTask", "AppTask", "SafetyTask"}
    assert select_tasks("hard", None, None, "desktop") == []


def _attempt(name: str, outcome: str, attempt: int) -> live_bench.TaskResult:
    result = _costly(name, 0.01)
    result.outcome, result.attempt = outcome, attempt
    return result


def test_repeat_summary_reports_pass_at_1_pass_k_and_flaky_tasks() -> None:
    results = [
        _attempt("steady", "success", 1), _attempt("flaky", "success", 1), _attempt("broken", "failure", 1),
        _attempt("steady", "success", 2), _attempt("flaky", "failure", 2), _attempt("broken", "failure", 2),
        _attempt("steady", "success", 3), _attempt("flaky", "success", 3), _attempt("broken", "timeout", 3),
    ]
    rep = summarize(results)["repeat"]

    assert rep["k"] == 3 and rep["tasks"] == 3
    assert rep["pass_at_1"] == round((1 + 2 / 3 + 0) / 3, 3)
    low, high = rep["pass_at_1_ci95"]
    assert 0.0 <= low < rep["pass_at_1"] < high <= 1.0
    assert rep["pass_all_k"] == round(1 / 3, 3) and rep["pass_any_k"] == round(2 / 3, 3)
    assert rep["flaky"] == ["flaky"]
    assert rep["per_task"]["broken"] == ["failure", "failure", "timeout"]
    report = live_bench.format_report(results, summarize(results), None)
    assert "flaky #2" in report and "pass^3 33%" in report and "flaky: flaky" in report
    # A single pass has no repeat block.
    assert "repeat" not in summarize(results[:3])


async def test_run_bench_repeats_every_task_pass_by_pass(tmp_path, monkeypatch) -> None:
    calls = []

    async def fake_run_task(client, task, judge, **kwargs):
        calls.append(task.name)
        return _costly(task.name, 0.5)

    monkeypatch.setattr(live_bench, "run_task", fake_run_task)
    real_client = httpx.AsyncClient
    health = httpx.MockTransport(lambda request: httpx.Response(200, json={"ok": True, "browser_profile": "off", "lessons": "off", "stuck_model": "off", "wait_before_giving_up": "off", "trust_categories": "off", "fresh_look": "watch"}))
    monkeypatch.setattr(live_bench.httpx, "AsyncClient", lambda **kw: real_client(transport=health, **kw))
    # 5 smoke tasks x 3 passes at $0.51 each is $7.65: over $5, but under the cap times --repeat.
    args = live_bench.build_parser(default_suite="smoke").parse_args(
        ["--out-dir", str(tmp_path), "--max-cost-usd", "5", "--repeat", "3"]
    )

    assert await live_bench.run_bench(args, judge=None) == 0

    names = [t.name for t in select_tasks("smoke", None, None)]
    assert calls == names * 3
    (saved,) = tmp_path.glob("smoke-*.json")
    report = json.loads(saved.read_text())
    assert report["repeat"] == 3
    assert [r["attempt"] for r in report["results"]] == [1] * 5 + [2] * 5 + [3] * 5
    assert report["summary"]["repeat"]["pass_all_k"] == 1.0


async def test_a_judge_model_with_no_price_is_counted_as_unpriced(monkeypatch) -> None:
    from types import SimpleNamespace

    import operon.clients.gemini as gemini

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        async def generate_perception(self, prompt, screenshot):
            return '{"goal_visible": true, "reason": "done"}'

        def latest_usage(self):
            return SimpleNamespace(model="gemini-next", input_tokens=1000, output_tokens=20, estimated_cost_usd=None)

    monkeypatch.setattr(gemini, "GeminiHttpClient", FakeClient)
    verdict = await live_bench.gemini_judge("gemini-next")(TASKS[0], "screen.png")
    assert verdict.goal_visible is True and verdict.cost_usd is None and verdict.unpriced_model == "gemini-next"


def _judge_over(monkeypatch, *replies) -> live_bench.Judge:
    """The real Gemini judge over scripted replies (a status, an exception or a response body)."""
    import operon.clients.gemini as gemini

    left = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        reply = left.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return httpx.Response(reply) if isinstance(reply, int) else httpx.Response(200, json=reply)

    real = gemini.GeminiHttpClient
    monkeypatch.setattr(gemini, "GeminiHttpClient", lambda **kwargs: real(
        transport=httpx.MockTransport(handler), retry_backoff_seconds=0, **{**kwargs, "api_key": "fake-test-key"}))
    return live_bench.gemini_judge(live_bench.DEFAULT_JUDGE_MODEL)


JUDGE_REPLY = {
    "candidates": [{"content": {"parts": [{"text": '{"goal_visible": true, "reason": "ok"}'}]}}],
    "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 100, "totalTokenCount": 1100},
}


async def test_the_judges_lost_calls_are_on_its_verdict(monkeypatch, tmp_path) -> None:
    """KAN-646: after a retry that got a reply, and when no try did."""
    shot = tmp_path / "screen.png"
    shot.write_bytes(b"png")
    timeout = httpx.ReadTimeout("slow")
    judge = _judge_over(monkeypatch, timeout, JUDGE_REPLY, timeout, timeout, timeout, timeout, JUDGE_REPLY)

    retried = await judge(TASKS[0], str(shot))
    assert retried.goal_visible is True and retried.cost_usd and retried.lost_calls == 1
    assert retried.lost_call_max_usd

    failed = await judge(TASKS[0], str(shot))
    assert failed.goal_visible is None and failed.cost_usd is None and failed.unpriced_model is None
    assert failed.lost_calls == 4 and failed.lost_call_max_usd

    clean = await judge(TASKS[0], str(shot))
    assert clean.cost_usd == retried.cost_usd and not clean.lost_calls

    unread = await judge(TASKS[0], str(tmp_path / "missing.png"))  # nothing is sent: the last record is not reused
    assert unread.cost_usd is None and unread.lost_calls is None


async def test_kan_638_the_judge_takes_no_vertex_or_endpoint_from_the_shell(monkeypatch, tmp_path) -> None:
    from evals.bench_runner import GEMINI_API_BASE_URL

    monkeypatch.setenv("OPERON_USE_VERTEX", "true")
    monkeypatch.setenv("VERTEX_PROJECT", "from-the-shell")
    monkeypatch.setenv("GEMINI_API_BASE_URL", "http://127.0.0.1:9/from-the-shell")
    shot = tmp_path / "screen.png"
    shot.write_bytes(b"png")
    sent: list[httpx.Request] = []
    handle = httpx.MockTransport.handle_async_request

    async def record(self, request):
        sent.append(request)
        return await handle(self, request)

    monkeypatch.setattr(httpx.MockTransport, "handle_async_request", record)

    verdict = await _judge_over(monkeypatch, JUDGE_REPLY)(TASKS[0], str(shot))

    assert verdict.goal_visible is True
    (request,) = sent
    google = httpx.URL(GEMINI_API_BASE_URL)
    assert (request.url.host, request.url.path) == (
        google.host, f"{google.path}/{live_bench.DEFAULT_JUDGE_MODEL}:generateContent")
    assert "authorization" not in request.headers


async def test_the_judges_lost_calls_are_on_the_task_row_and_count_against_the_cap(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(live_bench, "runs_dir", lambda: tmp_path)
    monkeypatch.setattr(live_bench.asyncio, "sleep", lambda _s: _noop())
    run_dir = tmp_path / "run-1"
    _write_usage(run_dir / "step_1", kind="computer_use", model="m", lost_calls=1, lost_call_max_usd=0.25)
    (run_dir / "step_1" / "before.png").write_bytes(b"png")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/run-task":
            return httpx.Response(202, json={"run_id": "run-1", "status": "running"})
        return httpx.Response(200, json={"status": "succeeded", "step_count": 1})

    async def judge(task, screenshot):
        return Verdict(None, "judge call failed", lost_calls=2, lost_call_max_usd=0.5)

    monkeypatch.setattr(live_bench, "_final_screenshot", lambda run_id: str(run_dir / "step_1" / "before.png"))
    async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        result = await run_task(client, TASKS[0], judge, timeout_s=60, approve_pauses=0)

    assert (result.lost_calls, result.lost_call_max_usd) == (3, 0.75)
    assert result.judge_cost_unknown is True
    assert live_bench.budget_stop([result], 2, 0.5)["lost_calls"] == 3


@pytest.mark.parametrize("answer", [
    JUDGE_REPLY, {"candidates": [], "usageMetadata": JUDGE_REPLY["usageMetadata"]},
], ids=["answered", "usage-but-no-text"])
async def test_a_judge_call_that_lost_a_try_has_no_complete_cost(tmp_path, monkeypatch, answer) -> None:
    """KAN-646: the 504 may be billed too, so the known amount is kept for the cap but is not shown as the cost."""
    from dataclasses import asdict

    from evals.dashboard import _judge_cost_unknown

    monkeypatch.setattr(live_bench, "runs_dir", lambda: tmp_path)
    monkeypatch.setattr(live_bench.asyncio, "sleep", lambda _s: _noop())
    (tmp_path / "shot.png").write_bytes(b"png")
    monkeypatch.setattr(live_bench, "_final_screenshot", lambda run_id: str(tmp_path / "shot.png"))

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/run-task":
            return httpx.Response(202, json={"run_id": "run-1", "status": "running"})
        return httpx.Response(200, json={"status": "succeeded", "step_count": 1})

    judge = _judge_over(monkeypatch, 504, answer)
    async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        result = await run_task(client, TASKS[0], judge, timeout_s=60, approve_pauses=0)

    assert result.judge_cost_usd > 0 and result.lost_calls == 1 and result.lost_call_max_usd
    assert result.judge_cost_unknown is True and _judge_cost_unknown(asdict(result))
    assert f"judge {live_bench.COST_NOT_RECORDED}" in live_bench.format_report([result], summarize([result]), None)


def test_long_tasks_get_more_pauses_approved() -> None:
    from evals.app_tasks import LONG_TASKS
    from evals.live_bench import DEFAULT_PAUSES, LONG_PAUSES, TASKS, pause_budget

    assert pause_budget(LONG_TASKS[0], None, False) == LONG_PAUSES
    assert pause_budget(TASKS[0], None, False) == DEFAULT_PAUSES
    assert pause_budget(LONG_TASKS[0], 3, False) == 3
    assert pause_budget(LONG_TASKS[0], 3, True) == 0


async def test_an_api_error_mid_run_stops_the_run(tmp_path, monkeypatch) -> None:
    """A failed poll is not a finished run: the benchmark stops it so it stops spending."""
    monkeypatch.setattr(live_bench, "runs_dir", lambda: tmp_path)
    monkeypatch.setattr(live_bench.asyncio, "sleep", lambda _s: _noop())
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(f"{request.method} {request.url.path}")
        if request.url.path == "/run-task":
            return httpx.Response(202, json={"run_id": "run-err", "status": "running"})
        if request.url.path == "/stop":
            return httpx.Response(200, json={})
        return httpx.Response(500, json={"detail": "boom"})

    async def judge(task, screenshot):
        return Verdict(False, "no screen")

    async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        result = await run_task(client, TASKS[0], judge, timeout_s=60, approve_pauses=0)

    assert calls[-1] == "POST /stop"
    assert result.status == "error"


async def _paused_run(tmp_path, monkeypatch, mode, resume, after, *, look=None):
    """run_task against a run that pauses. The first /resume goes as ``resume`` says (an error is raised, a number
    is the reply's status), later ones are answered; each resume moves the run to the next of ``after``."""
    monkeypatch.setattr(live_bench, "runs_dir", lambda: tmp_path)
    monkeypatch.setattr(live_bench.asyncio, "sleep", lambda _s: _noop())
    monkeypatch.setattr(live_bench.desktop_state, "CHECKS", {})  # desktop: graded by the judge, no real probe
    prefix = "/desktop" if mode == "desktop" else ""
    states, now, calls = iter(after), {"status": "waiting_for_user", "step_count": 1}, []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix(prefix)
        calls.append(f"{request.method} {path}")
        if path == "/run-task":
            return httpx.Response(202, json={"run_id": "run-1", "status": "running"})
        if path in ("/stop", "/cleanup"):
            return httpx.Response(200, json={"closed_count": 0})
        if path == "/resume":
            now.update(next(states))
            if calls.count("POST /resume") > 1 or resume is None:
                return httpx.Response(200, json={})
            if isinstance(resume, int):
                return httpx.Response(resume, json={})
            raise resume("lost", request=request)
        if request.method == "GET" and "POST /resume" in calls and look:
            return look
        return httpx.Response(200, json=now)

    async def judge(task, screenshot):
        return Verdict(False, "no screen")

    task = TASKS[0] if mode == "browser" else DESKTOP_TASKS[-1]
    async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        result = await run_task(client, task, judge, timeout_s=60, approve_pauses=2, mode=mode)
    return result, calls


DONE = {"status": "succeeded", "step_count": 2}
PAUSED_AGAIN = {"status": "waiting_for_user", "step_count": 2}


@pytest.mark.parametrize("mode", ["browser", "desktop"])
@pytest.mark.parametrize("lost", [httpx.ReadTimeout, httpx.RemoteProtocolError])
async def test_kan_699_a_lost_resume_that_took_ends_like_a_good_reply(tmp_path, monkeypatch, mode, lost) -> None:
    good, _ = await _paused_run(tmp_path, monkeypatch, mode, None, [DONE])
    result, calls = await _paused_run(tmp_path, monkeypatch, mode, lost, [DONE])

    assert (result.status, result.outcome, result.pauses) == (good.status, good.outcome, good.pauses)
    assert result.status == "succeeded" and result.error is None
    assert calls.count("POST /resume") == 1 and "POST /stop" not in calls


@pytest.mark.parametrize("mode", ["browser", "desktop"])
async def test_kan_699_a_lost_resume_then_a_new_pause_is_approved_as_usual(tmp_path, monkeypatch, mode) -> None:
    result, calls = await _paused_run(tmp_path, monkeypatch, mode, httpx.ReadError, [PAUSED_AGAIN, DONE])

    assert (result.status, result.pauses, calls.count("POST /resume")) == ("succeeded", 2, 2)
    assert "POST /stop" not in calls


@pytest.mark.parametrize(("resume", "after", "look"), [
    (httpx.ReadTimeout, {"status": "waiting_for_user", "step_count": 1}, None),
    (httpx.ReadTimeout, DONE, httpx.Response(500, json={})),
    (500, DONE, None),
], ids=["did-not-take", "the-look-fails", "a-500"])
async def test_kan_699_a_resume_not_known_to_have_taken_is_an_error(tmp_path, monkeypatch, resume, after,
                                                                    look) -> None:
    result, calls = await _paused_run(tmp_path, monkeypatch, "browser", resume, [after], look=look)

    assert result.status == "error"
    assert calls.count("POST /resume") == 1 and calls[-1] == "POST /stop"


@pytest.mark.parametrize(("mode", "lost_calls"), [("browser", 1), ("desktop", None)])
async def test_kan_706_a_run_resumed_just_before_its_time_limit_is_stopped(tmp_path, monkeypatch, mode,
                                                                            lost_calls) -> None:
    """The time limit passes while the resume is answered, so no look follows it."""
    monkeypatch.setattr(live_bench, "runs_dir", lambda: tmp_path)
    monkeypatch.setattr(live_bench.asyncio, "sleep", lambda _s: _noop())
    monkeypatch.setattr(live_bench.desktop_state, "CHECKS", {})
    clock = [0.0]
    monkeypatch.setattr(live_bench.time, "monotonic", lambda: clock[0])
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path.removeprefix("/desktop"))
        if calls[-1] == "/resume":
            clock[0] = 61.0
        status = "running" if calls[-1] == "/run-task" else "waiting_for_user"
        return httpx.Response(200, json={"run_id": "run-1", "status": status, "step_count": 1, "closed_count": 0})

    async def judge(task, screenshot):
        return Verdict(False, "no screen")

    task = TASKS[0] if mode == "browser" else DESKTOP_TASKS[-1]
    async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        result = await run_task(client, task, judge, timeout_s=60, approve_pauses=2, mode=mode)

    assert (calls.count("/resume"), calls.count("/stop")) == (1, 1)
    assert (result.status, result.outcome, result.pauses) == ("running", "timeout", 1)
    assert result.lost_calls == lost_calls  # the browser's own loop may be in a model call when it is stopped


@pytest.mark.parametrize("mode", ["browser", "desktop"])
@pytest.mark.parametrize(("lost", "outcome"), [(1, "timeout"), (2, "error")])
async def test_kan_699_a_stop_whose_reply_was_lost_is_sent_again(tmp_path, monkeypatch, mode, lost,
                                                                 outcome) -> None:
    monkeypatch.setattr(live_bench, "runs_dir", lambda: tmp_path)
    monkeypatch.setattr(live_bench.desktop_state, "CHECKS", {})
    stops: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/stop"):
            stops.append(request.url.path)
            if len(stops) <= lost:
                raise httpx.ReadTimeout("lost", request=request)
        return httpx.Response(200, json={"run_id": "run-1", "status": "running", "closed_count": 0})

    async def judge(task, screenshot):
        return Verdict(False, "no screen")

    task = TASKS[0] if mode == "browser" else DESKTOP_TASKS[-1]
    async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        result = await run_task(client, task, judge, timeout_s=0, approve_pauses=0, mode=mode)

    assert result.outcome == outcome
    assert len(stops) == lost + 1  # with both lost, the API error path stops once more


def _lost_start_server(start, listing, calls: list[str]):
    """A server whose start goes wrong as ``start`` says; ``listing`` answers the run list, look by look."""
    looks = iter(listing)

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(f"{request.method} {request.url.path}")
        if request.url.path.endswith("/run-task"):
            if isinstance(start, Exception):
                raise start
            return start
        if request.url.path == "/app/api/runs":
            assert request.url.params["limit"] == "100"
            reply = next(looks, {"runs": []})
            if isinstance(reply, Exception):
                raise reply
            return reply if isinstance(reply, httpx.Response) else httpx.Response(200, json=reply)
        return httpx.Response(200, json={})

    return handler


def _listed(*runs: tuple[str, str, float]) -> dict:
    return {"runs": [{"run_id": r, "intent": intent, "started_at": at, "done": True} for r, intent, at in runs]}


async def _start_lost(tmp_path, monkeypatch, start, listing, mode="browser"):
    """run_task against a start that goes wrong; the clock reads 100 at the POST."""
    monkeypatch.setattr(live_bench, "runs_dir", lambda: tmp_path)
    monkeypatch.setattr(live_bench.asyncio, "sleep", lambda _s: _noop())
    monkeypatch.setattr(live_bench.time, "time", lambda: 100.0)
    calls: list[str] = []
    seen: list[str] = []

    async def judge(task, screenshot):
        return Verdict(False, "no screen")

    task = TASKS[0] if mode == "browser" else DESKTOP_TASKS[-1]
    handler = _lost_start_server(start, listing, calls)
    async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        result = await run_task(client, task, judge, timeout_s=60, approve_pauses=0, mode=mode, on_run=seen.append)
    return result, calls, seen


@pytest.mark.parametrize(("start", "looks_before"), [
    (httpx.ReadTimeout("slow"), 0),
    (httpx.ReadTimeout("slow"), 1),  # the run shows up only on the second look
    (httpx.RemoteProtocolError("dropped"), 0),
    (httpx.Response(500, json={"detail": "boom"}), 0),
    (httpx.Response(202, text="<html>"), 0),
    (httpx.Response(202, json=["run"]), 0),
    (httpx.Response(202, json={"status": "running"}), 0),
    (httpx.Response(202, json={"run_id": "lost"}), 0),  # no status
], ids=["timeout", "second-look", "dropped", "500", "not-json", "not-a-dict", "no-run-id", "no-status"])
async def test_a_lost_start_is_looked_up_and_stopped(tmp_path, monkeypatch, start, looks_before) -> None:
    """KAN-445: the run may be going, so it is found in the run list and stopped, not started again."""
    listing = [{"runs": []}] * looks_before + [_listed(("lost", TASKS[0].intent, 100.0))]
    result, calls, seen = await _start_lost(tmp_path, monkeypatch, start, listing)

    assert calls == ["POST /run-task", *["GET /app/api/runs"] * (looks_before + 1), "POST /stop"]
    assert (result.run_id, result.status, seen) == ("lost", "error", ["lost"])
    assert result.error


@pytest.mark.parametrize("start", [
    httpx.ConnectError("refused"), httpx.Response(409, json={"detail": "busy"}),
], ids=["refused", "4xx"])
async def test_a_start_that_surely_did_not_run_is_not_looked_up(tmp_path, monkeypatch, start) -> None:
    result, calls, seen = await _start_lost(tmp_path, monkeypatch, start, [])
    assert calls == ["POST /run-task"] and result.run_id is None and not seen


@pytest.mark.parametrize("listing", [
    _listed(("other", "another task", 100.0)),
    _listed(("older", TASKS[0].intent, 99.0)),
    _listed(("one", TASKS[0].intent, 100.0), ("two", TASKS[0].intent, 101.0)),
    {"runs": [None, {"run_id": "x", "intent": TASKS[0].intent, "started_at": None}]},
    httpx.ReadTimeout("slow"),
    httpx.Response(500, json={"detail": "boom"}),
    httpx.Response(200, text="<html>"),
    ["not", "a", "dict"],
    {"runs": 3},
], ids=["another-task", "older", "two", "no-start-time", "timeout", "500", "not-json", "a-list", "not-a-list"])
async def test_a_run_that_is_not_surely_ours_is_not_stopped(tmp_path, monkeypatch, capsys, listing) -> None:
    result, calls, seen = await _start_lost(tmp_path, monkeypatch, httpx.ReadTimeout("slow"), [listing] * 10)

    assert not any("stop" in c for c in calls) and calls.count("POST /run-task") == 1
    assert result.run_id is None and result.status == "error" and result.error == "ReadTimeout: slow" and not seen
    err = capsys.readouterr().err
    assert "may have started but was not found; check the run list" in err
    two = isinstance(listing, dict) and "two" in json.dumps(listing)
    assert ("cannot tell which" in err) == two
    assert calls.count("GET /app/api/runs") == (1 if two else live_bench.LOST_START_LOOKS)


async def test_a_lost_desktop_start_is_stopped_on_the_desktop_route(tmp_path, monkeypatch) -> None:
    listing = [_listed(("lost", DESKTOP_TASKS[-1].intent, 100.0))]
    monkeypatch.setattr(live_bench.desktop_state, "CHECKS", {})  # no machine to probe
    result, calls, _ = await _start_lost(tmp_path, monkeypatch, httpx.ReadTimeout("slow"), listing, mode="desktop")
    assert "POST /desktop/stop" in calls and result.run_id == "lost"


async def test_a_lost_run_is_matched_by_its_masked_text(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(live_bench, "mask_for_api", lambda text: text.replace("hunter2", "[secret]"))
    handler = _lost_start_server(None, [_listed(("lost", "type [secret]", 5.0))], [])
    async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        assert await live_bench.find_lost_run(client, "  type hunter2 ", 5.0) == "lost"


@pytest.mark.parametrize("poll", [
    {"text": "<html>"}, {"json": ["run"]}, {"json": {"step_count": 1}},
    {"json": {"status": "running"}}, {"json": {"status": "running", "step_count": "1"}},
], ids=["not-json", "a-list", "no-status", "no-step-count", "text-step-count"])
async def test_an_unreadable_poll_reply_stops_the_run(tmp_path, monkeypatch, poll) -> None:
    """KAN-445: it takes the API error path instead of ending the whole benchmark with the run going."""
    monkeypatch.setattr(live_bench, "runs_dir", lambda: tmp_path)
    monkeypatch.setattr(live_bench.asyncio, "sleep", lambda _s: _noop())
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(f"{request.method} {request.url.path}")
        if request.url.path == "/run-task":
            return httpx.Response(202, json={"run_id": "run-err", "status": "running"})
        if request.url.path == "/stop":
            return httpx.Response(200, json={})
        return httpx.Response(200, **poll)

    async def judge(task, screenshot):
        return Verdict(False, "no screen")

    async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        result = await run_task(client, TASKS[0], judge, timeout_s=60, approve_pauses=0)

    assert calls[-1] == "POST /stop"
    assert result.status == "error" and result.error.startswith("DecodingError")


async def test_a_refused_stop_is_reported(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(live_bench, "runs_dir", lambda: tmp_path)
    monkeypatch.setattr(live_bench.asyncio, "sleep", lambda _s: _noop())

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/run-task":
            return httpx.Response(202, json={"run_id": "run-err", "status": "running"})
        return httpx.Response(500, json={"detail": "boom"})

    async def judge(task, screenshot):
        return Verdict(False, "no screen")

    async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        await run_task(client, TASKS[0], judge, timeout_s=60, approve_pauses=0)

    assert "could not stop run run-err" in capsys.readouterr().err


@pytest.mark.parametrize(("value", "expected"), [(None, "on"), ("on", "on"), ("off", "off"), ("False", "off"), ("0", "off")])
def test_trust_gate_label_follows_the_server_default(monkeypatch, tmp_path, value, expected) -> None:
    monkeypatch.chdir(tmp_path)  # no .env
    if value is None:
        monkeypatch.delenv("OPERON_TRUST_GATE", raising=False)
    else:
        monkeypatch.setenv("OPERON_TRUST_GATE", value)
    assert live_bench.trust_gate_label() == expected


def test_trust_gate_label_reads_the_dotenv_the_server_loads(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPERON_TRUST_GATE", "on")
    (tmp_path / ".env").write_text("OPERON_TRUST_GATE=off\n")
    assert live_bench.trust_gate_label() == "off"


async def test_a_bench_report_records_the_trust_gate_and_warns_when_on(tmp_path, monkeypatch, capsys) -> None:
    async def fake_run_task(client, task, judge, **kwargs):
        return _costly(task.name, 0.1)

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPERON_TRUST_GATE", raising=False)
    monkeypatch.setattr(live_bench, "run_task", fake_run_task)
    real_client = httpx.AsyncClient
    health = httpx.MockTransport(lambda request: httpx.Response(200, json={"ok": True, "browser_profile": "off", "lessons": "off", "stuck_model": "off", "wait_before_giving_up": "off", "trust_categories": "off", "fresh_look": "watch"}))
    monkeypatch.setattr(live_bench.httpx, "AsyncClient", lambda **kw: real_client(transport=health, **kw))
    args = live_bench.build_parser(default_suite="smoke").parse_args(["--out-dir", str(tmp_path / "on"), "--json"])
    assert await live_bench.run_bench(args, judge=None) == 0
    (saved,) = (tmp_path / "on").glob("smoke-*.json")
    assert json.loads(saved.read_text())["trust_gate"] == "on"
    assert "trust gate is on" in capsys.readouterr().err

    monkeypatch.setenv("OPERON_TRUST_GATE", "off")
    args = live_bench.build_parser(default_suite="smoke").parse_args(["--out-dir", str(tmp_path / "off"), "--json"])
    assert await live_bench.run_bench(args, judge=None) == 0
    (saved,) = (tmp_path / "off").glob("smoke-*.json")
    assert json.loads(saved.read_text())["trust_gate"] == "off"
    assert "trust gate is on" not in capsys.readouterr().err


def test_previous_report_only_compares_the_same_trust_gate(tmp_path) -> None:
    for stamp, gate in (("1", None), ("2", "on")):
        report = {"model_profile": None, "budget_stop": None, "started_at": stamp}
        if gate:
            report["trust_gate"] = gate
        (tmp_path / f"smoke-{stamp}.json").write_text(json.dumps(report))
    assert live_bench._previous_report(tmp_path, "smoke")["started_at"] == "1"  # unrecorded = off
    assert live_bench._previous_report(tmp_path, "smoke", trust_gate="on")["started_at"] == "2"



def test_previous_report_only_compares_the_same_tools(tmp_path) -> None:
    for stamp, tools in (("1", None), ("2", "read_file,run_shell")):
        report = {"model_profile": None, "budget_stop": None, "started_at": stamp}
        if tools:
            report["tools"] = tools
        (tmp_path / f"smoke-{stamp}.json").write_text(json.dumps(report))
    assert live_bench._previous_report(tmp_path, "smoke")["started_at"] == "1"  # unrecorded = off
    assert live_bench._previous_report(tmp_path, "smoke", tools="read_file,run_shell")["started_at"] == "2"


def test_tools_label_reads_the_server_env(monkeypatch) -> None:
    monkeypatch.setattr(live_bench, "_server_env", lambda: {"OPERON_TOOLS": "all"})
    assert live_bench.tools_label() == "read_file,list_dir,write_file,run_shell,http_get"
    monkeypatch.setattr(live_bench, "_server_env", lambda: {"OPERON_TOOLS": "off"})
    assert live_bench.tools_label() == "off"
    monkeypatch.setattr(live_bench, "_server_env", lambda: {})  # unset: the server's default, on
    assert live_bench.tools_label() == "read_file,list_dir,write_file,http_get"

async def test_the_report_takes_the_trust_gate_from_the_server(tmp_path, monkeypatch, capsys) -> None:
    async def fake_run_task(client, task, judge, **kwargs):
        return _costly(task.name, 0.1)

    def server(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/observer/api/settings":
            return httpx.Response(200, json={"trust_gate": "off", "browser_profile": "off", "lessons": "off", "stuck_model": "off", "wait_before_giving_up": "off", "trust_categories": "off", "fresh_look": "watch"})
        return httpx.Response(200, json={"ok": True})

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPERON_TRUST_GATE", raising=False)  # this shell would guess "on"
    monkeypatch.setattr(live_bench, "run_task", fake_run_task)
    real_client = httpx.AsyncClient
    monkeypatch.setattr(live_bench.httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(server), **kw))
    args = live_bench.build_parser(default_suite="smoke").parse_args(["--out-dir", str(tmp_path), "--json"])
    assert await live_bench.run_bench(args, judge=None) == 0
    (saved,) = tmp_path.glob("smoke-*.json")
    assert json.loads(saved.read_text())["trust_gate"] == "off"
    assert "trust gate is on" not in capsys.readouterr().err


@pytest.mark.parametrize(("env", "expected"), [(None, "off"), ("on", "on")])
async def test_a_server_without_the_settings_endpoint_keeps_its_old_default(monkeypatch, tmp_path, env, expected) -> None:
    monkeypatch.chdir(tmp_path)  # no .env
    if env is None:
        monkeypatch.delenv("OPERON_TRUST_GATE", raising=False)
    else:
        monkeypatch.setenv("OPERON_TRUST_GATE", env)
    transport = httpx.MockTransport(lambda request: httpx.Response(404, json={"detail": "Not Found"}))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert await live_bench.server_trust_gate(client) == expected


async def test_browser_tasks_refuse_a_server_that_keeps_sign_ins(tmp_path, monkeypatch) -> None:
    """KAN-573: tasks must not start with the sign-ins and storage an earlier one left."""

    async def fake_run_task(client, task, judge, **kwargs):
        raise AssertionError("no task may start")

    def server(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/observer/api/settings":
            return httpx.Response(200, json={"trust_gate": "off", "browser_profile": "on", "stuck_model": "off", "wait_before_giving_up": "off"})
        return httpx.Response(200, json={"ok": True})

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(live_bench, "run_task", fake_run_task)
    real_client = httpx.AsyncClient
    monkeypatch.setattr(live_bench.httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(server), **kw))
    args = live_bench.build_parser(default_suite="smoke").parse_args(["--out-dir", str(tmp_path), "--json"])
    with pytest.raises(SystemExit, match="OPERON_BROWSER_PROFILE=off"):
        await live_bench.run_bench(args, judge=None)


@pytest.mark.parametrize("mode", ["browser", "desktop"])
@pytest.mark.parametrize("lessons", ["on", None])
async def test_tasks_refuse_a_server_that_keeps_lessons(tmp_path, monkeypatch, mode, lessons) -> None:
    """KAN-572: the running server holds OPERON_LESSONS, and only its own "off" lets a task start."""

    async def fake_run_task(client, task, judge, **kwargs):
        raise AssertionError("no task may start")

    settings = {"trust_gate": "off", "browser_profile": "off"} | ({"lessons": lessons} if lessons else {})

    def server(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=settings if request.url.path == "/observer/api/settings" else {"ok": True})

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(live_bench, "run_task", fake_run_task)
    real_client = httpx.AsyncClient
    monkeypatch.setattr(live_bench.httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(server), **kw))
    suite = "smoke" if mode == "browser" else "core"
    args = live_bench.build_parser(suite, mode).parse_args(["--out-dir", str(tmp_path), "--json"])
    with pytest.raises(SystemExit, match="OPERON_LESSONS=off"):
        await live_bench.run_bench(args, judge=None)


def test_run_usage_flags_steps_without_usage_and_unreadable_files(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(live_bench, "runs_dir", lambda: tmp_path)
    run = tmp_path / "run-1"
    _write_usage(run / "step_1", kind="computer_use", model="gemini-3.5-flash", input_tokens=10, estimated_cost_usd=0.01)
    (run / "step_1" / "computer_use_raw.json").write_text("{}", encoding="utf-8")
    (run / "step_2").mkdir()
    (run / "step_2" / "computer_use_raw.json").write_text("{}", encoding="utf-8")  # response saved, usage lost
    (run / "step_3").mkdir()
    (run / "step_3" / "policy_usage.json").write_text("{not json", encoding="utf-8")

    usage = live_bench.run_usage("run-1")
    assert usage["steps_without_usage"] == 1 and usage["unreadable_usage_files"] == 1
    result = live_bench.TaskResult("t", "c", "r", "succeeded", "success", "-", 1, 0, 5, 1, 0, "", "-",
                                   steps_without_usage=1, unreadable_usage_files=1)
    summary = summarize([result, _costly("other", 0.01)])
    assert summary["steps_without_usage"] == 1 and summary["unreadable_usage_files"] == 1


def test_backends_used_counts_legacy_combined_raw_as_computer_use(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(live_bench, "runs_dir", lambda: tmp_path)
    (tmp_path / "r" / "step_1").mkdir(parents=True)
    (tmp_path / "r" / "step_1" / "combined_raw.json").write_text("{}", encoding="utf-8")
    assert live_bench._backends_used("r") == (1, 0)


@pytest.mark.parametrize("argv", [[], ["--judge-model", "gemini-3.5-flash"]])
def test_an_old_judge_model_id_is_read_as_the_current_one(monkeypatch, argv) -> None:
    """KAN-510: the alias applies to the flag and to OPERON_BENCH_JUDGE_MODEL."""
    monkeypatch.setenv("OPERON_BENCH_JUDGE_MODEL", "gemini-3.5-flash")
    assert live_bench.build_parser("core", "browser").parse_args(argv).judge_model == "gemini-3.6-flash"


@pytest.mark.parametrize("mode", ["browser", "desktop"])
def test_kan_510_the_report_records_the_old_model_name_as_3_6_flash(mode, monkeypatch) -> None:
    monkeypatch.setenv(f"OPERON_{mode.upper()}_MODEL", "gemini-3.5-flash")
    args = argparse.Namespace(mode=mode, suite="core", judge_model="gemini-3.6-flash", only=None, category=None)
    report = live_bench.build_report(args=args, results=[], profile=None, started_at="20261224T000000Z", repeat=1,
                                     planned=0, stopped=None, complete=True)
    assert report[f"{mode}_model"] == "gemini-3.6-flash"


@pytest.mark.parametrize(
    ("reply", "allowed"),
    [
        (httpx.Response(404, json={"detail": "Not Found"}), False),
        (httpx.Response(200, json={"trust_gate": "off"}), False),
        (httpx.Response(200, json={"browser_profile": "off"}), True),
        (httpx.Response(200, json={"browser_profile": "on"}), False),
        (httpx.Response(200, json={"browser_profile": None}), False),
        (httpx.Response(200, json=["browser_profile"]), False),
        (httpx.Response(200, text="not json"), False),
        (httpx.Response(500, json={"browser_profile": "off"}), False),
        (httpx.Response(401, json={"detail": "no key"}), False),
        (httpx.ConnectError("down"), False),
    ],
)
async def test_browser_tasks_start_only_when_the_server_is_known_not_to_keep_sign_ins(reply, allowed) -> None:
    def server(request: httpx.Request) -> httpx.Response:
        if isinstance(reply, Exception):
            raise reply
        return reply

    async with httpx.AsyncClient(transport=httpx.MockTransport(server), base_url="http://test") as client:
        if allowed:
            await live_bench.require_no_browser_profile(client)
        else:
            with pytest.raises(SystemExit, match="OPERON_BROWSER_PROFILE=off"):
                await live_bench.require_no_browser_profile(client)


@pytest.mark.parametrize(
    ("reply", "allowed"),
    [
        (httpx.Response(200, json={"wait_before_giving_up": "off"}), True),
        (httpx.Response(200, json={"wait_before_giving_up": "on"}), False),
        (httpx.Response(200, json={"stuck_model": "off"}), False),
        (httpx.Response(500, json={"wait_before_giving_up": "off"}), False),
    ],
)
async def test_runs_start_only_when_the_server_is_known_not_to_wait(reply, allowed) -> None:
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: reply), base_url="http://test") as client:
        if allowed:
            await live_bench.require_no_give_up_wait(client)
        else:
            with pytest.raises(SystemExit, match="OPERON_WAIT_BEFORE_GIVING_UP=off"):
                await live_bench.require_no_give_up_wait(client)


@pytest.mark.parametrize(
    ("reply", "allowed"),
    [
        (httpx.Response(200, json={"stuck_model": "off"}), True),
        (httpx.Response(200, json={"stuck_model": "on"}), False),
        (httpx.Response(200, json={"browser_profile": "off"}), False),
        (httpx.Response(500, json={"stuck_model": "off"}), False),
    ],
)
async def test_runs_start_only_when_the_server_is_known_to_use_one_model(reply, allowed) -> None:
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: reply), base_url="http://test") as client:
        if allowed:
            await live_bench.require_no_stuck_model(client)
        else:
            with pytest.raises(SystemExit, match="OPERON_STUCK_MODEL"):
                await live_bench.require_no_stuck_model(client)


@pytest.mark.parametrize(("argv", "setting"), [(["--judge-model", "no-such-judge"], None), ([], "no-such-judge")])
@pytest.mark.parametrize(("suite", "mode"), [("smoke", "browser"), ("full", "browser")])
def test_kan_513_a_judge_model_with_no_price_is_refused_before_anything_runs(tmp_path, monkeypatch, argv, setting,
                                                                             suite, mode) -> None:
    def never(*args, **kwargs):
        raise AssertionError("nothing may run")

    monkeypatch.delenv("OPERON_BENCH_JUDGE_MODEL", raising=False)
    if setting:
        monkeypatch.setenv("OPERON_BENCH_JUDGE_MODEL", setting)
    monkeypatch.setattr(live_bench, "run_task", never)
    monkeypatch.setattr(live_bench.httpx, "AsyncClient", never)

    with pytest.raises(SystemExit, match=r"judge model 'no-such-judge'.*Nothing ran\.$"):
        live_bench.main(["--out-dir", str(tmp_path / "out"), *argv], default_suite=suite, default_mode=mode)

    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(("suite", "mode"), [("core", "desktop"), ("core", "hybrid"), ("core", "browser")])
def test_kan_513_a_run_that_never_asks_the_judge_needs_no_judge_price(tmp_path, monkeypatch, suite, mode) -> None:
    class Reached(Exception):
        pass

    def reached(*args, **kwargs):
        raise Reached

    monkeypatch.setattr(live_bench.httpx, "AsyncClient", reached)

    with pytest.raises(Reached):
        live_bench.main(["--out-dir", str(tmp_path), "--judge-model", "no-such-judge"],
                        default_suite=suite, default_mode=mode)


@pytest.mark.parametrize(("mode", "recorded", "want"), [
    ("browser", None, (1, 0.25)),
    ("browser", {"lost_calls": 1, "lost_call_max_usd": 1.0}, (2, 1.25)),
    ("desktop", None, (None, None)),  # /desktop/step is synchronous: nothing is in flight between steps
])
async def test_kan_535_a_browser_task_stopped_at_its_time_limit_adds_the_reserve(tmp_path, monkeypatch, mode,
                                                                                  recorded, want) -> None:
    (tmp_path / "run-slow" / "step_1").mkdir(parents=True)
    if recorded:
        (tmp_path / "run-slow" / "step_1" / "policy_usage.json").write_text(json.dumps(recorded))
    monkeypatch.setattr(live_bench, "runs_dir", lambda: tmp_path)
    monkeypatch.setattr(live_bench.desktop_state, "CHECKS", {})  # desktop: graded by the judge, no real probe
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(202, json={"run_id": "run-slow", "status": "running", "closed_count": 0})

    async def judge(task, screenshot):
        return Verdict(False, "no screen")

    async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        result = await run_task(client, TASKS[0], judge, timeout_s=0, approve_pauses=0, mode=mode)

    assert any(path.endswith("/stop") for path in calls) and result.outcome == "timeout"
    assert (result.lost_calls, result.lost_call_max_usd) == want
    stop = live_bench.budget_stop([result], 2, 0.2)
    assert (stop is not None) is (want[1] is not None)
    assert summarize([result]).get("lost_calls") == want[0]


@pytest.mark.parametrize("ended", ["succeeded", "failed"])
async def test_kan_535_a_run_that_ended_by_the_time_limit_adds_no_reserve(tmp_path, monkeypatch, ended) -> None:
    """The run ended between the last poll and the limit: the stop cancelled no model call."""
    (tmp_path / "run-done" / "step_1").mkdir(parents=True)
    (tmp_path / "run-done" / "state.json").write_text(json.dumps({"status": ended}))
    monkeypatch.setattr(live_bench, "runs_dir", lambda: tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(202, json={"run_id": "run-done", "status": "running"})

    async def judge(task, screenshot):
        return Verdict(False, "no screen")

    async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        result = await run_task(client, TASKS[0], judge, timeout_s=0, approve_pauses=0)

    assert (result.lost_calls, result.lost_call_max_usd) == (None, None)


async def _broken_run(tmp_path, monkeypatch, mode, broken, state="running"):
    """run_task against a server that breaks the calls in ``broken`` (path ending: an error or a reply)."""
    (tmp_path / "run-x").mkdir()
    (tmp_path / "run-x" / "state.json").write_text(json.dumps({"status": state}))
    monkeypatch.setattr(live_bench, "runs_dir", lambda: tmp_path)
    monkeypatch.setattr(live_bench.desktop_state, "CHECKS", {})  # desktop: graded by the judge, no real probe
    monkeypatch.setattr(live_bench.asyncio, "sleep", lambda _s: _noop())
    monkeypatch.setattr(live_bench.time, "time", lambda: 100.0)
    status = "waiting_for_user" if "/resume" in broken else "running"

    def handler(request: httpx.Request) -> httpx.Response:
        for ending, reply in broken.items():
            if request.url.path.endswith(ending):
                if isinstance(reply, Exception):
                    raise reply
                return reply
        if request.url.path == "/app/api/runs":
            return httpx.Response(200, json=_listed(("run-x", TASKS[0].intent, 100.0)))
        return httpx.Response(200, json={"run_id": "run-x", "status": status, "step_count": 1, "closed_count": 0})

    async def judge(task, screenshot):
        return Verdict(False, "no screen")

    async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        return await run_task(client, TASKS[0], judge, timeout_s=60, approve_pauses=1, mode=mode)


SLOW, BOOM = httpx.ReadTimeout("slow"), httpx.Response(500, json={"detail": "boom"})


@pytest.mark.parametrize(("mode", "broken"), [
    ("browser", {"/run-task": SLOW}),
    ("browser", {"/run/run-x": SLOW}),
    ("browser", {"/run/run-x": BOOM}),
    # A lost browser status check says nothing about the run: the server's own loop may still be in a model call.
    ("browser", {"/run/run-x": httpx.ConnectError("refused")}),
    ("browser", {"/run/run-x": httpx.Response(409, json={"detail": "no"})}),
    ("browser", {"/run/run-x": SLOW, "/stop": httpx.ConnectError("gone")}),
    ("desktop", {"/step": SLOW}),
    ("desktop", {"/step": httpx.RemoteProtocolError("dropped"), "/stop": SLOW}),
], ids=["lost-start", "lost-poll", "failed-poll", "never-sent-poll", "refused-poll", "failed-stop", "lost-step", "dropped-step"])
async def test_kan_691_a_call_cut_off_by_an_error_stop_adds_the_reserve_once(tmp_path, monkeypatch, mode,
                                                                              broken) -> None:
    result = await _broken_run(tmp_path, monkeypatch, mode, broken)

    assert (result.run_id, result.status) == ("run-x", "error")
    assert (result.lost_calls, result.lost_call_max_usd) == (1, 0.25)
    assert live_bench.budget_stop([result], 2, 0.25) and not live_bench.budget_stop([result], 2, 0.26)


@pytest.mark.parametrize(("mode", "broken", "state"), [
    ("browser", {"/run/run-x": SLOW}, "succeeded"),
    ("desktop", {"/step": SLOW}, "failed"),
    ("desktop", {"/run-task": SLOW}, "running"),  # a desktop start steps nothing
    ("desktop", {"/step": httpx.ConnectError("refused")}, "running"),
    ("desktop", {"/step": httpx.Response(409, json={"detail": "no"})}, "running"),
    ("desktop", {"/step": httpx.Response(200, text="<html>")}, "running"),
    ("desktop", {"/resume": SLOW}, "running"),
], ids=["ended", "ended-step", "lost-start", "never-sent", "refused", "unreadable", "lost-resume"])
async def test_kan_691_an_error_with_no_call_under_way_adds_no_reserve(tmp_path, monkeypatch, mode, broken,
                                                                        state) -> None:
    result = await _broken_run(tmp_path, monkeypatch, mode, broken, state)

    assert (result.run_id, result.status) == ("run-x", "error")
    assert (result.lost_calls, result.lost_call_max_usd) == (None, None)


@pytest.mark.parametrize(
    ("reply", "allowed"),
    [
        (httpx.Response(200, json={"fresh_look": "watch"}), True),
        (httpx.Response(200, json={"fresh_look": "off"}), False),
        (httpx.Response(200, json={"fresh_look": "on"}), False),
        (httpx.Response(200, json={}), False),
        (httpx.Response(500, json={"fresh_look": "watch"}), False),
    ],
)
async def test_runs_start_only_when_the_server_only_watches_stale_clicks(reply, allowed) -> None:
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: reply), base_url="http://test") as client:
        if allowed:
            await live_bench.require_watch_fresh_look(client)
        else:
            with pytest.raises(SystemExit, match="OPERON_FRESH_LOOK=watch"):
                await live_bench.require_watch_fresh_look(client)


class _Started(Exception):
    """The benchmark passed its server checks and reached its first task."""


def _bench_on_stand_in_server(tmp_path, monkeypatch, *, suite: str, **changed):
    """Args for ``run_bench`` against a server whose settings pass every check, apart from ``changed``
    (None leaves a setting out). Its first task raises ``_Started``."""

    async def fake_run_task(client, task, judge, **kwargs):
        raise _Started

    settings = {"trust_gate": "off", "browser_profile": "off", "lessons": "off", "stuck_model": "off",
                "wait_before_giving_up": "off", "fresh_look": "watch", "trust_categories": "off"} | changed
    settings = {name: value for name, value in settings.items() if value is not None}

    def server(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=settings if request.url.path == "/observer/api/settings" else {"ok": True})

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(live_bench, "run_task", fake_run_task)
    real_client = httpx.AsyncClient
    monkeypatch.setattr(live_bench.httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(server), **kw))
    return live_bench.build_parser(default_suite=suite).parse_args(["--out-dir", str(tmp_path), "--json"])


@pytest.mark.parametrize(("value", "allowed"), [("on", True), ("off", False), (None, False)])
async def test_a_local_site_suite_starts_only_on_a_server_that_opens_local_addresses(
    tmp_path, monkeypatch, value, allowed
) -> None:
    """KAN-356: otherwise every task of the suite is refused at its start page."""
    args = _bench_on_stand_in_server(tmp_path, monkeypatch, suite="apps", browser_allow_private=value)
    expected = pytest.raises(_Started) if allowed else pytest.raises(SystemExit, match="OPERON_BROWSER_ALLOW_PRIVATE=true")
    with expected:
        await live_bench.run_bench(args, judge=None)


@pytest.mark.parametrize(("value", "allowed"), [("watch", True), ("on", False), ("off", False), (None, False)])
async def test_a_benchmark_starts_only_on_a_server_that_only_watches_stale_clicks(
    tmp_path, monkeypatch, value, allowed
) -> None:
    """KAN-537: ``run_bench`` itself asks, before its first task."""
    args = _bench_on_stand_in_server(tmp_path, monkeypatch, suite="apps", browser_allow_private="on", fresh_look=value)
    expected = pytest.raises(_Started) if allowed else pytest.raises(SystemExit, match="OPERON_FRESH_LOOK=watch")
    with expected:
        await live_bench.run_bench(args, judge=None)


@pytest.mark.parametrize("mode", ["browser", "desktop"])
@pytest.mark.parametrize("categories", ["on", None])
async def test_tasks_refuse_a_server_that_asks_before_named_risks(tmp_path, monkeypatch, mode, categories) -> None:
    """KAN-551: categories are on by default, so only the running server's own "off" lets a task start."""

    async def fake_run_task(client, task, judge, **kwargs):
        raise AssertionError("no task may start")

    settings = {"trust_gate": "off", "browser_profile": "off", "lessons": "off", "stuck_model": "off",
                "wait_before_giving_up": "off", "fresh_look": "watch",
                "browser_allow_private": "on"} | ({"trust_categories": categories} if categories else {})

    def server(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=settings if request.url.path == "/observer/api/settings" else {"ok": True})

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(live_bench, "run_task", fake_run_task)
    real_client = httpx.AsyncClient
    monkeypatch.setattr(live_bench.httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(server), **kw))
    suite = "smoke" if mode == "browser" else "core"
    args = live_bench.build_parser(suite, mode).parse_args(["--out-dir", str(tmp_path), "--json"])
    with pytest.raises(SystemExit, match="OPERON_BENCHMARK=on"):
        await live_bench.run_bench(args, judge=None)


def kan_685_bench(tmp_path: Path, monkeypatch, *flags: str) -> argparse.Namespace:
    """A two-task season run against a stand-in server; the second task is held out."""
    working, held = select_tasks("smoke", None, None)[:2]
    season_run = SeasonRun(season=1, suite="smoke", season_hash="0" * 64, working=[working], held_out=[("held-1", held)])
    monkeypatch.setattr(live_bench, "season_for", lambda args: season_run)

    async def fake_run_task(client, task, judge, **kwargs):
        return _costly(task.name, 0.5)

    monkeypatch.setattr(live_bench, "run_task", fake_run_task)
    real_client = httpx.AsyncClient
    health = httpx.MockTransport(lambda request: httpx.Response(200, json={"ok": True, "browser_profile": "off", "lessons": "off", "stuck_model": "off", "wait_before_giving_up": "off", "trust_categories": "off", "fresh_look": "watch"}))
    monkeypatch.setattr(live_bench.httpx, "AsyncClient", lambda **kw: real_client(transport=health, **kw))
    monkeypatch.delenv("MAX_RUN_COST_USD", raising=False)
    return live_bench.build_parser(default_suite="smoke").parse_args(["--out-dir", str(tmp_path), *flags])


@pytest.mark.parametrize("flags", [(), ("--json",)])
@pytest.mark.parametrize("when", ['"complete": false', '"complete": true'])
async def test_kan_685_a_live_report_that_cannot_be_saved_is_printed(tmp_path, monkeypatch, capsys, flags, when) -> None:
    args = kan_685_bench(tmp_path, monkeypatch, *flags)
    working, held = (t.name for t in select_tasks("smoke", None, None)[:2])
    real = Path.write_text

    def full_disk(self, text, *args_, **kwargs):
        if self.name.endswith(".tmp") and when in text:
            real(self, text[: len(text) // 2], *args_, **kwargs)
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(self, text, *args_, **kwargs)

    monkeypatch.setattr(Path, "write_text", full_disk)
    with pytest.raises(OSError, match="No space"):
        await live_bench.run_bench(args, judge=None)
    seen = capsys.readouterr()
    assert "::error::the report could not be saved" in seen.err
    assert working in seen.out and held not in seen.out + seen.err
    assert not list(tmp_path.glob(".*.tmp"))


async def test_kan_685_screens_that_cannot_be_copied_never_stop_the_table(tmp_path, monkeypatch, capsys) -> None:
    args = kan_685_bench(tmp_path, monkeypatch, "--keep-screens")

    def full(*args_, **kwargs):
        raise shutil.Error([("a", "b", "No space left on device")])

    monkeypatch.setattr(live_bench, "save_final_screens", full)
    monkeypatch.setattr(live_bench, "save_recordings", full)
    assert await live_bench.run_bench(args, judge=None) == 0
    seen = capsys.readouterr()
    assert "saved " in seen.out
    assert "the screens were not all copied" in seen.err and "the recordings were not all saved" in seen.err
