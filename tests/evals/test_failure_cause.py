"""KAN-175: bench failure causes, the by-step final screenshot, and the reports that carry them."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from types import SimpleNamespace

import httpx
import pytest

from evals import bench_runner, failure_cause, live_bench, osworld
from evals.failure_cause import (
    bench_cause,
    by_cause,
    final_screenshot,
    state_cause_value,
)
from evals.harness import run_scenario
from evals.live_tasks import TASKS
from operon.store import private_screens
from operon.store.private_screens import delete_private_screens


def _touch(path, mtime=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"png")
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def test_final_screenshot_is_by_step_index_not_mtime_or_name(tmp_path):
    _touch(tmp_path / "step_2" / "after.png", 100)
    _touch(tmp_path / "step_2" / "zoom.png", 9_999_999_999)
    last = _touch(tmp_path / "step_10" / "before.png", 50)
    assert final_screenshot(tmp_path) == last
    after = _touch(tmp_path / "step_10" / "after.png", 10)
    assert final_screenshot(tmp_path) == after


def test_final_screenshot_falls_back_to_a_lower_step_and_none(tmp_path):
    assert final_screenshot(tmp_path) is None
    assert final_screenshot(tmp_path / "missing") is None
    (tmp_path / "step_3").mkdir()
    low = _touch(tmp_path / "step_1" / "before.png")
    assert final_screenshot(tmp_path) == low


def _ended_private_run(run_dir, frames, private=2, mark=("private_screen", "")):
    """A run with these pictures and one private step, after an ended run's private screens were deleted."""
    for frame in frames:
        _touch(run_dir / frame)
    _touch(run_dir / f"step_{private}" / mark[0]).write_text(mark[1])
    delete_private_screens(run_dir, run_dir.parent / "browser", run_dir.parent / "desktop")
    return run_dir


@pytest.mark.parametrize("frames", [
    ["step_1/after.png", "step_2/before.png", "step_2/after.png"],  # the last step is private
    ["step_1/after.png", "step_2/after.png", "step_3/before.png"],  # the last step lost its before.png
])
def test_kan_598_no_older_screen_stands_in_for_a_deleted_private_one(tmp_path, frames):
    run = _ended_private_run(tmp_path / "run", frames)
    assert (run / "step_1" / "after.png").is_file()
    assert final_screenshot(run) is None


def test_kan_598_the_screen_after_a_private_step_is_still_the_final_one(tmp_path):
    run = _ended_private_run(tmp_path / "run", ["step_2/after.png", "step_3/before.png", "step_3/after.png"])
    assert final_screenshot(run) == run / "step_3" / "after.png"


def test_kan_598_a_crashed_private_step_with_no_log_row_hides_older_screens(tmp_path):
    decision = json.dumps({"action": {"action_type": "type", "text": "{{secret:pw}}"}})
    run = _ended_private_run(tmp_path / "run", ["step_1/after.png", "step_2/before.png"],
                             mark=("model_parsed.json", decision))
    assert not (run / "step_2" / "before.png").exists()
    assert final_screenshot(run) is None


def test_kan_598_an_unreadable_log_matters_only_where_a_picture_is_missing(tmp_path, monkeypatch):
    def broken(run_dir):
        raise OSError("unreadable")

    monkeypatch.setattr(private_screens, "secret_step_indexes", broken)
    low = _touch(tmp_path / "step_1" / "after.png")
    assert final_screenshot(tmp_path) == low
    (tmp_path / "step_2").mkdir()
    assert final_screenshot(tmp_path) is None


def test_bench_cause_precedence():
    kw = {"run_status": "failed", "stop_reason": "max_step_limit_reached", "state_cause": None}
    assert bench_cause(passed=True, bench_error=True, **kw) is None
    assert bench_cause(passed=False, bench_error=True, timed_out=True, **kw) == "bench_error"
    assert bench_cause(passed=False, bench_error=False, timed_out=True, **kw) == "timeout"
    assert bench_cause(passed=False, bench_error=False, **{**kw, "stop_reason": "interrupted"}) == "interrupted"
    assert bench_cause(passed=False, bench_error=False, **kw) == "max_steps"
    assert bench_cause(passed=False, bench_error=False, **{**kw, "state_cause": "api_error"}) == "api_error"
    ok = {"run_status": "succeeded", "stop_reason": "task_completed", "state_cause": None}
    assert bench_cause(passed=False, bench_error=False, **ok) == "wrong_result"
    assert bench_cause(passed=False, bench_error=False, run_status="running", stop_reason=None) == "other"


def test_by_cause_counts_sorted():
    assert by_cause(["b", "a", None, "b", "a", "c"]) == {"a": 2, "b": 2, "c": 1}
    assert list(by_cause(["x", "y", "y"])) == ["y", "x"]


def _result(outcome, cause=None):
    return live_bench.TaskResult("t", "c", "r", "failed", outcome, "-", 1, 0, 5, 0, 0, "why", "-", failure_cause=cause)


def test_live_summary_and_report_group_failures_by_cause():
    results = [_result("failure", "max_steps"), _result("failure", "max_steps"), _result("success"), _result("error", "bench_error")]
    summary = live_bench.summarize(results)
    assert summary["by_cause"] == {"max_steps": 2, "bench_error": 1}
    report = live_bench.format_report(results, summary, None)
    assert "failures by cause: max_steps 2 · bench_error 1" in report
    assert "[max_steps] why" in report


def test_an_old_report_row_without_the_new_fields_loads():
    row = {k: v for k, v in asdict(_result("failure")).items() if k not in ("failure_cause", "error")}
    loaded = live_bench.TaskResult(**row)
    assert loaded.failure_cause is None and loaded.error is None


async def test_run_task_keeps_the_api_error_text_and_bench_error(monkeypatch, tmp_path):
    class Client:
        async def post(self, path, json=None):
            raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(live_bench, "_run_dir", lambda run_id: tmp_path / run_id)

    async def judge(task, shot):
        raise AssertionError("no screenshot to judge")

    result = await live_bench.run_task(Client(), TASKS[0], judge, timeout_s=5, approve_pauses=0)
    assert result.failure_cause == "bench_error"
    assert result.error == "ConnectError: connection refused"


def test_osworld_run_one_labels_a_max_steps_run(tmp_path, monkeypatch):
    rid = "abc12345-0000-0000-0000-000000000000"
    (tmp_path / rid).mkdir()
    (tmp_path / rid / "state.json").write_text(json.dumps({"status": "failed", "stop_reason": "max_step_limit_reached"}))
    monkeypatch.setattr(bench_runner, "wait_for_desktop", lambda url, **kw: True)
    monkeypatch.setattr(bench_runner.time, "sleep", lambda s: None)
    env = SimpleNamespace(vm_ip="v", server_port=1, reset=lambda task_config: None, evaluate=lambda: 0.0)
    ran = SimpleNamespace(stdout=f"Run {rid} started", stderr="", returncode=0)
    task = {"domain": "os", "id": "t", "instruction": "i"}
    r = osworld.run_one(env, task, {}, max_steps=1, timeout_s=9, settle_s=0, runs_root=str(tmp_path), run=lambda *a, **k: ran)
    assert r["failure_cause"] == "max_steps"
    assert bench_runner.summarize([r])["by_cause"] == {"max_steps": 1}
    assert bench_runner.error_result(task, "n", "boom")["failure_cause"] == "bench_error"


async def test_a_runaway_scenario_records_max_steps(tmp_path):
    from evals.scenarios import cu_relaunch_runaway

    result = await run_scenario(cu_relaunch_runaway(), root=tmp_path)
    assert result.outcome == "incomplete" and result.steps == 12
    assert result.failure_cause == "max_steps"
    (run_dir,) = (tmp_path / "runs").iterdir()
    assert json.loads((run_dir / "state.json").read_text())["failure_cause"] == "max_steps"
    rows = [json.loads(line) for line in (run_dir / "run.jsonl").read_text().splitlines() if line.strip()]
    assert rows[-1]["record_type"] == "run_end"


def test_a_succeeded_run_the_judge_could_not_grade_is_a_bench_error() -> None:
    # The run said done but the judge gave no verdict: the grader never disagreed, so not wrong_result.
    assert (
        bench_cause(passed=False, bench_error=True, run_status="succeeded", stop_reason="task_completed", state_cause=None)
        == "bench_error"
    )


def test_the_bench_cause_table_matches_operons_own() -> None:
    # evals/failure_cause.py must not import operon (the OSWorld runner's venv has none), so it keeps
    # its own copy of the stop-reason table; it must agree with the loop's for every state.
    from evals.failure_cause import state_cause_value
    from operon.agent.failure_cause import cause_from_state
    from operon.models.common import RunStatus, StopReason

    for status in [*RunStatus, None]:
        for reason in [*StopReason, None]:
            assert state_cause_value(status, reason) == cause_from_state(status, reason), (status, reason)


def test_the_bench_helpers_import_without_operon() -> None:
    import subprocess
    import sys
    from pathlib import Path

    # Block every operon import, as on the OSWorld runner's own venv.
    code = (
        "import sys\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'operon' or name.startswith('operon.'):\n"
        "            raise ImportError(name)\n"
        "sys.meta_path.insert(0, Block())\n"
        "import evals.bench_runner as o\n"
        "assert o.failure_cause(passed=False, bench_error=False, timed_out=False, run_status='succeeded',"
        " stop_reason='task_completed', state_cause=None) == 'wrong_result'\n"
        "assert o.failure_cause(passed=False, bench_error=False, timed_out=False, run_status='cancelled',"
        " stop_reason=None, state_cause=None) == 'cancelled'\n"
    )
    root = Path(__file__).resolve().parents[2]
    subprocess.run([sys.executable, "-c", code], cwd=root, check=True)


@pytest.mark.parametrize(("stored", "exit_code"), [(None, 1), ("cancelled", 1)])
def test_kan_515_a_task_that_stopped_for_a_person_is_the_models_result(tmp_path, monkeypatch, stored, exit_code) -> None:
    # No terminal: ``operon run`` cancels a run that waits for a person, so state.json says cancelled.
    rid = "abc12345-0000-0000-0000-000000000000"
    (tmp_path / rid).mkdir()
    state = {"status": "cancelled", "stop_reason": "waiting_for_user", "failure_cause": stored}
    (tmp_path / rid / "state.json").write_text(json.dumps(state))
    monkeypatch.setattr(bench_runner, "wait_for_desktop", lambda url, **kw: True)
    monkeypatch.setattr(bench_runner.time, "sleep", lambda s: None)
    env = SimpleNamespace(vm_ip="v", server_port=1, reset=lambda task_config: None, evaluate=lambda: 0.0)
    ran = SimpleNamespace(stdout=f"Run {rid} started", stderr="", returncode=exit_code)
    task = {"domain": "os", "id": "t", "instruction": "i"}
    r = osworld.run_one(env, task, {}, max_steps=1, timeout_s=9, settle_s=0, runs_root=str(tmp_path), run=lambda *a, **k: ran)
    assert r["failure_cause"] == "needs_user"
    assert not failure_cause.no_score([r])


def test_kan_515_only_a_wait_for_a_person_turns_a_cancel_into_needs_user() -> None:
    assert failure_cause.run_cause("cancelled", None) == "cancelled"
    assert failure_cause.run_cause("cancelled", "task_completed") == "cancelled"
    assert failure_cause.run_cause("cancelled", "waiting_for_user", "api_error") == "api_error"
    assert failure_cause.run_cause("failed", "waiting_for_user", "cancelled") == "cancelled"


def test_model_only_talked_is_its_own_cause() -> None:
    assert state_cause_value("failed", "model_only_talked") == "model_only_talked"
    kw = {"passed": False, "bench_error": False, "run_status": "failed", "stop_reason": "model_only_talked"}
    assert bench_cause(**kw) == "model_only_talked"


# -- KAN-515: a run in which every task broke down has no score --------------------------------------------------


@pytest.mark.parametrize("result", [
    {"status": "error", "passed": False},
    {"status": "site_error", "passed": None},
    {"status": "ran", "passed": None, "failure_cause": "api_error", "error": "401 bad key"},
    {"status": "failed", "passed": False, "failure_cause": "environment_error"},
    {"status": "ran", "failure_cause": "run_crashed"},
    {"status": "ran", "failure_cause": "perception_failed", "error": "Error: BrowserType.launch: no chrome"},
    "not a row",
    {"status": "failed", "score": 0.0, "failure_cause": "api_error"},
    {"status": "error", "score": 0.5},
    {"status": "site_error", "score": 1.0},
    {"status": "failed", "score": True, "failure_cause": "api_error"},
    {"status": "failed", "score": float("nan"), "failure_cause": "api_error"},
    {"status": "failed", "score": float("inf"), "failure_cause": "api_error"},
    {"status": "failed", "score": "0.5", "failure_cause": "api_error"},
    {"status": "failed", "score": None, "failure_cause": "api_error"},
])
def test_a_task_that_broke_down(result) -> None:
    assert failure_cause.broke_down(result)


@pytest.mark.parametrize("result", [
    {"status": "error", "passed": True},
    {"status": "failed", "passed": False, "failure_cause": "wrong_result"},
    {"status": "timed_out", "passed": False, "failure_cause": "timeout"},
    {"status": "ran", "failure_cause": "model_gave_up"},
    {"status": "cost_capped", "passed": False, "failure_cause": "other"},
    {"status": "ran", "failure_cause": "perception_failed", "error": "ValueError: odd reply"},
    {"status": "ran", "failure_cause": "perception_failed", "error": "RuntimeError: no open page left"},
    {"status": "ran", "failure_cause": "api_error", "error": "Gemini response candidate content was missing."},
    {"status": ["odd"], "failure_cause": {"odd": 1}, "error": 7},
    {},
    {"status": "failed", "passed": False, "score": 0.5, "failure_cause": "api_error"},
    {"status": "timed_out", "passed": False, "score": 1, "failure_cause": "environment_error"},
    {"status": "failed", "score": 10**400, "failure_cause": "api_error"},
])
def test_a_real_result(result) -> None:
    assert not failure_cause.broke_down(result)


def test_no_score_and_its_words() -> None:
    broke, real = {"status": "error"}, {"status": "failed", "failure_cause": "wrong_result"}
    assert failure_cause.no_score([]) and failure_cause.no_score([broke, broke])
    assert not failure_cause.no_score([broke, real])
    assert failure_cause.no_score_line([]) == "The run gave no results, so it has no score."
    assert failure_cause.no_score_line([broke]) == (
        "Every task broke down before it could be scored, so this run has no score.")
    assert failure_cause.no_score_line([broke], "sample").startswith("Every sample broke down")


@pytest.mark.parametrize(("exit_code", "timed_out", "status", "words"), [
    (1, False, None, "exited 1 before the run ended"),
    (-9, False, "pending", "exited -9 before the run ended"),
    (1, False, "running", "exited 1 before the run ended"),
    (1, False, "failed", None),
    (1, False, "waiting_for_user", None),
    (0, False, None, None),
    (None, True, None, "did not start a run before the time limit"),
    (None, True, "pending", "did not start a run before the time limit"),
    (None, True, "running", None),
    (None, False, None, None),
])
def test_kan_515_an_operon_run_that_broke_off(exit_code, timed_out, status, words) -> None:
    got = failure_cause.broke_off(exit_code, timed_out, status)
    assert got is None if words is None else got == f"operon run {words}"


@pytest.mark.parametrize(("cause", "detail", "judged"), [
    ("perception_failed", "TargetClosedError: gone", "run_crashed"),
    ("perception_failed", "ValueError: bad reply", "perception_failed"),
    ("api_error", "RuntimeError: candidate content was missing", "perception_failed"),
    ("api_error", "401 bad key", "api_error"),
    ("max_steps", None, "max_steps"),
    (None, None, None),
])
def test_kan_515_the_cause_a_row_without_its_detail_keeps(cause, detail, judged) -> None:
    assert failure_cause.judged_cause(cause, detail) == judged
