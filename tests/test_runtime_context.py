"""Process runtime with a context per run (KAN-156)."""

from __future__ import annotations

import asyncio
import time

import pytest

from operon.agent import control
from operon.core import runtime as runtime_mod
from operon.core.runtime import OperonRuntime, current_runtime, reset_runtime


@pytest.fixture
def fresh_runtime(monkeypatch):
    fresh = OperonRuntime()
    monkeypatch.setattr(runtime_mod, "_runtime", fresh)
    return fresh


def test_run_context_is_created_once_and_peek_never_creates(fresh_runtime) -> None:
    assert fresh_runtime.peek_run("r1") is None
    first = fresh_runtime.run("r1")
    assert fresh_runtime.run("r1") is first
    assert fresh_runtime.peek_run("r1") is first
    fresh_runtime.forget_run("r1")
    assert fresh_runtime.peek_run("r1") is None


def test_override_hints_live_on_the_run_context(fresh_runtime) -> None:
    control.set_override_hint("r1", "click Next")
    assert fresh_runtime.peek_run("r1").override_hint == "click Next"
    assert control.consume_override_hint("r2") is None
    assert fresh_runtime.peek_run("r2") is None  # consuming never creates a context
    assert control.consume_override_hint("r1") == "click Next"
    assert control.consume_override_hint("r1") is None


def test_control_settings_are_per_runtime(fresh_runtime) -> None:
    control.set_confidence_threshold(0.7)
    assert fresh_runtime.control.confidence_threshold == 0.7
    other = OperonRuntime()
    assert other.control.confidence_threshold == 0.0


def test_finished_runs_are_pruned_oldest_first(fresh_runtime, monkeypatch) -> None:
    monkeypatch.setattr(runtime_mod, "MAX_FINISHED_RUNS", 2)
    fresh_runtime.run("live").started_at = time.time()  # still going: never pruned
    for name in ("a", "b", "c"):
        fresh_runtime.run(name).finished_at = time.time()
    fresh_runtime.run("d")  # adding a run prunes
    assert list(fresh_runtime.runs) == ["live", "b", "c", "d"]


async def test_a_finished_run_with_a_task_still_running_is_kept(fresh_runtime, monkeypatch) -> None:
    monkeypatch.setattr(runtime_mod, "MAX_FINISHED_RUNS", 0)
    release = asyncio.Event()
    task = asyncio.create_task(release.wait())
    context = fresh_runtime.run("a")
    context.finished_at = time.time()
    context.auto_run_task = task
    fresh_runtime.run("b")
    assert "a" in fresh_runtime.runs
    release.set()
    await task


async def test_auto_run_task_is_kept_on_the_run_context(fresh_runtime, monkeypatch) -> None:
    from operon.api.runtime import tasks

    release = asyncio.Event()

    async def fake_auto_run(_loop, _run_id: str, _max_steps: int) -> None:
        await release.wait()

    monkeypatch.setattr(tasks, "auto_run_loop", fake_auto_run)
    task = tasks.schedule_auto_run(object(), "r1", 5)
    assert fresh_runtime.peek_run("r1").auto_run_task is task
    await tasks.cancel_auto_run("r1")
    assert tasks.auto_run_task("r1") is None


def test_stream_and_loops_live_on_the_runtime(fresh_runtime) -> None:
    from operon.api import ws_stream
    from operon.api.runtime import loops
    from operon.browser.manager import get_active_manager, set_active_manager

    marker = object()
    ws_stream.set_active_run("r1", marker)
    assert fresh_runtime.stream.active_run_id == "r1" and fresh_runtime.stream.active_loop is marker
    ws_stream.set_agent_loop(marker)
    assert fresh_runtime.browser_loop is marker
    set_active_manager(marker)
    assert get_active_manager() is marker
    fresh_runtime.browser_loop = None
    fresh_runtime.desktop_loop = type("L", (), {"executor": "desk"})()
    assert list(loops.iter_built_executors()) == ["desk"]


def test_reset_runtime_starts_empty(monkeypatch) -> None:
    previous = current_runtime()
    try:
        previous.run("kept")
        fresh = reset_runtime()
        assert fresh is current_runtime() and fresh is not previous
        assert fresh.peek_run("kept") is None and fresh.browser_loop is None
    finally:
        monkeypatch.setattr(runtime_mod, "_runtime", previous)


async def test_a_run_that_ends_through_auto_run_is_marked_finished_and_prunable(fresh_runtime, monkeypatch) -> None:
    """A run driven only by /run-task (no front-door status read) must still become prunable."""
    from types import SimpleNamespace

    from operon.api.runtime import tasks
    from operon.models.common import RunStatus

    monkeypatch.setattr(runtime_mod, "MAX_FINISHED_RUNS", 0)

    class _Store:
        def __init__(self, status):
            self.status = status

        async def get_run(self, run_id):
            return SimpleNamespace(status=self.status, step_count=0, max_steps=5)

    done = tasks.schedule_auto_run(SimpleNamespace(run_store=_Store(RunStatus.SUCCEEDED)), "done", 5)
    paused = tasks.schedule_auto_run(SimpleNamespace(run_store=_Store(RunStatus.WAITING_FOR_USER)), "paused", 5)
    await asyncio.gather(done, paused)
    await asyncio.sleep(0)

    assert fresh_runtime.peek_run("done").finished_at is not None
    assert fresh_runtime.peek_run("paused").finished_at is None  # a pause is resumed later
    fresh_runtime.run("next")  # adding a run prunes
    assert fresh_runtime.peek_run("done") is None
    assert fresh_runtime.peek_run("paused") is not None


async def test_stopping_a_run_marks_it_finished(fresh_runtime) -> None:
    from types import SimpleNamespace

    from operon.api.runtime import tasks

    async def _cleanup(run_id):
        return None

    fresh_runtime.run("r1")
    await tasks.cleanup_cancelled_run(SimpleNamespace(_cleanup_completed_run=_cleanup), "r1")
    assert fresh_runtime.peek_run("r1").finished_at is not None
    tasks.current_runtime().finish_run("unknown")  # never creates a context
    assert fresh_runtime.peek_run("unknown") is None


@pytest.mark.parametrize("round_number", [1, 2])
def test_no_test_starts_with_what_another_left_on_the_runtime(round_number: int) -> None:
    """The first round leaves its notes and settings behind; the second must not see them (KAN-476)."""
    runtime = current_runtime()
    assert runtime.peek_run("run-1") is None
    assert (runtime.run_loops, runtime.control.confidence_threshold) == ({}, 0.0)
    control.queue_note("run-1", "left behind")
    control.set_confidence_threshold(0.7)
    runtime.run_loops["run-1"] = object()
