"""The run list, a run's status and its report read the run folder off the API event loop (KAN-192, KAN-394)."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

import pytest

from operon.agent.policy.thin import OwnDoneVerifier
from operon.api import frontdoor
from operon.api.routes.frontdoor import get_report, get_status, interrupted, list_runs
from operon.api.runtime import tasks
from operon.models.common import StepRequest
from operon.models.policy import ActionType, AgentAction
from operon.store.background_writer import bg_writer
from tests.api.test_dashboard_event_loop import _blocking, _off_the_loop
from tests.api.test_run_summary import _client, _start, _use
from tests.fixtures.frontdoor import build_loop


@pytest.fixture
def scheduled(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    monkeypatch.setattr(tasks, "schedule_auto_run", lambda loop, run_id, max_steps: calls.append(run_id))
    return calls


def _slow(real: Callable[..., Any], held: Callable[..., Any]) -> Callable[..., Any]:
    """Hold in ``held`` (it records the thread and waits), then give the real answer."""

    def call(*args: Any, **kwargs: Any) -> Any:
        held(*args, **kwargs)
        return real(*args, **kwargs)

    return call


async def _finished_run(monkeypatch: pytest.MonkeyPatch, tmp_path, scheduled: list[str]) -> str:
    loop, _ = build_loop(monkeypatch, tmp_path, [AgentAction(action_type=ActionType.STOP, text="Saved.")])
    loop.verifier_service = OwnDoneVerifier()
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id = (await _start(client, permission_mode="auto"))["run_id"]
    await loop.step_run(StepRequest(run_id=run_id))
    await bg_writer.flush()
    return run_id


async def test_the_run_list_reads_off_the_event_loop(monkeypatch, tmp_path, scheduled) -> None:
    await _finished_run(monkeypatch, tmp_path, scheduled)
    held, calls, entered, release = _blocking(None)
    monkeypatch.setattr(frontdoor, "recent_runs", _slow(frontdoor.recent_runs, held))
    result = await _off_the_loop(calls, entered, release, lambda: list_runs(limit=5))
    assert len(result["runs"]) == 1


async def test_a_runs_status_reads_off_the_event_loop(monkeypatch, tmp_path, scheduled) -> None:
    run_id = await _finished_run(monkeypatch, tmp_path, scheduled)
    held, calls, entered, release = _blocking(None)
    monkeypatch.setattr(frontdoor, "_steps_and_feed", _slow(frontdoor._steps_and_feed, held))
    result = await _off_the_loop(calls, entered, release, lambda: get_status(run_id))
    assert result["run_id"] == run_id and result["done"]


async def test_a_runs_report_reads_off_the_event_loop_and_builds_its_feed_once(monkeypatch, tmp_path, scheduled) -> None:
    run_id = await _finished_run(monkeypatch, tmp_path, scheduled)
    held, calls, entered, release = _blocking(None)
    feeds: list[int] = []
    real_feed = frontdoor.step_feed.feed_context
    monkeypatch.setattr(frontdoor.step_feed, "feed_context", lambda *a, **k: (feeds.append(threading.get_ident()), real_feed(*a, **k))[1])
    monkeypatch.setattr(frontdoor, "_cost_and_step_table", _slow(frontdoor._cost_and_step_table, held))
    result = await _off_the_loop(calls, entered, release, lambda: get_report(run_id))
    assert result["summary_card"]["final_answer"] == "Saved."
    assert len(feeds) == 1  # the secret-step and approval files are read once per report
    assert feeds[0] != threading.get_ident()


async def test_listing_runs_builds_the_browser_loop_on_the_event_loop(monkeypatch, tmp_path, scheduled) -> None:
    await _finished_run(monkeypatch, tmp_path, scheduled)
    loop_thread = threading.get_ident()
    built_on: list[int] = []
    real = frontdoor._loops.get_agent_loop

    def tracked():
        built_on.append(threading.get_ident())
        return real()

    monkeypatch.setattr(frontdoor._loops, "get_agent_loop", tracked)
    await list_runs(limit=5)
    await interrupted()
    assert built_on and all(thread == loop_thread for thread in built_on)


async def test_the_interrupted_list_reads_off_the_event_loop(monkeypatch) -> None:
    held, calls, entered, release = _blocking(None)
    monkeypatch.setattr(frontdoor, "interrupted_runs", _slow(lambda root=None: [], held))
    result = await _off_the_loop(calls, entered, release, interrupted)
    assert result == {"runs": []}
