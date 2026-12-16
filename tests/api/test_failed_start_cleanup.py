"""A start that crashes or is cancelled after its record was saved fails the run and closes what it opened (KAN-358)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from operon.agent.loop import AgentLoop, RunStartFailed
from operon.api import frontdoor
from operon.api.runtime.events import fail_started_run
from operon.api.server import app
from operon.core.contracts.perception import Environment as UnifiedEnvironment
from operon.models.common import RunFailureCause, RunResponse, RunStatus, RunTaskRequest
from operon.store.run_store import FileBackedRunStore


def _loop(store: FileBackedRunStore) -> SimpleNamespace:
    """A loop whose start saves a RUNNING record and returns; ``cleanup`` records the run ids it closed."""
    cleaned: list[str] = []

    async def start_run(request):
        record = store.create_run(request.intent)
        record = await store.set_status(record.run_id, RunStatus.RUNNING)
        return RunResponse(run_id=record.run_id, status=record.status, intent=record.intent, step_count=0)

    async def cleanup(run_id: str) -> None:
        cleaned.append(run_id)

    return SimpleNamespace(
        run_store=store,
        start_run=start_run,
        executor=SimpleNamespace(),
        _run_log_path=lambda run_id: str(store.run_log_path(run_id)),
        _cleanup_completed_run=cleanup,
        cleaned=cleaned,
    )


async def _only_run(store: FileBackedRunStore):
    ids = [p.name for p in store.root_dir.iterdir() if p.is_dir()]
    assert len(ids) == 1
    state = await store.get_run(ids[0])
    assert state is not None
    return state


async def test_a_failed_start_closes_what_it_opened(tmp_path) -> None:
    store = FileBackedRunStore(tmp_path, environment="browser")
    loop = _loop(store)
    record = store.create_run("x")
    exc = RunStartFailed(record.run_id)
    exc.__cause__ = RuntimeError("navigate exploded")
    with patch("operon.api.runtime.events.publish_run_completed"):
        detail = await fail_started_run(loop, exc)
    assert detail == "RuntimeError: navigate exploded"
    assert loop.cleaned == [record.run_id]
    state = await store.get_run(record.run_id)
    assert state is not None and state.status is RunStatus.FAILED


async def test_front_door_crash_after_the_start_fails_the_run(tmp_path) -> None:
    store = FileBackedRunStore(tmp_path, environment="desktop")
    loop = _loop(store)
    task = frontdoor.FrontDoorTask(intent="Open Calculator", environment="desktop")
    with (
        patch.object(frontdoor, "_loop_for_environment", return_value=loop),
        patch.object(frontdoor._ws_stream, "set_active_run", side_effect=RuntimeError("ws exploded")),
        patch("operon.api.runtime.events.publish_run_completed"),
        pytest.raises(frontdoor.FrontDoorError) as info,
    ):
        await frontdoor.start_task(task, auto_run=False)
    assert info.value.status == 500
    state = await _only_run(store)
    assert state.status is RunStatus.FAILED
    assert state.failure_cause is RunFailureCause.RUN_CRASHED
    assert state.failure_detail == "RuntimeError: ws exploded"
    assert loop.cleaned == [state.run_id]


async def test_browser_route_crash_after_the_start_fails_the_run(tmp_path) -> None:
    store = FileBackedRunStore(tmp_path, environment="browser")
    loop = _loop(store)
    with (
        patch("operon.api.dependencies.get_agent_loop", return_value=loop),
        patch("operon.api.routes.browser.get_agent_loop", return_value=loop),
        patch("operon.api.routes.browser._ws_stream.set_active_run", side_effect=RuntimeError("ws exploded")),
        patch("operon.api.runtime.events.publish_run_completed"),
    ):
        resp = TestClient(app).post("/run-task", json={"intent": "x"})
    assert resp.status_code == 500
    assert "ws exploded" in resp.json()["detail"]
    state = await _only_run(store)
    assert state.status is RunStatus.FAILED
    assert state.failure_detail == "RuntimeError: ws exploded"
    assert loop.cleaned == [state.run_id]


async def test_a_cancelled_start_marks_the_run_cancelled_and_cleans_up(tmp_path) -> None:
    store = FileBackedRunStore(tmp_path, environment="browser")
    loop = AgentLoop.__new__(AgentLoop)
    loop.run_store = store
    loop._created_runs = set()
    loop._trust_gate = SimpleNamespace()
    loop.environment = UnifiedEnvironment.BROWSER
    loop._start_saved_run = AsyncMock(side_effect=asyncio.CancelledError())
    loop._cleanup_completed_run = AsyncMock()
    loop._test_safe_mode_enabled = lambda: True
    loop._should_clear_desktop = lambda request: False
    with pytest.raises(asyncio.CancelledError):
        await loop.start_run(RunTaskRequest(intent="x"))
    state = await _only_run(store)
    assert state.status is RunStatus.CANCELLED
    loop._cleanup_completed_run.assert_awaited_once_with(state.run_id)
