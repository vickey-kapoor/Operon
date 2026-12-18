"""Every step route fails the run and saves why when the loop crashes mid-step (KAN-340)."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from operon.agent.loop import RunStartFailed
from operon.api.routes import router
from operon.api.server import app
from operon.models.common import RunFailureCause, RunResponse, RunStatus
from operon.store.run_store import FileBackedRunStore


def _api_routes(router) -> list[APIRoute]:
    """Every route under a router, following routers it includes."""
    found: list[APIRoute] = []
    for r in router.routes:
        inner = getattr(r, "original_router", None)
        if inner is not None:
            found.extend(_api_routes(inner))
        elif isinstance(r, APIRoute):
            found.append(r)
    return found


def _step_routes() -> list[APIRoute]:
    """Every POST route whose path ends in /step, found from the app's routers."""
    return sorted(
        (r for r in _api_routes(router) if "POST" in r.methods and r.path.rstrip("/").endswith("/step")),
        key=lambda r: r.path,
    )


def test_the_app_has_the_browser_and_desktop_step_routes() -> None:
    assert {r.path for r in _step_routes()} >= {"/step", "/desktop/step"}


@pytest.mark.parametrize("route", _step_routes(), ids=lambda r: r.path)
async def test_a_step_route_crash_marks_the_run_failed_and_saves_why(route: APIRoute, tmp_path, caplog) -> None:
    source = inspect.getsource(route.endpoint)
    assert "step_or_fail(" in source, f"{route.path} must run its step through step_or_fail"

    store = FileBackedRunStore(tmp_path, environment="desktop")
    record = store.create_run("Open Calculator")
    record = await store.set_status(record.run_id, RunStatus.RUNNING)
    loop = SimpleNamespace(
        run_store=store,
        step_run=AsyncMock(side_effect=RuntimeError("model exploded")),
        _run_log_path=lambda run_id: str(store.run_log_path(run_id)),
    )
    module = inspect.getmodule(route.endpoint)
    getters = [n for n in ("get_agent_loop", "get_desktop_agent_loop") if hasattr(module, n)]
    patches = [patch.object(module, n, return_value=loop) for n in getters]
    patches.append(patch("operon.api.runtime.loops.desktop_read_view", return_value=loop))  # the saved run
    with (
        patch("operon.api.runtime.events.publish_run_completed"),
        patch("operon.api.runtime.loops.release_parallel_run", new=AsyncMock()),
    ):
        for p in patches:
            p.start()
        try:
            resp = TestClient(app).post(route.path, json={"run_id": record.run_id})
        finally:
            for p in patches:
                p.stop()

    assert resp.status_code == 200
    assert resp.json()["status"] == "failed"
    surface = "desktop" if route.path.startswith("/desktop") else "browser"
    assert f"unhandled exception in {surface} step_run for {record.run_id}" in caplog.text
    state = await store.get_run(record.run_id)
    assert state is not None
    assert state.status is RunStatus.FAILED
    assert state.failure_cause is RunFailureCause.RUN_CRASHED
    assert state.failure_detail == "RuntimeError: model exploded"


# KAN-358: the start routes fail a run whose start crashed after its record was saved.

def _start_routes() -> list[APIRoute]:
    """Every POST route that starts a run: the run-task routes and the front door's /runs."""
    return sorted(
        (
            r
            for r in _api_routes(router)
            if "POST" in r.methods and (r.path.rstrip("/").endswith("/run-task") or r.path.endswith("/runs"))
        ),
        key=lambda r: r.path,
    )


def test_the_app_has_the_browser_desktop_and_front_door_start_routes() -> None:
    paths = {r.path for r in _start_routes()}
    assert {"/run-task", "/desktop/run-task"} <= paths
    assert any(p.endswith("/runs") for p in paths)


def _crashing_start_loop(store: FileBackedRunStore) -> SimpleNamespace:
    """A loop whose start saves the record and then crashes, as a failed start-URL navigate does."""

    async def start_run(request):
        record = store.create_run(request.intent)
        await store.set_status(record.run_id, RunStatus.RUNNING)
        raise RunStartFailed(record.run_id) from RuntimeError("navigate exploded")

    return SimpleNamespace(
        run_store=store,
        start_run=start_run,
        executor=SimpleNamespace(),
        _run_log_path=lambda run_id: str(store.run_log_path(run_id)),
    )


@pytest.mark.parametrize("route", _start_routes(), ids=lambda r: r.path)
async def test_a_start_route_crash_after_the_save_fails_the_run(route: APIRoute, tmp_path) -> None:
    source = inspect.getsource(route.endpoint)
    assert "_frontdoor.begin_run" in source or "frontdoor.start_task" in source

    store = FileBackedRunStore(tmp_path, environment="desktop")
    loop = _crashing_start_loop(store)
    body = {"intent": "Open Calculator"}
    if route.path.endswith("/runs"):
        body["environment"] = "desktop"
    with (
        patch("operon.api.dependencies.get_agent_loop", return_value=loop),
        patch("operon.api.routes.browser.get_agent_loop", return_value=loop),
        patch("operon.api.routes.desktop.get_desktop_agent_loop", return_value=loop),
        patch("operon.api.runtime.loops.get_desktop_agent_loop", return_value=loop),
        patch("operon.api.runtime.loops.get_agent_loop", return_value=loop),
        patch("operon.api.routes.browser.test_safe_mode_enabled", return_value=True),
        patch("operon.api.routes.frontdoor.test_safe_mode_enabled", return_value=True),
        patch("operon.api.runtime.events.publish_run_completed"),
    ):
        resp = TestClient(app).post(route.path, json=body)

    assert resp.status_code == 500
    assert "navigate exploded" in resp.json()["detail"]
    ids = [p.name for p in tmp_path.iterdir() if p.is_dir()]
    assert len(ids) == 1
    state = await store.get_run(ids[0])
    assert state is not None
    assert state.status is RunStatus.FAILED
    assert state.failure_cause is RunFailureCause.RUN_CRASHED
    assert state.failure_detail == "RuntimeError: navigate exploded"


async def test_start_run_wraps_a_crash_after_the_save_with_the_run_id(tmp_path) -> None:
    from operon.agent.loop import AgentLoop
    from operon.core.contracts.perception import Environment as UnifiedEnvironment
    from operon.models.common import RunTaskRequest

    store = FileBackedRunStore(tmp_path, environment="browser")
    loop = AgentLoop.__new__(AgentLoop)
    loop.run_store = store
    loop._created_runs = set()
    loop._trust_gate = SimpleNamespace()
    loop.environment = UnifiedEnvironment.BROWSER
    loop._start_saved_run = AsyncMock(side_effect=RuntimeError("boom"))
    loop._test_safe_mode_enabled = lambda: True
    loop._should_clear_desktop = lambda request: False
    with pytest.raises(RunStartFailed) as info:
        await loop.start_run(RunTaskRequest(intent="x"))
    assert isinstance(info.value.__cause__, RuntimeError)
    assert (await store.get_run(info.value.run_id)) is not None


async def test_a_parallel_start_crash_frees_the_slot_and_fails_the_run(tmp_path) -> None:
    from operon.api.runtime import loops
    from operon.core.runtime import current_runtime
    from operon.models.common import RunTaskRequest

    store = FileBackedRunStore(tmp_path, environment="browser")
    base = SimpleNamespace(run_store=store, memory_store=None)
    released: list[bool] = []

    class _Loop:
        async def start_run(self, request):
            record = store.create_run(request.intent)
            raise RunStartFailed(record.run_id) from RuntimeError("late crash")

        async def release_parallel_run(self, run_id=None):
            released.append(True)

    runtime = current_runtime()
    runtime.run_slots = None
    with (
        patch.object(loops, "get_agent_loop", return_value=base),
        patch.object(loops, "_new_browser_loop", return_value=(_Loop(), object())),
        patch.object(loops, "parallel_runs", return_value=1),
        pytest.raises(RunStartFailed),
    ):
        await loops.start_parallel_browser_run(RunTaskRequest(intent="x"))
    assert released == [True]


class _SpyExecutor:
    def __init__(self) -> None:
        self.closing: list[str] = []

    def close_apps_when_done(self, run_id: str) -> None:
        self.closing.append(run_id)


async def _start_with_spy(path: str, tmp_path, monkeypatch) -> list[str]:
    from fastapi.testclient import TestClient

    from operon.api.runtime import loops
    from operon.api.server import app

    store = FileBackedRunStore(tmp_path, environment="desktop")
    spy = _SpyExecutor()

    async def start_run(request):
        record = store.create_run(request.intent)
        return RunResponse(run_id=record.run_id, status=RunStatus.PENDING, intent=request.intent, step_count=0)

    loop = SimpleNamespace(run_store=store, start_run=start_run, executor=spy)

    async def _ready() -> None:
        return None

    monkeypatch.setattr(loops, "ensure_desktop_provider", _ready)
    monkeypatch.setattr(loops, "get_desktop_agent_loop", lambda: loop)
    monkeypatch.setattr("operon.api.routes.desktop.get_desktop_agent_loop", lambda: loop)
    if path == "front-door":
        from operon.api import frontdoor
        from operon.models.common import RunTaskRequest

        await frontdoor.begin_run(RunTaskRequest(intent="x"), "desktop", auto_run=False)
    else:
        assert TestClient(app).post(path, json={"intent": "x"}).status_code == 202
    return spy.closing


async def test_the_old_desktop_start_route_keeps_apps_open_for_grading(tmp_path, monkeypatch) -> None:
    """KAN-200 (Codex on #510): the benchmark probes the apps after the run ends and calls /desktop/cleanup."""
    assert await _start_with_spy("/desktop/run-task", tmp_path, monkeypatch) == []


async def test_the_front_door_still_closes_apps_when_a_desktop_run_ends(tmp_path, monkeypatch) -> None:
    assert len(await _start_with_spy("front-door", tmp_path, monkeypatch)) == 1
