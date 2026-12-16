"""Every step route fails the run and saves why when the loop crashes mid-step (KAN-340)."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from operon.api.routes import router
from operon.api.server import app
from operon.models.common import RunFailureCause, RunStatus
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
