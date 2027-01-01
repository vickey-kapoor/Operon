"""KAN-624: a model with no price counts as $0, so a dollar limit cannot stop its run. A named limit is refused;
the default one starts and says so. A scripted loop and no model call."""

from __future__ import annotations

from unittest.mock import AsyncMock

import httpx
import pytest

from operon.api import frontdoor, ws_stream
from operon.api.routes import browser as browser_routes
from operon.api.runtime import loops, tasks
from operon.api.server import app
from operon.models.common import RunTaskRequest
from operon.store.run_store import FileBackedRunStore
from tests.fixtures.frontdoor import CLICK_SAVE, build_loop

UNPRICED = "gemini-9-unpriced"


@pytest.fixture
def loop(monkeypatch: pytest.MonkeyPatch, tmp_path):
    loop, _ = build_loop(monkeypatch, tmp_path / "runs", [CLICK_SAVE])
    monkeypatch.setattr(loops, "get_agent_loop", lambda: loop)
    monkeypatch.setattr(loops, "desktop_loop_holds_run", lambda run_id: False)
    monkeypatch.setattr(ws_stream, "publish_event", lambda event: None)
    monkeypatch.setattr(tasks, "schedule_auto_run", lambda *args: None)
    return loop


def _request(**more) -> RunTaskRequest:
    return RunTaskRequest(intent="Save the form", **more)


async def _start(loop, **more):
    return await frontdoor.begin_run(_request(**more), "browser", loop_factory=lambda: loop)


def _runs(loop) -> list:
    return list(loop.run_store.root_dir.glob("*/state.json"))


async def test_a_named_limit_is_refused_before_any_run(loop, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_BROWSER_MODEL", UNPRICED)
    with pytest.raises(frontdoor.FrontDoorError, match="no price for the model") as refused:
        await _start(loop, max_cost_usd=0.5)
    assert refused.value.status == 400 and UNPRICED in str(refused.value)
    assert _runs(loop) == []


def _unpriced(monkeypatch, variable: str) -> None:
    monkeypatch.setenv("OPERON_DONE_CHECK", "on")
    monkeypatch.setenv(variable, UNPRICED)


async def _post_run_task(loop, monkeypatch, **more) -> tuple[httpx.Response, AsyncMock]:
    cdp = AsyncMock()
    monkeypatch.setattr(browser_routes, "ensure_cdp_ready", cdp)
    monkeypatch.setattr(browser_routes, "test_safe_mode_enabled", lambda: False)
    monkeypatch.setattr(browser_routes, "get_agent_loop", lambda: loop)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8080") as client:
        return await client.post("/run-task", json={"intent": "x", "max_cost_usd": 0.5} | more), cdp


@pytest.mark.parametrize("variable", ["OPERON_BROWSER_MODEL", "OPERON_DONE_CHECK_MODEL"])
async def test_run_task_is_refused_before_the_browser_comes_up(loop, monkeypatch, variable) -> None:
    _unpriced(monkeypatch, variable)
    refused, cdp = await _post_run_task(loop, monkeypatch)
    assert refused.status_code == 400 and UNPRICED in refused.text
    cdp.assert_not_awaited()
    assert _runs(loop) == []


async def test_a_task_that_switches_the_unpriced_helper_off_starts(loop, monkeypatch) -> None:
    """Guard: the route and the start judge the task's own abilities."""
    _unpriced(monkeypatch, "OPERON_DONE_CHECK_MODEL")
    started, cdp = await _post_run_task(loop, monkeypatch, abilities={"done_check": False})
    assert started.status_code == 202, started.text
    cdp.assert_awaited_once()
    assert (await frontdoor.run_status(started.json()["run_id"])).get("limit_note") is None


@pytest.mark.parametrize("variable", ["OPERON_BROWSER_MODEL", "OPERON_DONE_CHECK_MODEL"])
async def test_the_default_limit_starts_and_the_status_says_it_may_not_stop(loop, monkeypatch, variable) -> None:
    _unpriced(monkeypatch, variable)
    run_id = (await _start(loop)).run_id
    note = f"Operon has no price for the model {UNPRICED}, so the $1.00 limit may not stop this task."
    assert (await frontdoor.run_status(run_id))["limit_note"] == note

    loop.run_store = FileBackedRunStore(loop.run_store.root_dir)  # as after a restart
    assert (await frontdoor.run_status(run_id))["limit_note"] == note

    await frontdoor.stop(run_id)
    assert (await frontdoor.run_status(run_id))["limit_note"] is None


@pytest.mark.parametrize("variable,value,asked", [
    ("OPERON_BROWSER_MODEL", UNPRICED, 0),  # the caller asks for no limit
    ("OPERON_MAX_TASK_USD", "0", None),  # no limit by default
    (None, None, None),  # a priced model, the default limit
    (None, None, 0.5),  # a priced model, a named limit
])
async def test_without_a_limit_or_with_a_price_there_is_no_note(loop, monkeypatch, variable, value, asked) -> None:
    """Guard."""
    if variable:
        monkeypatch.setenv(variable, value)
    if variable == "OPERON_MAX_TASK_USD":
        monkeypatch.setenv("OPERON_BROWSER_MODEL", UNPRICED)
    run_id = (await _start(loop, max_cost_usd=asked)).run_id
    assert (await frontdoor.run_status(run_id)).get("limit_note") is None
