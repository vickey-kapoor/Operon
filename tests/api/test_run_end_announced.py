"""KAN-489: the live view is told once that a run ended, whichever way it ended."""

from __future__ import annotations

import asyncio

import pytest

from operon.api import frontdoor, ws_stream
from operon.api.routes import browser, desktop
from operon.api.runtime import loops, tasks
from operon.core.runtime import current_runtime
from operon.models.common import RunStatus, StepRequest, StopRunRequest
from operon.store.run_store import FileBackedRunStore
from tests.fixtures.frontdoor import CLICK_SAVE, PURCHASE, build_loop

STOPS = {
    "front_door": frontdoor.stop,
    "browser": lambda run_id: browser.stop_run(StopRunRequest(run_id=run_id)),
    "desktop": lambda run_id: desktop.desktop_stop_run(StopRunRequest(run_id=run_id)),
}


@pytest.fixture
def events(monkeypatch):
    sent: list[dict] = []
    monkeypatch.setattr(ws_stream, "publish_event", sent.append)
    return sent


def _endings(events) -> list[tuple[str, str]]:
    return [(e["run_id"], e["status"]) for e in events if e["type"] == "run_completed"]


def _on_screen() -> str | None:
    return current_runtime().stream.active_run_id


def _run(monkeypatch, root, *, kind="browser", max_steps=7, action=CLICK_SAVE):
    """A real loop wired in as the browser or the desktop loop, with one run of it on screen."""
    loop, executor = build_loop(monkeypatch, root, [action])
    monkeypatch.setattr(current_runtime(), "desktop_loop" if kind == "desktop" else "browser_loop", loop)
    run_id = loop.run_store.create_run("Save the form", max_steps=max_steps).run_id
    ws_stream.set_active_run(run_id, loop)
    return loop, executor, run_id


@pytest.mark.parametrize("kind", STOPS)
@pytest.mark.parametrize("in_flight", [False, True], ids=["idle", "step_in_flight"])
async def test_a_stop_announces_once_and_clears_the_screen(monkeypatch, tmp_path, events, kind, in_flight):
    loop, _, run_id = _run(monkeypatch, tmp_path, kind=kind)
    step = None
    if in_flight:
        frame, entered = loop.capture_service.capture.return_value, asyncio.Event()

        async def slow(*args, **kwargs):
            entered.set()
            await asyncio.sleep(0.05)
            return frame

        loop.capture_service.capture.side_effect = slow
        route = desktop.desktop_step_run if kind == "desktop" else browser.step_run
        step = asyncio.create_task(route(StepRequest(run_id=run_id)))
        await entered.wait()

    await STOPS[kind](run_id)
    if step is not None:
        await step

    assert _endings(events) == [(run_id, "cancelled")]
    assert _on_screen() is None


@pytest.mark.parametrize("kind", STOPS)
async def test_a_stop_leaves_another_run_on_screen_and_a_second_stop_says_nothing(
    monkeypatch, tmp_path, events, kind
):
    loop, _, run_id = _run(monkeypatch, tmp_path, kind=kind)
    ws_stream.set_active_run("another-run", loop)

    await STOPS[kind](run_id)
    await STOPS[kind](run_id)

    assert _endings(events) == [(run_id, "cancelled")]
    assert _on_screen() == "another-run"


@pytest.mark.parametrize("kind", ["front_door", "desktop"])
async def test_stopping_a_saved_desktop_run_announces_it(monkeypatch, tmp_path, events, kind):
    """A run an earlier process left behind, with no desktop started in this one."""
    monkeypatch.setenv("OPERON_ENVIRONMENT", "fake-billed")
    monkeypatch.setattr(loops, "FileBackedRunStore",
                        lambda environment=None: FileBackedRunStore(tmp_path, environment=environment))
    monkeypatch.setattr(frontdoor, "stored_environment", lambda run_id: "desktop")
    run_id = FileBackedRunStore(tmp_path, environment="desktop").create_run("Open Notepad").run_id
    ws_stream.set_active_run(run_id)

    await STOPS[kind](run_id)
    await STOPS[kind](run_id)

    assert _endings(events) == [(run_id, "cancelled")]
    assert _on_screen() is None and current_runtime().desktop_loop is None


async def test_a_desktop_step_announces_a_pause(monkeypatch, tmp_path, events):
    _, _, run_id = _run(monkeypatch, tmp_path, kind="desktop", action=PURCHASE)

    response = await desktop.desktop_step_run(StepRequest(run_id=run_id))

    assert response.status is RunStatus.WAITING_FOR_USER
    assert [e["type"] for e in events].count("hitl_required") == 1
    assert _endings(events) == []


async def test_a_desktop_step_announces_an_ending(monkeypatch, tmp_path, events):
    _, _, run_id = _run(monkeypatch, tmp_path, kind="desktop", max_steps=1)
    await desktop.desktop_step_run(StepRequest(run_id=run_id))
    assert _endings(events) == []

    response = await desktop.desktop_step_run(StepRequest(run_id=run_id))  # past the limit

    assert response.status is RunStatus.FAILED
    assert _endings(events) == [(run_id, "failed")]
    assert _on_screen() is None


async def test_the_step_limit_waits_for_the_last_step_and_is_announced_once(monkeypatch, tmp_path, events):
    """The auto-run used to fail the run while its last allowed step was still acting."""
    loop, executor, run_id = _run(monkeypatch, tmp_path, max_steps=1)
    real, acting, seen = executor.execute, asyncio.Event(), []

    async def slow(action):
        acting.set()
        await asyncio.sleep(0.1)
        seen.append(((await loop.run_store.get_run(run_id)).status, _endings(events)))
        return await real(action)

    monkeypatch.setattr(executor, "execute", slow)
    step = asyncio.create_task(browser.step_run(StepRequest(run_id=run_id)))
    await acting.wait()
    await asyncio.gather(step, tasks.schedule_auto_run(loop, run_id, 1))

    assert seen == [(RunStatus.RUNNING, [])]
    assert _endings(events) == [(run_id, "failed")]
