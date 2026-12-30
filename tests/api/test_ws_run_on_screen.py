"""/ws/stream shows and steers the run on screen only, not another run's live page (KAN-614)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from operon.api import ws_stream
from operon.browser.manager import NO_LIVE_PAGE_MESSAGE, BrowserManager
from operon.core.runtime import current_runtime
from operon.executor.browser_native import NativeBrowserExecutor
from operon.executor.tools import ToolExecutor


class _Exec:
    def __init__(self) -> None:
        self.user_input = AsyncMock(return_value=True)
        self.refollowed: list[str] = []

    async def live_frame_png(self, run_id: str) -> bytes | None:
        return b"own"

    def refollow_live_view(self, run_id: str) -> None:
        self.refollowed.append(run_id)


def _manager(*, streaming: bool) -> BrowserManager:
    """A manager on an open page, with its screencast running or stopped."""
    manager = BrowserManager()
    manager._browser = SimpleNamespace(is_connected=lambda: True)
    manager._page = SimpleNamespace(is_closed=lambda: False)
    manager._screencast_running = streaming
    manager.inject_input = AsyncMock()
    return manager


@pytest.fixture
def screen(monkeypatch: pytest.MonkeyPatch):
    """Put a run on screen; returns the events published to the viewers."""
    events: list[dict] = []
    monkeypatch.setattr(ws_stream, "_active_run_in_takeover", AsyncMock(return_value=True))
    monkeypatch.setattr(ws_stream, "publish_event", events.append)

    def put(*, manager=None, shared=None, own=None, desktop=None, run_id="run-b") -> list[dict]:
        stream = current_runtime().stream
        loop = SimpleNamespace(executor=own) if own is not None else None
        monkeypatch.setattr(stream, "browser_manager", manager)
        monkeypatch.setattr(stream, "browser_executor", shared)
        monkeypatch.setattr(stream, "desktop_executor", desktop)
        monkeypatch.setattr(stream, "active_loop", loop)
        monkeypatch.setattr(stream, "active_run_id", run_id)
        return events

    return put


async def _click(**extra) -> None:
    await ws_stream._handle_control({"type": "inject_input", "input_type": "click", "x_ratio": 0.5, **extra})


async def _viewer_queue() -> list:
    q: asyncio.Queue = asyncio.Queue(maxsize=10)
    ws_stream._stream().subscribers.append(q)
    try:
        ws_stream.publish_frame(b"live-page")
        task = asyncio.create_task(ws_stream._frame_pusher(q))
        await asyncio.sleep(0.25)
        task.cancel()
    finally:
        ws_stream._stream().subscribers.remove(q)
    return [q.get_nowait() for _ in range(q.qsize())]


async def test_another_runs_live_page_is_not_shown(screen) -> None:
    screen(manager=_manager(streaming=True), shared=_Exec(), own=_Exec())
    frames = await _viewer_queue()
    assert frames and set(frames) == {b"own"}


async def test_an_earlier_runs_page_on_the_shared_browser_is_not_shown(screen) -> None:
    shared = NativeBrowserExecutor()
    shared._sessions["run-a"] = SimpleNamespace()  # run-b has not opened its page yet
    screen(manager=_manager(streaming=True), shared=shared, own=shared)
    assert b"live-page" not in await _viewer_queue()


async def test_a_closing_runs_page_is_not_shown(screen) -> None:
    shared = NativeBrowserExecutor()
    shared._live_view_page = object()  # an earlier run's: its session is gone, its stream not yet stopped
    screen(manager=_manager(streaming=True), shared=shared, own=shared)
    assert b"live-page" not in await _viewer_queue()


async def test_the_live_page_is_shown_while_its_run_is_being_set_up(screen) -> None:
    shared = NativeBrowserExecutor()  # the first frame comes before the session is stored
    screen(manager=_manager(streaming=True), shared=shared, own=shared)
    assert await _viewer_queue() == [b"live-page"]


async def test_a_click_goes_to_the_run_on_screen_not_the_live_page(screen) -> None:
    manager, own = _manager(streaming=True), _Exec()
    screen(manager=manager, shared=_Exec(), own=own)
    await _click()
    manager.inject_input.assert_not_awaited()
    own.user_input.assert_awaited_once()
    assert own.user_input.await_args.args == ("run-b",)
    assert own.user_input.await_args.kwargs["x_ratio"] == 0.5


async def test_a_hidden_run_on_the_shared_browser_takes_clicks(screen) -> None:
    manager, shared = _manager(streaming=False), _Exec()
    events = screen(manager=manager, shared=shared)
    await _click()
    manager.inject_input.assert_not_awaited()
    shared.user_input.assert_awaited_once()
    assert not [e for e in events if e.get("error")]


async def test_tools_do_not_hide_the_shared_browser(screen) -> None:
    manager, shared = _manager(streaming=True), _Exec()
    events = screen(manager=manager, shared=shared, own=ToolExecutor(shared, ()))
    await _click()
    manager.inject_input.assert_awaited_once()
    assert not events


async def test_a_right_click_is_not_sent_as_a_left_click(screen) -> None:
    shared = _Exec()
    events = screen(manager=None, shared=shared)
    await _click(button="right")
    shared.user_input.assert_not_awaited()
    assert events[-1]["error"]


async def test_a_refused_click_on_the_runs_own_page_is_reported(screen) -> None:
    shared = _Exec()
    shared.user_input.side_effect = ValueError(NO_LIVE_PAGE_MESSAGE)
    events = screen(manager=None, shared=shared)
    await _click()
    assert events[-1]["error"] == NO_LIVE_PAGE_MESSAGE


async def test_a_desktop_run_takes_no_live_connection_click(screen) -> None:
    manager, desktop = _manager(streaming=True), _Exec()
    events = screen(manager=manager, shared=_Exec(), own=(wrapped := ToolExecutor(desktop, ())), desktop=wrapped)
    await _click()
    manager.inject_input.assert_not_awaited()
    desktop.user_input.assert_not_awaited()
    assert events[-1]["error"] == NO_LIVE_PAGE_MESSAGE


def _unmarked(monkeypatch: pytest.MonkeyPatch, **runs: tuple[str, bool]):
    """No run on screen, and the shared browser has these runs open as (status, in takeover)."""
    events: list[dict] = []
    manager, shared = _manager(streaming=True), NativeBrowserExecutor()
    records = {}
    for run_id, (status, in_takeover) in runs.items():
        shared._sessions[run_id] = SimpleNamespace()
        records[run_id] = SimpleNamespace(status=SimpleNamespace(value=status), in_takeover=in_takeover)
    loop = SimpleNamespace(run_store=SimpleNamespace(get_run=AsyncMock(side_effect=records.get)))
    stream = current_runtime().stream
    monkeypatch.setattr(current_runtime(), "browser_loop", loop)
    monkeypatch.setattr(stream, "browser_manager", manager)
    monkeypatch.setattr(stream, "browser_executor", shared)
    monkeypatch.setattr(stream, "active_loop", None)
    monkeypatch.setattr(stream, "active_run_id", None)
    monkeypatch.setattr(ws_stream, "publish_event", events.append)
    return manager, events


async def test_a_running_task_with_no_run_on_screen_takes_no_click(monkeypatch: pytest.MonkeyPatch) -> None:
    # KAN-616: e.g. approved or handed back after another run finished, which cleared the mark
    manager, events = _unmarked(monkeypatch, **{"run-a": ("running", False), "run-b": ("completed", False)})
    await _click()
    manager.inject_input.assert_not_awaited()
    assert events[-1]["error"] == "take control of the run first"


@pytest.mark.parametrize("state", [("waiting_for_user", False), ("running", True), ("completed", False)])
async def test_a_task_that_is_not_stepping_takes_the_click(monkeypatch: pytest.MonkeyPatch, state) -> None:
    manager, events = _unmarked(monkeypatch, **{"run-a": state})
    await _click()
    manager.inject_input.assert_awaited_once()
    assert not events
