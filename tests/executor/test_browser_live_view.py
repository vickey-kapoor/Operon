"""KAN-601: the live view shows the run's current page or nothing, and says so when input cannot reach it.
Fake pages and browsers only; the real-Chromium cases are in tests/browser/test_real_browser_lifecycle.py."""

from __future__ import annotations

import asyncio
from contextlib import ExitStack
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from operon.api import ws_stream
from operon.browser import manager as manager_mod
from operon.browser.manager import (
    NO_LIVE_PAGE_MESSAGE,
    BrowserManager,
    NoLivePageError,
    set_active_manager,
)
from operon.core.runtime import current_runtime
from operon.executor.browser_native import NativeBrowserExecutor, _BrowserSession
from operon.models.policy import ActionType, AgentAction


def _page(target: str) -> MagicMock:
    """A fake page whose CDP target id is ``target``."""
    page = MagicMock(name=target)
    page.target = target
    page.is_closed.return_value = False
    page.viewport_size = {"width": 800, "height": 600}
    page.mouse.click = AsyncMock()
    page.context.new_cdp_session = AsyncMock(return_value=AsyncMock(on=MagicMock()))
    return page


class _Browser:
    """A connected browser whose ``late`` pages show up only after ``looks`` listings."""

    def __init__(self, pages, late=(), looks: int = 0) -> None:
        self.pages, self.late, self.looks, self.alive = list(pages), list(late), looks, True

    def is_connected(self) -> bool:
        return self.alive

    @property
    def contexts(self):
        self.looks -= 1
        return [MagicMock(pages=self.pages + (self.late if self.looks < 0 else []))]


@pytest.fixture(autouse=True)
def fake_target_ids(monkeypatch):
    async def target_id(page):
        return page.target

    monkeypatch.setattr(manager_mod, "_target_id", target_id)
    monkeypatch.setattr(current_runtime(), "active_browser_manager", None)
    monkeypatch.setattr(current_runtime().stream, "browser_manager", None)
    monkeypatch.setattr(current_runtime().stream, "subscribers", [])


@pytest.fixture()
def executor(tmp_path):
    return NativeBrowserExecutor(artifact_dir=tmp_path, headless=True, record_video=False)


def _manager(browser: _Browser, page: MagicMock | None = None) -> BrowserManager:
    manager = BrowserManager()
    manager._browser = browser
    if page is not None:
        manager._page, manager._page_target = page, page.target
    return manager


def _run(executor, page, mode="observable", run_id="r1"):
    session = _BrowserSession.__new__(_BrowserSession)
    session.page = page
    session.context = MagicMock(pages=[page])
    session.profile_lock = None
    executor._run_mode[run_id] = mode
    executor._sessions[run_id] = session
    executor.set_current_run_id(run_id)
    return session


def test_a_manager_whose_browser_died_is_not_connected():
    old = _page("old")
    browser = _Browser([old])
    manager = _manager(browser, old)
    manager._latest_frame = b"frame"
    assert manager.is_connected and manager.latest_frame == b"frame"
    browser.alive = False
    assert not manager.is_connected
    assert manager.latest_frame is None


async def test_a_tab_the_connection_hears_of_late_is_still_followed():
    old, new = _page("old"), _page("new")
    manager = _manager(_Browser([old], late=[new], looks=3), old)
    assert await manager.follow_target("new", timeout_s=2.0) is True
    assert manager._page is new


async def test_a_tab_never_found_leaves_the_old_page_and_its_picture():
    old = _page("old")
    manager = _manager(_Browser([old]), old)
    await manager.start_screencast()
    manager._latest_frame = b"old frame"
    assert await manager.follow_target("new", timeout_s=0.1) is False
    assert manager._page is None and manager.latest_frame is None
    assert not manager._screencast_running


async def test_the_search_ends_when_the_caller_no_longer_wants_the_tab():
    manager = _manager(_Browser([_page("old")]))
    asked: list[int] = []

    def wanted() -> bool:
        asked.append(1)
        return len(asked) < 3

    async with asyncio.timeout(2):
        assert await manager.follow_target("new", timeout_s=60, wanted=wanted) is False
    assert len(asked) == 3


async def test_a_screencast_that_failed_to_start_can_be_started_again():
    page = _page("p")
    cdp = AsyncMock(on=MagicMock())
    cdp.send = AsyncMock(side_effect=RuntimeError("no object with guid page@1"))
    page.context.new_cdp_session = AsyncMock(return_value=cdp)
    manager = _manager(_Browser([page]), page)
    with pytest.raises(RuntimeError):
        await manager.start_screencast()
    assert not manager._screencast_running
    cdp.send = AsyncMock()
    await manager.start_screencast()
    assert manager._screencast_running


async def test_input_with_no_live_page_is_refused():
    manager = _manager(_Browser([]))
    with pytest.raises(NoLivePageError, match="nothing was sent"):
        await manager.inject_input(0.5, 0.5, "click")
    closed = _page("closed")
    closed.is_closed.return_value = True
    manager._page = closed
    with pytest.raises(NoLivePageError):
        await manager.inject_input(0.5, 0.5, "click")
    closed.mouse.click.assert_not_called()


@pytest.mark.parametrize("registered", [True, False])
async def test_the_stream_answers_input_it_could_not_send(registered):
    queue: asyncio.Queue = asyncio.Queue()
    current_runtime().stream.subscribers.append(queue)
    if registered:
        ws_stream.set_browser_manager(_manager(_Browser([])))
    with patch.object(ws_stream, "_active_run_in_takeover", AsyncMock(return_value=True)):
        await ws_stream._handle_control({"type": "inject_input", "input_type": "click"})
    assert queue.get_nowait() == {"type": "control_ack", "action": "inject_input", "error": NO_LIVE_PAGE_MESSAGE}


async def test_user_input_is_refused_while_the_picture_is_not_the_runs_page(executor):
    page = _page("run")
    _run(executor, page)
    view = _manager(_Browser([page]), page)
    await view.start_screencast()
    set_active_manager(view)
    with patch.object(executor, "_attach_live_view", new=AsyncMock()) as attach:
        with pytest.raises(ValueError, match="nothing was sent"):
            await executor.user_input("r1", input_type="click", x_ratio=0.5, y_ratio=0.5)
        await asyncio.gather(*executor._live_view_tasks)
    attach.assert_awaited_once()  # a new follow, so that trying again works
    page.mouse.click.assert_not_called()

    view._page = page  # the follow has put the picture on the page
    executor._live_view_page = page
    assert await executor.user_input("r1", input_type="click", x_ratio=0.5, y_ratio=0.5)
    page.mouse.click.assert_awaited_once()

    page.is_closed.return_value = True
    with pytest.raises(ValueError, match="nothing was sent"):
        await executor.user_input("r1", input_type="click")
    page.mouse.click.assert_awaited_once()


@pytest.mark.parametrize(("mode", "registered"), [("batch", True), ("observable", False)])
async def test_user_input_is_unchanged_without_a_cdp_picture(executor, mode, registered):
    page = _page("run")
    _run(executor, page, mode=mode)
    if registered:
        set_active_manager(_manager(_Browser([])))
    assert await executor.user_input("r1", input_type="click", x_ratio=0.5, y_ratio=0.5)
    page.mouse.click.assert_awaited_once()


async def test_a_click_that_opens_a_tab_does_not_wait_for_the_live_view(executor):
    first, new = _page("first"), _page("new")
    session = _run(executor, first)
    session.context.pages = [first, new]
    view = _manager(_Browser([first]), first)
    set_active_manager(view)
    release = asyncio.Event()
    started: list[object] = []

    async def stuck_attach(page, port, **_):
        started.append(page)
        await release.wait()

    with patch.object(executor, "_attach_live_view", new=stuck_attach):
        async with asyncio.timeout(2):
            await executor._follow_click_tabs(AgentAction(action_type=ActionType.CLICK, x=1, y=1), first, [first], False)
        assert view._page is None  # the old page was left at once
        release.set()
        await asyncio.gather(*executor._live_view_tasks)
    assert started == [new]


async def test_closing_the_run_during_a_follow_leaves_no_stream(executor):
    page = _page("run")
    session = _run(executor, page)
    session.context = AsyncMock()
    session.owns_context = True
    session.browser = session.playwright = session.video_dir = None
    view = _manager(_Browser([_page("other")]))  # the run's tab is never there
    set_active_manager(view)
    executor._follow_in_live_view_soon("r1", page)
    await asyncio.sleep(0.02)  # the follow is searching and holds the lock
    async with asyncio.timeout(1):  # far less than the search's own limit: a popped run ends it
        await executor.aclose_run("r1")
        await asyncio.gather(*executor._live_view_tasks)
    assert view._page is None and not view._screencast_running


async def test_a_dead_manager_is_replaced_and_a_failed_connect_leaves_none_registered(executor):
    page = _page("run")
    dead = _manager(_Browser([]))
    dead._browser.alive = False
    set_active_manager(dead)
    ws_stream.set_browser_manager(dead)
    with patch.object(BrowserManager, "connect", new=AsyncMock(side_effect=OSError("refused"))) as connect:
        await executor._attach_live_view(page, 9222)
    connect.assert_awaited_once()
    assert current_runtime().active_browser_manager is None and current_runtime().stream.browser_manager is None


@pytest.mark.parametrize("failing", ["target id", "screencast"])
async def test_a_tab_still_being_set_up_is_tried_again(executor, failing):
    page = _page("run")
    view = _manager(_Browser([page]))
    set_active_manager(view)
    calls: list[int] = []

    async def fails_once(*_, **__):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("no object with guid page@1")
        return "run"

    with ExitStack() as patches:
        if failing == "target id":
            patches.enter_context(patch.object(manager_mod, "_target_id", new=fails_once))
        else:
            patches.enter_context(patch.object(view, "start_screencast", new=fails_once))
        await executor._attach_live_view(page, 9222)
    assert len(calls) >= 2
    assert view._page is page and executor._live_view_page is page


async def test_a_page_that_cannot_be_shown_stops_the_picture_with_one_warning(executor, caplog):
    old, page = _page("old"), _page("run")
    view = _manager(_Browser([old]), old)
    await view.start_screencast()
    set_active_manager(view)
    async with asyncio.timeout(3):
        await executor._attach_live_view(page, 9222, wait_s=0.1)
    assert view._page is None and not view._screencast_running
    assert executor._live_view_page is None
    assert caplog.text.count("The live picture is stopped") == 1


@pytest.mark.parametrize("lost", ["connection", "screencast", "page"])
async def test_user_input_is_refused_when_the_picture_of_the_runs_page_is_frozen(executor, lost):
    page = _page("run")
    _run(executor, page)
    browser = _Browser([page])
    view = _manager(browser, page)
    await view.start_screencast()
    set_active_manager(view)
    executor._live_view_page = page
    if lost == "connection":
        browser.alive = False
    elif lost == "screencast":
        await view.stop_screencast()
    else:
        view.leave_page()
    with patch.object(executor, "_attach_live_view", new=AsyncMock()) as attach:
        with pytest.raises(ValueError, match="nothing was sent"):
            await executor.user_input("r1", input_type="click")
        assert view._page is None  # not "already there": the old picture is dropped
        await asyncio.gather(*executor._live_view_tasks)
    attach.assert_awaited_once()  # the follow that reconnects
    page.mouse.click.assert_not_called()


@pytest.mark.parametrize("desktop_or_parallel_has_refollow", [True, False])
async def test_the_stream_never_types_into_another_runs_page(monkeypatch, desktop_or_parallel_has_refollow):
    queue: asyncio.Queue = asyncio.Queue()
    current_runtime().stream.subscribers.append(queue)
    shown = _page("other run")
    view = _manager(_Browser([shown]), shown)
    # An executor of its own with no open page: the input goes to it alone (KAN-614).
    own = MagicMock(user_input=AsyncMock(return_value=False)) if desktop_or_parallel_has_refollow else object()
    monkeypatch.setattr(current_runtime().stream, "browser_manager", view)
    monkeypatch.setattr(current_runtime().stream, "browser_executor", MagicMock())
    monkeypatch.setattr(current_runtime().stream, "active_loop", MagicMock(executor=own))
    monkeypatch.setattr(current_runtime().stream, "active_run_id", "mine")
    with patch.object(ws_stream, "_active_run_in_takeover", AsyncMock(return_value=True)):
        await ws_stream._handle_control({"type": "inject_input", "input_type": "click"})
    assert queue.get_nowait()["error"] == NO_LIVE_PAGE_MESSAGE
    shown.mouse.click.assert_not_called()
    if desktop_or_parallel_has_refollow:
        own.refollow_live_view.assert_called_once_with("mine")


@pytest.mark.parametrize("has_own_loop", [True, False])
async def test_a_refused_stream_input_looks_for_the_runs_page_again(executor, monkeypatch, has_own_loop):
    page = _page("run")
    _run(executor, page)
    view = _manager(_Browser([page]))  # on no page
    set_active_manager(view)
    monkeypatch.setattr(current_runtime().stream, "browser_manager", view)
    monkeypatch.setattr(current_runtime().stream, "browser_executor", executor)
    monkeypatch.setattr(current_runtime().stream, "active_loop", MagicMock(executor=executor) if has_own_loop else None)
    monkeypatch.setattr(current_runtime().stream, "active_run_id", "r1")
    with patch.object(ws_stream, "_active_run_in_takeover", AsyncMock(return_value=True)), \
         patch.object(executor, "_attach_live_view", new=AsyncMock()) as attach:
        await ws_stream._handle_control({"type": "inject_input", "input_type": "click"})
        await asyncio.gather(*executor._live_view_tasks)
    attach.assert_awaited_once()
    assert attach.await_args.args == (page, 9222)
