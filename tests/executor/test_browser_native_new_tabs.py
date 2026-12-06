"""KAN-314: a held-key click that opens a tab or window is handled as a person's browser does.

Chromium adds the page a ctrl-, shift- or ctrl+shift-click opens shortly after ``mouse.click()``
returns and sends no popup event for it. The fakes here add the page the same way, a little after
the click, so these tests fail on code that only looks right after the click."""

from __future__ import annotations

import asyncio
import os
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from operon.executor import browser_native
from operon.models.policy import ActionType, AgentAction

RUN = "tabs"


def _page(name: str) -> MagicMock:
    page = MagicMock(name=name)
    page.url = f"http://example.test/{name}"
    page.closed = False
    page.is_closed = lambda: page.closed
    page.handlers = {}
    page.on = lambda event, fn: page.handlers.setdefault(event, fn)
    page.wait_for_load_state = AsyncMock()
    page.keyboard = SimpleNamespace(down=AsyncMock(), up=AsyncMock(), press=AsyncMock())
    return page


@pytest.fixture()
def executor(tmp_path):
    os.environ["OPERON_TEST_SAFE_MODE"] = "true"
    ex = browser_native.NativeBrowserExecutor(artifact_dir=tmp_path, headless=True, post_action_delay=0)
    ex._capture_after = AsyncMock(return_value=None)
    ex.settle_now = AsyncMock()
    ex.set_current_run_id(RUN)
    return ex


def _session(executor, page, *, opens: MagicMock | None = None, delay: float = 0.03):
    """A run whose page, when clicked, opens ``opens`` ``delay`` seconds after the click returns."""
    session = browser_native._BrowserSession(
        playwright=None, browser=None, context=SimpleNamespace(pages=[page]), page=page
    )
    executor._sessions[RUN] = session
    executor._attach_page_listeners(page, RUN)

    async def click(*_args, **_kwargs):
        if opens is not None:
            asyncio.get_running_loop().call_later(delay, session.context.pages.append, opens)

    page.mouse = SimpleNamespace(click=AsyncMock(side_effect=click), move=AsyncMock())
    return session


def _click(*keys: str, at: ActionType = ActionType.CLICK) -> AgentAction:
    return AgentAction(action_type=at, x=10, y=10, modifiers=list(keys) or None)


@pytest.fixture()
def not_mac(monkeypatch):
    monkeypatch.setattr(browser_native.sys, "platform", "linux")


async def test_a_ctrl_click_leaves_a_background_tab_and_tells_the_model(executor, not_mac):
    page, tab = _page("page"), _page("tab")
    session = _session(executor, page, opens=tab)

    result = await executor.execute(_click("ctrl"))

    assert result.success, result.detail
    assert session.page is page
    assert tab in session.context.pages
    assert "background tab" in result.detail
    note = executor.pop_change_note()
    assert note is not None and "new background tab" in note and "holding ctrl" in note
    assert executor.pop_change_note() is None  # told once


@pytest.mark.parametrize("keys", [("shift",), ("ctrl", "shift")])
async def test_a_shift_or_ctrl_shift_click_moves_to_the_new_page(executor, not_mac, keys):
    page, tab = _page("page"), _page("tab")
    session = _session(executor, page, opens=tab)

    result = await executor.execute(_click(*keys))

    assert result.success, result.detail
    assert session.page is tab
    note = executor.pop_change_note()
    assert note is not None and "the screen now shows it" in note


async def test_a_held_key_double_click_that_opens_a_window_is_followed(executor, not_mac):
    page, tab = _page("page"), _page("tab")
    session = _session(executor, page, opens=tab)

    result = await executor.execute(_click("shift", at=ActionType.DOUBLE_CLICK))

    assert result.success, result.detail
    assert session.page is tab


async def test_a_shift_click_that_opens_nothing_reports_nothing_and_waits_briefly(executor, not_mac):
    page = _page("page")
    session = _session(executor, page)

    started = time.monotonic()
    result = await executor.execute(_click("shift"))
    elapsed = time.monotonic() - started

    assert result.success
    assert session.page is page
    assert "tab" not in result.detail
    assert executor.pop_change_note() is None
    assert elapsed < browser_native._NEW_PAGE_WAIT_S + 1.0


async def test_a_plain_click_never_takes_an_older_background_tab(executor, not_mac):
    page, background = _page("page"), _page("background")
    session = _session(executor, page)
    session.context.pages.append(background)  # left by an earlier ctrl-click

    result = await executor.execute(_click())

    assert result.success
    assert session.page is page


async def test_a_plain_click_still_follows_a_tab_it_opened_at_once(executor, not_mac):
    page, background, popup = _page("page"), _page("background"), _page("popup")
    session = _session(executor, page)
    session.context.pages.append(background)

    async def click(*_args, **_kwargs):
        session.context.pages.append(popup)

    page.mouse.click = AsyncMock(side_effect=click)

    await executor.execute(_click())

    assert session.page is popup


async def test_a_ctrl_click_on_a_mac_is_not_a_background_click(executor, monkeypatch):
    """Command opens a background tab on a Mac; a ctrl-click there is a right-click."""
    monkeypatch.setattr(browser_native.sys, "platform", "darwin")
    page, tab = _page("page"), _page("tab")
    session = _session(executor, page, opens=tab)

    await executor.execute(_click("ctrl"))
    assert session.page is tab  # not held back as a background tab

    page2, tab2 = _page("page2"), _page("tab2")
    session = _session(executor, page2, opens=tab2)
    result = await executor.execute(_click("cmd"))
    assert session.page is page2
    assert "background tab" in result.detail


def test_the_new_tab_key_is_command_on_a_mac_and_control_elsewhere(monkeypatch):
    monkeypatch.setattr(browser_native.sys, "platform", "darwin")
    assert browser_native._new_tab_key() == "Meta"
    assert browser_native._opens_background_tab(_click("cmd")) is True
    assert browser_native._opens_background_tab(_click("ctrl")) is False
    monkeypatch.setattr(browser_native.sys, "platform", "win32")
    assert browser_native._new_tab_key() == "Control"
    assert browser_native._opens_background_tab(_click("ctrl")) is True
    assert browser_native._opens_background_tab(_click("ctrl", "shift")) is False
    assert browser_native._opens_background_tab(_click("shift")) is False
    assert browser_native._opens_background_tab(_click("win")) is False


async def test_a_popup_event_from_a_ctrl_click_is_not_adopted(executor, not_mac):
    page, tab = _page("page"), _page("tab")
    session = _session(executor, page)

    async def click(*_args, **_kwargs):
        session.context.pages.append(tab)
        page.handlers["popup"](tab)  # a popup event during the click

    page.mouse.click = AsyncMock(side_effect=click)

    await executor.execute(_click("ctrl"))

    assert session.page is page
    # Even if it fires late, after the click returned, it is not adopted while that click is the last action.
    page.handlers["popup"](tab)
    assert session.page is page


async def test_a_popup_after_the_next_action_starts_is_adopted_again(executor, not_mac):
    page, tab, popup = _page("page"), _page("tab"), _page("popup")
    session = _session(executor, page, opens=tab)
    await executor.execute(_click("ctrl"))

    await executor.execute(AgentAction(action_type=ActionType.WAIT, wait_ms=1))
    page.handlers["popup"](popup)

    assert session.page is popup


async def test_a_page_found_twice_gets_one_set_of_listeners(executor, not_mac):
    page, tab = _page("page"), _page("tab")
    tab.on = MagicMock()
    session = _session(executor, page)

    async def click(*_args, **_kwargs):
        session.context.pages.append(tab)
        page.handlers["popup"](tab)

    page.mouse.click = AsyncMock(side_effect=click)

    await executor.execute(_click("shift"))

    assert session.page is tab
    dialog_handlers = [c for c in tab.on.call_args_list if c.args[0] == "dialog"]
    assert len(dialog_handlers) == 1


async def test_a_tab_the_run_moved_to_returns_to_the_clicked_page_when_it_closes(executor, not_mac):
    page, tab = _page("page"), _page("tab")
    session = _session(executor, page, opens=tab)
    await executor.execute(_click("shift"))
    assert session.page is tab

    tab.closed = True
    session.context.pages.remove(tab)
    tab.handlers["close"](tab)

    assert session.page is page


async def test_tab_notes_belong_to_their_run(executor, not_mac):
    page, tab = _page("page"), _page("tab")
    _session(executor, page, opens=tab)
    await executor.execute(_click("ctrl"))

    executor._forget_run_dialogs(RUN)  # the run's session closed

    assert executor.pop_change_note() is None


@pytest.mark.parametrize("wrap_in_tools", [False, True])
async def test_the_loop_hands_the_tab_note_to_the_model(executor, not_mac, wrap_in_tools):
    """The note rides the change-note path every browser backend already reads (AgentLoop
    ``_pass_on_change_note``), with or without the tools wrapper around the executor."""
    from operon.agent.loop import AgentLoop
    from operon.executor.tools import ToolExecutor

    page, tab = _page("page"), _page("tab")
    _session(executor, page, opens=tab)
    await executor.execute(_click("ctrl"))

    loop = AgentLoop.__new__(AgentLoop)
    loop.executor = ToolExecutor(executor, ()) if wrap_in_tools else executor
    loop.perception_service = MagicMock()
    loop._pass_on_change_note(SimpleNamespace(run_id=RUN))

    hints, = loop.perception_service.add_advisory_hints.call_args.args
    assert len(hints) == 1 and "new background tab" in hints[0]
    assert loop.perception_service.add_advisory_hints.call_args.kwargs == {"source": "change_note", "run_id": RUN}


@pytest.mark.parametrize("person", ["takeover", "input"])
async def test_the_persons_popup_after_a_ctrl_click_is_followed(executor, not_mac, person):
    """Codex on #426: the background flag must not outlive the ctrl-click into the person's own input."""
    page, tab, popup = _page("page"), _page("tab"), _page("popup")
    session = _session(executor, page, opens=tab)
    await executor.execute(_click("ctrl"))
    session.background_click = True  # as if the person acted while the click was still being handled

    if person == "takeover":
        executor.set_person_driving(RUN, True)
    else:
        executor._user_input = AsyncMock(return_value=True)
        await executor.user_input(RUN, input_type="click", x_ratio=0.1, y_ratio=0.1)
    page.handlers["popup"](popup)

    assert session.page is popup


async def test_the_background_flag_ends_with_the_click(executor, not_mac):
    page, tab, popup = _page("page"), _page("tab"), _page("popup")
    session = _session(executor, page, opens=tab)
    await executor.execute(_click("ctrl"))

    assert session.background_click is False
    page.handlers["popup"](popup)  # a real popup the page opens later, before the next action
    assert session.page is popup


async def test_a_late_popup_event_for_the_background_tab_is_still_not_adopted(executor, not_mac):
    page, tab = _page("page"), _page("tab")
    session = _session(executor, page, opens=tab)
    await executor.execute(_click("ctrl"))

    page.handlers["popup"](tab)

    assert session.page is page


async def test_a_dialog_in_a_background_tab_is_cancelled_quietly(executor, not_mac):
    page, tab = _page("page"), _page("tab")
    _session(executor, page, opens=tab)
    await executor.execute(_click("ctrl"))
    dialog = SimpleNamespace(type="confirm", message="Leave?", accept=AsyncMock(), dismiss=AsyncMock())

    await tab.handlers["dialog"](dialog)

    dialog.dismiss.assert_awaited_once()
    dialog.accept.assert_not_called()
    assert executor._dialog_pending() is False


async def test_a_dialog_on_a_followed_tab_still_goes_to_the_gate(executor, not_mac):
    page, tab = _page("page"), _page("tab")
    _session(executor, page, opens=tab)
    await executor.execute(_click("shift"))
    dialog = SimpleNamespace(type="confirm", message="Leave?", accept=AsyncMock(), dismiss=AsyncMock())

    await tab.handlers["dialog"](dialog)

    assert executor._dialog_pending() is True


async def test_a_held_key_double_click_that_opens_two_tabs_wires_both(executor, not_mac):
    page, first, second = _page("page"), _page("first"), _page("second")
    session = _session(executor, page)

    async def click(*_args, **_kwargs):
        session.context.pages.extend([first, second])

    page.mouse.click = AsyncMock(side_effect=click)

    result = await executor.execute(_click("ctrl", at=ActionType.DOUBLE_CLICK))

    assert session.page is page
    assert "2 new background tabs" in result.detail
    assert "dialog" in first.handlers and "dialog" in second.handlers


async def test_a_popup_that_closes_while_loading_leaves_the_run_on_the_clicked_page(executor, not_mac):
    """Round-2 verifier: a self-closing popup (OAuth, payment) must not pull the run back onto it."""
    page, background, popup = _page("page"), _page("background"), _page("popup")
    session = _session(executor, page, opens=background)
    await executor.execute(_click("ctrl"))  # leaves a background tab
    executor.pop_change_note()

    async def closes_while_loading(*_args, **_kwargs):
        popup.closed = True
        session.context.pages.remove(popup)
        popup.handlers["close"](popup)

    popup.wait_for_load_state = AsyncMock(side_effect=closes_while_loading)

    async def click(*_args, **_kwargs):
        session.context.pages.append(popup)
        page.handlers["popup"](popup)

    page.mouse.click = AsyncMock(side_effect=click)

    result = await executor.execute(_click("shift"))

    assert session.page is page
    assert "tab" not in result.detail
    assert executor.pop_change_note() is None


async def test_when_the_run_page_closes_a_background_tab_is_the_last_choice(executor, not_mac):
    page, other, background = _page("page"), _page("other"), _page("background")
    session = _session(executor, page)
    session.context.pages.append(other)
    session.context.pages.append(background)
    executor._background_pages.add(background)

    assert executor._open_page_after_close(session) is other
    session.context.pages.remove(other)
    assert executor._open_page_after_close(session) is background  # still better than no page


async def test_a_popup_from_a_background_tab_is_background_too(executor, not_mac):
    page, tab, grandchild = _page("page"), _page("tab"), _page("grandchild")
    session = _session(executor, page, opens=tab)
    await executor.execute(_click("ctrl"))

    tab.handlers["popup"](grandchild)
    dialog = SimpleNamespace(type="confirm", message="Stay?", accept=AsyncMock(), dismiss=AsyncMock())
    await grandchild.handlers["dialog"](dialog)

    assert session.page is page
    dialog.dismiss.assert_awaited_once()
    assert executor._dialog_pending() is False


async def test_a_background_tab_the_run_falls_back_to_is_followed_like_any_page(executor, not_mac):
    """Codex round 3: once the run is on a former background tab, that tab's popups are followed."""
    page, background, popup = _page("page"), _page("background"), _page("popup")
    session = _session(executor, page, opens=background)
    await executor.execute(_click("ctrl"))

    page.closed = True
    session.context.pages.remove(page)
    page.handlers["close"](page)
    assert session.page is background

    executor.set_person_driving(RUN, True)
    background.handlers["popup"](popup)  # the person's own OAuth popup

    assert session.page is popup


@pytest.mark.parametrize("keys", [("shift",), ("ctrl",)])
async def test_a_popup_from_a_background_tab_during_a_held_key_click_wait_is_not_this_clicks(executor, not_mac, keys):
    page, background, its_popup = _page("page"), _page("background"), _page("its_popup")
    session = _session(executor, page, opens=background)
    await executor.execute(_click("ctrl"))
    executor.pop_change_note()

    async def click(*_args, **_kwargs):  # a shift-click that opens nothing; the background tab opens a popup
        asyncio.get_running_loop().call_later(0.03, session.context.pages.append, its_popup)
        background.handlers["popup"](its_popup)

    page.mouse.click = AsyncMock(side_effect=click)

    result = await executor.execute(_click(*keys))

    assert session.page is page
    assert "tab" not in result.detail
    assert executor.pop_change_note() is None


async def test_a_popup_closing_during_the_after_screenshot_does_not_fail_the_click(executor, not_mac):
    """Round-3 verifier (on main too): a plain click's popup that closes itself mid-capture."""
    page, popup = _page("page"), _page("popup")
    session = _session(executor, page)
    session.page = popup  # the popup event already moved the run there

    calls = []

    async def capture():
        calls.append(session.page)
        if len(calls) == 1:
            popup.closed = True  # closes while being captured
            session.context.pages.append(popup)
            raise RuntimeError("Page.screenshot: Target page, context or browser has been closed")
        return SimpleNamespace(artifact_path="after.png")

    executor.capture = capture

    assert await browser_native.NativeBrowserExecutor._capture_after(executor) == "after.png"
    assert len(calls) == 2


async def test_a_capture_error_on_an_open_page_still_fails(executor, not_mac):
    page = _page("page")
    _session(executor, page)

    async def capture():
        raise RuntimeError("disk full")

    executor.capture = capture

    with pytest.raises(RuntimeError, match="disk full"):
        await browser_native.NativeBrowserExecutor._capture_after(executor)


async def test_a_followed_tab_another_page_opened_returns_to_that_page_when_it_closes(executor, not_mac):
    page, other, tab = _page("page"), _page("other"), _page("tab")
    session = _session(executor, page, opens=tab)
    session.context.pages.append(other)
    executor._attach_page_listeners(other, RUN, opener=page)
    tab.opener = AsyncMock(return_value=other)  # the browser knows another page opened it
    await executor.execute(_click("shift"))
    assert session.page is tab

    tab.closed = True
    session.context.pages.remove(tab)
    tab.handlers["close"](tab)

    assert session.page is other


async def test_a_ctrl_click_clears_its_own_runs_flag_when_another_run_becomes_current(executor, not_mac):
    page, tab = _page("page"), _page("tab")
    session = _session(executor, page, opens=tab)
    other = browser_native._BrowserSession(
        playwright=None, browser=None, context=SimpleNamespace(pages=[_page("other")]), page=None
    )
    other.background_click = True  # marks whether this click touched the other run's flag
    executor._sessions["other-run"] = other
    clicked = page.mouse.click.side_effect

    async def click_then_switch(*args, **kwargs):
        await clicked(*args, **kwargs)
        executor.set_current_run_id("other-run")  # the API moves on to another run during the wait

    page.mouse.click = AsyncMock(side_effect=click_then_switch)

    await executor.execute(_click("ctrl"))

    assert session.background_click is False
    assert other.background_click is True
    assert session.page is page
    executor.set_current_run_id(RUN)
    assert "background tab" in (executor.pop_change_note() or "")


async def test_the_settle_wait_counts_toward_the_new_page_wait(executor, not_mac, monkeypatch):
    """Picking list rows with ctrl-clicks opens nothing: each click must not pay the settle wait
    and the whole page wait one after the other."""
    # Long waits so the gap is wide: the old order sleeps >= 3.0 s (fixed sleeps, so never less); now
    # about 1.5 s (local runs: 0.00-0.03 s over). The limit sits 0.75 s from each, over 20 times the overhead.
    monkeypatch.setattr(browser_native, "_NEW_PAGE_WAIT_S", 1.5)
    settle_s = 1.5

    async def settle(*_args, **_kwargs):
        await asyncio.sleep(settle_s)

    executor.settle_now = AsyncMock(side_effect=settle)
    page = _page("page")
    session = _session(executor, page)

    started = time.monotonic()
    result = await executor.execute(_click("ctrl"))
    elapsed = time.monotonic() - started

    assert result.success
    assert session.page is page
    assert executor.pop_change_note() is None
    assert elapsed < settle_s + 0.75


async def test_a_new_page_found_after_the_settle_wait_is_settled_before_the_screenshot(executor, not_mac):
    page, tab = _page("page"), _page("tab")
    session = _session(executor, page, opens=tab)

    await executor.execute(_click("shift"))

    assert session.page is tab
    assert executor.settle_now.await_count == 2  # once for the click, once for the page it moved to
    assert executor._capture_after.await_count == 1


async def test_a_ctrl_click_settles_once(executor, not_mac):
    page, tab = _page("page"), _page("tab")
    _session(executor, page, opens=tab)

    await executor.execute(_click("ctrl"))

    assert executor.settle_now.await_count == 1


async def test_a_dialog_from_a_ctrl_clicks_popup_during_the_page_wait_is_cancelled_quietly(executor, not_mac):
    page, tab = _page("page"), _page("tab")
    session = _session(executor, page)
    dialog = SimpleNamespace(type="confirm", message="Leave?", accept=AsyncMock(), dismiss=AsyncMock())

    async def click(*_args, **_kwargs):  # a script opens the tab: it comes with a popup event
        session.context.pages.append(tab)
        page.handlers["popup"](tab)

    async def settle(*_args, **_kwargs):  # the new tab asks something before the click is handled
        await tab.handlers["dialog"](dialog)

    page.mouse.click = AsyncMock(side_effect=click)
    executor.settle_now = AsyncMock(side_effect=settle)

    await executor.execute(_click("ctrl"))

    dialog.dismiss.assert_awaited_once()
    assert executor._dialog_pending() is False
    assert session.page is page
    assert "new background tab" in (executor.pop_change_note() or "")


async def test_a_popup_event_that_moves_the_run_during_the_settle_gets_its_own_settle(executor, not_mac):
    page, window = _page("page"), _page("window")
    session = _session(executor, page)
    page.mouse.click = AsyncMock()
    calls = []

    async def settle(*_args, **_kwargs):
        calls.append(session.page)
        if len(calls) == 1:  # the shift-click's window arrives with a popup event during the settle
            session.context.pages.append(window)
            page.handlers["popup"](window)

    executor.settle_now = AsyncMock(side_effect=settle)

    await executor.execute(_click("shift"))

    assert session.page is window
    assert calls == [page, window]


@pytest.mark.parametrize("fails", ["settle", "follow"])
async def test_the_background_flag_is_cleared_when_the_wait_fails(executor, not_mac, fails):
    page, tab = _page("page"), _page("tab")
    session = _session(executor, page, opens=tab)
    if fails == "settle":
        executor.settle_now = AsyncMock(side_effect=RuntimeError("settle broke"))
    else:
        executor._follow_click_tabs = AsyncMock(side_effect=RuntimeError("follow broke"))

    result = await executor.execute(_click("ctrl"))

    assert result.success is False
    assert session.background_click is False


async def test_a_ctrl_clicks_tab_the_run_moved_to_after_the_person_acted_is_not_background(executor, not_mac):
    page, tab = _page("page"), _page("tab")
    session = _session(executor, page)

    async def click(*_args, **_kwargs):
        session.context.pages.append(tab)

    async def settle(*_args, **_kwargs):  # the person clicks in the live view, then the tab's popup event comes
        executor._clear_background_click(RUN)
        page.handlers["popup"](tab)

    page.mouse.click = AsyncMock(side_effect=click)
    executor.settle_now = AsyncMock(side_effect=settle)

    await executor.execute(_click("ctrl"))

    assert session.page is tab
    assert tab not in executor._background_pages
    note = executor.pop_change_note() or ""
    assert "the screen now shows it" in note and "background" not in note


async def test_a_script_popup_after_a_ctrl_clicks_page_wait_is_followed(executor, not_mac, monkeypatch):
    """A slow page opens a sign-in popup by script after the click's page wait: it is the page's own popup."""
    monkeypatch.setattr(browser_native, "_NEW_PAGE_WAIT_S", 0.05)
    page, popup = _page("page"), _page("popup")
    session = _session(executor, page)

    async def settle(*_args, **_kwargs):
        await asyncio.sleep(0.15)  # well past the page wait, the click still being handled
        session.context.pages.append(popup)
        page.handlers["popup"](popup)

    executor.settle_now = AsyncMock(side_effect=settle)

    await executor.execute(_click("ctrl"))

    assert session.page is popup
    assert popup not in executor._background_pages
    note = executor.pop_change_note() or ""
    assert "background" not in note
    assert "the screen now shows it" in note  # what the model is told matches the screen


async def test_a_page_with_no_listeners_gets_them_when_the_run_falls_back_to_it(executor, not_mac):
    page, late = _page("page"), _page("late")  # late: came after its click's wait, never wired
    session = _session(executor, page)
    session.context.pages.append(late)

    page.closed = True
    session.context.pages.remove(page)
    page.handlers["close"](page)

    assert session.page is late
    assert {"dialog", "popup", "close"} <= set(late.handlers)


async def test_the_person_s_popup_during_a_shift_click_wait_is_not_claimed_for_the_click(executor, not_mac):
    page, window, theirs = _page("page"), _page("window"), _page("theirs")
    session = _session(executor, page, opens=window)

    async def settle(*_args, **_kwargs):  # the person clicks in the live view and opens a popup
        executor._clear_background_click(RUN)
        session.context.pages.append(theirs)
        page.handlers["popup"](theirs)

    executor.settle_now = AsyncMock(side_effect=settle)

    await executor.execute(_click("shift"))

    note = executor.pop_change_note() or ""
    assert "person" in note and "The click holding shift" not in note


async def test_when_one_of_two_new_pages_closes_while_loading_the_run_takes_the_other(executor, not_mac):
    page, first, second = _page("page"), _page("first"), _page("second")
    session = _session(executor, page)

    async def click(*_args, **_kwargs):
        session.context.pages.extend([first, second])

    async def closes_while_loading(*_args, **_kwargs):
        second.closed = True
        session.context.pages.remove(second)

    page.mouse.click = AsyncMock(side_effect=click)
    second.wait_for_load_state = AsyncMock(side_effect=closes_while_loading)

    result = await executor.execute(_click("shift", at=ActionType.DOUBLE_CLICK))

    assert session.page is first
    assert "opened a new tab or window, and the screen now shows it" in result.detail


async def test_a_ctrl_click_held_up_by_a_busy_page_still_keeps_its_tab_in_the_background(executor, not_mac, monkeypatch):
    """A busy page holds mouse.click() longer than the page wait; the tab's popup event comes after."""
    # The popup comes 0.02 s after the click returns, 0.48 s inside the 0.5 s window; the click
    # itself takes three times the window, so a window counted from the press has long closed.
    monkeypatch.setattr(browser_native, "_NEW_PAGE_WAIT_S", 0.5)
    page, tab = _page("page"), _page("tab")
    session = _session(executor, page)

    async def slow_click(*_args, **_kwargs):
        await asyncio.sleep(1.5)

        def opens():
            session.context.pages.append(tab)
            page.handlers["popup"](tab)

        asyncio.get_running_loop().call_later(0.02, opens)

    page.mouse.click = AsyncMock(side_effect=slow_click)

    await executor.execute(_click("ctrl"))

    assert session.page is page
    assert tab in executor._background_pages
    assert "new background tab" in (executor.pop_change_note() or "")


async def test_a_plain_clicks_popup_gets_a_note_only_when_the_person_also_acted(executor, not_mac):
    page, popup = _page("page"), _page("popup")
    session = _session(executor, page)

    async def click(*_args, **_kwargs):  # the person sends input while the click runs; a popup opens
        executor._clear_background_click(RUN)
        session.context.pages.append(popup)
        page.handlers["popup"](popup)

    page.mouse.click = AsyncMock(side_effect=click)

    await executor.execute(_click())

    assert session.page is popup
    assert "while the person was also acting" in (executor.pop_change_note() or "")

    plain, its_popup = _page("plain"), _page("its_popup")
    session = _session(executor, plain)

    async def plain_click(*_args, **_kwargs):  # the same popup, the person not acting: no note, as before
        session.context.pages.append(its_popup)
        plain.handlers["popup"](its_popup)

    plain.mouse.click = AsyncMock(side_effect=plain_click)

    await executor.execute(_click())

    assert session.page is its_popup
    assert executor.pop_change_note() is None


@pytest.mark.parametrize("keys", [("shift",), ("ctrl",)])
async def test_a_page_that_comes_after_the_wait_is_a_background_tab_and_the_model_is_told(executor, not_mac, monkeypatch, keys):
    """A slower platform adds the page after the page wait, with no popup event. The page comes
    0.55 s after the 0.05 s wait ends and is looked for 0.3 s after it comes: wide margins both ways."""
    monkeypatch.setattr(browser_native, "_NEW_PAGE_WAIT_S", 0.05)
    page, late = _page("page"), _page("late")
    session = _session(executor, page, opens=late, delay=0.6)

    result = await executor.execute(_click(*keys))
    assert result.success and "tab" not in result.detail
    await asyncio.sleep(0.9)  # the page arrives

    note = executor.pop_change_note() or ""
    assert "after a delay, left in the background" in note
    assert session.page is page
    assert late in executor._background_pages
    assert {"dialog", "popup", "close"} <= set(late.handlers)


async def test_a_late_page_is_not_claimed_for_the_next_click(executor, not_mac, monkeypatch):
    monkeypatch.setattr(browser_native, "_NEW_PAGE_WAIT_S", 0.05)
    page, late = _page("page"), _page("late")
    session = _session(executor, page, opens=late, delay=0.6)
    await executor.execute(_click("shift"))
    await asyncio.sleep(0.9)
    page.mouse.click = AsyncMock()  # the next click opens nothing

    result = await executor.execute(_click("shift"))

    assert session.page is page
    assert "tab" not in result.detail
    assert "after a delay" in (executor.pop_change_note() or "")  # told once, about the earlier click
    assert executor.pop_change_note() is None


async def test_a_late_page_after_the_watch_or_after_the_person_acted_gets_no_note(executor, not_mac, monkeypatch):
    monkeypatch.setattr(browser_native, "_NEW_PAGE_WAIT_S", 0.05)
    monkeypatch.setattr(browser_native, "_LATE_PAGE_WATCH_S", 0.1)
    page, late = _page("page"), _page("late")
    session = _session(executor, page, opens=late, delay=0.6)  # 0.5 s after the 0.1 s watch ends
    await executor.execute(_click("shift"))
    await asyncio.sleep(0.9)
    assert executor.pop_change_note() is None
    assert late not in executor._background_pages

    monkeypatch.setattr(browser_native, "_LATE_PAGE_WATCH_S", 5.0)
    page2, theirs = _page("page2"), _page("theirs")
    session = _session(executor, page2, opens=theirs, delay=0.6)
    await executor.execute(_click("shift"))
    executor._clear_background_click(RUN)  # the person acts; the late page may be theirs
    await asyncio.sleep(0.9)
    assert executor.pop_change_note() is None
    assert session.page is page2


@pytest.mark.parametrize("next_step", ["note_check", "next_click"])
async def test_the_late_page_watch_survives_a_note_check_before_the_page_comes(executor, not_mac, monkeypatch, next_step):
    """The loop asks for notes right after the click returns, before a late page exists (Codex,
    verifier); the page comes while the model thinks, and the next note or next action finds it."""
    monkeypatch.setattr(browser_native, "_NEW_PAGE_WAIT_S", 0.05)
    page, late = _page("page"), _page("late")
    session = _session(executor, page, opens=late, delay=0.6)
    await executor.execute(_click("ctrl"))

    assert executor.pop_change_note() is None  # the page is not there yet
    await asyncio.sleep(0.9)
    if next_step == "next_click":
        page.mouse.click = AsyncMock()
        await executor.execute(_click())

    assert "after a delay, left in the background" in (executor.pop_change_note() or "")
    assert late in executor._background_pages
    assert session.late_watch is None


async def test_a_popup_the_new_page_opens_during_its_load_wait_keeps_the_run(executor, not_mac):
    """The click's popup opens its own popup while loading; the run follows it and stays there (Codex)."""
    page, first, child = _page("page"), _page("first"), _page("child")
    session = _session(executor, page)

    async def click(*_args, **_kwargs):  # the popup comes with a popup event, which moves the run
        session.context.pages.append(first)
        page.handlers["popup"](first)

    async def first_loads(*_args, **_kwargs):
        session.context.pages.append(child)
        first.handlers["popup"](child)

    page.mouse.click = AsyncMock(side_effect=click)
    first.wait_for_load_state = AsyncMock(side_effect=first_loads)

    await executor.execute(_click("shift", at=ActionType.DOUBLE_CLICK))

    assert session.page is child


async def test_the_loops_own_dialog_policy_call_does_not_end_the_late_page_watch(executor, not_mac, monkeypatch):
    """Before every action the loop calls set_person_driving(run, False); the person did nothing (Codex)."""
    monkeypatch.setattr(browser_native, "_NEW_PAGE_WAIT_S", 0.05)
    page, late = _page("page"), _page("late")
    _session(executor, page, opens=late, delay=0.6)
    await executor.execute(_click("ctrl"))
    assert executor.pop_change_note() is None
    await asyncio.sleep(0.9)

    executor.set_person_driving(RUN, False)  # the loop, before its next action
    page.mouse.click = AsyncMock()
    await executor.execute(_click())

    assert "after a delay, left in the background" in (executor.pop_change_note() or "")


async def test_a_takeover_still_ends_the_late_page_watch(executor, not_mac, monkeypatch):
    monkeypatch.setattr(browser_native, "_NEW_PAGE_WAIT_S", 0.05)
    page, late = _page("page"), _page("late")
    _session(executor, page, opens=late, delay=0.6)
    await executor.execute(_click("ctrl"))
    executor.set_person_driving(RUN, True)  # the person takes over; a late page may be theirs
    await asyncio.sleep(0.9)

    assert executor.pop_change_note() is None


async def test_when_the_followed_page_closes_while_loading_the_run_takes_the_other_new_page(executor, not_mac):
    """The close handler sends the run back to the clicked page; that is not a child popup (verifier)."""
    page, first, second = _page("page"), _page("first"), _page("second")
    session = _session(executor, page)

    async def click(*_args, **_kwargs):
        session.context.pages.extend([first, second])
        page.handlers["popup"](second)  # the run moves onto second

    async def second_closes(*_args, **_kwargs):  # an OAuth page that closes itself while loading
        second.closed = True
        session.context.pages.remove(second)
        second.handlers["close"](second)

    page.mouse.click = AsyncMock(side_effect=click)
    second.wait_for_load_state = AsyncMock(side_effect=second_closes)

    result = await executor.execute(_click("shift", at=ActionType.DOUBLE_CLICK))

    assert session.page is first
    assert "the screen now shows it" in result.detail


async def test_a_window_with_no_popup_event_that_opens_a_popup_while_loading_hands_the_run_to_it(executor, not_mac):
    """Chromium adds a shift-click's window with no popup event; its own popup during the load wait
    is still followed (Codex)."""
    page, window, child = _page("page"), _page("window"), _page("child")
    session = _session(executor, page, opens=window)

    async def window_loads(*_args, **_kwargs):
        session.context.pages.append(child)
        window.handlers["popup"](child)

    window.wait_for_load_state = AsyncMock(side_effect=window_loads)

    result = await executor.execute(_click("shift"))

    assert session.page is child
    assert "the screen now shows it" in result.detail


async def test_a_held_key_double_click_keeps_collecting_pages_that_come_on_separate_polls(executor, not_mac):
    """Each click of a double-click opens its own tab, the second one poll later (Codex)."""
    page, first, second = _page("page"), _page("first"), _page("second")
    session = _session(executor, page)

    async def click(*_args, **_kwargs):
        loop = asyncio.get_running_loop()
        loop.call_later(0.03, session.context.pages.append, first)
        loop.call_later(0.15, session.context.pages.append, second)  # a later poll, well inside the 0.5 s wait

    page.mouse.click = AsyncMock(side_effect=click)

    result = await executor.execute(_click("ctrl", at=ActionType.DOUBLE_CLICK))

    assert session.page is page
    assert "2 new background tabs" in result.detail
    assert first in executor._background_pages and second in executor._background_pages
    assert "dialog" in first.handlers and "dialog" in second.handlers


async def test_a_plain_click_that_opens_two_sibling_popups_takes_the_newest(executor, not_mac):
    """The first popup event moves the run; the second cannot (its opener is no longer the run's
    page), but the run still ends on the newest window, as before this change (Codex)."""
    page, first, second = _page("page"), _page("first"), _page("second")
    session = _session(executor, page)

    async def click(*_args, **_kwargs):
        session.context.pages.extend([first, second])
        page.handlers["popup"](first)
        page.handlers["popup"](second)

    page.mouse.click = AsyncMock(side_effect=click)

    await executor.execute(_click())

    assert session.page is second


class _Context:
    """A context that sends a page event when a page is added, like Playwright's."""

    def __init__(self, pages):
        self.pages = pages
        self.handlers = {}

    def on(self, event, fn):
        self.handlers[event] = fn

    def add(self, page):
        self.pages.append(page)
        if "page" in self.handlers:
            self.handlers["page"](page)


def _session_with_page_events(executor, page, late, delay):
    session = _session(executor, page)
    session.context = _Context([page])

    async def click(*_args, **_kwargs):
        asyncio.get_running_loop().call_later(delay, session.context.add, late)

    page.mouse.click = AsyncMock(side_effect=click)
    return session


async def test_a_late_page_that_came_inside_the_watch_counts_however_late_the_run_looks(executor, not_mac, monkeypatch):
    """The page comes 1.0 s after the click, the model thinks past the 2.0 s watch, and the next
    action looks at 3.0 s. The click returns about 0.07 s after it is made here, so every step has
    about 1 s of margin, many times the measured sample (Fable 5.2)."""
    monkeypatch.setattr(browser_native, "_NEW_PAGE_WAIT_S", 0.05)
    monkeypatch.setattr(browser_native, "_LATE_PAGE_WATCH_S", 2.0)
    page, late = _page("page"), _page("late")
    session = _session_with_page_events(executor, page, late, delay=1.0)
    await executor.execute(_click("shift"))
    assert executor.pop_change_note() is None  # not there yet: the loop's check right after the click
    await asyncio.sleep(3.0)

    page.mouse.click = AsyncMock()
    await executor.execute(_click())

    assert "after a delay, left in the background" in (executor.pop_change_note() or "")
    assert session.page is page
    assert late in executor._background_pages


async def test_a_page_that_came_after_the_watch_is_not_claimed_even_with_its_arrival_known(executor, not_mac, monkeypatch):
    monkeypatch.setattr(browser_native, "_NEW_PAGE_WAIT_S", 0.05)
    monkeypatch.setattr(browser_native, "_LATE_PAGE_WATCH_S", 0.1)
    page, late = _page("page"), _page("late")
    _session_with_page_events(executor, page, late, delay=0.6)  # 0.5 s after the 0.1 s watch ends
    await executor.execute(_click("shift"))
    await asyncio.sleep(0.9)

    assert executor.pop_change_note() is None
    assert late not in executor._background_pages


async def test_the_late_page_watch_never_credits_the_click_with_another_pages_popup(executor, not_mac, monkeypatch):
    """The run followed popup B from page A, shift-clicked in B (nothing opened), and A's script then
    opened a window: that window is A's, not the click's, so no note claims it (Fable 5.2)."""
    monkeypatch.setattr(browser_native, "_NEW_PAGE_WAIT_S", 0.05)
    a, b, theirs = _page("a"), _page("b"), _page("theirs")
    session = _session(executor, a)
    session.context.pages.append(b)
    executor._attach_page_listeners(b, RUN)
    session.page = b
    b.mouse = SimpleNamespace(click=AsyncMock(), move=AsyncMock())
    await executor.execute(_click("shift"))
    assert session.late_watch is not None

    session.context.pages.append(theirs)
    a.handlers["popup"](theirs)  # A's script opens a window, with a popup event from A

    assert executor.pop_change_note() is None
    assert session.page is b


async def test_a_background_tab_the_run_falls_back_to_after_a_closed_popup_is_no_longer_background(executor, not_mac):
    """A ctrl double-click's first tab is background; the person acts, a second popup moves the run and
    closes itself while loading, so the run lands on the first tab: it is not background any more (Fable 5.2)."""
    page, first, second = _page("page"), _page("first"), _page("second")
    session = _session(executor, page)

    async def click(*_args, **_kwargs):
        session.context.pages.append(first)
        page.handlers["popup"](first)  # inside the click: a background tab
        executor._clear_background_click(RUN)  # the person sends input
        session.context.pages.append(second)
        page.handlers["popup"](second)  # moves the run

    async def second_closes(*_args, **_kwargs):
        second.closed = True
        session.context.pages.remove(second)
        second.handlers["close"](second)

    page.mouse.click = AsyncMock(side_effect=click)
    second.wait_for_load_state = AsyncMock(side_effect=second_closes)

    await executor.execute(_click("ctrl", at=ActionType.DOUBLE_CLICK))

    assert session.page is first
    assert first not in executor._background_pages
