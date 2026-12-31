"""KAN-416: desktop input that ran is not reported as failed when the step after it (screenshot) fails."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from operon.agent.done_proof import (
    DoneFinding,
    LoggedAction,
    _collect_executed,
    check_done,
)
from operon.executor import desktop as _desktop
from operon.executor import linux_desktop
from operon.executor.desktop import DesktopExecutor
from operon.executor.linux_desktop import LinuxDesktopExecutor
from operon.models.common import FailureCategory
from operon.models.policy import ActionType, AgentAction
from tests.fixtures.paths import unique_artifact_dir


@pytest.fixture
def gui(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    fake = MagicMock()
    fake.KEYBOARD_KEYS = ["ctrl", "a", "v", "enter", "tab"]
    monkeypatch.setattr(_desktop, "pyautogui", fake)
    monkeypatch.setattr(_desktop, "pyperclip", MagicMock())
    for name in ("_vscroll", "_hscroll", "_startfile"):
        monkeypatch.setattr(_desktop, name, MagicMock())
    return fake


def _prepare(ex: DesktopExecutor, monkeypatch: pytest.MonkeyPatch) -> DesktopExecutor:
    ex.set_current_run_id("run-1")
    monkeypatch.setattr(ex, "_post_action_delay", 0)
    monkeypatch.setattr(ex, "_post_launch_delay", 0)
    monkeypatch.setattr(ex, "settle_now", AsyncMock())
    monkeypatch.setattr(ex, "_coord_in_monitor_bounds", lambda x, y: (True, []))
    monkeypatch.setattr(ex, "_region_has_content", lambda *args: (True, 100.0))
    monkeypatch.setattr(ex, "_capture_after", AsyncMock(side_effect=RuntimeError("screenshot exploded")))
    return ex


@pytest.fixture
def executor(monkeypatch: pytest.MonkeyPatch, gui) -> DesktopExecutor:
    monkeypatch.setenv("OPERON_TEST_SAFE_MODE", "true")
    ex = DesktopExecutor(artifact_dir=unique_artifact_dir("desktop-input-ran"))
    return _prepare(ex, monkeypatch)


def _assert_ran(result, name: str) -> None:
    assert result.success is True, result.detail
    assert result.artifact_path is None
    assert result.failure_category is None
    assert result.detail == f"{name} ran; the step after it failed: screenshot exploded"


_AT = {"x": 10, "y": 20}

_HANDLERS = [
    (AgentAction(action_type=ActionType.CLICK, **_AT), "click"),
    (AgentAction(action_type=ActionType.DOUBLE_CLICK, **_AT), "doubleClick"),
    (AgentAction(action_type=ActionType.TRIPLE_CLICK, **_AT), "click"),
    (AgentAction(action_type=ActionType.RIGHT_CLICK, **_AT), "rightClick"),
    (AgentAction(action_type=ActionType.TYPE, text="hello"), "hotkey"),
    (AgentAction(action_type=ActionType.PRESS_KEY, key="enter"), "press"),
    (AgentAction(action_type=ActionType.HOTKEY, key="ctrl+a"), "hotkey"),
    (AgentAction(action_type=ActionType.DRAG, x=10, y=20, x_end=30, y_end=40), "mouseDown"),
    (AgentAction(action_type=ActionType.HOVER, **_AT), "moveTo"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("action", "call"), _HANDLERS, ids=[a.action_type.value for a, _ in _HANDLERS])
async def test_input_whose_after_screenshot_fails_is_reported_as_run(executor, gui, action, call) -> None:
    result = await executor.execute(action)

    getattr(gui, call).assert_called()
    _assert_ran(result, action.action_type.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("horizontal", [False, True])
async def test_scroll_whose_after_screenshot_fails_is_reported_as_run(executor, horizontal) -> None:
    action = AgentAction(action_type=ActionType.SCROLL, scroll_amount=300, horizontal=horizontal, **_AT)

    result = await executor.execute(action)

    (_desktop._hscroll if horizontal else _desktop._vscroll).assert_called_once()
    _assert_ran(result, "scroll")


@pytest.mark.asyncio
async def test_launch_whose_after_screenshot_fails_is_reported_as_run(executor, monkeypatch) -> None:
    popen = MagicMock(return_value=SimpleNamespace(pid=4321, poll=lambda: None))
    monkeypatch.setattr(_desktop.subprocess, "Popen", popen)
    monkeypatch.setattr(_desktop, "_executable_missing", lambda command: False)
    monkeypatch.setattr(_desktop, "_resolve_launch_command", lambda command: command)
    monkeypatch.setattr(_desktop, "_image_pids", lambda exe: frozenset())
    monkeypatch.setattr(_desktop, "_visible_windows", lambda: None)

    result = await executor.execute(AgentAction(action_type=ActionType.LAUNCH_APP, text="notepad"))

    popen.assert_called_once()
    _assert_ran(result, "launch_app")


@pytest.fixture
def linux_executor(monkeypatch: pytest.MonkeyPatch, gui) -> LinuxDesktopExecutor:
    monkeypatch.setenv("OPERON_TEST_SAFE_MODE", "true")
    ex = LinuxDesktopExecutor(artifact_dir=unique_artifact_dir("linux-input-ran"))
    _prepare(ex, monkeypatch)
    return ex


@pytest.mark.asyncio
async def test_linux_launch_whose_after_screenshot_fails_is_reported_as_run(linux_executor, monkeypatch) -> None:
    popen = MagicMock(return_value=SimpleNamespace(pid=4321, poll=lambda: None))
    monkeypatch.setattr(linux_desktop.subprocess, "Popen", popen)

    result = await linux_executor.execute(AgentAction(action_type=ActionType.LAUNCH_APP, text="Spreadsheet"))

    popen.assert_called_once()
    _assert_ran(result, "launch_app")


@pytest.mark.asyncio
async def test_linux_launch_missing_file_after_the_start_is_not_called_not_installed(linux_executor, monkeypatch) -> None:
    monkeypatch.setattr(
        linux_desktop.subprocess, "Popen", MagicMock(return_value=SimpleNamespace(pid=4321, poll=lambda: None))
    )
    monkeypatch.setattr(linux_executor, "_capture_after", AsyncMock(side_effect=FileNotFoundError("no shot dir")))

    result = await linux_executor.execute(AgentAction(action_type=ActionType.LAUNCH_APP, text="Spreadsheet"))

    assert result.success is True, result.detail
    assert result.detail == "launch_app ran; the step after it failed: no shot dir"


@pytest.mark.asyncio
async def test_a_click_that_fails_before_input_keeps_its_wording_and_a_later_failure_does_not(executor, gui) -> None:
    action = AgentAction(action_type=ActionType.CLICK, **_AT)
    gui.click.side_effect = RuntimeError("fail-safe")
    before = await executor.execute(action)
    gui.click.side_effect = None
    after = await executor.execute(action)

    assert before.success is False
    assert before.detail == "Click failed: fail-safe"
    assert before.failure_category is FailureCategory.EXECUTION_ERROR
    _assert_ran(after, "click")
    assert after.visual_variance == 100.0


@pytest.mark.asyncio
async def test_a_drag_broken_part_way_is_a_failure_and_a_finished_one_ran(executor, gui) -> None:
    action = AgentAction(action_type=ActionType.DRAG, x=10, y=20, x_end=30, y_end=40)
    gui.moveTo.side_effect = [None, RuntimeError("move exploded")]
    broken = await executor.execute(action)
    gui.moveTo.side_effect = None
    finished = await executor.execute(action)

    assert broken.success is False
    assert broken.detail == f"Drag failed: {_MAY_HAVE_DRAGGED}: move exploded"
    _assert_ran(finished, "drag")


_MAY_HAVE_DRAGGED = "the mouse button went down, so something may have been dragged or dropped"
_DRAG = AgentAction(action_type=ActionType.DRAG, x=10, y=20, x_end=30, y_end=40)


@pytest.mark.asyncio
@pytest.mark.parametrize("call", ["mouseDown", "mouseUp", "keyUp"])
async def test_kan_469_a_drag_broken_after_the_button_went_down_says_so(executor, gui, monkeypatch, call) -> None:
    action = _DRAG
    if call == "keyUp":  # the gesture finished; releasing the held key is what failed
        action = _DRAG.model_copy(update={"modifiers": ["ctrl"]})
        monkeypatch.setattr(_desktop, "_release_held", MagicMock(side_effect=RuntimeError("exploded")))
    else:
        getattr(gui, call).side_effect = RuntimeError("exploded")

    result = await executor.execute(action)

    assert result.success is False
    assert result.detail == f"Drag failed: {_MAY_HAVE_DRAGGED}: exploded"
    assert result.failure_category is FailureCategory.EXECUTION_ERROR


@pytest.mark.asyncio
async def test_kan_469_a_drag_that_never_pressed_the_button_keeps_the_plain_words(executor, gui) -> None:
    gui.moveTo.side_effect = RuntimeError("move exploded")

    result = await executor.execute(_DRAG)

    assert result.detail == "Drag failed: move exploded"
    gui.mouseDown.assert_not_called()


@pytest.mark.asyncio
async def test_a_type_whose_enter_fails_says_the_text_was_typed(executor, gui) -> None:
    gui.press.side_effect = RuntimeError("enter exploded")

    result = await executor.execute(AgentAction(action_type=ActionType.TYPE, text="hello", press_enter=True))

    assert result.success is False
    assert result.artifact_path is None
    assert result.detail == "type ran but Enter failed: enter exploded"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "expected"),
    [
        (AgentAction(action_type=ActionType.CLICK, **_AT), "click"),
        (AgentAction(action_type=ActionType.TYPE, text="hello", press_enter=True), "type"),
    ],
    ids=["click", "type"],
)
async def test_done_check_counts_input_that_ran_with_a_failing_screenshot(executor, action, expected) -> None:
    result = await executor.execute(action)
    found: list[LoggedAction] = []
    _collect_executed(result.model_dump(mode="json"), found)

    assert result.success is True, result.detail
    assert any(a.action_type == expected for a in found)
    if expected == "type":
        # A success also counts the Enter: that is what a type that ran must show.
        assert any(a.action_type == "press_key" and a.key == "enter" for a in found)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "last",
    [
        AgentAction(action_type=ActionType.CLICK, **_AT),
        AgentAction(action_type=ActionType.WRITE_CLIPBOARD, text="copied"),
    ],
    ids=["ran_without_screenshot", "clipboard"],
)
async def test_batch_keeps_no_older_screenshot_than_its_last_child(executor, monkeypatch, last) -> None:
    monkeypatch.setattr(
        executor, "_capture_after", AsyncMock(side_effect=["first.png", RuntimeError("screenshot exploded")])
    )
    batch = AgentAction(action_type=ActionType.BATCH, actions=[AgentAction(action_type=ActionType.CLICK, **_AT), last])

    result = await executor.execute(batch)

    assert result.success is True, result.detail
    assert result.artifact_path is None


@pytest.mark.asyncio
async def test_a_wait_whose_after_screenshot_fails_is_reported_as_run(executor) -> None:
    result = await executor.execute(AgentAction(action_type=ActionType.WAIT, wait_ms=1))

    _assert_ran(result, "wait")


@pytest.mark.asyncio
async def test_a_batch_ending_in_a_wait_keeps_its_click_when_the_screenshot_fails(executor, gui) -> None:
    batch = AgentAction(
        action_type=ActionType.BATCH,
        actions=[AgentAction(action_type=ActionType.CLICK, **_AT), AgentAction(action_type=ActionType.WAIT, wait_ms=1)],
    )

    result = await executor.execute(batch)

    gui.click.assert_called()
    assert result.success is True, result.detail
    assert result.detail == "Executed batch: click:ok, wait:ok"
    assert result.artifact_path is None


def _launch_claim(result) -> tuple[DoneFinding, ...]:
    found: list[LoggedAction] = []
    _collect_executed(result.model_dump(mode="json"), found)
    return check_done("I launched Notepad.", found)


_UNPROVEN = (DoneFinding("unlogged_action", "claimed launched"),)


@pytest.mark.asyncio
async def test_a_desktop_launch_that_failed_is_not_proof_and_one_that_ran_is(executor, monkeypatch) -> None:
    monkeypatch.setattr(_desktop, "_executable_missing", lambda command: False)
    monkeypatch.setattr(_desktop, "_resolve_launch_command", lambda command: command)
    monkeypatch.setattr(_desktop, "_image_pids", lambda exe: frozenset())
    monkeypatch.setattr(_desktop, "_visible_windows", lambda: None)
    action = AgentAction(action_type=ActionType.LAUNCH_APP, text="notepad")

    monkeypatch.setattr(_desktop.subprocess, "Popen", MagicMock(side_effect=OSError("access denied")))
    failed = await executor.execute(action)
    monkeypatch.setattr(
        _desktop.subprocess, "Popen", MagicMock(return_value=SimpleNamespace(pid=1, poll=lambda: None))
    )
    ran = await executor.execute(action)

    assert failed.detail == "Launch failed: access denied"
    assert _launch_claim(failed) == _UNPROVEN
    _assert_ran(ran, "launch_app")
    assert _launch_claim(ran) == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "prefix"),
    [(FileNotFoundError("libreoffice"), "launch failed: "), (OSError("access denied"), "Launch failed: ")],
    ids=["not_installed", "start_error"],
)
async def test_a_linux_launch_that_failed_is_not_proof(linux_executor, monkeypatch, error, prefix) -> None:
    monkeypatch.setattr(linux_desktop.subprocess, "Popen", MagicMock(side_effect=error))

    result = await linux_executor.execute(AgentAction(action_type=ActionType.LAUNCH_APP, text="Spreadsheet"))

    assert result.success is False
    assert result.detail.startswith(prefix), result.detail
    assert _launch_claim(result) == _UNPROVEN


def _break_after_click(ex: DesktopExecutor, gui: MagicMock, monkeypatch: pytest.MonkeyPatch, where: str) -> AgentAction:
    error = RuntimeError("broke here")
    samples: list[object] = [b"\x00", b"\xff"]  # the region changes, so there is no second click
    if where == "focus_check":
        samples[1] = error
    else:
        gui.hotkey.side_effect = error
    monkeypatch.setattr(ex, "_sample_region", MagicMock(side_effect=samples))
    return AgentAction(action_type=ActionType.TYPE, text="hello", clear_before_typing=where == "clear", **_AT)


def _done_types(result) -> list[str]:
    found: list[LoggedAction] = []
    _collect_executed(result.model_dump(mode="json"), found)
    return [a.action_type for a in found]


def _batched(action: AgentAction, batch: bool) -> AgentAction:
    return AgentAction(action_type=ActionType.BATCH, actions=[action]) if batch else action


@pytest.mark.asyncio
@pytest.mark.parametrize("batch", [False, True], ids=["alone", "batch"])
@pytest.mark.parametrize("where", ["focus_check", "clear", "paste"])
async def test_a_type_that_breaks_off_after_its_click_says_the_field_may_be_half_filled(
    executor, gui, monkeypatch, where, batch
) -> None:
    action = _break_after_click(executor, gui, monkeypatch, where)

    result = await executor.execute(_batched(action, batch))

    gui.click.assert_called_once()
    assert result.success is False
    assert "Type failed: " in result.detail and "may hold part of the text" in result.detail
    assert "broke here" in result.detail
    assert _done_types(result) == ["click", "clipboard_lost"]


@pytest.mark.asyncio
async def test_a_linux_type_that_breaks_off_after_its_click_says_so_too(linux_executor, gui, monkeypatch) -> None:
    action = _break_after_click(linux_executor, gui, monkeypatch, "paste")
    monkeypatch.setattr(linux_desktop, "_write_ascii", MagicMock(side_effect=RuntimeError("broke here")))

    result = await linux_executor.execute(action)

    assert "may hold part of the text" in result.detail, result.detail
    assert _done_types(result) == ["click", "clipboard_lost"]


@pytest.mark.asyncio
@pytest.mark.parametrize("batch", [False, True], ids=["alone", "batch"])
@pytest.mark.parametrize("where", ["screen_look", "click"])
async def test_a_type_that_breaks_before_its_click_counts_no_click(executor, gui, monkeypatch, where, batch) -> None:
    look = MagicMock(return_value=b"\x00")
    if where == "screen_look":
        look.side_effect = RuntimeError("broke here")
    else:
        gui.click.side_effect = RuntimeError("broke here")
    monkeypatch.setattr(executor, "_sample_region", look)

    result = await executor.execute(_batched(AgentAction(action_type=ActionType.TYPE, text="hello", **_AT), batch))

    assert result.success is False
    assert "type failed: broke here" in result.detail
    assert "Type failed" not in result.detail
    if not batch:
        assert result.detail.startswith("type failed:")
    gui.hotkey.assert_not_called()
    _desktop.pyperclip.copy.assert_not_called()
    assert _done_types(result) == []


@pytest.mark.asyncio
async def test_a_type_with_no_point_that_breaks_off_says_the_field_may_be_half_filled(executor, gui) -> None:
    gui.hotkey.side_effect = RuntimeError("broke here")

    result = await executor.execute(AgentAction(action_type=ActionType.TYPE, text="hello"))

    assert result.detail.startswith("Type failed: ") and "may hold part of the text" in result.detail
    assert _done_types(result) == ["clipboard_lost"]
