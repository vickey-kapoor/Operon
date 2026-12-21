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
    assert broken.detail == "Drag failed: move exploded"
    _assert_ran(finished, "drag")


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
