"""Tests for the upload_file_native cross-environment action type."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from operon.models.common import FailureCategory
from operon.models.policy import ActionType, AgentAction


@pytest.fixture(autouse=True)
def visible_browser(monkeypatch: pytest.MonkeyPatch) -> None:
    """tests/conftest.py turns on test-safe mode, which hides every browser and so refuses a native upload."""
    monkeypatch.setenv("OPERON_TEST_SAFE_MODE", "false")


# ---------------------------------------------------------------------------
# 1. Enum presence checks
# ---------------------------------------------------------------------------


def test_upload_file_native_action_type_exists() -> None:
    """Legacy ActionType enum must include upload_file_native."""
    assert ActionType.UPLOAD_FILE_NATIVE == "upload_file_native"


def test_failure_category_includes_picker_not_detected() -> None:
    """Legacy FailureCategory enum must include picker_not_detected."""
    assert FailureCategory.PICKER_NOT_DETECTED == "picker_not_detected"


def test_failure_category_includes_file_not_reflected() -> None:
    """Legacy FailureCategory enum must include file_not_reflected."""
    assert FailureCategory.FILE_NOT_REFLECTED == "file_not_reflected"


# ---------------------------------------------------------------------------
# 5. NativeBrowserExecutor: upload_file_native execution path
# ---------------------------------------------------------------------------


BROWSER_PID = 4321


def _make_executor_and_page(
    *,
    run_id: str = "run_test",
    headless: bool = False,
):
    """Return (executor, mock_page) wired up for upload_file_native tests."""
    from operon.executor.browser_native import NativeBrowserExecutor

    mock_page = MagicMock()
    mock_page.mouse = MagicMock()
    mock_page.mouse.click = AsyncMock()
    mock_locator = MagicMock()
    mock_locator.first = MagicMock()
    mock_locator.first.click = AsyncMock()
    mock_page.locator = MagicMock(return_value=mock_locator)
    mock_page.wait_for_load_state = AsyncMock()

    executor = NativeBrowserExecutor.__new__(NativeBrowserExecutor)
    executor._current_run_id = run_id
    executor._headless = headless
    executor._run_headless = {}
    executor._run_mode = {}
    executor._post_action_delay = 0.0
    executor._artifact_dir = MagicMock()
    executor._sessions = {}
    executor._own_browser_pid = AsyncMock(return_value=BROWSER_PID)
    return executor, mock_page


@pytest.mark.asyncio
async def test_browser_native_executor_upload_file_native_clicks_and_runs_macro() -> None:
    """upload_file_native should click, then delegate to the OS picker macro."""
    from operon.executor.os_picker_macro import PickerMacroResult, PickerOutcome

    executor, mock_page = _make_executor_and_page()

    async def _fake_current_page(**_kw):
        return mock_page

    async def _fake_capture_after():
        return "after.png"

    mock_macro_result = PickerMacroResult(
        outcome=PickerOutcome.SUCCESS,
        detail="os_picker_macro typed file path and confirmed: C:\\tmp\\test.txt",
    )

    with (
        patch.object(executor, "_current_page", side_effect=_fake_current_page),
        patch.object(executor, "_capture_after", side_effect=_fake_capture_after),
        patch(
            "operon.executor.browser_native.run_os_picker_macro",
            return_value=mock_macro_result,
        ) as mock_macro,
    ):
        action = AgentAction(
            action_type=ActionType.UPLOAD_FILE_NATIVE,
            x=100,
            y=200,
            text=r"C:\tmp\test.txt",
        )
        result = await executor.execute(action)

    assert result.success is True
    assert "os_picker_macro" in result.detail
    mock_page.mouse.click.assert_called_once_with(100, 200)
    mock_macro.assert_called_once_with(r"C:\tmp\test.txt", browser_pid=BROWSER_PID)


@pytest.mark.asyncio
async def test_browser_native_executor_upload_file_native_rejects_selector_only() -> None:
    """Vision-only contract: a CSS selector is NOT enough. Without coordinates,
    upload_file_native must fail rather than fall back to a DOM locator."""
    executor, mock_page = _make_executor_and_page(run_id="run_test2")

    async def _fake_current_page(**_kw):
        return mock_page

    with patch.object(executor, "_current_page", side_effect=_fake_current_page):
        action = AgentAction(
            action_type=ActionType.UPLOAD_FILE_NATIVE,
            selector="#upload-btn",
            text=r"C:\tmp\test.txt",
        )
        result = await executor.execute(action)

    assert result.success is False
    assert result.failure_category is FailureCategory.EXECUTION_TARGET_NOT_FOUND
    assert "x,y coordinates" in result.detail
    mock_page.locator.assert_not_called()


@pytest.mark.asyncio
async def test_browser_native_executor_upload_file_native_headless_guard() -> None:
    """upload_file_native must fail immediately in headless mode."""
    executor, _ = _make_executor_and_page(headless=True)

    action = AgentAction(
        action_type=ActionType.UPLOAD_FILE_NATIVE,
        x=100,
        y=200,
        text=r"C:\tmp\test.txt",
    )
    result = await executor.execute(action)

    assert result.success is False
    assert "headed" in result.detail
    assert result.failure_category is FailureCategory.EXECUTION_ERROR


@pytest.mark.asyncio
async def test_browser_native_executor_upload_file_native_refused_when_the_run_left_headless_blank() -> None:
    """KAN-547: a blank choice on a hidden browser read as "visible", so the picker macro could type into another app."""
    executor, _ = _make_executor_and_page(headless=True)
    executor.configure_run("run_test", headless=None, mode="observable")

    action = AgentAction(action_type=ActionType.UPLOAD_FILE_NATIVE, x=100, y=200, text=r"C:\tmp\test.txt")
    result = await executor.execute(action)

    assert result.success is False
    assert "requires headed browser mode" in result.detail


@pytest.mark.asyncio
async def test_browser_native_executor_upload_file_native_missing_text() -> None:
    """upload_file_native must fail when text (file path) is missing."""
    executor, _ = _make_executor_and_page()

    action = AgentAction(
        action_type=ActionType.UPLOAD_FILE_NATIVE,
        x=100,
        y=200,
    )
    result = await executor.execute(action)

    assert result.success is False
    assert "requires text" in result.detail
    assert result.failure_category is FailureCategory.EXECUTION_ERROR


@pytest.mark.asyncio
async def test_browser_native_executor_upload_file_native_picker_not_detected() -> None:
    """PICKER_NOT_DETECTED outcome maps to the correct failure category."""
    from operon.executor.os_picker_macro import PickerMacroResult, PickerOutcome

    executor, mock_page = _make_executor_and_page()

    async def _fake_current_page(**_kw):
        return mock_page

    async def _fake_capture_after():
        return "after.png"

    mock_macro_result = PickerMacroResult(
        outcome=PickerOutcome.PICKER_NOT_DETECTED,
        detail="No OS file picker window appeared within 3.0s",
    )

    with (
        patch.object(executor, "_current_page", side_effect=_fake_current_page),
        patch.object(executor, "_capture_after", side_effect=_fake_capture_after),
        patch(
            "operon.executor.browser_native.run_os_picker_macro",
            return_value=mock_macro_result,
        ),
    ):
        action = AgentAction(
            action_type=ActionType.UPLOAD_FILE_NATIVE,
            x=100,
            y=200,
            text=r"C:\tmp\test.txt",
        )
        result = await executor.execute(action)

    assert result.success is False
    assert result.failure_category is FailureCategory.PICKER_NOT_DETECTED
    assert result.artifact_path == "after.png"


@pytest.mark.asyncio
async def test_browser_native_executor_upload_file_native_file_not_reflected() -> None:
    """FILE_NOT_REFLECTED outcome maps to the correct failure category."""
    from operon.executor.os_picker_macro import PickerMacroResult, PickerOutcome

    executor, mock_page = _make_executor_and_page()

    async def _fake_current_page(**_kw):
        return mock_page

    async def _fake_capture_after():
        return "after.png"

    mock_macro_result = PickerMacroResult(
        outcome=PickerOutcome.FILE_NOT_REFLECTED,
        detail="OS file picker did not close within 3.0s",
    )

    with (
        patch.object(executor, "_current_page", side_effect=_fake_current_page),
        patch.object(executor, "_capture_after", side_effect=_fake_capture_after),
        patch(
            "operon.executor.browser_native.run_os_picker_macro",
            return_value=mock_macro_result,
        ),
    ):
        action = AgentAction(
            action_type=ActionType.UPLOAD_FILE_NATIVE,
            x=100,
            y=200,
            text=r"C:\tmp\test.txt",
        )
        result = await executor.execute(action)

    assert result.success is False
    assert result.failure_category is FailureCategory.FILE_NOT_REFLECTED
    assert result.artifact_path == "after.png"


@pytest.mark.asyncio
async def test_browser_native_executor_upload_file_native_rejects_target_element_id_only() -> None:
    """Vision-only contract: target_element_id is NOT enough either. Coordinates
    are the only valid input — no DOM locator construction."""
    executor, mock_page = _make_executor_and_page()

    async def _fake_current_page(**_kw):
        return mock_page

    with patch.object(executor, "_current_page", side_effect=_fake_current_page):
        action = AgentAction(
            action_type=ActionType.UPLOAD_FILE_NATIVE,
            target_element_id="some_id",
            text=r"C:\tmp\test.txt",
        )
        result = await executor.execute(action)

    assert result.success is False
    assert result.failure_category is FailureCategory.EXECUTION_TARGET_NOT_FOUND
    assert "x,y coordinates" in result.detail
    mock_page.locator.assert_not_called()


# ---------------------------------------------------------------------------
# 9. os_picker_macro unit tests
# ---------------------------------------------------------------------------


HWND = 1001
LONG_PATH = "C:\\Users\\someone\\Documents\\a-long-file-name.txt"  # three pieces of 16


class _Desktop:
    """The macro's window seams: which window is the browser's own, and which one is in front."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, front: int = HWND, can_raise: bool = True) -> None:
        from operon.executor import os_picker_macro

        self.front = front
        self.can_raise = can_raise
        self.open = True
        self.typed: list[str] = []
        self.gui = MagicMock()
        self.gui.write.side_effect = lambda text, interval: self.typed.append(text)
        self.gui.press.side_effect = self._press
        monkeypatch.setattr(os_picker_macro, "_PYAUTOGUI_IMPORT_ERROR", None)
        monkeypatch.setattr(os_picker_macro, "pyautogui", self.gui)
        monkeypatch.setattr(os_picker_macro, "_can_check_windows", lambda: True)
        monkeypatch.setattr(
            os_picker_macro, "_find_picker_window",
            lambda pid: HWND if self.open and pid == BROWSER_PID else None,
        )
        monkeypatch.setattr(os_picker_macro, "_is_in_front", lambda hwnd: self.front == hwnd)
        monkeypatch.setattr(os_picker_macro, "_bring_to_front", self._raise)
        monkeypatch.setattr(os_picker_macro, "_is_open", lambda hwnd: self.open and hwnd == HWND)

    def _raise(self, hwnd: int) -> None:
        if self.can_raise:
            self.front = hwnd

    def _press(self, _key: str) -> None:
        self.open = False

    def run(self, path: str = LONG_PATH, *, browser_pid: int = BROWSER_PID):
        from operon.executor.os_picker_macro import run_os_picker_macro

        return run_os_picker_macro(path, browser_pid=browser_pid, appear_timeout_s=0.1, close_timeout_s=0.1)


def test_os_picker_macro_unavailable_when_deps_missing() -> None:
    """Macro returns UNAVAILABLE when pyautogui can't import."""
    from operon.executor.os_picker_macro import PickerOutcome

    with (
        patch("operon.executor.os_picker_macro._PYAUTOGUI_IMPORT_ERROR", RuntimeError("no display")),
    ):
        from operon.executor.os_picker_macro import run_os_picker_macro
        result = run_os_picker_macro(r"C:\tmp\test.txt", browser_pid=BROWSER_PID)

    assert result.outcome is PickerOutcome.UNAVAILABLE
    assert "unavailable" in result.detail.lower()


def test_os_picker_macro_unavailable_where_windows_cannot_be_told_apart(monkeypatch) -> None:
    from operon.executor import os_picker_macro

    desktop = _Desktop(monkeypatch)
    monkeypatch.setattr(os_picker_macro, "_can_check_windows", lambda: False)

    result = desktop.run()

    assert result.outcome is os_picker_macro.PickerOutcome.UNAVAILABLE
    assert "cannot tell" in result.detail
    assert desktop.typed == []
    desktop.gui.press.assert_not_called()


def test_os_picker_macro_picker_not_detected(monkeypatch) -> None:
    """Macro returns PICKER_NOT_DETECTED if no picker window appears."""
    from operon.executor.os_picker_macro import PickerOutcome

    desktop = _Desktop(monkeypatch)
    desktop.open = False

    assert desktop.run().outcome is PickerOutcome.PICKER_NOT_DETECTED
    assert desktop.typed == []


def test_os_picker_macro_success(monkeypatch) -> None:
    """Macro types path and presses Enter when picker window found and closes."""
    from operon.executor.os_picker_macro import PickerOutcome

    desktop = _Desktop(monkeypatch)

    result = desktop.run()

    assert result.outcome is PickerOutcome.SUCCESS
    assert "".join(desktop.typed) == LONG_PATH
    assert [len(piece) for piece in desktop.typed[:-1]] == [16] * (len(desktop.typed) - 1)
    desktop.gui.press.assert_called_once_with("enter")


def test_os_picker_macro_file_not_reflected(monkeypatch) -> None:
    """Macro returns FILE_NOT_REFLECTED when picker doesn't close after Enter."""
    from operon.executor.os_picker_macro import PickerOutcome

    desktop = _Desktop(monkeypatch)
    desktop.gui.press.side_effect = None  # the picker stays open

    assert desktop.run().outcome is PickerOutcome.FILE_NOT_REFLECTED


def test_os_picker_macro_never_types_into_another_apps_window(monkeypatch) -> None:
    from operon.executor.os_picker_macro import PickerOutcome

    desktop = _Desktop(monkeypatch, front=2002)

    result = desktop.run(browser_pid=BROWSER_PID + 1)  # the open file window is another program's

    assert result.outcome is PickerOutcome.PICKER_NOT_DETECTED
    assert desktop.typed == []
    desktop.gui.press.assert_not_called()


def test_os_picker_macro_brings_the_picker_to_the_front_before_typing(monkeypatch) -> None:
    from operon.executor.os_picker_macro import PickerOutcome

    desktop = _Desktop(monkeypatch, front=2002)

    assert desktop.run().outcome is PickerOutcome.SUCCESS
    assert "".join(desktop.typed) == LONG_PATH


def test_os_picker_macro_types_nothing_when_the_picker_cannot_be_brought_forward(monkeypatch) -> None:
    from operon.executor import os_picker_macro

    desktop = _Desktop(monkeypatch, front=2002, can_raise=False)
    monkeypatch.setattr(os_picker_macro, "_FRONT_TIMEOUT_S", 0.1)

    result = desktop.run()

    assert result.outcome is os_picker_macro.PickerOutcome.NOT_IN_FRONT
    assert "nothing was typed" in result.detail
    assert desktop.typed == []
    desktop.gui.press.assert_not_called()


def test_os_picker_macro_stops_typing_when_the_picker_loses_the_front(monkeypatch) -> None:
    from operon.executor.os_picker_macro import PickerOutcome

    desktop = _Desktop(monkeypatch)

    def write(text: str, interval: float) -> None:
        desktop.typed.append(text)
        desktop.front = 2002  # another window comes forward during the first piece

    desktop.gui.write.side_effect = write

    result = desktop.run()

    assert result.outcome is PickerOutcome.NOT_IN_FRONT
    assert "typing stopped part way" in result.detail
    assert desktop.typed == [LONG_PATH[:16]]
    desktop.gui.press.assert_not_called()


def test_os_picker_macro_presses_no_enter_when_the_front_is_lost_after_typing(monkeypatch) -> None:
    from operon.executor.os_picker_macro import PickerOutcome

    desktop = _Desktop(monkeypatch)

    def write(text: str, interval: float) -> None:
        desktop.typed.append(text)
        desktop.front = 2002

    desktop.gui.write.side_effect = write

    result = desktop.run("C:\\a.txt")  # one piece

    assert result.outcome is PickerOutcome.NOT_IN_FRONT
    assert "Enter was not pressed" in result.detail
    assert desktop.typed == ["C:\\a.txt"]
    desktop.gui.press.assert_not_called()


@pytest.mark.parametrize(
    ("class_name", "has_file_view", "pid", "owner_pid", "accepted"),
    [
        ("#32770", True, BROWSER_PID, BROWSER_PID, True),  # the browser's own
        ("#32770", True, 7, BROWSER_PID, True),  # a helper process, owned by a browser window
        ("#32770", True, 7, 7, False),  # another program's file window
        ("#32770", False, BROWSER_PID, BROWSER_PID, False),  # the browser's own message box
        ("Chrome_WidgetWin_1", True, BROWSER_PID, BROWSER_PID, False),  # the browser's own window
    ],
)
def test_which_window_is_the_browsers_file_window(class_name, has_file_view, pid, owner_pid, accepted) -> None:
    from operon.executor.os_picker_macro import _is_browser_picker

    assert _is_browser_picker(class_name, has_file_view, pid, owner_pid, BROWSER_PID) is accepted


@pytest.mark.asyncio
async def test_upload_file_native_clicks_nothing_when_the_browser_pid_is_unknown() -> None:
    executor, mock_page = _make_executor_and_page()
    executor._own_browser_pid = AsyncMock(return_value=None)

    with (
        patch.object(executor, "_current_page", AsyncMock(return_value=mock_page)),
        patch("operon.executor.browser_native.run_os_picker_macro") as macro,
    ):
        result = await executor.execute(
            AgentAction(action_type=ActionType.UPLOAD_FILE_NATIVE, x=100, y=200, text=r"C:\tmp\test.txt")
        )

    assert result.success is False
    assert result.failure_category is FailureCategory.EXECUTION_ERROR
    assert "could not tell which file window would be its own" in result.detail
    assert "upload control was clicked" not in result.detail
    mock_page.mouse.click.assert_not_called()
    macro.assert_not_called()


def _page_with_processes(send: AsyncMock):
    cdp = MagicMock()
    cdp.send = send
    cdp.detach = AsyncMock()
    page = MagicMock()
    page.context.browser.new_browser_cdp_session = AsyncMock(return_value=cdp)
    return page, cdp


@pytest.mark.asyncio
async def test_own_browser_pid_is_the_process_of_type_browser() -> None:
    executor, _ = _make_executor_and_page()
    del executor._own_browser_pid
    page, cdp = _page_with_processes(AsyncMock(return_value={"processInfo": [
        {"type": "renderer", "id": 9999},
        {"type": "browser", "id": 1234},
        {"type": "GPU", "id": 8888},
    ]}))

    assert await executor._own_browser_pid(page) == 1234
    cdp.send.assert_awaited_once_with("SystemInfo.getProcessInfo")
    cdp.detach.assert_awaited_once()


@pytest.mark.asyncio
async def test_own_browser_pid_is_none_on_an_error() -> None:
    executor, _ = _make_executor_and_page()
    del executor._own_browser_pid
    page, cdp = _page_with_processes(AsyncMock(side_effect=RuntimeError("target closed")))

    assert await executor._own_browser_pid(page) is None
    cdp.detach.assert_awaited_once()


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_os_picker_macro_types_less_than_with_xtest_only_on_linux(monkeypatch, platform):
    from operon.executor import os_picker_macro
    from tests.fixtures.fake_x import FakeX

    fake = FakeX(monkeypatch, xlib=platform == "linux")
    monkeypatch.setattr("time.sleep", lambda s: fake.calls.append(("sleep", s)))
    gui = MagicMock()
    gui.write.side_effect = fake.pyautogui.write
    monkeypatch.setattr(os_picker_macro, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(os_picker_macro, "_PYAUTOGUI_IMPORT_ERROR", None)
    monkeypatch.setattr(os_picker_macro, "_can_check_windows", lambda: True)
    monkeypatch.setattr(os_picker_macro, "_is_in_front", lambda _: True)
    monkeypatch.setattr(os_picker_macro, "pyautogui", gui)
    monkeypatch.setattr(os_picker_macro, "_poll_for_picker", lambda pid, timeout_s: HWND)
    monkeypatch.setattr(os_picker_macro, "_poll_for_picker_closed", lambda hwnd, timeout_s: True)

    result = os_picker_macro.run_os_picker_macro("/tmp/a<b.txt", browser_pid=BROWSER_PID)
    assert result.outcome is os_picker_macro.PickerOutcome.SUCCESS
    if platform == "linux":
        assert fake.calls == [
            ("write", "/tmp/a"),
            ("map", 8, (0x3C, 0x3C)), ("sleep", 0.05),
            ("xtest", 2, 8), ("xtest", 3, 8), ("sleep", 0.05),
            ("write", "b.txt"), ("sleep", 0.2), ("map", 8, (0, 0)),
            ("sleep", 0.2),
        ]
    else:
        assert fake.calls == [("write", "/tmp/a<b.txt"), ("sleep", 0.2)]
    gui.press.assert_called_once_with("enter")
