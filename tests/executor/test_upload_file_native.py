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
    mock_macro.assert_called_once_with(r"C:\tmp\test.txt")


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


def test_os_picker_macro_unavailable_when_deps_missing() -> None:
    """Macro returns UNAVAILABLE when pyautogui/pygetwindow can't import."""
    from operon.executor.os_picker_macro import PickerOutcome

    with (
        patch("operon.executor.os_picker_macro._PYAUTOGUI_IMPORT_ERROR", RuntimeError("no display")),
    ):
        from operon.executor.os_picker_macro import run_os_picker_macro
        result = run_os_picker_macro(r"C:\tmp\test.txt")

    assert result.outcome is PickerOutcome.UNAVAILABLE
    assert "unavailable" in result.detail.lower()


def test_os_picker_macro_picker_not_detected() -> None:
    """Macro returns PICKER_NOT_DETECTED if no picker window appears."""
    from operon.executor.os_picker_macro import PickerOutcome, run_os_picker_macro

    with (
        patch("operon.executor.os_picker_macro._PYAUTOGUI_IMPORT_ERROR", None),
        patch("operon.executor.os_picker_macro.pygetwindow") as mock_pgw,
    ):
        mock_pgw.getAllWindows.return_value = []
        result = run_os_picker_macro(r"C:\tmp\test.txt", appear_timeout_s=0.1)

    assert result.outcome is PickerOutcome.PICKER_NOT_DETECTED


def test_os_picker_macro_success() -> None:
    """Macro types path and presses Enter when picker window found and closes."""
    from operon.executor.os_picker_macro import PickerOutcome, run_os_picker_macro

    mock_window = MagicMock()
    mock_window.title = "Open File Dialog"
    mock_window.activate = MagicMock()

    call_count = {"n": 0}

    def _mock_get_all_windows():
        call_count["n"] += 1
        # First call: picker visible; subsequent: picker closed
        if call_count["n"] <= 2:
            return [mock_window]
        return []

    with (
        patch("operon.executor.os_picker_macro._PYAUTOGUI_IMPORT_ERROR", None),
        patch("operon.executor.os_picker_macro.pygetwindow") as mock_pgw,
        patch("operon.executor.os_picker_macro.pyautogui") as mock_pag,
    ):
        mock_pgw.getAllWindows = _mock_get_all_windows
        result = run_os_picker_macro(r"C:\tmp\test.txt", appear_timeout_s=1.0, close_timeout_s=1.0)

    assert result.outcome is PickerOutcome.SUCCESS
    mock_pag.write.assert_called_once_with(r"C:\tmp\test.txt", interval=0.02)
    mock_pag.press.assert_called_once_with("enter")


def test_os_picker_macro_file_not_reflected() -> None:
    """Macro returns FILE_NOT_REFLECTED when picker doesn't close after Enter."""
    from operon.executor.os_picker_macro import PickerOutcome, run_os_picker_macro

    mock_window = MagicMock()
    mock_window.title = "Open File Dialog"
    mock_window.activate = MagicMock()

    with (
        patch("operon.executor.os_picker_macro._PYAUTOGUI_IMPORT_ERROR", None),
        patch("operon.executor.os_picker_macro.pygetwindow") as mock_pgw,
        patch("operon.executor.os_picker_macro.pyautogui"),
    ):
        # Picker always visible — never closes
        mock_pgw.getAllWindows.return_value = [mock_window]
        result = run_os_picker_macro(r"C:\tmp\test.txt", appear_timeout_s=0.1, close_timeout_s=0.1)

    assert result.outcome is PickerOutcome.FILE_NOT_REFLECTED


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
    monkeypatch.setattr(os_picker_macro, "pygetwindow", MagicMock())
    monkeypatch.setattr(os_picker_macro, "pyautogui", gui)
    monkeypatch.setattr(os_picker_macro, "_poll_for_picker", lambda _: MagicMock())
    monkeypatch.setattr(os_picker_macro, "_poll_for_picker_closed", lambda _: True)

    result = os_picker_macro.run_os_picker_macro("/tmp/a<b.txt")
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
