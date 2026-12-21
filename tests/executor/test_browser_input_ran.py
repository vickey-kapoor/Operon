"""KAN-400: input that ran is not reported as failed when the step after it (screenshot) fails."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from operon.models.policy import ActionType, AgentAction
from tests.executor.test_browser_native_more_actions import _executor, _page


def _boom(executor) -> None:
    executor._capture_after = AsyncMock(side_effect=RuntimeError("screenshot exploded"))


@pytest.mark.asyncio
async def test_click_whose_after_screenshot_fails_is_reported_as_run(tmp_path: Path) -> None:
    page = _page()
    executor = _executor(tmp_path, page)
    _boom(executor)

    result = await executor.execute(AgentAction(action_type=ActionType.CLICK, x=10, y=20))

    page.mouse.click.assert_awaited_once()
    assert result.success is True
    assert result.artifact_path is None
    assert result.failure_category is None
    assert "click ran" in result.detail
    assert "screenshot exploded" in result.detail


@pytest.mark.asyncio
async def test_type_whose_after_screenshot_fails_is_reported_as_run(tmp_path: Path) -> None:
    page = _page()
    executor = _executor(tmp_path, page)
    _boom(executor)

    result = await executor.execute(AgentAction(action_type=ActionType.TYPE, text="hello"))

    page.keyboard.type.assert_awaited_once_with("hello")
    assert result.success is True
    assert result.artifact_path is None
    assert "type ran" in result.detail
    assert "type failed:" not in result.detail


@pytest.mark.asyncio
async def test_scroll_whose_settle_fails_is_reported_as_run(tmp_path: Path) -> None:
    page = _page()
    executor = _executor(tmp_path, page)
    executor.settle_now = AsyncMock(side_effect=RuntimeError("settle exploded"))

    result = await executor.execute(AgentAction(action_type=ActionType.SCROLL, x=50, y=50, scroll_amount=300))

    page.mouse.wheel.assert_awaited_once()
    assert result.success is True
    assert result.artifact_path is None
    assert "scroll ran" in result.detail
    assert "settle exploded" in result.detail


@pytest.mark.asyncio
async def test_a_click_that_fails_before_input_is_still_a_failure(tmp_path: Path) -> None:
    page = _page()
    page.mouse.click = AsyncMock(side_effect=RuntimeError("target closed"))
    executor = _executor(tmp_path, page)

    result = await executor.execute(AgentAction(action_type=ActionType.CLICK, x=10, y=20))

    assert result.success is False
    assert result.detail.startswith("click failed:")
    assert "target closed" in result.detail


@pytest.mark.asyncio
async def test_a_type_that_fails_between_the_focus_click_and_the_keys_stays_a_failure(tmp_path: Path) -> None:
    page = _page()
    page.keyboard.type = AsyncMock(side_effect=RuntimeError("keyboard gone"))
    executor = _executor(tmp_path, page)

    result = await executor.execute(AgentAction(action_type=ActionType.TYPE, text="hi", x=5, y=5))

    assert result.success is False
    assert result.detail.startswith("type failed:")


@pytest.mark.asyncio
async def test_a_secret_that_cannot_be_resolved_still_says_type_failed(tmp_path: Path) -> None:
    page = _page()
    executor = _executor(tmp_path, page)

    result = await executor.execute(AgentAction(action_type=ActionType.TYPE, text="{{secret:NO_SUCH_SECRET}}"))

    assert result.success is False
    assert result.detail.startswith("type failed:")
    page.keyboard.type.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_type_whose_enter_fails_is_a_failure_that_says_the_text_was_typed(tmp_path: Path) -> None:
    page = _page()
    page.keyboard.press = AsyncMock(side_effect=RuntimeError("enter exploded"))
    executor = _executor(tmp_path, page)

    result = await executor.execute(AgentAction(action_type=ActionType.TYPE, text="hello", press_enter=True))

    page.keyboard.type.assert_awaited_once_with("hello")
    assert result.success is False
    assert result.artifact_path is None
    assert result.detail.startswith("type ran but Enter failed:")
    assert not result.detail.startswith("type failed:")  # the done check reads that one as a refusal before any key


@pytest.mark.asyncio
async def test_done_check_counts_the_text_but_not_the_enter_of_a_type_whose_enter_failed() -> None:
    from operon.agent.done_proof import LoggedAction, _collect_executed

    executed = {
        "action": {"action_type": "type", "text": "hello", "press_enter": True},
        "success": False,
        "detail": "type ran but Enter failed: enter exploded",
        "failure_category": "execution_error",
    }
    found: list[LoggedAction] = []
    _collect_executed(executed, found)

    assert any(a.action_type == "type" and a.text == "hello" for a in found)
    assert not any(a.action_type == "press_key" for a in found)


def _upload_executor(tmp_path: Path):
    page = _page()
    executor = _executor(tmp_path, page)
    executor._run_headless[executor._current_run_id or ""] = False
    executor._headless = False
    return executor


def _upload_action() -> AgentAction:
    return AgentAction(action_type=ActionType.UPLOAD_FILE_NATIVE, x=10, y=20, text="/tmp/f.txt")


@pytest.mark.asyncio
async def test_native_upload_macro_failure_survives_a_failing_capture(tmp_path: Path) -> None:
    from unittest.mock import patch

    from operon.executor.os_picker_macro import PickerMacroResult, PickerOutcome
    from operon.models.common import FailureCategory

    executor = _upload_executor(tmp_path)
    _boom(executor)
    macro = PickerMacroResult(outcome=PickerOutcome.FILE_NOT_REFLECTED, detail="file not reflected")
    with patch("operon.executor.browser_native.run_os_picker_macro", return_value=macro):
        result = await executor.execute(_upload_action())

    assert result.success is False
    assert result.failure_category is FailureCategory.FILE_NOT_REFLECTED
    assert result.artifact_path is None
    assert "file not reflected" in result.detail


@pytest.mark.asyncio
async def test_native_upload_macro_exception_is_a_failure(tmp_path: Path) -> None:
    from unittest.mock import patch

    executor = _upload_executor(tmp_path)
    with patch("operon.executor.browser_native.run_os_picker_macro", side_effect=RuntimeError("macro exploded")):
        result = await executor.execute(_upload_action())

    assert result.success is False
    assert result.detail.startswith("upload_file_native failed:")
    assert "macro exploded" in result.detail


@pytest.mark.asyncio
async def test_native_upload_success_with_a_failing_capture_is_reported_as_run(tmp_path: Path) -> None:
    from unittest.mock import patch

    from operon.executor.os_picker_macro import PickerMacroResult, PickerOutcome

    executor = _upload_executor(tmp_path)
    _boom(executor)
    macro = PickerMacroResult(outcome=PickerOutcome.SUCCESS, detail="picked")
    with patch("operon.executor.browser_native.run_os_picker_macro", return_value=macro):
        result = await executor.execute(_upload_action())

    assert result.success is True
    assert result.artifact_path is None
    assert "upload_file_native ran" in result.detail
