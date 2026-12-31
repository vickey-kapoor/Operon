"""KAN-400: input that ran is not reported as failed when the step after it (screenshot) fails."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from operon.agent.done_proof import LoggedAction, _collect_executed
from operon.executor import browser_native
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction
from tests.executor.test_browser_native_more_actions import _executor, _page


def _boom(executor) -> None:
    executor._capture_after = AsyncMock(side_effect=RuntimeError("screenshot exploded"))


def _logged(result: ExecutedAction) -> list[str]:
    """What the done check counts from this result, read from its saved form."""
    found: list[LoggedAction] = []
    _collect_executed(result.model_dump(mode="json"), found)
    return [action.action_type for action in found]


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
@pytest.mark.parametrize("broken", ["wait", "clear", "text"])
@pytest.mark.parametrize("batch", [False, True])
async def test_a_type_that_breaks_off_after_its_focus_click_counts_the_click_and_no_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, broken: str, batch: bool
) -> None:
    # KAN-444: "type failed:" is the refusal before any input, so the done check dropped the click.
    page = _page()
    boom = AsyncMock(side_effect=RuntimeError("keyboard gone"))
    if broken == "wait":
        monkeypatch.setattr(browser_native.asyncio, "sleep", boom)
    elif broken == "clear":
        page.keyboard.press = boom
    else:
        page.keyboard.type = boom
    action = AgentAction(action_type=ActionType.TYPE, text="hello", x=5, y=5, clear_before_typing=True)
    if batch:
        action = AgentAction(action_type=ActionType.BATCH, actions=[action])

    result = await _executor(tmp_path, page).execute(action)

    page.mouse.click.assert_awaited_once()
    assert result.success is False
    assert "Type failed: " in result.detail and "keyboard gone" in result.detail
    assert "may hold part of the text" in result.detail  # the model must not type it again blindly
    assert _logged(result) == ["click", "clipboard_lost"]


@pytest.mark.asyncio
@pytest.mark.parametrize("clear", [False, True])
async def test_a_type_with_no_point_that_breaks_off_may_have_typed(tmp_path: Path, clear: bool) -> None:
    page = _page()
    boom = AsyncMock(side_effect=RuntimeError("keyboard gone"))
    page.keyboard.press = page.keyboard.type = boom
    action = AgentAction(action_type=ActionType.TYPE, text="hello", clear_before_typing=clear)

    result = await _executor(tmp_path, page).execute(action)

    assert result.detail.startswith("Type failed: ") and "may hold part of the text" in result.detail
    assert _logged(result) == ["clipboard_lost"]


@pytest.mark.asyncio
async def test_a_type_whose_focus_click_fails_sent_nothing(tmp_path: Path) -> None:
    page = _page()
    page.mouse.click = AsyncMock(side_effect=RuntimeError("target closed"))

    result = await _executor(tmp_path, page).execute(AgentAction(action_type=ActionType.TYPE, text="hi", x=5, y=5))

    assert result.success is False
    assert result.detail.startswith("type failed:")
    page.keyboard.type.assert_not_awaited()
    assert _logged(result) == []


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


@pytest.fixture
def visible_browser(monkeypatch: pytest.MonkeyPatch) -> None:
    """tests/conftest.py turns on test-safe mode, which hides every browser and so refuses a native upload."""
    monkeypatch.setenv("OPERON_TEST_SAFE_MODE", "false")


def _upload_executor(tmp_path: Path):
    page = _page()
    executor = _executor(tmp_path, page)
    executor._run_headless[executor._current_run_id or ""] = False
    executor._headless = False
    executor._own_browser_pid = AsyncMock(return_value=4321)
    return executor


def _upload_action() -> AgentAction:
    return AgentAction(action_type=ActionType.UPLOAD_FILE_NATIVE, x=10, y=20, text="/tmp/f.txt")


@pytest.mark.asyncio
@pytest.mark.usefixtures("visible_browser")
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
@pytest.mark.usefixtures("visible_browser")
async def test_native_upload_macro_exception_is_a_failure(tmp_path: Path) -> None:
    from unittest.mock import patch

    executor = _upload_executor(tmp_path)
    with patch("operon.executor.browser_native.run_os_picker_macro", side_effect=RuntimeError("macro exploded")):
        result = await executor.execute(_upload_action())

    assert result.success is False
    assert result.detail.startswith("upload_file_native failed:")
    assert "macro exploded" in result.detail


@pytest.mark.asyncio
@pytest.mark.usefixtures("visible_browser")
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


_UPLOAD_PHRASE = "the upload control was clicked"


class _Chooser:
    """``page.expect_file_chooser``: leaving the block raises, or ``set_files`` on the chooser does."""

    def __init__(self, exit_error: Exception | None = None, set_error: Exception | None = None) -> None:
        self.exit_error = exit_error
        self.set_files = AsyncMock(side_effect=set_error)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        if exc_type is None and self.exit_error is not None:
            raise self.exit_error
        return False

    @property
    def value(self):
        async def _value():
            return self

        return _value()


def _chooser_executor(tmp_path: Path, **errors):
    page = _page()
    chooser = _Chooser(**errors)
    page.expect_file_chooser = lambda timeout: chooser
    return page, _executor(tmp_path, page)


def _maybe_batched(action: AgentAction, batched: bool) -> AgentAction:
    return AgentAction(action_type=ActionType.BATCH, actions=[action]) if batched else action


_UPLOAD = AgentAction(action_type=ActionType.UPLOAD_FILE, x=10, y=20, text="/tmp/f.txt")


@pytest.mark.asyncio
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("broken", ["exit_error", "set_error"])
@pytest.mark.parametrize("error", ["chooser gone", "nothing was sent"])
async def test_an_upload_that_fails_after_its_click_says_so_and_counts_the_click(
    tmp_path: Path, batched: bool, broken: str, error: str
) -> None:
    page, executor = _chooser_executor(tmp_path, **{broken: RuntimeError(error)})

    result = await executor.execute(_maybe_batched(_UPLOAD, batched))

    page.mouse.click.assert_awaited_once()
    assert result.success is False
    assert f"upload_file failed: {_UPLOAD_PHRASE}, but the file may not have been chosen: {error}" in result.detail
    assert _logged(result) == ["click"]


@pytest.mark.asyncio
@pytest.mark.parametrize("batched", [False, True])
async def test_an_upload_whose_click_fails_counts_no_click(tmp_path: Path, batched: bool) -> None:
    page, executor = _chooser_executor(tmp_path)
    page.mouse.click = AsyncMock(side_effect=RuntimeError("target closed"))

    result = await executor.execute(_maybe_batched(_UPLOAD, batched))

    assert result.success is False
    assert "upload_file failed: target closed" in result.detail
    assert _UPLOAD_PHRASE not in result.detail
    assert "click" not in _logged(result)


@pytest.mark.asyncio
@pytest.mark.parametrize("batched", [False, True])
async def test_a_successful_upload_counts_its_click(tmp_path: Path, batched: bool) -> None:
    _, executor = _chooser_executor(tmp_path)

    result = await executor.execute(_maybe_batched(_UPLOAD, batched))

    assert result.success is True
    assert _logged(result) == ["upload_file", "click"]


@pytest.mark.asyncio
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("outcome", [None, "PICKER_NOT_DETECTED", "FILE_NOT_REFLECTED", "NOT_IN_FRONT", "UNAVAILABLE"])
@pytest.mark.usefixtures("visible_browser")
async def test_a_native_upload_that_fails_after_its_click_says_so(
    tmp_path: Path, batched: bool, outcome: str | None
) -> None:
    from unittest.mock import patch

    from operon.executor.os_picker_macro import PickerMacroResult, PickerOutcome
    from operon.models.common import FailureCategory

    macro = {"side_effect": RuntimeError("macro broke")}
    category = FailureCategory.EXECUTION_ERROR
    if outcome is not None:
        macro = {"return_value": PickerMacroResult(outcome=PickerOutcome[outcome], detail="macro broke")}
        if outcome not in ("NOT_IN_FRONT", "UNAVAILABLE"):
            category = FailureCategory[outcome]
    executor = _upload_executor(tmp_path)
    with patch("operon.executor.browser_native.run_os_picker_macro", **macro):
        result = await executor.execute(_maybe_batched(_upload_action(), batched))

    assert result.success is False
    assert result.failure_category is category
    assert (
        f"upload_file_native failed: {_UPLOAD_PHRASE}, and the file window may still be open "
        "with part of the path in it: macro broke"
    ) in result.detail
    assert _logged(result) == ["click"]


@pytest.mark.asyncio
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize(("broken", "point"), [("press", True), ("click", True), ("press", False)])
@pytest.mark.parametrize("error", ["target closed", "nothing was sent"])
async def test_a_key_press_that_fails_says_whether_its_point_was_clicked(
    tmp_path: Path, batched: bool, broken: str, point: bool, error: str
) -> None:
    page = _page()
    target = page.keyboard if broken == "press" else page.mouse
    setattr(target, broken, AsyncMock(side_effect=RuntimeError(error)))
    xy = {"x": 10, "y": 20} if point else {}
    action = AgentAction(action_type=ActionType.PRESS_KEY, key="Enter", **xy)

    result = await _executor(tmp_path, page).execute(_maybe_batched(action, batched))

    assert result.success is False
    clicked = "the point was clicked, but the key may not have been pressed: " if broken == "press" and point else ""
    assert f"press_key failed: {clicked}{error}" in result.detail
    assert ("the point was clicked" in result.detail) is bool(clicked)
    if clicked:
        assert _logged(result) == ["click"]  # the click ran, the key may not have
