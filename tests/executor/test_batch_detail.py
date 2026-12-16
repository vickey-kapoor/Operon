"""KAN-344: every executor words and records a failed nested batch through executor/batch_detail.py.

The same three-deep failing batch goes through each executor that runs a BATCH. They must give the
same text and the same typed fields, so the done check reads data and not a text protocol copied
into five places.
"""

from __future__ import annotations

from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from operon.executor import batch_detail
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction


def _click() -> AgentAction:
    return AgentAction(action_type=ActionType.CLICK, x=1, y=2)


def _batch(*children: AgentAction) -> AgentAction:
    return AgentAction(action_type=ActionType.BATCH, actions=list(children))


def _nested() -> AgentAction:
    """outer[ middle[ inner[click, click(fails)] ] ]."""
    return _batch(_batch(_batch(_click(), _click())))


def _leaf_result(action: AgentAction) -> ExecutedAction:
    ok = action.x == 1 and action is not _FAILING["action"]
    return ExecutedAction(action=action, success=ok, detail="ok" if ok else "boom")


_FAILING: dict[str, AgentAction | None] = {"action": None}
_CHECK: dict[str, Any] = {"fn": None}


async def _drive_desktop(outer: AgentAction) -> ExecutedAction:
    from operon.executor.desktop import DesktopExecutor

    executor = DesktopExecutor.__new__(DesktopExecutor)
    executor.batch_child_check = _CHECK["fn"]

    async def execute(action: AgentAction) -> ExecutedAction:
        if action.action_type is ActionType.BATCH:
            return await DesktopExecutor._execute_batch(executor, action)
        return _leaf_result(action)

    setattr(executor, "execute", execute)
    return await DesktopExecutor._execute_batch(executor, outer)


async def _drive_browser(outer: AgentAction) -> ExecutedAction:
    from operon.executor.browser_native import NativeBrowserExecutor

    executor = NativeBrowserExecutor(headless=True)
    executor._sessions = {}
    executor.batch_child_check = _CHECK["fn"]

    async def execute(action: AgentAction) -> ExecutedAction:
        if action.action_type is ActionType.BATCH:
            return await executor._execute_batch(action)
        return _leaf_result(action)

    setattr(executor, "execute", execute)
    return await executor._execute_batch(outer)


async def _drive_tools(outer: AgentAction) -> ExecutedAction:
    from operon.executor.tools import ToolExecutor

    executor = ToolExecutor(SimpleNamespace(), (), runner=SimpleNamespace())
    executor.batch_child_check = _CHECK["fn"]

    async def execute(self: ToolExecutor, action: AgentAction) -> ExecutedAction:
        if action.action_type is ActionType.BATCH:
            return await ToolExecutor._run_batch(self, action)
        return _leaf_result(action)

    with patch.object(ToolExecutor, "execute", execute):
        return await executor.execute(outer)


async def _drive_osworld(outer: AgentAction) -> ExecutedAction:
    from operon.environments.osworld import OSWorldExecutor

    executor = OSWorldExecutor.__new__(OSWorldExecutor)
    executor.batch_child_check = _CHECK["fn"]
    real = OSWorldExecutor._execute_one

    async def execute_one(self: OSWorldExecutor, action: AgentAction, *, in_batch: bool = False):
        if action.action_type is ActionType.BATCH:
            return await real(self, action, in_batch=in_batch)
        return _leaf_result(action), False

    with patch.object(OSWorldExecutor, "_execute_one", execute_one):
        result, _ = await real(executor, outer)
    return result


async def _drive_remote(outer: AgentAction) -> ExecutedAction:
    from operon.environments.remote import RemoteDesktopExecutor

    executor = RemoteDesktopExecutor.__new__(RemoteDesktopExecutor)
    executor.batch_child_check = _CHECK["fn"]

    async def execute_one(self: RemoteDesktopExecutor, action: AgentAction) -> ExecutedAction:
        if action.action_type is ActionType.BATCH:  # the real one forwards a nested batch to the guest
            return await RemoteDesktopExecutor._execute_batch(self, action)
        return _leaf_result(action)

    with patch.object(RemoteDesktopExecutor, "_execute_one", execute_one):
        return await executor.execute(outer)


_DRIVERS = {
    "desktop": _drive_desktop,
    "browser": _drive_browser,
    "tools": _drive_tools,
    "osworld": _drive_osworld,
    "remote": _drive_remote,
}


@pytest.mark.asyncio
@pytest.mark.parametrize("name", sorted(_DRIVERS))
async def test_a_nested_failing_batch_has_the_same_text_and_fields_in_every_executor(name: str) -> None:
    outer = _nested()
    # the second click of the innermost batch fails
    middle = (outer.actions or [])[0]
    inner = (middle.actions or [])[0]
    _FAILING["action"] = (inner.actions or [])[1]
    modules = (
        "operon.executor.desktop",
        "operon.executor.browser_native",
        "operon.executor.tools",
        "operon.environments.osworld",
        "operon.environments.remote",
    )
    helper = MagicMock(wraps=batch_detail.batch_failure_fields)
    try:
        with ExitStack() as stack:
            for module in modules:  # each executor imported the helper by name
                stack.enter_context(patch(f"{module}.batch_failure_fields", helper))
            result = await _DRIVERS[name](outer)
    finally:
        _FAILING["action"] = None

    assert helper.call_count == 3, (
        f"the {name} executor must build a failed batch's detail and fields with "
        "operon.executor.batch_detail.batch_failure_fields (KAN-344), not its own text"
    )
    assert result.success is False
    assert result.batch_failed_index == 0
    assert result.inner_failed_indexes == [1, 0]
    assert result.detail == (
        "Batch failed on batch: Batch failed on batch: Batch failed on click: boom"
        "; inner batch failed at 1; inner batch failed at 0"
    )
    assert result.inner_stopped_indexes is None
    assert result.typed_prefix_chars is None
    assert result.stopped_before_typing is None


@pytest.mark.asyncio
@pytest.mark.parametrize("name", sorted(_DRIVERS))
async def test_a_child_the_check_refuses_has_the_same_text_and_fields_in_every_executor(name: str) -> None:
    outer = _batch(_click(), _click())

    async def refuse(child: AgentAction) -> str | None:
        return "the page changed"

    _CHECK["fn"] = refuse
    modules = (
        "operon.executor.desktop",
        "operon.executor.browser_native",
        "operon.executor.tools",
        "operon.environments.osworld",
        "operon.environments.remote",
    )
    helper = MagicMock(wraps=batch_detail.batch_blocked_fields)
    try:
        with ExitStack() as stack:
            for module in modules:
                stack.enter_context(patch(f"{module}.batch_blocked_fields", helper))
            result = await _DRIVERS[name](outer)
    finally:
        _CHECK["fn"] = None

    assert helper.call_count == 1, (
        f"the {name} executor must word a refused batch child with "
        "operon.executor.batch_detail.batch_blocked_fields (KAN-344), not its own text"
    )
    assert result.success is False
    assert result.batch_failed_index == 1
    assert result.detail == "Batch stopped before click: the page changed"


def test_the_helper_carries_the_typed_prefix_and_the_before_typing_flag_up_one_batch() -> None:
    typed = AgentAction(action_type=ActionType.TYPE, text="hello world")
    child = ExecutedAction(
        action=typed, success=False, detail="Stopped after typing at least 5 of 11 characters: stop",
        typed_prefix_chars=5,
    )
    fields = batch_detail.batch_failure_fields(typed, child, 2)
    assert fields["batch_failed_index"] == 2
    assert fields["typed_prefix_chars"] == 5
    assert fields["inner_failed_indexes"] is None
    stopped = ExecutedAction(action=typed, success=True, detail="Stopped before typing: x", stopped_before_typing=True)
    assert batch_detail.batch_failure_fields(typed, stopped, 0)["stopped_before_typing"] is True


def test_a_dialog_stop_keeps_deeper_marks_unless_the_type_never_started() -> None:
    inner = _batch(_click())
    deeper = ExecutedAction(action=inner, success=True, detail="x", batch_failed_index=0, inner_stopped_indexes=[3])
    fields = batch_detail.batch_stop_fields(inner, deeper, 1, ["batch:ok"])
    assert fields["inner_stopped_indexes"] == [3, 0]
    assert fields["detail"] == (
        "Batch stopped after batch: the page asked a question; inner batch stopped at 3; "
        "inner batch stopped at 0 (batch:ok)"
    )
    assert fields["batch_failed_index"] == 1
    never_typed = ExecutedAction(
        action=inner, success=True, detail="Stopped before typing: the page asked a question",
        batch_failed_index=0, inner_stopped_indexes=[3],
    )
    fields = batch_detail.batch_stop_fields(inner, never_typed, 1, ["batch:ok"])
    assert fields["inner_stopped_indexes"] == [3, 0]  # the typed field keeps every deeper index
    assert fields["stopped_before_typing"] is True
    assert "Stopped before typing" in fields["detail"]
