"""A turn holding a tool call stops at a page dialog, like the browser's own batch (KAN-446).

No browser is launched: the real NativeBrowserExecutor under a ToolExecutor, on test doubles.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from operon.executor.tools import ToolExecutor
from operon.models.execution import ExecutedAction, ToolOutput
from operon.models.policy import ActionType, AgentAction

READ = AgentAction(action_type=ActionType.TOOL, tool="read_file", tool_args={"path": "a.txt"})
FIRST = AgentAction(action_type=ActionType.WAIT, wait_ms=1)
ASKS = AgentAction(action_type=ActionType.CLICK, x=1, y=1)  # raises the confirm
LAST = AgentAction(action_type=ActionType.CLICK, x=2, y=2)


def _batch(*children: AgentAction) -> AgentAction:
    return AgentAction(action_type=ActionType.BATCH, actions=list(children))


def _runner():
    return SimpleNamespace(run=AsyncMock(return_value=ToolOutput(tool="read_file", output="text", ok=True)))


@pytest.fixture()
def rig(monkeypatch):
    monkeypatch.setenv("OPERON_TEST_SAFE_MODE", "true")
    from operon.executor.browser_native import NativeBrowserExecutor

    browser = NativeBrowserExecutor(headless=True)
    browser._sessions = {}
    page = MagicMock()
    page.handlers = {}
    page.on = lambda event, fn: page.handlers.setdefault(event, fn)
    browser._attach_page_listeners(page, "r1")
    browser.set_current_run_id("r1")
    ran: list[AgentAction] = []
    browser_execute = browser.execute

    async def execute(action: AgentAction) -> ExecutedAction:
        if action.action_type is ActionType.BATCH:
            return await browser_execute(action)
        ran.append(action)
        if action == ASKS:
            dialog = SimpleNamespace(type="confirm", message="Sure?", accept=AsyncMock(), dismiss=AsyncMock())
            await page.handlers["dialog"](dialog)
        return ExecutedAction(action=action, success=True, detail="ok")

    with patch.object(browser, "execute", new=execute):
        yield ToolExecutor(browser, (), runner=_runner()), browser, ran


@pytest.mark.asyncio
async def test_a_turn_with_a_tool_call_stops_at_the_dialog(rig):
    tools, browser, ran = rig

    result = await tools.execute(_batch(READ, FIRST, ASKS, LAST))

    assert ran == [FIRST, ASKS]  # the last call never runs
    assert result.success is True and result.batch_failed_index == 2
    assert result.detail == "Batch stopped after click: the page asked a question (tool:ok, wait:ok, click:ok)"
    assert [o.tool for o in result.tool_outputs] == ["read_file"]
    assert browser.pop_pending_dialog("r1") == ("confirm", "Sure?", 2)
    assert browser._executing_child is None


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", [_batch(FIRST, ASKS, LAST), _batch(READ, ASKS, LAST)], ids=["gui", "tools"])
async def test_a_nested_batch_keeps_the_top_level_index(rig, nested):
    tools, browser, ran = rig

    result = await tools.execute(_batch(READ, nested, LAST))

    assert LAST not in ran
    assert result.batch_failed_index == 1 and result.inner_stopped_indexes == [1]
    assert browser.pop_pending_dialog("r1") == ("confirm", "Sure?", 1)
    assert browser._executing_child is None


@pytest.mark.asyncio
async def test_the_child_index_is_set_while_a_child_runs_and_cleared_when_it_raises(rig):
    tools, browser, _ran = rig
    seen: list[int | None] = []

    async def boom(*_args, **_kwargs):
        seen.append(browser._executing_child)
        raise RuntimeError("tool blew up")

    tools.runner.run = boom
    with pytest.raises(RuntimeError):
        await tools.execute(_batch(FIRST, READ))

    assert seen == [1]
    assert browser._executing_child is None


@pytest.mark.asyncio
async def test_the_child_index_covers_the_check_and_is_cleared_when_it_blocks(rig):
    tools, browser, _ran = rig
    seen: list[int | None] = []

    async def check(_child):
        seen.append(browser._executing_child)
        return "not allowed"

    tools.batch_child_check = check
    result = await tools.execute(_batch(READ, FIRST))

    assert result.success is False and result.batch_failed_index == 1
    assert seen == [1]
    assert browser._executing_child is None


@pytest.mark.asyncio
async def test_with_no_dialog_every_call_runs(rig):
    tools, browser, ran = rig

    result = await tools.execute(_batch(READ, FIRST, LAST))

    assert ran == [FIRST, LAST]
    assert result.success is True and result.batch_failed_index is None
    assert browser._executing_child is None


@pytest.mark.asyncio
async def test_an_executor_without_dialogs_runs_the_whole_turn():
    async def execute(action):
        return ExecutedAction(action=action, success=True, detail="ok")

    desktop = SimpleNamespace(execute=execute)

    result = await ToolExecutor(desktop, (), runner=_runner()).execute(_batch(READ, ASKS, LAST))

    assert result.success is True and result.detail == "Executed batch: tool:ok, click:ok, click:ok"
    assert not hasattr(desktop, "_executing_child")
