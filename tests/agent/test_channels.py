"""KAN-274: count which way the model acted (code, structure, pixels) per step and run."""

from __future__ import annotations

import json

import pytest

from evals.harness import run_scenario
from evals.scenarios import cu_click_then_done
from operon.agent.channels import (
    CODE,
    OTHER,
    PIXELS,
    STRUCTURE,
    STRUCTURE_TOOLS,
    classify_action,
    count_channels,
    structure_problems,
)
from operon.models.execution import ExecutedAction, ToolOutput
from operon.models.logs import StepLog
from operon.models.policy import ActionType, AgentAction
from tests.fixtures.batches import batch, failed_batch, stopped_batch

_OTHER = {ActionType.WAIT, ActionType.WAIT_FOR_USER, ActionType.STOP}


def _executed(action: AgentAction, **kw) -> ExecutedAction:
    return ExecutedAction(action=action, success=True, detail="ok", **kw)


def _tool(name: str) -> AgentAction:
    return AgentAction(action_type=ActionType.TOOL, tool=name, tool_args={})


def _wait() -> AgentAction:
    return AgentAction(action_type=ActionType.WAIT, wait_ms=100)


@pytest.mark.parametrize("action_type", [t for t in ActionType if t not in (ActionType.TOOL, ActionType.BATCH)])
def test_every_non_tool_action_type_is_classified(action_type):
    action = AgentAction.model_construct(action_type=action_type)
    assert classify_action(action) == (OTHER if action_type in _OTHER else PIXELS)


def test_tools_split_into_structure_and_code():
    for name in STRUCTURE_TOOLS:
        assert classify_action(_tool(name)) == STRUCTURE
    for name in ("read_file", "list_dir", "write_file", "run_shell", "http_get"):
        assert classify_action(_tool(name)) == CODE


def test_batch_counts_only_children_that_ran():
    children = [_wait(), _tool("read_file"), _tool("act_on_controls"), _wait()]
    batch = AgentAction(action_type=ActionType.BATCH, actions=children)
    # Tool calls count from their outputs; a tool that was never reached has none.
    ran = [ToolOutput(tool="read_file", ok=True, output="x"), ToolOutput(tool="act_on_controls", ok=True, output="x")]
    assert count_channels(_executed(batch, tool_outputs=ran)) == {OTHER: 2, CODE: 1, STRUCTURE: 1}
    # Stopped on child 1: that tool ran and failed (it has an output), the later ones never ran.
    failed = [ToolOutput(tool="read_file", ok=False, output="boom")]
    assert count_channels(_executed(batch, batch_failed_index=1, tool_outputs=failed)) == {OTHER: 1, CODE: 1}
    # Stopped on child 2 before it ran (blocked): no output for it, so it is not counted.
    assert count_channels(_executed(batch, batch_failed_index=2, tool_outputs=failed)) == {OTHER: 1, CODE: 1}
    assert count_channels(_executed(_wait())) == {OTHER: 1}


def test_a_failed_inner_batch_does_not_count_tools_that_never_ran():
    inner = AgentAction(action_type=ActionType.BATCH, actions=[_tool("read_file"), _tool("write_file")])
    outer = AgentAction(action_type=ActionType.BATCH, actions=[_wait(), inner])
    first_failed = [ToolOutput(tool="read_file", ok=False, output="boom")]
    got = count_channels(_executed(outer, batch_failed_index=1, tool_outputs=first_failed))
    assert got == {OTHER: 1, CODE: 1}


def test_structure_problem_kinds():
    outputs = [
        ToolOutput(tool="act_on_controls", ok=False, output="Refused: not allowed"),
        ToolOutput(tool="read_controls", ok=False, output="read_controls failed: boom"),
        ToolOutput(tool="read_controls", ok=False, output="NO_TREE"),
        ToolOutput(tool="read_controls", ok=False, output="boom"),
        ToolOutput(tool="read_controls", ok=True, output="refused? fine"),
        ToolOutput(tool="read_file", ok=False, output="refused"),
        ToolOutput(tool="read_controls", ok=True, output="No controls found."),
        ToolOutput(tool="act_on_controls", ok=False, output="The window changed since you looked."),
        ToolOutput(tool="act_on_controls", ok=False, output="a3 is no longer on the screen; nothing was sent."),
    ]
    got = structure_problems(_executed(_tool("act_on_controls"), tool_outputs=outputs))
    assert got == {"refused": 3, "no_tree": 1, "failed": 3}
    assert structure_problems(_executed(_wait())) == {}


async def test_loop_run_totals_add_up_to_executed_steps(tmp_path):
    result = await run_scenario(cu_click_then_done(), root=tmp_path)
    assert result.action_channels.get("pixels", 0) >= 1
    assert sum(result.action_channels.values()) >= result.steps - 1 > 0
    assert result.structure_problems == {}

    # Each step's log row carries its own counts; a row without the fields still loads.
    rows = [json.loads(line) for f in tmp_path.rglob("run.jsonl") for line in f.read_text().splitlines()]
    steps = [r for r in rows if "executed_action" in r and "step_id" in r]
    assert steps and all(r["action_channels"] for r in steps)
    assert sum(sum(r["action_channels"].values()) for r in steps) == sum(result.action_channels.values())
    old = {k: v for k, v in steps[0].items() if k not in ("action_channels", "structure_problems")}
    loaded = StepLog.model_validate(old)
    assert loaded.action_channels == {} and loaded.structure_problems == {}


def test_nested_batch_counts_its_leaves_not_the_inner_batch():
    inner = AgentAction(action_type=ActionType.BATCH, actions=[_tool("read_file"), _tool("write_file")])
    outer = AgentAction(action_type=ActionType.BATCH, actions=[inner, _tool("read_controls")])
    ran = [ToolOutput(tool=t, ok=True, output="x") for t in ("read_file", "write_file", "read_controls")]
    assert count_channels(_executed(outer, tool_outputs=ran)) == {CODE: 2, STRUCTURE: 1}


def test_an_action_the_fresh_look_skipped_is_not_counted():
    from operon.models.common import FailureCategory

    batch = AgentAction(action_type=ActionType.BATCH, actions=[_wait(), _wait()])
    for action in (_wait(), batch):
        skipped = _executed(action, failure_category=FailureCategory.STALE_TARGET_BEFORE_ACTION)
        assert count_channels(skipped) == {}


def test_a_batch_that_stopped_after_a_child_ran_counts_that_child():
    batch = AgentAction(action_type=ActionType.BATCH, actions=[_wait(), _wait(), _wait()])
    stopped = ExecutedAction(action=batch, success=True, detail="dialog", batch_failed_index=0)
    assert count_channels(stopped) == {OTHER: 1}
    failed = ExecutedAction(action=batch, success=False, detail="blocked", batch_failed_index=1)
    assert count_channels(failed) == {OTHER: 1}


def test_a_populated_control_list_is_not_an_empty_screen():
    listing = 'a1 textbox "no_tree" value "no controls found here"'
    out = ToolOutput(tool="read_controls", ok=True, output=listing)
    assert structure_problems(_executed(_tool("read_controls"), tool_outputs=[out])) == {}


def test_a_nested_batch_that_stopped_or_failed_counts_only_what_ran():
    click = AgentAction(action_type=ActionType.CLICK, x=1, y=2)
    inner = batch(click, click, click)
    outer = batch(_wait(), inner, click)

    stopped = stopped_batch(outer, 1, stopped_batch(inner, 0))
    failed = failed_batch(outer, 1, failed_batch(inner, 2))

    assert count_channels(stopped) == {OTHER: 1, PIXELS: 1}
    assert count_channels(failed) == {OTHER: 1, PIXELS: 2}
