"""What a run started from a phone may not do (KAN-557, RFC 0005): no file or shell tools.

The loop asks at the one place the model's action runs, so it holds for batches, held calls and a resume
from the PC alike. Tools are an allow-list, so one added later is refused until it is put here."""

from __future__ import annotations

from operon.agent.policy.file_guard import FILE_PATH_ACTIONS
from operon.agent.structure import STRUCTURE_TOOL_NAMES
from operon.agent.tools import HTTP_GET
from operon.models.common import FailureCategory, LoopStage
from operon.models.execution import ExecutedAction, ToolOutput
from operon.models.policy import ActionType, AgentAction

PHONE_TOOLS = frozenset({HTTP_GET, *STRUCTURE_TOOL_NAMES})
# Every action the file guard judges (so a new one is refused too); tools have the allow-list above.
_FILE_ACTIONS = FILE_PATH_ACTIONS - {ActionType.TOOL}


def _leaves(action: AgentAction) -> list[AgentAction]:
    if action.action_type is not ActionType.BATCH:
        return [action]
    return [leaf for child in action.actions or [] for leaf in _leaves(child)]


def _refused(leaf: AgentAction) -> bool:
    if leaf.action_type is ActionType.TOOL:
        return leaf.tool not in PHONE_TOOLS
    return leaf.action_type in _FILE_ACTIONS


def phone_refusal(action: AgentAction) -> str | None:
    """Why ``action`` may not run in a phone run, or None. One refused part refuses the whole turn."""
    for leaf in _leaves(action):
        if _refused(leaf):
            name = leaf.tool or leaf.action_type.value
            return (f"Not run: {name} is not available in a task started from a phone (no files, uploads or "
                    "shell). Nothing in this turn ran. Do the task another way, or say it cannot be done.")
    return None


def refused_result(action: AgentAction, reason: str) -> ExecutedAction:
    """A failed action with one answer per tool call, so the model hears it for each."""
    outputs = [
        ToolOutput(tool=leaf.tool or "tool", ok=False, output=reason)
        for leaf in _leaves(action)
        if leaf.action_type is ActionType.TOOL
    ]
    return ExecutedAction(
        action=action,
        success=False,
        detail=reason,
        failure_category=FailureCategory.EXECUTION_ERROR,
        failure_stage=LoopStage.EXECUTE,
        tool_outputs=outputs or None,
    )
