"""Executed batches in the layout the executors write, built through ``executor/batch_detail.py``."""

from __future__ import annotations

from operon.executor.batch_detail import batch_failure_fields, batch_stop_fields
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction


def batch(*actions: AgentAction) -> AgentAction:
    return AgentAction(action_type=ActionType.BATCH, actions=list(actions))


def untyped(action: AgentAction) -> ExecutedAction:
    """A type whose focus click opened a dialog, so no text was sent."""
    return ExecutedAction(
        action=action, success=True, detail="Stopped before typing: the page asked a question", stopped_before_typing=True
    )


def stopped_batch(action: AgentAction, index: int, child: ExecutedAction | None = None) -> ExecutedAction:
    """A batch a page dialog stopped after its child ``index``; ``child`` is what that child returned."""
    stopping = action.actions[index]
    child = child or ExecutedAction(action=stopping, success=True, detail="ok")
    return ExecutedAction(action=action, success=True, **batch_stop_fields(stopping, child, index, []))


def failed_batch(action: AgentAction, index: int, child: ExecutedAction | None = None) -> ExecutedAction:
    """A batch that failed on its child ``index``."""
    failing = action.actions[index]
    child = child or ExecutedAction(action=failing, success=False, detail="nope")
    return ExecutedAction(action=action, success=False, **batch_failure_fields(failing, child, index))
