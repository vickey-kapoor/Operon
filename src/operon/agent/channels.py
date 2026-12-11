"""Which way the model acted: code, structure or pixels (KAN-274).

Pure counting helpers. A step's action is one of:

- ``code``: a tool that reads or changes files, runs a command or fetches a URL
- ``structure``: a call to the structure tools (read or act on the screen's structure)
- ``pixels``: everything the model does by looking at and driving the screen
- ``other``: waiting, handing over to the person, stopping or finishing

Nothing here does I/O; the loop adds the counts to the step log and the run's state.
"""

from __future__ import annotations

from operon.agent.structure import STRUCTURE_TOOL_NAMES
from operon.models.common import FailureCategory
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction

CODE = "code"
STRUCTURE = "structure"
PIXELS = "pixels"
OTHER = "other"

# The structure tools (KAN-270): read_controls and act_on_controls.
STRUCTURE_TOOLS: frozenset[str] = frozenset(STRUCTURE_TOOL_NAMES)

_OTHER_ACTIONS = frozenset({ActionType.WAIT, ActionType.WAIT_FOR_USER, ActionType.STOP})


def classify_action(action: AgentAction) -> str:
    """The channel one (non-batch) action belongs to."""
    if action.action_type is ActionType.TOOL:
        return STRUCTURE if action.tool in STRUCTURE_TOOLS else CODE
    if action.action_type in _OTHER_ACTIONS:
        return OTHER
    return PIXELS


def _leaves(action: AgentAction) -> list[AgentAction]:
    """The actions that actually run: a batch is replaced by its children, however deeply nested."""
    if action.action_type is not ActionType.BATCH:
        return [action]
    found: list[AgentAction] = []
    for child in action.actions or []:
        found.extend(_leaves(child))
    return found


def count_channels(executed: ExecutedAction) -> dict[str, int]:
    """Channel counts for one executed action: only what ran.

    A batch counts the leaves of the children before its failed one. A tool call counts when it
    was attempted, which ``tool_outputs`` records (so a tool that failed counts, one the batch
    never reached does not). The child a failed batch stopped on is not counted, unless it was a
    tool call that ran: the executors set ``batch_failed_index`` for a child that failed and for
    one that was blocked before running, and only the tool outputs tell them apart. A batch
    that stopped with success (a dialog opened) did run that child, so it is counted.
    """
    if executed.failure_category is FailureCategory.STALE_TARGET_BEFORE_ACTION:
        return {}  # the fresh look skipped the action before it ran: nothing was done
    action = executed.action
    if action.action_type is not ActionType.BATCH:
        return {classify_action(action): 1}
    children = action.actions or []
    if executed.batch_failed_index is not None:
        # A successful result with an index means the batch stopped after that child ran (a
        # dialog opened); a failed one may have been blocked before it ran, so it is left out.
        stop = executed.batch_failed_index + (1 if executed.success else 0)
        children = children[:stop]
    counts: dict[str, int] = {}
    for child in children:
        for leaf in _leaves(child):
            if leaf.action_type is ActionType.TOOL and executed.tool_outputs is not None:
                continue  # counted from the tool outputs below
            channel = classify_action(leaf)
            counts[channel] = counts.get(channel, 0) + 1
    for out in executed.tool_outputs or []:
        channel = STRUCTURE if out.tool in STRUCTURE_TOOLS else CODE
        counts[channel] = counts.get(channel, 0) + 1
    return counts


# How the structure runner (KAN-270) starts its answer for a screen with no controls.
_EMPTY_SCREEN = "no controls found"
# Words in the structure runner's answers (KAN-270) for a call it did not run or could not finish.
_REFUSED_MARKS = ("refused", "nothing was", "changed since", "no longer", "not available", "needs '")


def structure_problems(executed: ExecutedAction) -> dict[str, int]:
    """Structure tool calls that did not work: ``refused`` (not allowed, not turned on, or the
    window changed since the model looked), ``no_tree`` (no controls found, even when the
    call itself succeeded) or ``failed``."""
    problems: dict[str, int] = {}
    for out in executed.tool_outputs or []:
        if out.tool not in STRUCTURE_TOOLS:
            continue
        text = out.output.strip().lower()
        # The runner's own empty-screen answer, matched at its start: a populated list can
        # hold control names with any words in them.
        empty = text.startswith(_EMPTY_SCREEN)
        if out.ok and not empty:
            continue
        if empty:
            kind = "no_tree"
        elif any(mark in text for mark in _REFUSED_MARKS):
            kind = "refused"
        else:
            kind = "failed"
        problems[kind] = problems.get(kind, 0) + 1
    return problems


def add_counts(total: dict[str, int], more: dict[str, int]) -> None:
    """Add ``more`` into ``total`` in place."""
    for key, value in more.items():
        total[key] = total.get(key, 0) + value
