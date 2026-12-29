"""Running task note: progress memory for long tasks (KAN-102).

The loop builds one short text note from what it already holds, with no model call: the
task, the plan steps (when ``OPERON_PLANNER`` wrote a plan), the last few actions with their
verification outcome, and the step count. It is sent with each step as an advisory hint
(``source="task_note"``), the same channel as the plan and the change note.

Vision-only is intact: the note is text about what Operon did, never about the page.
It changes what the model sees, not what it does, so the thin harness gets it too.

Off by default (``OPERON_TASK_NOTE``). Rebuilt each step from the run's history, so a run
resumed after a restart gets the same note and no per-run state is kept.
"""

from __future__ import annotations

from collections.abc import Sequence

from operon.agent.done_proof import ran_leaves, sent_chars, typed_part_uncounted
from operon.agent.structure import ACT_ON_CONTROLS
from operon.agent.structure.runner import (
    failed_item_asked,
    failed_item_index,
    failed_item_uncertain,
    requested_items,
)
from operon.core.held_keys import holding_phrase
from operon.core.secret_text import (
    REDACTED,
    WITHHELD,
    cut_without_fragment,
    masked_for_model,
)
from operon.models.common import FailureCategory
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction
from operon.models.verification import VerificationResult, VerificationStatus

MAX_NOTE_CHARS = 1200
_MAX_TEXT_CHARS = 40
_MAX_PLAN_STEP_CHARS = 80

_VERBS = {
    ActionType.CLICK: "clicked",
    ActionType.DOUBLE_CLICK: "double-clicked",
    ActionType.TRIPLE_CLICK: "triple-clicked",
    ActionType.RIGHT_CLICK: "right-clicked",
    ActionType.HOVER: "hovered",
}


# The base form of each past-tense word a label or a note can start with.
_BASE_FORMS = {
    "chose": "choose", "clicked": "click", "copied": "copy", "did": "do", "double-clicked": "double-click",
    "dragged": "drag", "fetched": "fetch", "hovered": "hover", "launched": "launch", "listed": "list",
    "looked": "look", "opened": "open", "pressed": "press", "ran": "run", "right-clicked": "right-click",
    "scrolled": "scroll", "triple-clicked": "triple-click", "typed": "type", "uploaded": "upload", "used": "use",
    "visited": "visit", "waited": "wait", "wrote": "write",
}  # fmt: skip


def tried_to(phrase: str) -> str:
    """"Clicked (1, 2)" as "tried to click (1, 2)", for a step that failed or was refused (KAN-453)."""
    first, space, rest = phrase.partition(" ")
    first = first.lower()
    return f"tried to {_BASE_FORMS.get(first, first)}{space}{rest}"


def enter_failed(executed: object) -> bool:
    """Whether a type's text went in and only its Enter failed, alone or as the child a batch failed on.
    The model must not be told it did not type, or it types again."""
    detail = str(getattr(executed, "detail", "")).lower()
    marker = "type ran but enter failed:"
    return detail.startswith(marker) or f"batch failed on type: {marker}" in detail


def _sent_of(executed: ExecutedAction, typing: AgentAction, its: str = "") -> str:
    """"typed at least 400 of 600 chars" for a type that stopped part-way, or "" when none is confirmed,
    so the model does not type it all again. A masked saved copy has no true total (KAN-433), and a
    text with a secret gives no count at all."""
    sent = sent_chars(executed)
    if not sent:
        return "typed part of the text" if typed_part_uncounted(executed) else ""
    text = (typing.text or "").replace("\r\n", "\n")
    if not text or REDACTED in text or WITHHELD in text:
        return f"typed at least {sent} chars"
    return f"typed at least {sent} of {its}{len(text)} chars"


def _controls_done(action: AgentAction, output: object) -> str:
    """"used tool act_on_controls: 1 of 3 controls done, then failed" for a controls call that stopped after
    some had worked, so the model does not repeat them; "" when none is known to have (KAN-453). A control the
    page asked a question after counts as done."""
    if action.tool != ACT_ON_CONTROLS:
        return ""
    items = requested_items(action.tool_args)
    text = str(getattr(output, "output", ""))
    at = failed_item_index(items, text)
    if at is None:
        return ""
    if failed_item_asked(text, at):
        return f"used tool {action.tool}: {at + 1} of {len(items)} controls done, then the page asked a question"
    if not at:
        return ""
    # The one that failed may have been acted on too: the count is then only a floor.
    floor = "at least " if failed_item_uncertain(text, at) else ""
    return f"used tool {action.tool}: {floor}{at} of {len(items)} controls done, then failed"


def _short(text: str, limit: int = _MAX_TEXT_CHARS) -> str:
    joined = " ".join(text.split())
    # A stored secret with a double space or a line break no longer matches once joined, so the saved copies of the
    # note would keep it: mask before joining whenever joining changes the text (KAN-600).
    text = joined if joined == text else " ".join(masked_for_model(text).split())
    return text if len(text) <= limit else cut_without_fragment(text, limit - 3) + "..."


def _where(action: AgentAction) -> str:
    if action.x is not None and action.y is not None:
        return f"({action.x},{action.y})"
    if action.target_element_id:
        return f"element {action.target_element_id}"
    return ""


def describe_action(executed: ExecutedAction) -> str:
    """A short human-readable phrase for what one executed action did, or tried to do."""
    action = executed.action
    if action.action_type is ActionType.BATCH:
        return _describe_batch(executed) + holding_phrase(action.modifiers)
    held = holding_phrase(action.modifiers)
    got = ran_leaves(executed)
    if got.untyped:
        where = _where(action)
        text = (
            f"clicked {where}; the page asked a question before anything was typed"
            if where
            else "typed nothing: the page asked a question first"
        )
        return text + held
    text = _describe_action(action)
    if action.action_type in (ActionType.STOP, ActionType.WAIT_FOR_USER) or executed.success:
        return text + held
    if action.action_type is ActionType.TYPE:
        if enter_failed(executed):
            return f"{text}, then tried to press Enter{held}"
        if part := _sent_of(executed, action):
            where = _where(action)
            return f"{part}{f' into field at {where}' if where else ''}, then failed{held}"
        if action.press_enter:
            text += " and press Enter"
    if action.action_type is ActionType.TOOL and (part := _controls_done(action, next(iter(executed.tool_outputs or []), None))):
        return part + held
    text = tried_to(text) + held
    return text if got.ran else f"{text}; nothing was done"


def _describe_batch(executed: ExecutedAction) -> str:
    got = ran_leaves(executed)
    total = len(got.ran) + got.unrun
    if executed.failure_category is FailureCategory.STALE_TARGET_BEFORE_ACTION:
        return f"tried to run {total} actions in a row; nothing was done"
    if not executed.success and got.unfinished is None and not got.unrun:
        return f"tried to run {total} actions in a row"  # no usable index: which ones ran is unknown
    text = f"ran {f'{len(got.ran)} of {total}' if got.unrun else total} actions in a row"
    if got.untyped:
        text += "; the page asked a question before anything was typed in the last one"
    elif got.unfinished is not None:
        # It may have sent input before it failed, so say it was reached.
        name = got.unfinished.action_type.value.replace("_", " ")
        how = "typed its text but Enter failed" if enter_failed(executed) else "did not finish"
        if got.unfinished.action_type is ActionType.TYPE and (part := _sent_of(executed, got.unfinished, "its ")):
            how = f"{part}, then failed"
        if got.unfinished.action_type is ActionType.TOOL:
            # Outputs are saved in the order the tool calls ran, so the failed one follows those that ran.
            before = sum(leaf.action_type is ActionType.TOOL for leaf in got.ran)
            output = next(iter((executed.tool_outputs or [])[before:]), None)
            how = _controls_done(got.unfinished, output) or how
        text += f"; the next one ({name}) {how}"
    return text


def _describe_action(action: AgentAction) -> str:
    kind = action.action_type
    where = _where(action)
    if kind in _VERBS:
        return f"{_VERBS[kind]} {where}".strip()
    if kind is ActionType.TYPE:
        # The text itself stays out: it may be a password, and the note is sent and saved.
        what = f"typed {len(action.text)} chars" if action.text else "typed text"
        return f"{what} into field at {where}" if where else what
    if kind is ActionType.NAVIGATE:
        return f"opened {_short(action.url or '', 60)}".strip()
    if kind in (ActionType.PRESS_KEY, ActionType.HOTKEY):
        return f"pressed {action.key or action.text or 'a key'}"
    if kind is ActionType.SCROLL:
        direction = "sideways" if action.horizontal else ("up" if (action.scroll_amount or 0) > 0 else "down")
        return f"scrolled {direction}"
    if kind is ActionType.DRAG:
        return f"dragged from {where}".strip()
    if kind is ActionType.TOOL:
        return f"used tool {action.tool}"
    if kind is ActionType.LAUNCH_APP:
        return f"launched {_short(action.text or 'an app')}"
    if kind is ActionType.WAIT:
        return "waited"
    return f"{kind.value.replace('_', ' ')} {where}".strip()


def describe_outcome(executed: ExecutedAction, verification: VerificationResult | None) -> str:
    """The verification outcome in a few words."""
    if not executed.success:
        return "failed"
    if verification is None or verification.unchecked:
        return "done"
    status = verification.status
    if status in (VerificationStatus.SUCCESS, VerificationStatus.PROGRESSING_STABLE):
        return "success"
    if status is VerificationStatus.FAILURE:
        return "no visible change" if not verification.expected_outcome_met else "failed"
    return "unclear"


def build_task_note(
    intent: str,
    step_count: int,
    actions: Sequence[ExecutedAction],
    verifications: Sequence[VerificationResult],
    plan_steps: Sequence[str] = (),
    max_items: int = 8,
    max_chars: int = MAX_NOTE_CHARS,
) -> str:
    """The note text; "" when nothing has run yet (the first step needs no memory).

    Lines are numbered by position in the action list. When over ``max_chars``, the oldest action lines go first,
    then the plan, so the task and the latest action always stay.
    """
    if not actions:
        return ""
    recent = list(actions)[-max(1, max_items):]
    # Numbered by position in the action list: a pause bumps step_count without an action.
    first = len(actions) - len(recent) + 1
    lines = []
    for offset, executed in enumerate(recent):
        index = len(actions) - len(recent) + offset
        verification = verifications[index] if index < len(verifications) else None
        lines.append(f"{first + offset}. {describe_action(executed)} -> {describe_outcome(executed, verification)}")

    head = f"Task so far (step {step_count}): {_short(intent, 160)}"
    plan = ""
    if plan_steps:
        numbered = "; ".join(f"{i}. {_short(s, _MAX_PLAN_STEP_CHARS)}" for i, s in enumerate(plan_steps, 1))
        plan = f"Plan: {numbered}"

    def render(plan_text: str, action_lines: list[str]) -> str:
        parts = [head]
        if plan_text:
            parts.append(plan_text)
        parts.append("Last actions:\n" + "\n".join(action_lines))
        return "\n".join(parts)

    note = render(plan, lines)
    while len(note) > max_chars and len(lines) > 1:
        lines.pop(0)
        note = render(plan, lines)
    if len(note) > max_chars and plan:
        note = render("", lines)
    return note if len(note) <= max_chars else cut_without_fragment(note, max_chars - 3) + "..."
