"""Operator control state the agent reads each step.

A ``/ws/stream`` client sets these (``api/ws_stream.py`` writes them); the
loop only reads them. Living in the agent layer keeps that
dependency pointing api -> agent, so agent code never imports the API.

- confidence threshold: pause for approval when a decision's confidence is below
  it (0.0 = off). A session-wide setting.
- override hints: a correction typed during a HITL pause, consumed once by the
  next step of the run it was sent for.

The values live on the process runtime (``operon.core.runtime``, KAN-156): the
session settings on ``current_runtime().control``, a run's hint on its ``RunContext``.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from operon.core.runtime import current_runtime
from operon.models.common import RunStatus

# The fixed words Operon puts in front of what the person typed in a decline and a hand back. The intent
# check keeps only the person's own words (KAN-407), so the loop strips these; the front door and the
# loop build their hints from the same constants.
DECLINE_HINT = "The user declined that action; do not do it."
DECLINE_INSTEAD = " Instead: "
HAND_BACK_HINT = (
    "The user took control of the screen and has now handed it back. The screen "
    "may have changed: look at it again before acting."
)
HAND_BACK_SAYS = " The user says: "
# KAN-634: what the model reads when a give-up that waited for the person goes on.
GAVE_UP_NOT_ENDED = "giving up did not end the task: a person is helping. Look at the screen and go on."
GAVE_UP_ANSWERED = "You gave up, and the person answered with their words in this turn's notes. Go on with the task."
# KAN-393: the answers to a plan pause.
PLAN_DECLINE_HINT = "The user read your plan and wants a different one. Write a new plan before you act."
PLAN_EDIT_HINT = "The user edited your plan before the start. Follow this edited plan as your plan."


def plan_edit_hint(plan_text: str, wrote: list[str], removed: list[str]) -> str:
    """The note for an edited plan. Line 2 is what the person changed, on one line, so ``person_words`` can
    keep it apart from the plan's lines, which are mostly the model's own."""
    changed = []
    if wrote:
        changed.append(f"Steps I wrote: {'; '.join(wrote)}.")
    if removed:
        changed.append(f"Steps I took out: {'; '.join(removed)}.")
    return "\n".join([
        PLAN_EDIT_HINT,
        " ".join(changed) or "I changed the order of the steps.",
        "The plan now:",
        plan_text,
    ])


def person_words(hint: str) -> str:
    """What the person wrote in ``hint``: a decline's or a hand back's fixed wording is Operon's, not
    theirs, so it is dropped (a decline with no words names no action, and would read as a ban on any
    later one). An edited plan (KAN-393) keeps only the line naming what the person changed. Any other hint
    is the person's own text."""
    if hint.startswith(PLAN_EDIT_HINT + "\n"):
        return hint.split("\n", 2)[1]
    for fixed, joiner in (
        (DECLINE_HINT, DECLINE_INSTEAD), (HAND_BACK_HINT, HAND_BACK_SAYS), (PLAN_DECLINE_HINT, DECLINE_INSTEAD),
    ):
        if hint.startswith(fixed):
            rest = hint[len(fixed):]
            return rest[len(joiner):].strip() if rest.startswith(joiner) else ""
    return hint


def get_confidence_threshold() -> float:
    return current_runtime().control.confidence_threshold


def set_confidence_threshold(value: float) -> float:
    """Clamp to [0, 1], store, and return the stored value."""
    control = current_runtime().control
    value = float(value)
    if value != value:  # NaN: clamping would turn it into 1.0 (every action gated)
        return control.confidence_threshold
    control.confidence_threshold = max(0.0, min(1.0, value))
    return control.confidence_threshold


def set_override_hint(run_id: str, hint: str | None) -> None:
    """Store ``hint`` for ``run_id``'s next step; an empty hint clears a pending one."""
    runtime = current_runtime()
    if hint:
        active = runtime.run(run_id)
        active.override_hint = hint
        active.override_hint_seq = _arrival(active)
    elif (context := runtime.peek_run(run_id)) is not None:
        context.override_hint = None


def set_aside_hint(run_id: str) -> None:
    """A give-up begins to wait (KAN-634): a correction still unread was not sent as a reply to it, so it is kept
    apart, where ``peek_override_hint`` does not see it."""
    context = current_runtime().peek_run(run_id)
    if context is not None and context.override_hint:
        context.earlier_hint = (context.override_hint_seq, context.override_hint)
        context.override_hint = None


def _arrival(context: Any) -> int:
    """The next arrival number of this run: hints and messages share it (KAN-407)."""
    context.arrivals += 1
    return context.arrivals


def queue_decision(run_id: str, sentence: str) -> None:
    """Keep ``sentence``, a decision of the person's, for the next step (KAN-395). With an override hint
    still unread it takes that hint's arrival number: the no and its words came together."""
    context = current_runtime().run(run_id)
    seq = context.override_hint_seq if context.override_hint else _arrival(context)
    context.decisions.append((seq, sentence))


def hand_back_unread(run_id: str) -> bool:
    """True when the unread hint is a hand back: a resume with it is not a no from the person (KAN-395)."""
    return (peek_override_hint(run_id) or "").startswith(HAND_BACK_HINT)


def take_decisions(run_id: str) -> list[tuple[int, str]]:
    """Return and clear the unread decisions, as (arrival number, sentence)."""
    context = current_runtime().peek_run(run_id)
    if context is None:
        return []
    decisions, context.decisions = context.decisions, []
    return decisions


def _joined(notes: list[tuple[int, str]]) -> str | None:
    return "\n".join(text for _seq, text in notes) or None


def queue_note(run_id: str, note: str, *, limit: int = 4000) -> None:
    """Add the person's ``note`` after any message still waiting for the next step (KAN-391).

    A message has its own slot, apart from the override hint a decline, a live-view correction or a
    hand back writes, so none of them replaces the other and a message never counts as a correction.
    Several messages before one step are read together, oldest first; past ``limit`` characters the
    oldest words go."""
    context = current_runtime().run(run_id)
    notes = context.person_notes
    notes.append((_arrival(context), note))
    over = len(_joined(notes) or "") - limit
    while over > 0:
        seq, oldest = notes[0]
        if len(oldest) <= over:
            notes.pop(0)
            over -= len(oldest) + 1  # and the line break after it
        else:
            notes[0] = (seq, oldest[over:])
            over = 0


def peek_person_note(run_id: str) -> str | None:
    context = current_runtime().peek_run(run_id)
    return None if context is None else _joined(context.person_notes)


def consume_person_note(run_id: str) -> str | None:
    """Pop and return the person's pending message for ``run_id`` (one-shot)."""
    context = current_runtime().peek_run(run_id)
    if context is None:
        return None
    notes, context.person_notes = context.person_notes, []
    return _joined(notes)


def pending_items(run_id: str) -> list[tuple[int, bool, str]]:
    """What the next step will consume, oldest first, as (arrival number, is_correction, text), each
    message apart. Reads only; nothing is popped."""
    context = current_runtime().peek_run(run_id)
    if context is None:
        return []
    items = [(seq, False, text) for seq, text in context.person_notes]
    if context.earlier_hint:
        items.append((context.earlier_hint[0], True, context.earlier_hint[1]))
    if context.override_hint:
        items.append((context.override_hint_seq, True, context.override_hint))
    return sorted(items)


def pending_in_arrival_order(run_id: str) -> list[tuple[bool, str]]:
    """``pending_items`` as (is_correction, text): the override hint in its place among the messages, with
    messages that arrived together joined (KAN-407, KAN-427)."""
    said: list[tuple[bool, str]] = []
    for _seq, is_correction, text in pending_items(run_id):
        if said and not is_correction and not said[-1][0]:
            said[-1] = (False, said[-1][1] + "\n" + text)
        else:
            said.append((is_correction, text))
    return said


def keep_instruction(run_id: str, entry_id: str, said: str, *, limit: int) -> None:
    """Keep the person's unmasked words for the intent check, in memory only (KAN-407)."""
    context = current_runtime().run(run_id)
    context.person_instructions = [*context.person_instructions, (entry_id, said)][-limit:]


def kept_instructions(run_id: str) -> list[tuple[str, str]]:
    context = current_runtime().peek_run(run_id)
    return [] if context is None else list(context.person_instructions)


def peek_override_hint(run_id: str) -> str | None:
    """Return the pending override hint for ``run_id`` without popping it (None: no run context)."""
    context = current_runtime().peek_run(run_id)
    return None if context is None else context.override_hint


def _override_hint_seq(run_id: str) -> int:
    context = current_runtime().peek_run(run_id)
    return 0 if context is None else context.override_hint_seq


def _put_back_hint(run_id: str, hint: str | None, seq: int) -> None:
    """Restore an earlier hint with the arrival number it had (KAN-407)."""
    set_override_hint(run_id, hint)
    if hint:
        current_runtime().run(run_id).override_hint_seq = seq


async def restore_override_hint_if_still_waiting(
    run_store: Any, run_id: str, ours: str | None, previous: str | None, *, previous_seq: int
) -> None:
    """Put ``previous`` back when a refused or failed resume left the run still waiting (KAN-308).

    Call it after a resume that raised: ``ours`` is the note this request queued. The earlier note is
    restored only if the run is still WAITING_FOR_USER and the queued note is still ``ours`` (a newer
    note stays). The status re-check relies on ``run_store.get_run`` returning the cached record
    without yielding (FileBackedRunStore), so nothing can accept the resume between the failure and
    the check. On any read error the note is kept.
    """
    try:
        record = await run_store.get_run(run_id)
    except Exception:  # on doubt keep the note
        return
    if (
        record is not None
        and record.status is RunStatus.WAITING_FOR_USER
        and peek_override_hint(run_id) == ours
    ):
        _put_back_hint(run_id, previous, previous_seq)


@asynccontextmanager
async def attempt_while_waiting(
    run_store: Any,
    run_id: str,
    record: Any,
    hint: str | None,
    *,
    on_abort: Callable[[], None] | None = None,
    **fields: Any,
) -> AsyncIterator[None]:
    """Apply a note and record fields that belong to a resume, and put them back if it is refused.

    The resume is the ``yield``. When it raises and the run is still ``WAITING_FOR_USER``, the note
    queued here is replaced with the one that was there before (a newer note is left alone) and each
    keyword field (``in_takeover``, ``force_fresh_perception``) returns to its previous value.
    ``on_abort`` runs then too, for state that is not on the record (who is driving the screen).
    A resume that was accepted (the run is no longer waiting) keeps the note and the fields (KAN-308).
    """
    stored = hint if hint else None
    previous_hint = peek_override_hint(run_id)
    previous_seq = _override_hint_seq(run_id)
    context = current_runtime().peek_run(run_id)
    earlier_decisions = 0 if context is None else len(context.decisions)
    previous_fields = {name: getattr(record, name) for name in fields}
    set_override_hint(run_id, stored)
    for name, value in fields.items():
        setattr(record, name, value)
    try:
        yield
    except BaseException:
        try:
            current = await run_store.get_run(run_id)
        except Exception:
            current = None
        if current is not None and current.status is RunStatus.WAITING_FOR_USER:
            if peek_override_hint(run_id) == stored:
                _put_back_hint(run_id, previous_hint, previous_seq)
            # A retry queues its own, so this attempt's decisions go (KAN-395).
            if (context := current_runtime().peek_run(run_id)) is not None:
                del context.decisions[earlier_decisions:]
            for name, value in previous_fields.items():
                setattr(record, name, value)
            if on_abort is not None:
                on_abort()
        raise


def consume_override_hint(run_id: str) -> str | None:
    """Pop and return the pending override hint for ``run_id`` (one-shot)."""
    context = current_runtime().peek_run(run_id)
    if context is None:
        return None
    earlier, context.earlier_hint = context.earlier_hint, None
    hint, context.override_hint = context.override_hint, None
    # Nobody reads the joined text today: the step reads pending_items. This call only clears both.
    return "\n".join(text for text in (earlier and earlier[1], hint) if text) or None


def reset() -> None:
    """Restore defaults (tests)."""
    runtime = current_runtime()
    runtime.control.confidence_threshold = 0.0
    for context in runtime.runs.values():
        context.override_hint = context.earlier_hint = None
        context.decisions.clear()
