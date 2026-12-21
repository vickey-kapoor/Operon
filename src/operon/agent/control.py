"""Operator control state the agent reads each step.

A ``/ws/stream`` client sets these (``api/ws_stream.py`` writes them); the
loop only reads them. Living in the agent layer keeps that
dependency pointing api -> agent, so agent code never imports the API.

- confidence threshold: pause for approval when a decision's confidence is below
  it (0.0 = off). A session-wide setting.
- disabled rules: rule-engine primitives the operator switched off. Session-wide.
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


def person_words(hint: str) -> str:
    """What the person wrote in ``hint``: a decline's or a hand back's fixed wording is Operon's, not
    theirs, so it is dropped (a decline with no words names no action, and would read as a ban on any
    later one). Any other hint is the person's own text."""
    for fixed, joiner in ((DECLINE_HINT, DECLINE_INSTEAD), (HAND_BACK_HINT, HAND_BACK_SAYS)):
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
        runtime.run(run_id).override_hint = hint
    elif (context := runtime.peek_run(run_id)) is not None:
        context.override_hint = None


def queue_note(run_id: str, note: str, *, limit: int = 4000) -> None:
    """Add the person's ``note`` after any message still waiting for the next step (KAN-391).

    A message has its own slot, apart from the override hint a decline, a live-view correction or a
    hand back writes, so none of them replaces the other and a message never counts as a correction.
    Several messages before one step are read together, oldest first; past ``limit`` characters the
    oldest words go."""
    context = current_runtime().run(run_id)
    pending = context.person_note
    context.person_note = (f"{pending}\n{note}" if pending else note)[-limit:]


def peek_person_note(run_id: str) -> str | None:
    context = current_runtime().peek_run(run_id)
    return None if context is None else context.person_note


def consume_person_note(run_id: str) -> str | None:
    """Pop and return the person's pending message for ``run_id`` (one-shot)."""
    context = current_runtime().peek_run(run_id)
    if context is None:
        return None
    note, context.person_note = context.person_note, None
    return note


def peek_override_hint(run_id: str) -> str | None:
    """Return the pending override hint for ``run_id`` without popping it (None: no run context)."""
    context = current_runtime().peek_run(run_id)
    return None if context is None else context.override_hint


async def restore_override_hint_if_still_waiting(
    run_store: Any, run_id: str, ours: str | None, previous: str | None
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
        set_override_hint(run_id, previous)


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
                set_override_hint(run_id, previous_hint)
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
    hint, context.override_hint = context.override_hint, None
    return hint


def reset() -> None:
    """Restore defaults (tests)."""
    runtime = current_runtime()
    runtime.control.confidence_threshold = 0.0
    for context in runtime.runs.values():
        context.override_hint = None
