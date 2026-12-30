"""The one place that decides what state a run is in, for every view of it (KAN-580).

A saved "running" status only says what the run was doing when it was last saved. Whether
anything still runs it is judged here from evidence (this process, the owner file, when the
state was saved), so the list, the header and the report always say the same.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from operon.agent.done_proof import GAVE_UP_PREFIX
from operon.agent.failure_cause import DETAIL_LIMIT, cause_from_state
from operon.agent.pause_words import KEPT_JOINERS, show_hidden
from operon.agent.running_plan import saved_words
from operon.api.plan_view import plan_field
from operon.core.answer_text import plain_answer
from operon.core.paths import safe_run_dir
from operon.core.runtime import current_runtime
from operon.core.secret_text import (
    REDACTED,
    WITHHELD,
    mask_for_api,
    says_more_than_secrets,
)
from operon.core.settings import get_settings
from operon.models import task_model
from operon.models.common import ModelErrorKind, RunFailureCause, RunStatus
from operon.models.policy import ActionType
from operon.store import owner as run_owner
from operon.store.checkpoints import is_interrupted
from operon.store.run_store import FileBackedRunStore

# A run with no owner file, saved more recently than this, may still be running.
ABANDONED_AFTER_S = 120.0


class RunState(StrEnum):
    WORKING = "working"
    NEEDS_YOU = "needs_you"
    FINISHED = "finished"
    COULDNT_FINISH = "couldnt_finish"
    STOPPED = "stopped"
    NEVER_STARTED = "never_started"


LABELS = {
    RunState.WORKING: "Working",
    RunState.NEEDS_YOU: "Needs you",
    RunState.FINISHED: "Finished",
    RunState.COULDNT_FINISH: "Couldn't finish",
    RunState.STOPPED: "Stopped",
    RunState.NEVER_STARTED: "Never started",
}
OVER = frozenset({RunState.FINISHED, RunState.COULDNT_FINISH, RunState.STOPPED, RunState.NEVER_STARTED})
_IN_FLIGHT = frozenset({RunStatus.PENDING, RunStatus.RUNNING})

_CLOSED_EARLY = ("Operon closed before this task was done", "Start it again to finish it.")
# A dead run is flagged for a resume only when the server next starts (OPERON_CHECKPOINTS).
_RESTART_TO_RESUME = "Restart Operon to resume it, or start it again."
_OTHER = ("Operon couldn't finish this task", "Try again, or word the task differently.")
_OTHER_DETAILS = "Details are in the report below."
# What went wrong and what to try, by failure cause. A cause not listed claims nothing: ``_OTHER``.
_FAILURES: dict[str, tuple[str, str]] = {
    RunFailureCause.MAX_STEPS.value: (
        "Operon ran out of steps",
        "It used all {n} steps before the task was done. Try again with a higher limit in Settings, "
        "or split the task into smaller ones."),
    RunFailureCause.MODEL_GAVE_UP.value: (
        "Operon gave up on this task", "Try again with more detail, or name another site."),
    RunFailureCause.MODEL_ONLY_TALKED.value: (
        "Operon answered in words and took no action", "Try again and say what to open or do first."),
    RunFailureCause.API_ERROR.value: (
        "Operon couldn't get an answer from the AI model",
        "Check the internet connection and the model's API key, then try again."),
    RunFailureCause.ENVIRONMENT_ERROR.value: (
        "The computer Operon was using stopped answering", "Wait a few minutes, then try again."),
    RunFailureCause.MODEL_BLOCKED.value: (
        "The AI model refused to go on", "Try again with the task worded differently."),
    RunFailureCause.PERCEPTION_FAILED.value: (
        "Operon couldn't read the screen",
        "Try again. If it happens again, check that the page or app is open."),
    RunFailureCause.RUN_CRASHED.value: (
        "Operon hit an error of its own", "Try again."),
    RunFailureCause.COST_LIMIT.value: (
        "This task reached its dollar limit",
        "It stopped before the task was done. Raise the limit (setting OPERON_MAX_TASK_USD) "
        "or split the task into smaller ones."),
    # One cause for two limits (the whole task, one step), so the words fit both.
    RunFailureCause.TIME_LIMIT.value: (
        "This task reached a time limit",
        "It stopped before the task was done because the task, or one step of it, took too long. Raise that "
        "limit (setting OPERON_MAX_TASK_MINUTES or OPERON_MAX_STEP_SECONDS) or split the task into smaller ones."),
    RunFailureCause.INTERRUPTED.value: _CLOSED_EARLY,
}
# KAN-635: an api_error whose kind is known says it; an unknown kind keeps the API_ERROR words above.
_MODEL_ERRORS: dict[str, tuple[str, str]] = {
    # A 403 can also mean a model the key may not use, or an API turned off for it, so the words claim no more.
    ModelErrorKind.KEY_REFUSED.value: (
        "The AI model didn't accept the key for this request",
        "Check the API key and that it may use this model, then try again."),
    ModelErrorKind.LIMIT_REACHED.value: (
        "The AI model said there were too many requests, or a limit is used up",
        "Wait a few minutes. If it happens again, check the limits of your AI account."),
    ModelErrorKind.SERVICE_PROBLEM.value: (
        "The AI model's service is not working right now", "Try again in a few minutes."),
    ModelErrorKind.NOT_REACHED.value: (
        "Operon couldn't reach the AI model, or it didn't answer in time", "Check the internet connection, then try again."),
    ModelErrorKind.MODEL_UNAVAILABLE.value: (
        "The AI model's service does not offer this model to your key",
        "Check that your account may use this model, or try again with another one."),
}
# KAN-626: an error of unknown kind from a named company; an account without credit can answer this way too.
_UNKNOWN_FROM_COMPANY = "Check the internet connection, your API key and your account's credit, then try again."
# The model's own words on the card (its reason for giving up, the plan step it was on) are cut here.
_QUOTE_LIMIT = 200
# Those words must not close the card's quote and go on as if Operon said them, so their double quotes become
# single ones, and a run of single ones becomes one. ``onTheCard`` (runroom.js) does the same before it compares.
_SINGLE_QUOTES = str.maketrans({
    **dict.fromkeys("\u201c\u201e\u201f\u301d\u275d\u2760\u2e42\U0001f676\U0001f678\u00ab", "\u2018"),
    **dict.fromkeys("\u201d\u301e\u301f\u2033\u275e\u02ba\u02ee\U0001f677\u00bb", "\u2019"),
    **dict.fromkeys('"\uff02', "'"),
})
_SINGLES = "'\u2018\u2019\u201a\u201b`\u00b4\u2032\u2035\u02b9\u02bb\u02bc\u02c8\uff07\uff40\u275b\u275c\u275f"
_QUOTE_RUN = re.compile(f"([{_SINGLES}])[{_SINGLES}]+")  # two in a row read as a double quote
# Letters to Unicode that show as nothing (Hangul fillers): a text of only these says nothing.
_BLANK_LETTERS = str.maketrans("", "", "\u115f\u1160\u3164\uffa0")
_LIMIT_CAUSES = frozenset({
    RunFailureCause.MAX_STEPS.value, RunFailureCause.TIME_LIMIT.value, RunFailureCause.COST_LIMIT.value})
_GAVE_UP_SAID = "Operon gave up"  # the title when the card also says why
# KAN-627: the word-only stop of a run that did act, so the title above would not be true.
_TALKED_AFTER_ACTING = (
    "Operon stopped acting before the task was done",
    "Its last replies were only words. Look at what it did, then try again or word the task differently.")
_NOT_ACTIONS = frozenset({ActionType.WAIT, ActionType.STOP, ActionType.WAIT_FOR_USER})
# What the report below also holds, said only when the run saved its own words (``failure_detail``).
_SEE_BELOW: dict[str, str] = {
    RunFailureCause.MODEL_GAVE_UP.value: "What it said is in the report below.",  # KAN-635: only when cut
    RunFailureCause.RUN_CRASHED.value: "The exact error is in the report below.",
    RunFailureCause.TIME_LIMIT.value: "The exact limit is in the report below.",
}


@dataclass(frozen=True)
class Evidence:
    """What the disk and this process say about a pending or running run."""

    running: bool = True
    nothing_done: bool = False  # no step folder holds anything
    free: bool = False  # and it is known to have cost nothing


def being_stepped(run_dir: Path, run_id: str) -> bool:
    """Whether something runs this run, from evidence rather than age alone."""
    runtime = current_runtime()
    context = runtime.peek_run(run_id)  # peek: a read must not create a context
    if context is not None:
        task = context.auto_run_task
        if context.created_here or (task is not None and not task.done()):
            return True
    owner = run_owner.read(run_dir)
    if owner is not None:
        return run_owner.owner_alive(owner)
    # No owner file (the usual case: OPERON_CHECKPOINTS is off). Another live process may be
    # stepping the run, so say "Working" when we cannot tell: it is abandoned only when it was
    # last saved before this server started, and not just now.
    try:
        saved = (run_dir / "state.json").stat().st_mtime
    except OSError:
        return True
    return not (saved < runtime.started_at and time.time() - saved > ABANDONED_AFTER_S)


def _nothing_done(run_dir: Path) -> bool:
    try:
        return not any(step.is_dir() and any(step.iterdir()) for step in run_dir.glob("step_*"))
    except OSError:
        return False  # cannot tell: claim nothing


def gather(
    record: Any, root_dir: Any, *, environment: str | None = None,
    cost_of: Callable[[str], float | None] | None = None,
) -> Evidence:
    """Read the disk for a pending or running run. Blocking: call it from a worker thread."""
    if record.status not in _IN_FLIGHT or root_dir is None:  # a run kept only in memory is running
        return Evidence()
    try:
        run_dir = safe_run_dir(root_dir, record.run_id)
    except ValueError:
        return Evidence()
    if being_stepped(run_dir, record.run_id):
        return Evidence()
    nothing = record.step_count == 0 and _nothing_done(run_dir)
    # Only a browser run is free for sure: a desktop machine can cost money.
    free = nothing and environment == "browser" and cost_of is not None and cost_of(record.run_id) == 0
    return Evidence(running=False, nothing_done=nothing, free=free)


def _cut_off_before_a_step(record: Any) -> bool:
    """Flagged by a restart, with no step taken and not waiting for the person: a resume starts it."""
    return (is_interrupted(record) and record.step_count == 0
            and getattr(record, "interrupted_from", None) in _IN_FLIGHT)


def state_of(record: Any, evidence: Evidence) -> RunState:
    if record.status is RunStatus.SUCCEEDED:
        return RunState.FINISHED
    if record.status is RunStatus.FAILED:
        return RunState.COULDNT_FINISH
    if record.status is RunStatus.CANCELLED:
        return RunState.STOPPED
    if record.status is RunStatus.WAITING_FOR_USER:
        return RunState.NEVER_STARTED if _cut_off_before_a_step(record) else RunState.NEEDS_YOU
    if evidence.running:
        return RunState.WORKING
    return RunState.NEVER_STARTED if record.step_count == 0 else RunState.COULDNT_FINISH


def _is_real_action(action: Any) -> bool:
    kind = getattr(action, "action_type", None)
    if kind is ActionType.BATCH:
        return any(_is_real_action(child) for child in getattr(action, "actions", None) or [])
    return kind is not None and kind not in _NOT_ACTIONS


def _took_no_action(record: Any) -> bool:
    """Whether the saved record shows the run never acted. False when its history was trimmed: cannot tell."""
    history = getattr(record, "action_history", None) or []
    # state.json keeps only the last entries. step_count alone can pass the history of an untrimmed run too.
    complete = len(history) < FileBackedRunStore._MAX_HISTORY or getattr(record, "step_count", 0) <= len(history)
    return complete and not any(_is_real_action(getattr(done, "action", None)) for done in history)


def _quoted(text: str) -> tuple[str, bool]:
    """The model's words as the card may quote them, and whether they were cut: secrets masked, no markdown
    marks, one line, hidden characters written out, no double quotes. Empty when nothing of them may be shown."""
    plain = " ".join(plain_answer(text).split())
    # Masked again, now on one line. Quotes change only after the last mask.
    plain = show_hidden(mask_for_api(plain) or "", keep=KEPT_JOINERS).translate(_SINGLE_QUOTES)
    plain = _QUOTE_RUN.sub(r"\1", plain)
    if not says_more_than_secrets(plain.translate(_BLANK_LETTERS)):
        return "", False
    if len(plain) <= _QUOTE_LIMIT:
        return plain, False
    end = _QUOTE_LIMIT - 1
    mark = plain.find(REDACTED, end - len(REDACTED) + 1, end + len(REDACTED) - 1)  # a mark the cut would split
    return plain[: end if mark < 0 else mark].rstrip() + "…", True


def _gave_up_reason(detail: str) -> tuple[str, bool] | None:
    """The quoted reason in a give-up's saved text (empty when there is none to show) and whether it was cut.
    None when the text is not a give-up's, so it claims nothing."""
    words = saved_words(detail).strip()
    if not words.startswith(GAVE_UP_PREFIX.rstrip()):
        return None
    reason = words[len(GAVE_UP_PREFIX.rstrip()):].strip()
    if reason.rstrip(".").casefold() == "no reason given" or WITHHELD in reason:
        return "", False
    said, cut = _quoted(reason)
    if said and len(detail) >= DETAIL_LIMIT and not cut:  # the saved text itself was cut
        return f"{said}…", True
    return said, cut


def whole_reason(saved: str | None) -> str | None:
    """A give-up's reason when the card quotes all of it, else None."""
    reason = _gave_up_reason(saved or "")
    return reason[0] if reason and reason[0] and not reason[1] else None


def without_below(note: dict[str, str], *, details: bool = True) -> dict[str, str]:
    """``note`` for a view that does not hold what its last sentence points to "below". ``details=False``
    keeps the general sentence, for a view that still shows the stop reason."""
    text = note["text"]
    for sentence in (*_SEE_BELOW.values(), *([_OTHER_DETAILS] if details else [])):
        text = text.removesuffix(f" {sentence}")
    return {**note, "text": text}


def for_phone(note: dict[str, str]) -> dict[str, str]:
    """``note`` for the phone, which holds nothing "below": a cut reason says where the rest is."""
    bare = without_below(note)
    if note["title"] == _GAVE_UP_SAID and note["text"].endswith(_SEE_BELOW[RunFailureCause.MODEL_GAVE_UP.value]):
        bare["text"] += " The rest is in the Run room on the PC."
    return bare


def _plan_step(record: Any) -> str:
    """The step of the model's plan it was on, quoted like a reason; empty when there is none."""
    plan = plan_field(record)
    text = next((step["text"] for step in (plan or {}).get("steps", []) if step["status"] == "now"), "")
    return _quoted(text)[0] if WITHHELD not in text else ""


def _note(
    state: RunState, record: Any, evidence: Evidence, done_checked: bool | None, has_picture: bool,
) -> dict[str, str] | None:
    if state is RunState.FINISHED:
        if done_checked is True:
            text = "A separate check agreed the task was done."
        elif done_checked is False:
            text = "Nothing double-checked it" + (", so compare it with the picture." if has_picture else ".")
        else:
            text = "No check was saved for this task."
        return {"title": "Finished", "text": text}
    if state is RunState.STOPPED:
        by_person = getattr(record, "stopped_by_person", False)
        return {
            "title": "You stopped this task" if by_person else "This task was stopped",
            "text": "What Operon did before that is still listed." if record.step_count
            else "Operon had not taken a step yet.",
        }
    if state is RunState.NEVER_STARTED:
        if record.status is RunStatus.WAITING_FOR_USER:  # flagged, so its disk was not read
            way = "Press Resume to start it." if get_settings().checkpoints else "Start it again as a new task."
            return {"title": "This task never started",
                    "text": f"Operon closed before the first step was finished. {way}"}
        if not evidence.nothing_done:
            text = "Operon closed before the first step was finished."
        elif evidence.free:
            text = "Operon closed before the first step. Nothing was done and it cost nothing."
        else:
            text = "Operon closed before the first step. Nothing was done."
        if get_settings().checkpoints:
            text = f"{text} {_RESTART_TO_RESUME}"
        return {"title": "This task never started", "text": text}
    if state is RunState.COULDNT_FINISH:
        if record.status in _IN_FLIGHT:
            title, text = _CLOSED_EARLY
            if get_settings().checkpoints:
                text = _RESTART_TO_RESUME
        else:
            cause = cause_from_state(record.status, record.stop_reason, getattr(record, "failure_cause", None))
            title, text = _FAILURES.get(cause or "", _OTHER)
            if cause == RunFailureCause.MODEL_ONLY_TALKED.value and not _took_no_action(record):
                title, text = _TALKED_AFTER_ACTING
            kind = getattr(record, "model_error_kind", None)
            if cause == RunFailureCause.API_ERROR.value:
                if kind:
                    title, text = _MODEL_ERRORS[kind.value]
                company = task_model.company_of(record)
                if company:  # KAN-626: say whose service it was
                    title = title.replace("The AI model", company).replace("the AI model", company)
                    text = text if kind else _UNKNOWN_FROM_COMPANY
            text = text.replace("{n}", str(record.max_steps))  # before the model's words are added
            detail = getattr(record, "failure_detail", None)
            if cause in _FAILURES:
                below = _SEE_BELOW.get(cause) if detail else None
            else:  # the report also words a bare stop reason
                below = _OTHER_DETAILS if detail or record.stop_reason else None
            if cause == RunFailureCause.MODEL_GAVE_UP.value and detail:
                reason = _gave_up_reason(detail)
                if detail == WITHHELD:
                    below = None
                elif reason is not None:
                    said, cut = reason
                    if said:
                        title, text = _GAVE_UP_SAID, f"It said: “{said}” {text}"
                    below = below if cut else None
            elif cause in _LIMIT_CAUSES and (step := _plan_step(record)):
                text = f"{text} It was on: “{step}”"
            if below:
                text = f"{text} {below}"
        return {"title": title, "text": text}
    return None


def state_fields(
    record: Any, evidence: Evidence, *, done_checked: bool | None = None,
    last_step: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The four keys a run's status and report carry. ``last_step`` is the step feed's last row."""
    state = state_of(record, evidence)
    has_picture = bool(last_step and last_step.get("screenshot_url"))
    return {
        "state": state.value,
        "state_label": LABELS[state],
        "state_note": _note(state, record, evidence, done_checked, has_picture),
        # A flagged run that never started can still be resumed or stopped, so it is not over.
        "over": state in OVER and record.status is not RunStatus.WAITING_FOR_USER,
    }
