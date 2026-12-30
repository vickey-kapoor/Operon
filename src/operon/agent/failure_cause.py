"""KAN-175: one failure cause per failed run, from a fixed list a bench can group by.

Labelling only: nothing here changes, retries or blocks a model action. The loop and the
API call :func:`note_failure` where a run fails; :func:`cause_from_state` derives the cause
for runs saved before ``AgentState.failure_cause`` existed, so old state.json files and
reports group the same way. Benchmarks import this module (it imports no loop code).
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import httpx

from operon.core.answer_text import safe_cut
from operon.core.secret_text import saved_text
from operon.models.common import (
    FailureCategory,
    LoopStage,
    ModelErrorKind,
    RunFailureCause,
    RunStatus,
    StopReason,
)
from operon.models.logs import FailureRecord, RunEndLog
from operon.models.state import AgentState
from operon.store.run_lifecycle import duration_since_start
from operon.store.run_logger import append_step_log_critical

# Longest failure text kept in state.json (a provider error body can be long).
DETAIL_LIMIT = 500

_CAUSE_BY_STOP_REASON: dict[str, RunFailureCause] = {
    StopReason.MAX_STEP_LIMIT_REACHED.value: RunFailureCause.MAX_STEPS,
    StopReason.COST_LIMIT_REACHED.value: RunFailureCause.COST_LIMIT,
    StopReason.TIME_LIMIT_REACHED.value: RunFailureCause.TIME_LIMIT,
    # Only the thin harness's "gave up" verdict ends a run with this reason.
    StopReason.COMPLETION_UNVERIFIED.value: RunFailureCause.MODEL_GAVE_UP,
    StopReason.MODEL_BLOCKED.value: RunFailureCause.MODEL_BLOCKED,
    StopReason.PRE_STEP_PERCEPTION_FAILED.value: RunFailureCause.PERCEPTION_FAILED,
    StopReason.PERCEPTION_LOW_QUALITY.value: RunFailureCause.PERCEPTION_FAILED,
    StopReason.INTERRUPTED.value: RunFailureCause.INTERRUPTED,
    # KAN-204/KAN-253: the model replied with words only.
    StopReason.MODEL_ONLY_TALKED.value: RunFailureCause.MODEL_ONLY_TALKED,
}

# Names of the model-client exception types (matched by class name along the MRO, so this
# module needs no import of the clients or backends).
_API_ERROR_TYPES = frozenset({"ModelTransportError", "AnthropicClientError", "GeminiClientError", "GeminiComputerUseError"})
# KAN-369: the environment's own server (OSWorld VM, guest agent) failed. Checked before httpx.
_ENVIRONMENT_ERROR_TYPES = frozenset({"EnvironmentUnavailableError"})
_BLOCKED_TYPES = frozenset({"ModelBlockedError", "GeminiPromptBlockedError"})
_PERCEPTION_TYPES = frozenset({"PerceptionError", "BackendCompatibilityError"})


def _value(item: object) -> str | None:
    if item is None:
        return None
    return str(getattr(item, "value", item))


def cause_from_state(
    status: object,
    stop_reason: object,
    failure_cause: object = None,
) -> str | None:
    """The cause value for a run's final state, or None when the run did not fail.

    Takes enum members or their string values (as read from state.json). A stored cause
    wins; otherwise the cause is derived from the stop reason and status.
    """
    stored = _value(failure_cause)
    if stored:
        return stored
    status_value = _value(status)
    reason = _value(stop_reason)
    if status_value == RunStatus.CANCELLED.value:
        return RunFailureCause.CANCELLED.value
    if reason == StopReason.INTERRUPTED.value:
        return RunFailureCause.INTERRUPTED.value
    if status_value == RunStatus.WAITING_FOR_USER.value:
        return RunFailureCause.NEEDS_USER.value
    if status_value != RunStatus.FAILED.value:
        return None
    if reason in _CAUSE_BY_STOP_REASON:
        return _CAUSE_BY_STOP_REASON[reason].value
    return RunFailureCause.OTHER.value


def _chain(exc: BaseException) -> Iterator[BaseException]:
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _is(exc: BaseException, names: frozenset[str]) -> bool:
    return any(klass.__name__ in names for klass in type(exc).__mro__)


def cause_of_error(exc: BaseException) -> RunFailureCause:
    """Classify an exception that ended a run (it and its ``__cause__``/``__context__`` chain)."""
    chain = list(_chain(exc))
    if any(_is(item, _BLOCKED_TYPES) for item in chain):
        return RunFailureCause.MODEL_BLOCKED
    if any(_is(item, _ENVIRONMENT_ERROR_TYPES) for item in chain):
        return RunFailureCause.ENVIRONMENT_ERROR
    if any(isinstance(item, httpx.HTTPError) or _is(item, _API_ERROR_TYPES) for item in chain):
        return RunFailureCause.API_ERROR
    if any(_is(item, _PERCEPTION_TYPES) for item in chain):
        return RunFailureCause.PERCEPTION_FAILED
    return RunFailureCause.RUN_CRASHED


def kind_of_error(exc: BaseException) -> ModelErrorKind | None:
    """KAN-635: what a model API error was, or None when unknown.

    Decided by the first error in the chain that carries facts from the client (the HTTP status, no answer in
    time, no connection; ``operon.clients.errors``). Never from the words of a message.
    """
    for item in _chain(exc):
        status = getattr(item, "status", None)
        unreached = getattr(item, "timed_out", False) or getattr(item, "not_connected", False)
        if not _is(item, _API_ERROR_TYPES) or (status is None and not unreached):
            continue
        code = getattr(item, "error_code", None)
        if (
            status == 401
            or (status == 400 and code == "API_KEY_INVALID")
            # A 403 counts only with these two providers' own codes (OpenAI's also means the country). The codes also
            # cover a model the key may not use and an API that is turned off, so the card says only that the key
            # was not accepted for this request (api/run_state.py).
            or (status == 403 and code == "permission_error" and _is(item, frozenset({"AnthropicClientError"})))
            or (status == 403 and code == "PERMISSION_DENIED"
                and _is(item, frozenset({"GeminiClientError", "GeminiComputerUseError"})))
        ):
            return ModelErrorKind.KEY_REFUSED
        if status == 404 and code in ("not_found_error", "model_not_found"):  # Anthropic's and OpenAI's codes
            return ModelErrorKind.MODEL_UNAVAILABLE
        if status in (402, 429):
            return ModelErrorKind.LIMIT_REACHED
        if status is not None and 500 <= status < 600:
            return ModelErrorKind.SERVICE_PROBLEM
        if status == 408 or unreached:
            return ModelErrorKind.NOT_REACHED
        return None
    return None


def error_text(exc: BaseException) -> str:
    """Short text for an exception: its message, or its type name when it has none."""
    text = str(exc).strip()
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def note_failure(
    state: AgentState,
    *,
    cause: RunFailureCause | None = None,
    detail: str | None = None,
    error: BaseException | None = None,
) -> None:
    """Record the run's failure cause and text once; an existing cause is never overwritten.

    ``error`` is the exception that ended the run: for an ``api_error`` its kind is saved too."""
    if state.failure_cause is not None:
        return
    if cause is None:
        derived = cause_from_state(RunStatus.FAILED, state.stop_reason)
        cause = RunFailureCause(derived) if derived else RunFailureCause.OTHER
    state.failure_cause = cause
    if cause is RunFailureCause.API_ERROR and error is not None:
        state.model_error_kind = kind_of_error(error)
    if detail and detail.strip():
        state.failure_detail = safe_cut(detail.strip(), DETAIL_LIMIT, mask=saved_text)


def append_run_end(
    log_path: str | Path,
    state: AgentState,
    *,
    status: RunStatus,
    category: FailureCategory | None,
    message: str,
) -> None:
    """Write the terminal ``run_end`` row to run.jsonl for a run that ended outside a step."""
    failure = None
    if category is not None:
        failure = FailureRecord(
            category=category,
            stage=LoopStage.RECOVER,
            retry_count=0,
            terminal=True,
            recoverable=False,
            reason=message,
            stop_reason=state.stop_reason,
        )
    ended = datetime.now(UTC)
    append_step_log_critical(
        log_path,
        RunEndLog(
            run_id=state.run_id,
            step_index=state.step_count,
            status=status,
            stop_reason=state.stop_reason,
            failure_cause=state.failure_cause,
            failure=failure,
            message=message,
            outcome="cancelled" if status is RunStatus.CANCELLED else "failed",
            reason=message,
            duration_s=duration_since_start(state, ended),
            ended_at=ended,
        ),
    )
    state.ended_at = ended  # the store's set_status then writes no second end row (KAN-257)
