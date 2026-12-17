"""KAN-257: the start and end rows every run writes to run.jsonl.

``write_run_start`` runs once, when a run is created (a resume does not call it).
``record_run_end`` runs wherever a run ends; it writes nothing when the state already
carries ``ended_at`` (an ending path that wrote a richer ``run_end`` row first, see
``failure_cause.append_run_end``), so each ending leaves exactly one row. Resuming an
interrupted run clears ``ended_at`` so its next ending writes its own.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from operon.models.common import RunStatus
from operon.models.logs import RunEndLog, RunStartLog
from operon.models.state import AgentState
from operon.store.run_logger import append_step_log, append_step_log_critical

logger = logging.getLogger(__name__)

Outcome = Literal["finished", "failed", "cancelled", "interrupted"]

_OUTCOME_BY_STATUS: dict[RunStatus, Outcome] = {
    RunStatus.SUCCEEDED: "finished",
    RunStatus.FAILED: "failed",
    RunStatus.CANCELLED: "cancelled",
}


_ending_in_step: ContextVar[bool] = ContextVar("operon_run_end_in_step", default=False)


@contextmanager
def ending_in_step() -> Iterator[None]:
    """Mark the run_end row written inside this block as a step's own ending (``in_step``)."""
    token = _ending_in_step.set(True)
    try:
        yield
    finally:
        _ending_in_step.reset(token)


def outcome_of(status: RunStatus) -> Outcome | None:
    """The outcome word for a terminal status; None for a status that is not an ending."""
    return _OUTCOME_BY_STATUS.get(status)


def duration_since_start(state: AgentState, ended_at: datetime) -> float | None:
    if state.started_at is None:
        return None
    return max(0.0, (ended_at - state.started_at).total_seconds())


def write_run_start(log_path: str | Path, state: AgentState) -> None:
    started = state.started_at or datetime.now(UTC)
    append_step_log(
        log_path,
        RunStartLog(
            run_id=state.run_id,
            started_at=started,
            environment=state.environment,
            mode=state.mode,
            max_steps=state.max_steps,
        ),
    )


def record_run_end(
    log_path: str | Path,
    state: AgentState,
    outcome: Outcome,
    *,
    status: RunStatus | None = None,
    critical: bool = False,
) -> bool:
    """Write the run's end row unless it already has one; True when a row was written.

    Never raises: a log row must not stop the run from ending."""
    if state.ended_at is not None:
        return False
    ended = datetime.now(UTC)
    reason = state.failure_detail or (state.stop_reason.value if state.stop_reason else None)
    try:
        entry = RunEndLog(
            run_id=state.run_id,
            step_index=state.step_count,
            status=status or state.status,
            stop_reason=state.stop_reason,
            failure_cause=state.failure_cause,
            message=reason or f"Run {outcome}.",
            outcome=outcome,
            reason=reason,
            duration_s=duration_since_start(state, ended),
            ended_at=ended,
            in_step=_ending_in_step.get(),
        )
        (append_step_log_critical if critical else append_step_log)(log_path, entry)
    except Exception as exc:  # noqa: BLE001 - see the docstring
        logger.warning("could not write the end row of run %s: %s", state.run_id, exc)
        return False
    state.ended_at = ended
    return True
