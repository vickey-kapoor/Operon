"""Background auto-run task scheduling."""

from __future__ import annotations

import asyncio
import logging

from operon.agent.loop import AgentLoop
from operon.api import ws_stream as _ws_stream
from operon.api.runtime import loops as _loops
from operon.api.runtime.events import (
    StepStart,
    fail_saved_run,
    mark_run_failed,
    publish_run_completed,
    publish_step_outcome,
)
from operon.api.runtime.loops import release_parallel_run
from operon.core.run_logging import run_log_scope, run_scope_for_store
from operon.core.runtime import current_runtime
from operon.models.common import RunResponse, RunStatus, StepRequest
from operon.models.state import AgentState
from operon.store.background_writer import bg_writer

logger = logging.getLogger(__name__)

_ENDED = {RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELLED}


def auto_run_task(run_id: str) -> asyncio.Task | None:
    """The task stepping ``run_id``, kept on its run context (KAN-156)."""
    context = current_runtime().peek_run(run_id)
    return context.auto_run_task if context is not None else None


def _clear_auto_run_task(run_id: str, task: asyncio.Task | None = None) -> asyncio.Task | None:
    """Drop ``run_id``'s task (only if it is ``task``, when given) and return what was there."""
    context = current_runtime().peek_run(run_id)
    if context is None or context.auto_run_task is None:
        return None
    if task is not None and context.auto_run_task is not task:
        return None
    held, context.auto_run_task = context.auto_run_task, None
    return held


async def cleanup_cancelled_run(loop: AgentLoop, run_id: str) -> None:
    current_runtime().finish_run(run_id)
    try:
        await loop._cleanup_completed_run(run_id)
    except Exception as exc:
        logger.warning("cleanup after cancellation failed for %s: %s", run_id, exc)


async def stop_run(loop: AgentLoop | _loops._StoredDesktopRuns, run_id: str) -> AgentState:
    """Cancel a run and tell the live view once. Every stop path goes through here (KAN-489).

    A run that already ended, also while the caller waited, is returned untouched with no event."""
    with run_scope_for_store(loop.run_store, run_id):  # KAN-257
        record = await loop.run_store.get_run(run_id)
        if record is None:
            raise ValueError(f"Run {run_id!r} not found")
        if record.status in _ENDED:
            return record
        if isinstance(loop, _loops._StoredDesktopRuns):
            # Saved by an earlier process and nothing started here: stop it from the saved run alone.
            # KAN-676: its save is only queued, so another stop's own store still reads the old status.
            stopped = current_runtime().stopped_saved_runs
            if run_id in stopped:
                # The file still shows a live run: the first save is queued or was lost. Save again and wait for
                # it; that stop already announced the end and wrote the run_end row.
                await loop.run_store.save_state(stopped[run_id])
                await bg_writer.flush()
                return stopped[run_id]
            stopped[run_id] = record  # before any await
            try:
                record = await _loops.stop_saved_run(loop.run_store, record)
            except BaseException:
                del stopped[run_id]
                raise
        else:
            record = await loop.run_store.set_status(run_id, RunStatus.CANCELLED)
            await cancel_auto_run(run_id)
            await cleanup_cancelled_run(loop, run_id)
    publish_run_completed(run_id, record.status)
    if isinstance(loop, _loops._StoredDesktopRuns):
        # KAN-676: the CANCELLED save is only queued; a later step or a new desktop loop must not read the old one.
        await bg_writer.flush()
    return record


def _auto_run_done_callback(run_id: str, loop: AgentLoop | None = None):
    def _callback(task: asyncio.Task) -> None:
        _clear_auto_run_task(run_id, task)
        if task.cancelled():
            logger.info("[loop] run %s auto-run task cancelled", run_id)
            return
        exc = task.exception()
        if exc is not None:
            # KAN-257: the task's scope has ended; log the crash in the run's own scope.
            with run_scope_for_store(getattr(loop, "run_store", None), run_id):
                logger.error("[loop] run %s crashed", run_id, exc_info=(type(exc), exc, exc.__traceback__))

    return _callback


def schedule_auto_run(loop: AgentLoop, run_id: str, max_steps: int) -> asyncio.Task:
    context = current_runtime().run(run_id)
    existing = context.auto_run_task
    if existing is not None:
        if not existing.done():
            logger.info("[loop] run %s auto-run already scheduled", run_id)
            return existing
        context.auto_run_task = None

    task = asyncio.create_task(auto_run_loop(loop, run_id))
    context.auto_run_task = task
    task.add_done_callback(_auto_run_done_callback(run_id, loop))
    logger.info("[loop] run %s auto-run scheduled (max_steps=%d)", run_id, max_steps)
    return task


async def _schedule_or_fail(loop: AgentLoop, run_id: str) -> None:
    """Schedule a resumed run; if that fails, fail the run with its cause and free what it opened.

    The resume already flipped the run to RUNNING, so a crash here would leave it RUNNING with
    nothing stepping it (the shape KAN-358 fixed for a start). The error is raised again."""
    try:
        state = await loop.run_store.get_run(run_id)
        if state is not None and state.status is RunStatus.RUNNING:  # not stopped meanwhile
            _ws_stream.show_run(run_id, loop)
        schedule_auto_run(loop, run_id, state.max_steps if state is not None else 200)
    except Exception as exc:
        await fail_saved_run(loop, run_id, exc)
        raise


async def resume_and_schedule(
    loop: AgentLoop,
    run_id: str,
    *,
    approve_gated_action: bool = True,
    question: str | None = None,
    answer: str | None = None,
) -> RunResponse:
    """Resume a HITL-paused run and restart its auto-run task.

    The auto-run loop exits when a run pauses, so every resume path (HTTP and
    WebSocket) must reschedule it or the run sits in RUNNING with nothing stepping it.
    ``approve_gated_action`` is passed to ``AgentLoop.resume_run``: False when the
    user resumes with a correction rather than approving the paused action.
    ``question`` names the question a yes answers (KAN-473). ``answer`` replies to the model's question (KAN-575).
    Raises ValueError when the run is missing or not waiting for the user.
    """
    said = {} if answer is None else {"answer": answer}
    response = await loop.resume_run(run_id, approve_gated_action=approve_gated_action, question=question, **said)
    await _schedule_or_fail(loop, run_id)
    return response


async def resume_interrupted_and_schedule(loop: AgentLoop, run_id: str) -> RunResponse:
    """Resume a run a restart interrupted (OPERON_CHECKPOINTS, KAN-80) and step it again.

    Only an explicit call gets here; nothing resumes at startup. A run that was waiting
    for the person stays paused (``resume_interrupted`` re-pauses it) and is not scheduled.
    Raises ValueError when the run is missing or not interrupted."""
    response = await loop.resume_interrupted(run_id)
    if response.status is RunStatus.RUNNING:
        await _schedule_or_fail(loop, run_id)
    return response


async def cancel_auto_run(run_id: str) -> None:
    task = _clear_auto_run_task(run_id)
    if task is None or task.done():
        return
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    except Exception as exc:
        logger.warning("[loop] run %s auto-run cancellation surfaced error: %s", run_id, exc)


async def auto_run_loop(loop: AgentLoop, run_id: str) -> None:
    """Fire-and-forget step loop: runs until a terminal state or a pause (a step ends a run at its limit)."""
    # KAN-257: this task's log lines (and the ones it makes below it) carry the run id.
    with run_log_scope(run_id, getattr(loop, "_run_dir", lambda _id: None)(run_id)):
        await _auto_run_steps(loop, run_id)


async def _auto_run_steps(loop: AgentLoop, run_id: str) -> None:
    logger.info("[loop] starting run %s", run_id)
    while True:
        state = await loop.run_store.get_run(run_id)
        if state is None:
            logger.warning("[loop] run %s disappeared from store", run_id)
            current_runtime().finish_run(run_id)
            break
        if state.status in {
            RunStatus.SUCCEEDED,
            RunStatus.FAILED,
            RunStatus.WAITING_FOR_USER,
            RunStatus.CANCELLED,
        }:
            logger.info("[loop] run %s terminal: %s", run_id, state.status.value)
            if state.status is not RunStatus.WAITING_FOR_USER:  # a pause resumes later
                current_runtime().finish_run(run_id)
            break
        logger.info("[loop] run %s entering step %d", run_id, state.step_count + 1)
        start = StepStart()
        try:
            response = await loop.step_run(StepRequest(run_id=run_id), on_begin=start.note)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Without this the task dies and the run is stuck in RUNNING forever.
            logger.exception("[loop] run %s step crashed; marking failed", run_id)
            await mark_run_failed(loop, run_id, exc, start=start)
            await release_parallel_run(loop, run_id)
            current_runtime().finish_run(run_id)
            break
        await publish_step_outcome(loop, response, start)

