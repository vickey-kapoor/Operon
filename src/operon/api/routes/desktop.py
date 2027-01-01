"""Desktop automation run-control routes."""

from __future__ import annotations

import asyncio
import logging
from contextlib import nullcontext

from fastapi import APIRouter, HTTPException, status

from operon.agent.efficiency import efficiency_for_response
from operon.agent.loop import (
    NothingToApproveError,
    QuestionChangedError,
    StartUrlBlockedError,
    TakeoverActiveError,
    check_question,
)
from operon.agent.subtask_planner import PlannerConfigError
from operon.api import frontdoor as _frontdoor
from operon.api import ws_stream as _ws_stream
from operon.api.dependencies import (
    get_desktop_agent_loop,
    publish_step_outcome,
    require_checkpoints,
    resume_interrupted_and_schedule,
    step_or_fail,
    validate_run_id,
)
from operon.api.runtime import loops as _loops
from operon.api.runtime import tasks as _tasks
from operon.api.runtime.events import StepStart
from operon.core.runtime import current_runtime
from operon.core.secret_text import error_for_api, intent_for_api
from operon.environments import DEFAULT_ENVIRONMENT, environment_name
from operon.models.common import (
    CleanupRequest,
    CleanupResponse,
    ResumeRequest,
    RunResponse,
    RunStatus,
    RunTaskRequest,
    StepRequest,
    StopReason,
    StopRunRequest,
)
from operon.models.task_model import ModelNotOfferedError

logger = logging.getLogger(__name__)
router = APIRouter()


_TERMINAL = {RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELLED}


async def _saved_run(run_id: str):
    """The run as saved on disk (or held by the built loop). Never starts the machine: a route reads
    this first and starts the (possibly billed) environment only when the run really needs it."""
    return await _loops.desktop_read_view().run_store.get_run(run_id)


def _response_of(run) -> RunResponse:
    return RunResponse(run_id=run.run_id, status=run.status, intent=intent_for_api(run.intent), step_count=run.step_count)


@router.post("/desktop/run-task", response_model=RunResponse, status_code=status.HTTP_202_ACCEPTED)
async def desktop_run_task(request: RunTaskRequest) -> RunResponse:
    """Create a new desktop automation run."""
    try:
        # The caller steps this run itself (/desktop/step) and calls /desktop/cleanup after it has graded the
        # screen, so nothing is auto-run and the apps stay open when the run ends.
        return await _frontdoor.begin_run(
            request, "desktop", auto_run=False, loop_factory=get_desktop_agent_loop, close_apps_when_done=False,
            refuse_busy=False,  # KAN-645: live_bench leaves a run waiting and starts the next one
        )
    except (StartUrlBlockedError, PlannerConfigError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=error_for_api(exc)) from exc
    except _frontdoor.FrontDoorError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc


@router.post("/desktop/step", response_model=RunResponse)
async def desktop_step_run(request: StepRequest) -> RunResponse:
    """Advance an existing desktop run by one step."""
    validate_run_id(request.run_id)
    saved = await _saved_run(request.run_id)
    if saved is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found")
    if saved.status in _TERMINAL:
        return _response_of(saved)  # nothing to step: do not start a machine for it
    try:
        await _loops.ensure_desktop_provider_for_run(saved)  # a run of another provider never boots this one
    except ModelNotOfferedError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=error_for_api(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=error_for_api(exc)) from exc
    loop = get_desktop_agent_loop()
    # A step of a paused run runs nothing, so it takes nothing (KAN-645).
    steps = saved.status in {RunStatus.PENDING, RunStatus.RUNNING}

    start = StepStart()

    async def _step() -> RunResponse:
        response = await loop.step_run(request, on_begin=start.note)
        await publish_step_outcome(loop, response, start)
        return response

    with _frontdoor.driving_desktop(request.run_id) if steps else nullcontext():
        return await step_or_fail(loop, request.run_id, _step, route="desktop", start=start)


@router.post("/desktop/resume", response_model=RunResponse)
async def desktop_resume_run(request: ResumeRequest) -> RunResponse:
    """Resume a desktop run paused for user input."""
    validate_run_id(request.run_id)
    try:
        saved = await _saved_run(request.run_id)
        if saved is None:
            raise ValueError(f"Run {request.run_id!r} not found")
        if saved.status is not RunStatus.WAITING_FOR_USER:  # the loop would refuse it: no machine needed
            raise ValueError(f"Run {request.run_id!r} is {saved.status.value}, not waiting_for_user")
        check_question(None, saved, request.question)  # a yes for another question starts no machine
        await _loops.ensure_desktop_provider_for_run(saved)
        with _frontdoor.driving_desktop(request.run_id):
            loop = get_desktop_agent_loop()
            response = await loop.resume_run(request.run_id, question=request.question)
            if response.status is RunStatus.RUNNING:
                _ws_stream.show_run(request.run_id, loop)
            return response
    except (TakeoverActiveError, QuestionChangedError, NothingToApproveError, ModelNotOfferedError) as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=error_for_api(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=error_for_api(exc)) from exc


@router.post("/desktop/run/{run_id}/resume-interrupted", response_model=RunResponse)
async def desktop_resume_interrupted(run_id: str) -> RunResponse:
    """Continue a desktop run a restart interrupted, from the current screen (OPERON_CHECKPOINTS)."""
    validate_run_id(run_id)
    require_checkpoints()
    try:
        saved = await _saved_run(run_id)
        if saved is None:
            raise ValueError(f"Run {run_id!r} not found")
        if saved.stop_reason is not StopReason.INTERRUPTED:
            raise ValueError(f"Run {run_id!r} was not interrupted")
        await _loops.ensure_desktop_provider_for_run(saved)
        with _frontdoor.driving_desktop(run_id):
            return await resume_interrupted_and_schedule(get_desktop_agent_loop(), run_id)
    except ModelNotOfferedError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=error_for_api(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=error_for_api(exc)) from exc


@router.post("/desktop/stop", response_model=RunResponse)
async def desktop_stop_run(request: StopRunRequest) -> RunResponse:
    """Cancel an active desktop run. Safe to call on already-terminal runs."""
    validate_run_id(request.run_id)
    run = await _saved_run(request.run_id)
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found")
    # A billed start in flight is something this process launched: wait for it, then cancel through the driving
    # loop. One that failed leaves nothing to drive, so the saved-run path below stops the run. A failed start's
    # requester may begin another at once, so look again after each wait and read: the decision below follows
    # the last check with no await, so a stop never joins a start it did not see.
    while run.status not in _TERMINAL and _loops.start_in_flight():
        await _loops.wait_for_pending_start()
        run = await _saved_run(request.run_id)  # it may have ended while the start ran
        if run is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found")
    # KAN-696: a run already stopped from its saved state reads as ended, but its save may need repeating.
    stopped_here = request.run_id in current_runtime().stopped_saved_runs
    if run.status not in _TERMINAL or stopped_here:
        if stopped_here or _loops.nothing_started_here():
            # A run an earlier process left behind: nothing here launched anything, so cancel it from its saved state.
            loop = _loops.desktop_read_view()
        else:
            # Only a live run needs the machine (to close what it opened); a finished one never starts it.
            await _loops.ensure_desktop_provider()
            loop = get_desktop_agent_loop()
            # After a restart the loop's own store is empty: the saved run must load into it before any status update.
            if await loop.run_store.get_run(request.run_id) is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found")
        run = await _tasks.stop_run(loop, request.run_id)
    return RunResponse(
        run_id=run.run_id,
        status=run.status,
        intent=intent_for_api(run.intent),
        step_count=run.step_count,
    )


@router.post("/desktop/run/{run_id}/stop")
async def desktop_stop_run_by_id(run_id: str) -> dict:
    """Cancel a desktop run by path parameter. Idempotent on terminal runs."""
    response = await desktop_stop_run(StopRunRequest(run_id=run_id))
    return {"run_id": response.run_id, "status": response.status.value}


@router.post("/desktop/cleanup", response_model=CleanupResponse)
async def desktop_cleanup(request: CleanupRequest) -> CleanupResponse:
    """Close applications launched during a desktop run."""
    validate_run_id(request.run_id)
    runtime = current_runtime()
    if runtime.desktop_loop is None and runtime.desktop_provider is None and environment_name() != DEFAULT_ENVIRONMENT:
        # Nothing was started in this process (a start still in flight has launched no apps yet), so it
        # launched nothing: never start a machine, wait for one, or build the loop to say so.
        return CleanupResponse(run_id=request.run_id, closed_count=0, detail="No applications to close")
    loop = get_desktop_agent_loop()
    executor = loop.executor
    if not hasattr(executor, "cleanup_run"):
        return CleanupResponse(run_id=request.run_id, closed_count=0, detail="Executor does not support cleanup")
    # KAN-192: cleanup_run waits on processes; same off-loop call as aclose_run.
    closed = await asyncio.to_thread(executor.cleanup_run, request.run_id)
    detail = f"Closed {closed} application(s)" if closed else "No applications to close"
    return CleanupResponse(run_id=request.run_id, closed_count=closed, detail=detail)


@router.get("/desktop/run/{run_id}", response_model=RunResponse)
async def desktop_get_run(run_id: str) -> RunResponse:
    """Return current state for a desktop run."""
    validate_run_id(run_id)
    # Read-only: a saved run is read from disk, never by starting the (possibly billed) machine.
    run_store = _loops.desktop_read_view().run_store
    run = await run_store.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found")
    return RunResponse(
        run_id=run.run_id,
        status=run.status,
        intent=intent_for_api(run.intent),
        step_count=run.step_count,
        efficiency=await efficiency_for_response(run, run_store),
    )
