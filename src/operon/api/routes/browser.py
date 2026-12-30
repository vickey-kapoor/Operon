"""Browser automation run-control routes."""

from __future__ import annotations

import inspect
import logging

from fastapi import APIRouter, HTTPException, status

from operon.agent.efficiency import efficiency_for_response
from operon.agent.loop import (
    NothingToApproveError,
    QuestionChangedError,
    StartUrlBlockedError,
    TakeoverActiveError,
)
from operon.agent.subtask_planner import PlannerConfigError
from operon.api import frontdoor as _frontdoor
from operon.api.dependencies import (
    cancel_auto_run,
    cleanup_cancelled_run,
    ensure_cdp_ready,
    get_agent_loop,
    publish_step_outcome,
    require_checkpoints,
    resume_and_schedule,
    resume_interrupted_and_schedule,
    step_or_fail,
    test_safe_mode_enabled,
    validate_run_id,
)
from operon.api.runtime import loops as _loops
from operon.api.runtime.events import StepStart
from operon.core.run_logging import run_scope_for_store
from operon.core.secret_text import error_for_api, intent_for_api, mask_for_api
from operon.models.common import (
    CleanupRequest,
    CleanupResponse,
    HealthResponse,
    ResumeRequest,
    RunResponse,
    RunStatus,
    RunTaskRequest,
    StepRequest,
    StopRunRequest,
)
from operon.models.task_model import ModelNotOfferedError

logger = logging.getLogger(__name__)
router = APIRouter()


def _loop_of_run(run_id: str):
    """A parallel run's own loop (OPERON_PARALLEL_RUNS), else the shared browser loop."""
    return _loops.loop_for_run(run_id) or get_agent_loop()


@router.post("/run-task", response_model=RunResponse, status_code=status.HTTP_202_ACCEPTED)
async def run_task(request: RunTaskRequest) -> RunResponse:
    """Create a new run and immediately kick off the agent loop in the background."""
    try:
        await _frontdoor.check_task_files(request, "browser")
        await _frontdoor.check_follow_up(request, "browser")
        await _frontdoor.check_model(request, "browser")
    except _frontdoor.FrontDoorError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
    if not test_safe_mode_enabled():
        await ensure_cdp_ready(mode=request.mode)
    try:
        return await _frontdoor.begin_run(
            request,
            "browser",
            auto_run=not test_safe_mode_enabled(),
            loop_factory=get_agent_loop,
            close_apps_when_done=False,
            files_checked=True,
        )
    except (StartUrlBlockedError, PlannerConfigError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=error_for_api(exc)) from exc
    except _frontdoor.FrontDoorError as exc:
        headers = {"Retry-After": "5"} if exc.status == 429 else None
        raise HTTPException(status_code=exc.status, detail=str(exc), headers=headers) from exc


@router.post("/step", response_model=RunResponse)
async def step_run(request: StepRequest) -> RunResponse:
    """Advance an existing browser run by one loop step."""
    validate_run_id(request.run_id)
    try:
        loop = _loop_of_run(request.run_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=error_for_api(exc)) from exc

    async def _step() -> RunResponse:
        start = StepStart()
        response = await loop.step_run(request, on_begin=start.note)
        await publish_step_outcome(loop, response, start)
        return response

    async def _release() -> None:
        await _loops.release_parallel_run(loop, request.run_id)

    return await step_or_fail(loop, request.run_id, _step, route="browser", on_fail=_release)


@router.post("/resume", response_model=RunResponse)
async def resume_run(request: ResumeRequest) -> RunResponse:
    """Resume a HITL-paused run and continue the auto-loop."""
    validate_run_id(request.run_id)
    try:
        return await resume_and_schedule(_loop_of_run(request.run_id), request.run_id, question=request.question)
    except (TakeoverActiveError, QuestionChangedError, NothingToApproveError, ModelNotOfferedError) as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=error_for_api(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=error_for_api(exc)) from exc


@router.post("/run/{run_id}/resume-interrupted", response_model=RunResponse)
async def resume_interrupted_run(run_id: str) -> RunResponse:
    """Continue a browser run a restart interrupted, from the current screen (OPERON_CHECKPOINTS)."""
    validate_run_id(run_id)
    require_checkpoints()
    try:
        return await resume_interrupted_and_schedule(_loop_of_run(run_id), run_id)
    except ModelNotOfferedError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=error_for_api(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=error_for_api(exc)) from exc


@router.post("/cleanup", response_model=CleanupResponse)
async def cleanup(request: CleanupRequest) -> CleanupResponse:
    """Close resources created during a browser-native run."""
    validate_run_id(request.run_id)
    loop = _loop_of_run(request.run_id)
    executor = loop.executor
    # Prefer the async close so the response is sent after the browser is shut down.
    # MagicMock.aclose_run is not a coroutine function, so the sync fallback stays.
    aclose = getattr(executor, "aclose_run", None)
    if aclose is not None and inspect.iscoroutinefunction(aclose):
        closed = await aclose(request.run_id)
    elif hasattr(executor, "cleanup_run"):
        closed = executor.cleanup_run(request.run_id)
    else:
        return CleanupResponse(run_id=request.run_id, closed_count=0, detail="Executor does not support cleanup")
    detail = f"Closed {closed} browser session(s)" if closed else "No browser sessions to close"
    return CleanupResponse(run_id=request.run_id, closed_count=closed, detail=detail)


@router.get("/run/{run_id}", response_model=RunResponse)
async def get_run(run_id: str) -> RunResponse:
    """Return the current state for a stored browser run."""
    validate_run_id(run_id)
    run_store = get_agent_loop().run_store
    run = await run_store.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found")
    return RunResponse(
        run_id=run.run_id,
        status=run.status,
        intent=intent_for_api(run.intent),
        step_count=run.step_count,
        hitl_message=mask_for_api(getattr(run, "hitl_message", None)),
        efficiency=await efficiency_for_response(run, run_store),
    )


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Return a minimal in-process health response.

    ``start_budget_s`` is a plain number (seconds, 0 for the live desktop) on an unauthenticated route of a
    loopback-bound server; it hints at the run environment but names nothing."""
    from operon.environments.registry import start_budget_s

    return HealthResponse(status="ok", start_budget_s=start_budget_s())


@router.post("/stop", response_model=RunResponse)
async def stop_run(request: StopRunRequest) -> RunResponse:
    """Cancel an active browser run. Safe to call on already-terminal runs."""
    validate_run_id(request.run_id)
    loop = _loop_of_run(request.run_id)
    run = await loop.run_store.get_run(request.run_id)
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found")
    terminal = {RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELLED}
    cancelled_now = False
    if run.status not in terminal:
        run = await loop.run_store.set_status(request.run_id, RunStatus.CANCELLED)
        cancelled_now = True
    if cancelled_now:
        with run_scope_for_store(loop.run_store, request.run_id):  # KAN-257
            await cancel_auto_run(request.run_id)
            await cleanup_cancelled_run(loop, request.run_id)
    return RunResponse(
        run_id=run.run_id,
        status=run.status,
        intent=intent_for_api(run.intent),
        step_count=run.step_count,
    )


@router.post("/run/{run_id}/stop")
async def stop_run_by_id(run_id: str) -> dict:
    """Stop a browser run by path parameter. Idempotent on already-terminal runs."""
    response = await stop_run(StopRunRequest(run_id=run_id))
    return {"run_id": response.run_id, "status": response.status.value}


@router.post("/run/{run_id}/pause")
async def pause_run(run_id: str) -> dict:
    """Pause an active browser run by transitioning it to waiting_for_user."""
    validate_run_id(run_id)
    try:
        run = await _loop_of_run(run_id).pause_run(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found") from exc
    return {"run_id": run_id, "status": run.status.value}
