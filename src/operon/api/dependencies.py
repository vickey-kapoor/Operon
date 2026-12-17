"""FastAPI-facing runtime dependencies."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import TypeVar

from fastapi import HTTPException, status
from pydantic import ValidationError

from operon.agent.loop import AgentLoop, RunStartFailed
from operon.api.runtime.cdp import ensure_cdp_ready
from operon.api.runtime.common import (
    require_checkpoints,
    test_safe_mode_enabled,
    validate_run_id,
)
from operon.api.runtime.events import (
    fail_started_run,
    mark_run_failed,
    publish_step_outcome,
)
from operon.api.runtime.loops import (
    desktop_loop_holds_run,
    get_agent_loop,
    get_desktop_agent_loop,
)
from operon.api.runtime.tasks import (
    cancel_auto_run,
    cleanup_cancelled_run,
    resume_and_schedule,
    resume_interrupted_and_schedule,
    schedule_auto_run,
)
from operon.core.run_logging import run_scope_for_store
from operon.models.common import RunResponse

T = TypeVar("T")

logger = logging.getLogger(__name__)


async def step_or_fail(
    loop: AgentLoop,
    run_id: str,
    call: Callable[[], Awaitable[RunResponse]],
    *,
    route: str,
    on_fail: Callable[[], Awaitable[None]] | None = None,
) -> RunResponse:
    """Run one step route's call; a crash mid-step fails the run and saves why (KAN-189, KAN-340).

    A ValueError is a missing run (404) unless it is a pydantic ValidationError, which is a
    crash like any other. ``on_fail`` runs after the run is marked failed (the browser route
    releases its parallel-run slot there). ``route`` names the surface ("browser", "desktop") in the log
    line. Every step route goes through this helper.
    """
    try:
        return await call()
    except ValueError as exc:
        if not isinstance(exc, ValidationError):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        crash: Exception = exc
    except Exception as exc:
        crash = exc
    with run_scope_for_store(loop.run_store, run_id):  # KAN-257: the line that explains the failure
        logger.error("unhandled exception in %s step_run for %s: %s", route, run_id, crash, exc_info=crash)
        failed = await mark_run_failed(loop, run_id, crash)
    if on_fail is not None:
        await on_fail()
    if failed is not None:
        return failed
    raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(crash)) from crash


async def start_or_fail(loop: AgentLoop, call: Callable[[], Awaitable[T]]) -> T:
    """Run a start route's call; a crash after the run was saved fails the run and answers 500 (KAN-358).

    ``loop`` only needs the run store the run was saved in. A start refused before the run
    exists (StartUrlBlockedError, RunSlotsFull) passes through untouched."""
    try:
        return await call()
    except RunStartFailed as exc:
        detail = await fail_started_run(loop, exc)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=detail) from exc


__all__ = [
    "cancel_auto_run",
    "cleanup_cancelled_run",
    "desktop_loop_holds_run",
    "ensure_cdp_ready",
    "get_agent_loop",
    "get_desktop_agent_loop",
    "mark_run_failed",
    "publish_step_outcome",
    "require_checkpoints",
    "resume_and_schedule",
    "resume_interrupted_and_schedule",
    "schedule_auto_run",
    "start_or_fail",
    "step_or_fail",
    "test_safe_mode_enabled",
    "validate_run_id",
]
