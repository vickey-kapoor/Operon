"""FastAPI-facing runtime dependencies."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from fastapi import HTTPException, status
from pydantic import ValidationError

from operon.api.runtime.cdp import ensure_cdp_ready
from operon.api.runtime.common import (
    require_checkpoints,
    test_safe_mode_enabled,
    validate_run_id,
)
from operon.api.runtime.events import mark_run_failed, publish_step_outcome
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
from operon.models.common import RunResponse

if TYPE_CHECKING:
    from operon.agent.loop import AgentLoop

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
    logger.error("unhandled exception in %s step_run for %s: %s", route, run_id, crash, exc_info=crash)
    failed = await mark_run_failed(loop, run_id, crash)
    if on_fail is not None:
        await on_fail()
    if failed is not None:
        return failed
    raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(crash)) from crash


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
    "step_or_fail",
    "test_safe_mode_enabled",
    "validate_run_id",
]
