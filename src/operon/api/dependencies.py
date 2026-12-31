"""FastAPI-facing runtime dependencies."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import TypeVar

from fastapi import HTTPException, status
from pydantic import ValidationError

from operon.agent.loop import AgentLoop
from operon.api.runtime.cdp import ensure_cdp_ready
from operon.api.runtime.common import (
    checked_run_id,
    require_checkpoints,
    test_safe_mode_enabled,
    validate_run_id,
)
from operon.api.runtime.events import (
    StepStart,
    mark_run_failed,
    publish_step_outcome,
)
from operon.api.runtime.loops import (
    desktop_loop_holds_run,
    get_agent_loop,
    get_desktop_agent_loop,
)
from operon.api.runtime.tasks import (
    resume_and_schedule,
    resume_interrupted_and_schedule,
    schedule_auto_run,
)
from operon.core.run_logging import run_scope_for_store
from operon.core.secret_text import error_for_api
from operon.models.common import RunResponse
from operon.models.task_model import ModelNotOfferedError

T = TypeVar("T")

logger = logging.getLogger(__name__)


async def step_or_fail(
    loop: AgentLoop,
    run_id: str,
    call: Callable[[], Awaitable[RunResponse]],
    *,
    route: str,
    on_fail: Callable[[], Awaitable[None]] | None = None,
    start: StepStart | None = None,
) -> RunResponse:
    """Run one step route's call; a crash mid-step fails the run and saves why (KAN-189, KAN-340).

    A ValueError is a missing run (404) unless it is a pydantic ValidationError, which is a
    crash like any other. ``on_fail`` runs after the run is marked failed (the browser route
    releases its parallel-run slot there). ``route`` names the surface ("browser", "desktop") in the log
    line. Every step route goes through this helper. ``start`` is the one ``call`` notes the run in, so a step
    that ended its run and then crashed is still announced (KAN-676).
    """
    try:
        return await call()
    except ModelNotOfferedError as exc:  # KAN-625: a saved run's model is gone; nothing ran
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=error_for_api(exc)) from exc
    except ValueError as exc:
        if not isinstance(exc, ValidationError):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=error_for_api(exc)) from exc
        crash: Exception = exc
    except Exception as exc:
        crash = exc
    with run_scope_for_store(loop.run_store, run_id):  # KAN-257: the line that explains the failure
        logger.error("unhandled exception in %s step_run for %s: %s", route, run_id, crash, exc_info=crash)
        failed = await mark_run_failed(loop, run_id, crash, start=start)
    if on_fail is not None:
        await on_fail()
    if failed is not None:
        return failed
    raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=error_for_api(crash)) from crash


__all__ = [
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
    "checked_run_id",
    "validate_run_id",
]
