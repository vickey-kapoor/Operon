"""Start scheduled tasks when they are due (KAN-556), while the API runs.

Every start goes through the front door (``frontdoor.begin_run``) like any other run, always with a
dollar limit. A task more than an hour late (the computer was off) is marked missed, not run.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

from operon.api import frontdoor
from operon.core.runtime import current_runtime
from operon.core.secret_text import error_for_api
from operon.core.settings import get_settings
from operon.environments import get_provider
from operon.models.common import RunTaskRequest
from operon.store.schedules import (
    HOLDS_SECRET,
    Schedule,
    ScheduleFileError,
    ScheduleStore,
    holds_stored_value,
    instant,
)

logger = logging.getLogger(__name__)

TICK_S = 30.0
GRACE = timedelta(hours=1)


def refusal(environment: str, max_cost_usd: float | None) -> str | None:
    """Why a task must not be scheduled or started unattended, or None."""
    limit = get_settings().max_task_usd if max_cost_usd is None else max_cost_usd
    if not limit:
        return "A scheduled task needs a dollar limit: give one, or set OPERON_MAX_TASK_USD above 0."
    if environment == "desktop":
        try:
            billed = get_provider().billed
        except ValueError as exc:
            return error_for_api(exc)
        if billed:
            return ("A desktop task cannot be scheduled on a billed machine: it would start a paid machine "
                    "with nobody watching.")
    return None


def _busy() -> bool:
    """A run of this process is being stepped now."""
    return any(
        context.auto_run_task is not None and not context.auto_run_task.done()
        for context in list(current_runtime().runs.values())
    )


def _local_now() -> datetime:
    return datetime.now(timezone.utc)


class Scheduler:
    def __init__(self, store: ScheduleStore | None = None, clock: Callable[[], datetime] = _local_now) -> None:
        self.store = store if store is not None else ScheduleStore()
        self.clock = clock
        self._file_problem_logged = False

    async def tick(self) -> None:
        """Start what is due now: at most one task, and none while another run is being stepped."""
        now = self.clock()
        try:
            entries = await asyncio.to_thread(self.store.list)
            self._file_problem_logged = False
            due = sorted(
                (instant(entry.next_at, self.store.tz), entry.id, entry)
                for entry in entries if entry.next_at is not None
            )
            started = False
            for when, _id, entry in due:
                if when > now or entry.next_at is None:
                    continue
                if now - when > GRACE:
                    await asyncio.to_thread(self.store.claim, entry.id, entry.next_at, now, status="missed")
                elif not started and not _busy():
                    started = True
                    await self._run(entry, now)
        except ScheduleFileError as exc:
            if not self._file_problem_logged:
                self._file_problem_logged = True
                logger.error("scheduled tasks: %s", error_for_api(exc))

    async def _run(self, entry: Schedule, now: datetime) -> None:
        assert entry.next_at is not None
        claimed = await asyncio.to_thread(self.store.claim, entry.id, entry.next_at, now)
        if claimed is None:
            return  # another Operon on this computer took it
        error: str | None = None
        run_id: str | None = None
        try:
            error = refusal(entry.environment, entry.max_cost_usd)
            if error is None and (
                await asyncio.to_thread(holds_stored_value, entry.intent)
                or await asyncio.to_thread(holds_stored_value, entry.start_url)
            ):
                error = HOLDS_SECRET
            if error is None:
                request = RunTaskRequest(
                    intent=entry.intent, start_url=entry.start_url, max_steps=entry.max_steps,
                    permission_mode=entry.permission_mode, mode="batch",
                    max_cost_usd=get_settings().max_task_usd if entry.max_cost_usd is None else entry.max_cost_usd,
                )
                run_id = (await frontdoor.begin_run(request, entry.environment)).run_id
        except frontdoor.FrontDoorError as exc:
            if exc.status == 429:  # every run slot is taken: try again on the next tick
                await asyncio.to_thread(self.store.release, entry, claimed)
                return
            error = error_for_api(exc)
        except Exception as exc:  # one failed start must not end the scheduler
            logger.warning("scheduled task %s did not start: %s", entry.id, error_for_api(exc))
            error = error_for_api(exc)
        status = "started" if error is None else "failed"
        await asyncio.to_thread(self.store.record, entry.id, status, error=error, run_id=run_id)

    async def run_forever(self) -> None:
        while True:
            try:
                await self.tick()
            except Exception as exc:
                logger.error("scheduled tasks: a check failed: %s", error_for_api(exc))
            await asyncio.sleep(TICK_S)
