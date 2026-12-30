"""Start scheduled tasks when they are due (KAN-556), while the API runs.

Every start goes through the front door (``frontdoor.begin_run``) like any other run, always with a
dollar limit. A task more than an hour late (the computer was off) is marked missed, not run.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterable
from datetime import datetime, timedelta, timezone

from operon.agent import abilities as task_abilities
from operon.agent.backends.model_adapter.registry import (
    ModelRegistryError,
    resolve_profile,
)
from operon.agent.policy.trust_gate import resolve_permission_mode
from operon.api import frontdoor
from operon.api.runtime import loops as _loops
from operon.api.runtime_config import browser_mode_config, desktop_mode_config
from operon.core.runtime import current_runtime
from operon.core.secret_text import error_for_api
from operon.core.settings import HELPER_MODELS, get_settings
from operon.environments import get_provider
from operon.models import task_model
from operon.models.catalog import catalog
from operon.models.common import RunTaskRequest
from operon.models.usage import price_date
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
STILL_OPEN = "another run was still open"


def unpriced_model(
    environment: str, model: str | None = None, helpers: Iterable[str] | None = None,
) -> str | None:
    """A model a run would call that Operon has no price for: its calls count as $0, so no dollar limit works.
    ``helpers``: the helper switches to count, instead of the ones on."""
    settings = get_settings()
    config = desktop_mode_config() if environment == "desktop" else browser_mode_config()
    models: list[tuple[str, str]] = []  # (price table, model id)
    if config.backend == "model":
        profile = resolve_profile()
        if profile.adapter == "claude_native":
            models.append(("anthropic", profile.model))
        elif profile.pricing.input_per_mtok is None or profile.pricing.output_per_mtok is None:
            return profile.model
    else:
        chosen = model or config.primary_model
        if task_model.provider_of(environment, chosen) == "gemini":
            models.append(("gemini", chosen))
        elif task_model.prices(environment, chosen) is None:  # KAN-626: a Claude or GPT model
            return chosen
    models.extend(
        (company, getattr(settings, setting)) for flag, (company, setting) in HELPER_MODELS.items()
        if (getattr(settings, flag) if helpers is None else flag in helpers))
    for provider, name in models:
        if catalog().price(provider, name.strip().lower(), price_date()) is None:
            return name
    return None


def unpriced_helper(flag: str) -> bool:
    """Whether the model the helper switch ``flag`` calls has no price."""
    company, setting = HELPER_MODELS[flag]
    return catalog().price(company, getattr(get_settings(), setting).strip().lower(), price_date()) is None


def refusal(
    environment: str, max_cost_usd: float | None, model: str | None = None,
    abilities: dict[str, bool] | None = None, permission_mode: str | None = None,
) -> str | None:
    """Why a task must not be scheduled or started unattended, or None. ``model`` is the task's chosen one,
    ``abilities`` its own choice (KAN-639)."""
    if model is not None and (refused := task_model.refusal(environment, model)):
        return refused
    if abilities and get_settings().is_benchmark_run:
        return "A benchmark run uses the settings of this computer."
    if abilities and (refused := task_abilities.refusal(
        abilities, environment=environment, model=model, mode=resolve_permission_mode(permission_mode).value,
        on_host=environment != "desktop" or _loops.desktop_runs_on_host(),
    )):
        return refused
    limit = get_settings().max_task_usd if max_cost_usd is None else max_cost_usd
    if not limit:
        return "A scheduled task needs a dollar limit: give one, or set OPERON_MAX_TASK_USD above 0."
    try:
        with task_abilities.choice_scope(abilities, permission_mode):  # the extra models the task turns on
            unpriced = unpriced_model(environment, model)
    except ModelRegistryError as exc:
        return error_for_api(exc)
    if unpriced is not None:
        return (f"Operon has no price for the model {unpriced!r}, so a dollar limit could not stop the run. "
                "A scheduled task needs a priced model.")
    if environment == "desktop":
        try:
            billed = get_provider().billed
        except ValueError as exc:
            return error_for_api(exc)
        if billed:
            return ("A desktop task cannot be scheduled on a billed machine: it would start a paid machine "
                    "with nobody watching.")
    return None


def _busy(environment: str) -> bool:
    """Whether a task for ``environment`` must wait for another run of this process."""
    runtime = current_runtime()
    if runtime.again_starting:  # KAN-640
        return True
    if any(
        context.auto_run_task is not None and not context.auto_run_task.done()
        for context in list(runtime.runs.values())
    ):
        return True
    if environment == "browser":  # a step or resume by hand; a paused run does not count
        return any(getattr(loop, "mid_step", False) for loop in [runtime.browser_loop, *runtime.run_loops.values()])
    # The desktop has one mouse: any run that has not ended holds it, as does a start on its way.
    if runtime.desktop_starts or _loops.start_in_flight():
        return True
    store = getattr(runtime.desktop_loop, "run_store", None)
    return store is not None and any(run.status not in frontdoor.TERMINAL for run in store.held_runs())


def _local_now() -> datetime:
    return datetime.now(timezone.utc)


class Scheduler:
    def __init__(self, store: ScheduleStore | None = None, clock: Callable[[], datetime] = _local_now) -> None:
        self.store = store if store is not None else ScheduleStore()
        self.clock = clock
        self._file_problem_logged = False
        self._waited: set[tuple[str, str]] = set()  # (id, due time) held back by another run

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
                key = (entry.id, entry.next_at)
                if now - when > GRACE:
                    reason = STILL_OPEN if key in self._waited else None
                    skipped = await asyncio.to_thread(
                        self.store.claim, entry.id, entry.next_at, now, status="missed", error=reason,
                        keep_since=now - GRACE,
                    )
                    self._waited.discard(key)
                    # A weekly task may have a later occurrence that is still in time: handle it now.
                    if skipped is None or skipped.next_at is None or instant(skipped.next_at, self.store.tz) > now:
                        continue
                    entry, key = skipped, (skipped.id, skipped.next_at)
                if _busy(entry.environment):
                    self._waited.add(key)
                elif not started:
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
            error = refusal(
                entry.environment, entry.max_cost_usd, entry.model, task_abilities.own_choice(entry),
                entry.permission_mode,
            )
            if error is None and (
                await asyncio.to_thread(holds_stored_value, entry.intent)
                or await asyncio.to_thread(holds_stored_value, entry.start_url)
            ):
                error = HOLDS_SECRET
            if error is None:
                request = RunTaskRequest(
                    intent=entry.intent, start_url=entry.start_url, max_steps=entry.max_steps,
                    permission_mode=entry.permission_mode, mode="batch", model=entry.model,
                    abilities=task_abilities.own_choice(entry),
                    max_cost_usd=get_settings().max_task_usd if entry.max_cost_usd is None else entry.max_cost_usd,
                )
                # A run may have begun during the awaits above. No await from this check to ``begin_run``,
                # which counts a desktop start before its own first await.
                if _busy(entry.environment):
                    self._waited.add((entry.id, entry.next_at))
                    await asyncio.to_thread(self.store.release, entry, claimed)
                    return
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
