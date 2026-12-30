"""Lazy AgentLoop construction for API routes."""

from __future__ import annotations

import asyncio
import importlib
import logging
import sys
import threading
from pathlib import Path
from typing import Any

from operon.agent.backends.model_adapter.backend import GAVE_UP_PREFIX
from operon.agent.hitl import wait_for_phone_notices
from operon.agent.loop import AgentLoop
from operon.agent.perception.capture import ScreenCaptureService
from operon.agent.policy.thin import OwnDoneVerifier, ThinPolicy, ThinRecovery
from operon.agent.structure import structure_enabled, structure_read_only
from operon.agent.tools import enabled_tools
from operon.api import ws_stream as _ws_stream
from operon.api.runtime.services import build_browser_services, build_desktop_services
from operon.api.runtime_config import browser_mode_config, desktop_mode_config
from operon.core.contracts.perception import Environment as UnifiedEnvironment
from operon.core.paths import browser_artifacts_dir, desktop_artifacts_dir, safe_run_dir
from operon.core.runtime import current_runtime
from operon.core.settings import Settings, get_settings, server_settings_scope
from operon.environments import EnvironmentProvider, get_provider
from operon.models.common import RunStatus
from operon.models.task_model import check_saved_model
from operon.store.memory import FileBackedMemoryStore
from operon.store.private_screens import delete_private_screens
from operon.store.run_store import FileBackedRunStore

# The loops and the desktop provider live on the process runtime (KAN-156).
NativeBrowserExecutor = None
logger = logging.getLogger(__name__)


def iter_built_executors():
    """Yield the executor of each agent loop that has actually been built.

    Reads the runtime's fields directly so it never triggers lazy construction
    (which would launch a browser). Used by the server lifespan to tear down
    executor-held resources at shutdown.
    """
    runtime = current_runtime()
    for loop in (runtime.browser_loop, runtime.desktop_loop, *runtime.run_loops.values()):
        if loop is not None:
            yield getattr(loop, "raw_executor", loop.executor)


async def close_built_runtime() -> None:
    """Release what the built loops hold: each executor's ``aclose()``, then the
    desktop environment provider's ``stop()`` (KAN-80). Last, the phone notices still being sent are
    awaited, also those started while closing (KAN-555). Never raises.

    The executors close side by side: each close has its own time limit, and one after another the
    (billed) machine would stay on for the sum of them (KAN-496)."""

    async def close(aclose: Any) -> None:
        try:
            await aclose()
        except Exception as exc:  # shutdown cleanup must not raise
            logger.warning("executor shutdown cleanup skipped: %s", exc)

    # KAN-634: no waiting give-up may end its run during the close. It stays saved as waiting.
    for context in current_runtime().runs.values():
        if context.give_up_timer is not None:
            context.give_up_timer.cancel()
            context.give_up_timer = None
    executors = {id(executor): executor for executor in iter_built_executors()}
    closers = [getattr(executor, "aclose", None) for executor in executors.values()]
    await asyncio.gather(*(close(aclose) for aclose in closers if aclose is not None))
    runtime = current_runtime()
    runtime.shutting_down = True  # first: a retry still running in a worker thread must not start a machine now
    start_timed_out = await _wait_for_pending_start(runtime)
    provider = runtime.desktop_provider or runtime.desktop_starting
    if provider is not None:
        try:
            await asyncio.to_thread(provider.stop)
        except Exception as exc:  # shutdown cleanup must not raise
            if getattr(provider, "billed", False):
                # The machine may still be billing: say so loudly, on stderr too.
                message = f"environment {provider.name!r} could NOT be stopped and may still be billing: {exc}"
                logger.error(message)
                print(message, file=sys.stderr, flush=True)
            else:
                logger.warning("environment %r stop skipped: %s", provider.name, exc)
        else:
            runtime.desktop_starting = None
            if start_timed_out and getattr(provider, "billed", False):
                _warn_start_still_running(provider)
    await wait_for_phone_notices()  # after the closes, so a billed machine is not kept on for a slow send


#: How long shutdown waits for a desktop start that is still running before it stops the machine anyway.
START_WAIT_AT_SHUTDOWN_S = 180.0


def _warn_start_still_running(provider: Any) -> None:
    message = (
        f"environment {provider.name!r} was still starting at shutdown; Operon asked it to stop, but the start "
        "may finish afterwards and the machine may still be billing. Check it and stop it by hand "
        "(see docs/environments.md for the command)."
    )
    logger.error(message)
    print(message, file=sys.stderr, flush=True)


async def _wait_for_pending_start(runtime: Any) -> bool:
    """Wait (bounded) for a desktop start still running in its worker thread. True if it did not
    finish in time. A thread cannot be cancelled, so the wait never cancels it."""
    task = runtime.desktop_start_task
    if task is None or task.done():
        if task is not None and not task.cancelled():
            task.exception()  # a failed start is stopped below; mark its error as seen
        return False
    done, _ = await asyncio.wait({task}, timeout=START_WAIT_AT_SHUTDOWN_S)
    if not done:
        return True
    if not task.cancelled():
        task.exception()
    return False


_PROVIDER_START_LOCK = threading.Lock()


@server_settings_scope()
def desktop_provider() -> EnvironmentProvider:
    """The desktop run environment (``OPERON_ENVIRONMENT``), built and started once.

    Blocking (subprocesses, HTTP, polling sleeps): async callers use ``ensure_desktop_provider()``.
    The lock makes two threads start the provider once."""
    runtime = current_runtime()
    if runtime.desktop_provider is None:
        with _PROVIDER_START_LOCK:
            if runtime.desktop_provider is None:
                _refuse_when_shutting_down(runtime)
                _stop_failed_start(runtime)  # can take minutes: shutdown may have begun meanwhile
                _refuse_when_shutting_down(runtime)
                provider = get_provider()
                check = provider.check()
                if not check.ok:
                    raise RuntimeError(
                        f"Environment {provider.name!r} cannot run here: " + " ".join(check.problems)
                    )
                runtime.desktop_starting = provider  # before start(): a shutdown mid-start can still stop it
                _refuse_when_shutting_down(runtime)  # shutdown looks at desktop_starting only after this line
                provider.start()
                runtime.desktop_provider = provider
    return runtime.desktop_provider


def _refuse_when_shutting_down(runtime: Any) -> None:
    """Nothing builds or starts a (billed) provider once shutdown began: nothing would be left to stop it."""
    if runtime.shutting_down:
        raise RuntimeError("The API is shutting down: not starting a desktop environment.")


def _stop_failed_start(runtime: Any) -> None:
    """Before a replacement is built, stop the provider whose start failed or whose machine stopped
    answering (it may still be billing).

    Never drop it: a replacement can see the machine already running and so skip the stop that the
    first one still owes. If the stop fails again the new start is refused, loudly, and the provider
    stays on the runtime so shutdown tries once more."""
    old = runtime.desktop_starting
    if old is None:
        return
    try:
        old.stop()
    except Exception as exc:
        message = (
            f"environment {old.name!r} failed to start or stopped answering, and could NOT be stopped, "
            f"so it may still be billing: {exc}. Not starting another one until it is stopped; stop it by hand or retry."
        )
        logger.error(message)
        print(message, file=sys.stderr, flush=True)
        raise RuntimeError(message) from exc
    runtime.desktop_starting = None


async def ensure_desktop_provider() -> None:
    """Start the desktop environment off the event loop (KAN-80, KAN-192).

    A billed provider (an Azure VM) starts on the first desktop request, and its
    ``check()``/``start()`` can block for minutes. Run in a worker thread, shielded: a cancelled request
    must not abandon the thread mid-start, so the start finishes (or cleans up after itself) on its own.
    The live desktop (the default) starts inline as before, so this is a no-op there."""
    from operon.environments import DEFAULT_ENVIRONMENT, environment_name

    runtime = current_runtime()
    if runtime.desktop_provider is not None or runtime.desktop_loop is not None:
        return
    if environment_name() == DEFAULT_ENVIRONMENT:
        return
    task = runtime.desktop_start_task
    if task is None or task.done():
        # Kept on the runtime so shutdown can wait for it; a failed one is replaced by the next request.
        task = runtime.desktop_start_task = asyncio.ensure_future(asyncio.to_thread(desktop_provider))
    await asyncio.shield(task)


async def replace_dead_desktop() -> None:
    """Before a new desktop task: replace a started machine that no longer answers (KAN-607).

    Only a new task calls this; a stop or a resume never starts a machine. Kept as
    ``desktop_start_task`` and shielded like a first start, so shutdown and a stop wait for it."""
    from operon.environments import DEFAULT_ENVIRONMENT, environment_name

    if environment_name() == DEFAULT_ENVIRONMENT:
        return
    runtime = current_runtime()
    task = runtime.desktop_start_task
    if task is None or task.done():
        if runtime.desktop_provider is None:
            # No loop: nothing was started, or ensure_desktop_provider() retries it. A loop without a
            # provider is an earlier replacement that failed, when its executor can be re-pointed.
            loop = runtime.desktop_loop
            if loop is None or not hasattr(getattr(loop, "raw_executor", loop.executor), "reconnect"):
                return
        task = runtime.desktop_start_task = asyncio.ensure_future(asyncio.to_thread(_replace_if_dead))
    await asyncio.shield(task)


@server_settings_scope()
def _replace_if_dead() -> None:
    """The blocking half of ``replace_dead_desktop``. The executor is re-pointed here, in the worker
    thread, so a cancelled request cannot leave the loop driving the old machine."""
    runtime = current_runtime()
    old = runtime.desktop_provider
    if old is not None:
        if old.alive():
            return
        logger.warning("environment %r stopped answering; replacing its machine", old.name)
        runtime.desktop_starting = old  # desktop_provider() stops it before it starts another
        runtime.desktop_provider = None
    provider = desktop_provider()
    loop = runtime.desktop_loop
    reconnect = getattr(provider, "reconnect", None)
    if loop is not None and reconnect is not None:
        reconnect(getattr(loop, "raw_executor", loop.executor))


def check_saved_run_environment(record: Any) -> None:
    """Refuse, before any machine starts, a desktop run saved under another environment provider.

    The same rule as ``AgentLoop.check_resume_environment`` (``store.checkpoints.check_resume_environment``),
    read from the saved run so it holds without a built loop: ``ensure_desktop_provider()`` would
    otherwise boot this process's (billed) machine and only then have the loop refuse. The live desktop
    starts nothing, so it is left to the loop's own check. A run whose saved model cannot be used any more
    is refused the same way (KAN-625), unless this process's loop created it. Raises ValueError. Never used
    for a stop."""
    from operon.environments import DEFAULT_ENVIRONMENT, environment_name
    from operon.store.checkpoints import check_resume_environment

    model = getattr(record, "model", None)
    if model and record.run_id not in getattr(current_runtime().desktop_loop, "_created_runs", ()):
        check_saved_model("desktop", model)
    if environment_name() == DEFAULT_ENVIRONMENT:
        return
    root = getattr(desktop_read_view().run_store, "root_dir", None)
    provider = current_runtime().desktop_provider
    check_resume_environment(record, Path(root) if root is not None else None, getattr(provider, "name", None))


async def ensure_desktop_provider_for_run(record: Any) -> None:
    """Start the machine for an existing run, after refusing a provider mismatch (ValueError)."""
    check_saved_run_environment(record)
    await ensure_desktop_provider()


def start_in_flight() -> bool:
    """True while a desktop start (``desktop_start_task``) is still running in this process."""
    task = current_runtime().desktop_start_task
    return task is not None and not task.done()


async def wait_for_pending_start() -> None:
    """Wait for the desktop start running now, without starting or cancelling anything.

    A stop calls this before it decides whether the process is idle: a start in flight is
    something this process launched. A start that failed is its requester's error, not the
    stop's, so it is marked seen here and left for shutdown to clean up (``desktop_starting``).
    A requester may begin another start the moment this one fails, so the caller loops
    ``while start_in_flight()`` and decides only when that is false, with no await in between."""
    task = current_runtime().desktop_start_task
    if task is None or task.done():
        return
    await asyncio.wait({task})  # never cancels the task, even if this wait is cancelled
    if not task.cancelled():
        task.exception()


class _StoredDesktopRuns:
    """What a read of a saved desktop run needs (its run store, no executor), without building the
    desktop loop or starting the environment."""

    executor = None

    def __init__(self) -> None:
        self.run_store = FileBackedRunStore(environment="desktop")
        self._pending: dict[str, Any] = {}

    # What a paused run waits on is saved with the run (``AgentState.pending_approval``, KAN-226), so a
    # status read shows it from the file, the same way ``AgentLoop.restore_pending_approval`` and
    # ``pending_gate*`` would after a restart. Nothing here approves or resumes anything.
    def restore_pending_approval(self, record, *, force: bool = False) -> None:
        pending = getattr(record, "pending_approval", None)
        if pending is None or record.status is not RunStatus.WAITING_FOR_USER:
            return
        self._pending[record.run_id] = pending
        if pending.reason:
            record.pause_reason = pending.reason

    def pending_gate(self, run_id: str) -> str | None:
        pending = self._pending.get(run_id)
        if pending is None:
            return None
        if pending.gate is not None and pending.fingerprint is not None:
            return pending.gate
        return "dialog" if pending.dialog_kind is not None else None

    def pending_gate_category(self, run_id: str) -> str | None:
        pending = self._pending.get(run_id)
        return (pending.category or None) if pending is not None and pending.gate == "trust" else None

    def pending_gate_verdict(self, run_id: str) -> str | None:
        pending = self._pending.get(run_id)
        return (pending.verdict or None) if pending is not None and pending.gate == "trust" else None


def nothing_started_here() -> bool:
    """True when a non-live environment was never started in this process: no loop, no provider and no
    start still running. No run of this process launched anything, so a run saved by an earlier process
    owns nothing here, and stopping it from its saved state starts nothing.

    A start in flight (``desktop_start_task`` not done) is not idle: ``desktop_provider`` is set only
    after ``start()`` returns. A start that already ended without a provider (failed) is idle: its
    leftover ``desktop_starting`` is only for shutdown to stop, and a stop must not touch it, since
    ``ensure_desktop_provider()`` would stop it and start a replacement billed machine. Never True for live."""
    from operon.environments import DEFAULT_ENVIRONMENT, environment_name

    runtime = current_runtime()
    return (
        runtime.desktop_loop is None
        and runtime.desktop_provider is None
        and not start_in_flight()
        and environment_name() != DEFAULT_ENVIRONMENT
    )


async def stop_saved_run(run_store: Any, record: Any) -> Any:
    """Stop a run from its saved state alone, without starting the machine: drop the question it
    was asking and mark it cancelled. For a run an earlier process left behind, when nothing was
    started in this one, so there is nothing to close."""
    record.cancel_ask()
    record.in_takeover = False
    await run_store.save_state(record)
    stopped = await run_store.set_status(record.run_id, RunStatus.CANCELLED)
    try:  # KAN-552: no loop cleanup runs for this one, so its private screens are deleted here
        run_dir = safe_run_dir(run_store.root_dir, record.run_id)
        await asyncio.to_thread(delete_private_screens, run_dir, browser_artifacts_dir(), desktop_artifacts_dir())
    except Exception as exc:
        logger.warning("could not delete the private screens of a stopped run: %s", type(exc).__name__)
    return stopped


def desktop_read_view():
    """The built desktop loop if there is one, else a read-only view of the saved runs. Never starts anything."""
    loop = current_runtime().desktop_loop
    return loop if loop is not None else _StoredDesktopRuns()


def _build_browser_executor():
    global NativeBrowserExecutor
    if NativeBrowserExecutor is None:
        NativeBrowserExecutor = importlib.import_module("operon.executor.browser_native").NativeBrowserExecutor
    return NativeBrowserExecutor()


def model_tools(config) -> tuple[str, ...]:
    """The tools the model is offered: ``OPERON_TOOLS``, and only the Gemini computer-use backend declares them."""
    return enabled_tools() if config.backend == "computer_use" else ()


def desktop_runs_on_host() -> bool:
    """Whether desktop runs act on this machine. Never starts the environment."""
    provider = current_runtime().desktop_provider
    if provider is None:
        try:
            provider = get_provider()
        except ValueError:  # an unknown name is reported when the environment starts
            return True
    return provider.runs_on_host


def run_was_on_host(environment: str, saved: dict[str, Any]) -> bool:
    """Whether a finished run acted on this machine, by the provider in its own ``settings.json``; today's
    setting is never used. A run that names none counts as this PC, where ``live``, the default, runs."""
    if environment != "desktop":
        return True
    name = saved.get(Settings.env_names()["environment"])
    if not name:
        return True
    try:
        return get_provider(name).runs_on_host
    except ValueError:  # a provider this version does not know
        return True


def _with_tools(executor, config):
    """The executor plus Operon's tools (RFC 0002). Only the Gemini computer-use backend declares tools, so only
    its runs get them. Wrapped even with every switch off, since a task may have its own (KAN-639)."""
    if config.backend != "computer_use":
        return executor
    from operon.executor.tools import ToolExecutor

    # KAN-270: read_controls / act_on_controls (OPERON_STRUCTURE, or OPERON_STRUCTURE_READ to read only)
    return ToolExecutor(
        executor, model_tools(config), structure_tools=structure_enabled(), read_only=structure_read_only()
    )


def _loop_layers(*, services) -> dict:
    """Policy, verifier and recovery: the model's action is never replaced, retried or reset."""
    return {
        "policy_service": ThinPolicy(services.policy_delegate),
        "verifier_service": OwnDoneVerifier(gave_up_prefix=GAVE_UP_PREFIX),
        "recovery_manager": ThinRecovery(),
    }


@server_settings_scope()
def _new_browser_loop(*, run_store=None, memory_store=None, loop_cls=AgentLoop):
    """One browser AgentLoop with its own executor, backends and policy; returns
    ``(loop, raw executor)``. Stores are given when several loops share them."""
    browser_config = browser_mode_config()
    executor = _build_browser_executor()
    run_store = run_store or FileBackedRunStore(environment="browser")
    services = build_browser_services(executor, model_of=run_store.model_of)
    memory_store = memory_store or FileBackedMemoryStore()
    loop = loop_cls(
        capture_service=ScreenCaptureService(executor=executor, root_dir=run_store.root_dir),
        perception_service=services.perception_service,
        run_store=run_store,
        executor=_with_tools(executor, browser_config),
        memory_store=memory_store,
        environment=UnifiedEnvironment.BROWSER,
        **_loop_layers(services=services),
    )
    loop.on_gave_up_ended = _announce_ending
    return loop, executor


def _announce_ending(run_id: str, status: RunStatus) -> None:
    """Tell the live views a run that waited after giving up has ended (KAN-634)."""
    from operon.api.runtime.events import (
        publish_run_completed,  # events imports the loop modules
    )

    publish_run_completed(run_id, status)


@server_settings_scope()
def get_agent_loop() -> AgentLoop:
    """Build the browser runtime lazily so env loading can happen first."""
    runtime = current_runtime()
    if runtime.browser_loop is None:
        loop, executor = _new_browser_loop()
        runtime.browser_loop = loop
        _ws_stream.set_executor(executor)
        _ws_stream.set_agent_loop(loop)
    return runtime.browser_loop


# --- Parallel batch runs (KAN-81, OPERON_PARALLEL_RUNS) -------------------------------


class RunSlotsFull(Exception):
    """Every parallel run slot is taken; the caller answers 429 and the client retries."""


def parallel_runs() -> int:
    return max(1, get_settings().parallel_runs)


def runs_in_parallel(mode: str | None) -> bool:
    """Whether a browser run of ``mode`` gets its own loop. Only batch mode does:
    observable mode owns the one CDP port (9222) and the live view."""
    return parallel_runs() > 1 and (mode or "batch") == "batch"


def loop_for_run(run_id: str):
    """The loop of a parallel run, or None when ``run_id`` runs on the shared loop."""
    return current_runtime().run_loops.get(run_id)


class ParallelRunLoop(AgentLoop):
    """A loop that serves one parallel batch run: it owns the run's executor and a
    slot, and gives both back when the run ends (terminal status, cancel or crash)."""

    raw_executor: Any = None
    _slot_held = False
    _released = False

    async def release_parallel_run(self, run_id: str | None = None) -> None:
        """Close this loop's executor and free its slot. Idempotent."""
        if self._released:
            return
        self._released = True
        runtime = current_runtime()
        for key in [k for k, v in runtime.run_loops.items() if v is self]:
            runtime.run_loops.pop(key, None)
        aclose = getattr(self.raw_executor, "aclose", None)
        if aclose is not None:
            try:
                await aclose()
            except Exception as exc:  # cleanup must not raise
                logger.warning("parallel run executor cleanup skipped: %s", exc)
        if self._slot_held:
            self._slot_held = False
            if runtime.run_slots is not None:
                runtime.run_slots.release()

    async def _cleanup_completed_run(self, run_id: str) -> None:
        try:
            await super()._cleanup_completed_run(run_id)
        finally:
            await self.release_parallel_run(run_id)


async def release_parallel_run(loop, run_id: str) -> None:
    """Free a parallel run's executor and slot after a crash path that skips the
    loop's own cleanup. A no-op for the shared loop."""
    if isinstance(loop, ParallelRunLoop):
        await loop.release_parallel_run(run_id)


async def start_parallel_browser_run(request):
    """Start a batch run on its own loop. Returns ``(loop, response)``; raises
    ``RunSlotsFull`` when ``OPERON_PARALLEL_RUNS`` runs already hold a slot."""
    runtime = current_runtime()
    if runtime.run_slots is None:
        runtime.run_slots = asyncio.Semaphore(parallel_runs())
    slots = runtime.run_slots
    if slots.locked():
        raise RunSlotsFull(f"{parallel_runs()} parallel runs are already active; retry when one finishes")
    await slots.acquire()  # not locked, so this does not wait
    base = get_agent_loop()
    loop = None
    try:
        loop, executor = _new_browser_loop(
            run_store=base.run_store, memory_store=base.memory_store, loop_cls=ParallelRunLoop
        )
        loop.raw_executor = executor
        loop._slot_held = True
        response = await loop.start_run(request)
    except BaseException:
        if loop is not None:
            await loop.release_parallel_run()
        else:
            slots.release()
        raise
    runtime.run_loops[response.run_id] = loop
    return loop, response


def desktop_loop_holds_run(run_id: str) -> bool:
    """Whether the desktop loop (if it was ever built) owns ``run_id``. Never builds it."""
    loop = current_runtime().desktop_loop
    holds = getattr(getattr(loop, "run_store", None), "holds_run", None)
    return bool(holds is not None and holds(run_id))


@server_settings_scope()
def get_desktop_agent_loop() -> AgentLoop:
    """Build the desktop runtime lazily so env loading can happen first."""
    runtime = current_runtime()
    if runtime.desktop_loop is None:
        desktop_config = desktop_mode_config()
        run_store = FileBackedRunStore(environment="desktop")
        services = build_desktop_services(model_of=run_store.model_of)
        # KAN-80: the environment provider owns the machine and builds its executor.
        provider = desktop_provider()
        executor = provider.build_executor()
        memory_store = FileBackedMemoryStore()
        runtime.desktop_loop = AgentLoop(
            capture_service=ScreenCaptureService(executor=executor, root_dir=run_store.root_dir),
            perception_service=services.perception_service,
            run_store=run_store,
            # A machine reached through the guest agent runs the tools itself (guest.py),
            # so they act inside it, never on this host.
            executor=_with_tools(executor, desktop_config) if provider.runs_on_host else executor,
            memory_store=memory_store,
            environment=UnifiedEnvironment.DESKTOP,
            **_loop_layers(services=services),
        )
        runtime.desktop_loop.on_gave_up_ended = _announce_ending
        # The API streams the desktop when its executor can (the Linux desktop executor).
        _ws_stream.set_desktop_executor(executor)
    return runtime.desktop_loop

