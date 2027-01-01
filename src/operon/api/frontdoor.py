"""Front door (KAN-89): start a task, follow it, approve, take over, and report.

One small service used by its HTTP routes (``/app/api/...``) and ``operon run`` (in process, or
against a running API with ``--request``), so the two always behave the same way.

A run lives in the browser loop or the desktop loop. The service finds the loop
from the run itself, so callers only pass a run id.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import Field, StrictBool

from operon.agent import abilities, follow_up, task_files
from operon.agent import control as run_control
from operon.agent.backends.model_adapter.registry import ModelRegistryError
from operon.agent.done_proof import ran_leaves
from operon.agent.fresh_look_report import fresh_look_summary
from operon.agent.loop import (
    AgentLoop,
    QuestionChangedError,
    RunStartFailed,
    check_question,
)
from operon.agent.loop_flag import loop_flag_text
from operon.agent.pause_words import shown_lines
from operon.agent.policy.trust_gate import resolve_permission_mode
from operon.agent.running_plan import (
    MAX_ANSWER_CHARS,
    MAX_STEPS,
    clip_plan_text,
    render_plan,
    with_plan_answer,
)
from operon.agent.subtask_planner import REPORTED_LABEL, check_planner_config
from operon.agent.tools import LIST_DIR, READ_FILE
from operon.api import run_state, step_feed
from operon.api import ws_stream as _ws_stream
from operon.api.legacy_rationale import legacy_rationales as _legacy_rationales
from operon.api.legacy_rationale import shown_rationale
from operon.api.plan_view import plan_field
from operon.api.run_export import effective_secret_steps, screenshot_is_secret
from operon.api.runtime import loops as _loops
from operon.api.runtime import tasks as _tasks
from operon.api.runtime.events import fail_saved_run, fail_started_run
from operon.api.runtime_config import browser_mode_config, desktop_mode_config
from operon.core.answer_text import plain_answer, safe_to_unmark
from operon.core.paths import safe_run_dir
from operon.core.runtime import current_runtime
from operon.core.secret_text import (
    clean_text,
    default_masker,
    error_for_api,
    mask_for_api,
)
from operon.core.settings import get_settings
from operon.core.vault import SecretError
from operon.environments.base import EnvironmentUnavailableError
from operon.models import task_model
from operon.models.common import (
    MAX_INTENT_CHARS,
    MAX_MODEL_CHARS,
    RunResponse,
    RunStatus,
    RunTaskRequest,
    StopReason,
    StrictModel,
    TaskFile,
)
from operon.models.logs import StepLog
from operon.models.plan import PlanStep, RunningPlan
from operon.models.policy import ActionType
from operon.models.state import PauseAction
from operon.store.background_writer import bg_writer
from operon.store.replay import load_run_replay
from operon.store.run_store import stored_environment

logger = logging.getLogger(__name__)

TERMINAL = frozenset({RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELLED})
ENVIRONMENTS = ("browser", "desktop")

# Wall-clock bounds of runs started here, for the report's duration, live on each
# run's context (``RunContext.started_at`` / ``finished_at``, KAN-156).


class FrontDoorTask(StrictModel):
    """A task as the API and ``operon run`` send it."""

    intent: str = Field(min_length=1, max_length=MAX_INTENT_CHARS)
    environment: str = Field(default="browser", pattern=r"^(browser|desktop)$")
    start_url: str | None = Field(default=None, min_length=1)
    permission_mode: str | None = Field(default=None, pattern=r"^(ask|risky|auto)$")
    max_steps: int = Field(default=25, ge=1, le=200)
    headless: bool | None = None
    review_plan: bool = False  # KAN-393: show the plan and wait for an OK before the first action
    # KAN-397 (OPERON_TASK_FILES): uploaded files, or one folder on this computer the run may use.
    files: list[TaskFile] = Field(default_factory=list, max_length=task_files.MAX_FILES)
    work_folder: str | None = Field(default=None, min_length=1, max_length=4096)
    # KAN-554: an ended run this task follows up on ("now also do this").
    follow_up_of: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")
    # KAN-625, KAN-626: the model for this task (Gemini, Claude or GPT), from ``/app/api/defaults``.
    model: str | None = Field(default=None, min_length=1, max_length=MAX_MODEL_CHARS)
    # KAN-639: abilities this task switches on or off; the rest are as the server has them.
    abilities: dict[str, StrictBool] | None = Field(default=None, max_length=64)


class FrontDoorError(Exception):
    """A request the run's state does not allow. ``status`` is the HTTP status to answer."""

    def __init__(self, message: str, status: int = 409) -> None:
        super().__init__(message)
        self.status = status


DESKTOP_BUSY = "Another task is using this PC's desktop. Wait for it to end, or stop it."
_STARTING = "starting"


class DesktopBusy(FrontDoorError):
    """KAN-645: another task has this PC's desktop. ``run_id`` names it; None while it is still starting."""

    def __init__(self, holder: Any) -> None:
        super().__init__(DESKTOP_BUSY)
        self.run_id: str | None = None if holder is _STARTING else holder.run_id


def desktop_holder(*, loaded_too: bool = False) -> Any:
    """What has this PC's desktop: the record of a desktop run this process drives and that has not ended (a
    paused or waiting one too), "starting" while a start is on its way, or None. A run an earlier process saved
    and nobody continued does not count, unless ``loaded_too`` (the scheduler also waits for one only read)."""
    runtime = current_runtime()
    store = getattr(runtime.desktop_loop, "run_store", None)
    for run in store.held_runs() if store is not None else ():
        if run.status not in TERMINAL and (loaded_too or _drives(run.run_id)):
            return run
    return _STARTING if runtime.desktop_starts or _loops.start_in_flight() else None


def _drives(run_id: str) -> bool:
    context = current_runtime().peek_run(run_id)  # peek: a read must not create a context
    if context is None:
        return False
    task = context.auto_run_task
    return context.created_here or context.holds_desktop or (task is not None and not task.done())


def refuse_busy_desktop(environment: str) -> None:
    """Refuse a new desktop task while the desktop is taken (KAN-645)."""
    if environment == "desktop" and (holder := desktop_holder()) is not None:
        raise DesktopBusy(holder)


@contextmanager
def driving_desktop(run_id: str) -> Iterator[None]:
    """Around whatever brings a saved desktop run back to life (KAN-645): refused while another run has the
    desktop, and this run has it from here on, unless the call fails. A run this process already drives is
    never refused, and a browser run is left alone."""
    if _environment_of(run_id) != "desktop":
        yield
        return
    if not _drives(run_id) and (holder := desktop_holder()) is not None:
        raise DesktopBusy(holder)
    context = current_runtime().run(run_id)
    before, context.holds_desktop = context.holds_desktop, True  # no await since the look above
    try:
        yield
    except BaseException:
        context.holds_desktop = before
        raise


def _loop_for_environment(environment: str):
    if environment == "desktop":
        return _loops.get_desktop_agent_loop()
    return _loops.get_agent_loop()


def _environment_of(run_id: str) -> str:
    if _loops.desktop_loop_holds_run(run_id):
        return "desktop"
    # Not loaded since the server started: the run says which loop it belongs to.
    return stored_environment(run_id) or "browser"


def _loop_of(run_id: str):
    own = _loops.loop_for_run(run_id)  # a parallel batch run has its own loop (KAN-81)
    return own if own is not None else _loop_for_environment(_environment_of(run_id))


def _waits_for_the_person(record) -> bool:
    """approve and decline need the machine only for a paused run the agent (not the person) holds."""
    return record.status is RunStatus.WAITING_FOR_USER and not getattr(record, "in_takeover", False)


def _cut_off(record) -> bool:
    """A restart interrupted this run and only a resume answers it (KAN-558)."""
    return get_settings().checkpoints and record.stop_reason is StopReason.INTERRUPTED


def _refuse_cut_off(record) -> None:
    """A yes or a no here would skip the re-ask resume_interrupted does."""
    if _cut_off(record):
        raise FrontDoorError("This run was cut off by a restart; resume it first")


def _under_the_persons_control(record) -> bool:
    """hand_back and user_input need the machine only while the person has taken over a live run."""
    return record.status not in TERMINAL and bool(getattr(record, "in_takeover", False))


async def _require_run(
    run_id: str, *, drive: bool = True, drive_if=None, check_environment: bool = True,
    wait_for_start: bool = False,
):
    """The run's loop and record. A desktop run is read from its saved files first; the (possibly
    billed) machine starts only when the run needs it: ``drive`` is False for a read (status, report), and
    for a driving call ``drive_if(record)`` decides (default: the run has not finished), so stopping or
    refusing a finished run never starts a machine that nothing would then stop. Before a machine
    starts for the run, a run saved under another environment provider is refused (409), so the wrong
    machine never boots; a stop passes ``check_environment=False``, since it must cancel any leftover run.
    ``wait_for_start`` (a stop) waits for a billed start in flight, but only for a saved desktop run that has
    not finished: a browser run, a finished run and an unknown run never wait for a machine."""
    if _loops.loop_for_run(run_id) is None and _environment_of(run_id) == "desktop":
        view = _loops.desktop_read_view()
        saved = await view.run_store.get_run(run_id)
        if saved is None:
            raise FrontDoorError("Run not found", 404)
        # A failed start's requester may begin another at once, so look again after each wait and each read:
        # the decision below follows the last check with no await, so a stop never joins a start it did not see.
        while wait_for_start and saved.status not in TERMINAL and _loops.start_in_flight():
            await _loops.wait_for_pending_start()
            # Read again from a fresh view, as /desktop/stop does: a view's run store caches the record, so the
            # first view would still show RUNNING for a run that ended on disk while the start ran, and the
            # stop would cancel it again (a second run_end row). The rest of the stop uses this view and record.
            view = _loops.desktop_read_view()
            saved = await view.run_store.get_run(run_id)
            if saved is None:
                raise FrontDoorError("Run not found", 404)
        needs_machine = drive_if(saved) if drive_if is not None else saved.status not in TERMINAL
        if not (drive and needs_machine):
            return view, saved
        if check_environment:
            try:
                _loops.check_saved_run_environment(saved)
            except ValueError as exc:  # the run started in another environment provider
                raise FrontDoorError(error_for_api(exc)) from exc
        await _loops.ensure_desktop_provider()  # a billed machine starts off the event loop
    loop = _loop_of(run_id)
    record = await loop.run_store.get_run(run_id)
    if record is None:
        raise FrontDoorError("Run not found", 404)
    return loop, record


async def start_task(
    task: FrontDoorTask, *, auto_run: bool = True, live_view: bool = True, files_checked: bool = False,
    compare_with: str | None = None,
) -> dict[str, Any]:
    """Create the run and, unless ``auto_run`` is False (offline tests), start stepping it.

    A browser run with ``live_view`` runs in observable mode: one headless Chromium on
    CDP port 9222 whose screencast reaches a client over ``/ws/stream``. Without it
    (``operon run`` in process, where nobody watches) it is an ordinary batch run."""
    request = RunTaskRequest(
        intent=task.intent,
        start_url=task.start_url,
        headless=task.headless,
        max_steps=task.max_steps,
        permission_mode=task.permission_mode,
        review_plan=task.review_plan,
        files=task.files,
        work_folder=task.work_folder,
        follow_up_of=task.follow_up_of,
        model=task.model,
        abilities=task.abilities,
        compare_with=compare_with,
        mode="observable" if live_view and task.environment == "browser" else "batch",
    )
    response = await begin_run(request, task.environment, auto_run=auto_run, files_checked=files_checked)
    return await run_status(response.run_id)


async def check_start(task: FrontDoorTask) -> None:
    """Every refusal of a start that can be told beforehand, for the route that starts a task and for the box
    that says whether it would (KAN-640)."""
    await check_abilities(task, task.environment)
    await check_task_files(task, task.environment)
    await check_follow_up(task, task.environment)
    await check_model(task, task.environment)


async def check_task_files(task: RunTaskRequest | FrontDoorTask, environment: str) -> None:
    """Refuse files or a folder a run cannot use (KAN-397), before anything is started or saved.

    ``begin_run`` calls it for a start; a route that brings up a browser first calls it itself (then passes ``files_checked``).
    It also refuses an ``OPERON_WORK_FOLDER`` that cannot be used, and a picked folder outside it (KAN-563)."""
    choice = await check_abilities(task, environment)
    if not (task.files or task.work_folder):
        try:
            await asyncio.to_thread(task_files.under_limit, None)
        except task_files.TaskFilesError as exc:
            raise FrontDoorError(error_for_api(exc), exc.status) from exc
        return
    with abilities.choice_scope(choice, task.permission_mode):
        await _check_given_files(task, environment)


async def _check_given_files(task: RunTaskRequest | FrontDoorTask, environment: str) -> None:
    if task.files and task.work_folder:
        raise FrontDoorError("Upload files or work in a folder, not both.", 400)
    if not get_settings().task_files:
        raise FrontDoorError("Giving a task files or a folder is off (set OPERON_TASK_FILES=on).", 400)
    # KAN-626: the run's own model, which for a follow-up is the earlier run's.
    await check_follow_up(task, environment)
    model = await check_model(task, environment)
    if model and task_model.screen_only(environment, model):
        raise FrontDoorError(task_model.screen_only_words(model), 400)
    config = desktop_mode_config() if environment == "desktop" else browser_mode_config()
    needed = {READ_FILE, LIST_DIR} if task.work_folder else {READ_FILE}
    if not needed <= set(_loops.model_tools(config)):
        raise FrontDoorError(
            "This run's model cannot read files: it needs the computer_use backend with "
            f"{' and '.join(sorted(needed))} on (OPERON_TOOLS).", 400,
        )
    if environment == "desktop" and not _loops.desktop_runs_on_host():
        raise FrontDoorError(
            "This desktop run happens on another machine, which does not have your files.", 400
        )
    try:
        given = await asyncio.to_thread(task_files.read_request, task.files, task.work_folder)
        await asyncio.to_thread(task_files.under_limit, given)
    except task_files.TaskFilesError as exc:
        raise FrontDoorError(error_for_api(exc), exc.status) from exc


async def check_follow_up(task: RunTaskRequest | FrontDoorTask, environment: str) -> None:
    """Refuse a follow-up of a run that is unknown, has not ended or ran elsewhere (KAN-554), before anything is
    started. ``begin_run`` calls it; a route that brings up a browser first calls it itself too."""
    run_id = task.follow_up_of
    if not run_id:
        return
    await bg_writer.flush()
    try:
        await asyncio.to_thread(follow_up.load_ended, run_id, environment, runs_root())
    except follow_up.FollowUpError as exc:
        raise FrontDoorError(error_for_api(exc), exc.status) from exc


async def check_model(task: RunTaskRequest | FrontDoorTask, environment: str) -> str | None:
    """The model the new run is to use (KAN-625), refused before anything is started. None for a model service
    that gives no choice. ``begin_run`` calls it; a route that brings up a browser first calls it itself too."""
    from_phone = bool(getattr(task, "from_phone", False))
    if task.model:
        refused = (
            "A task from a phone uses the default model." if from_phone
            else task_model.refusal(environment, task.model)
        )
        if refused:
            raise FrontDoorError(refused, 400)
        return task.model
    default = task_model.default_model(environment)
    if default is None or from_phone or not task.follow_up_of:
        return default
    try:
        earlier = await asyncio.to_thread(follow_up.load_ended, task.follow_up_of, environment, runs_root())
    except follow_up.FollowUpError as exc:
        raise FrontDoorError(error_for_api(exc), exc.status) from exc
    if not earlier.model:
        return default
    if refused := task_model.refusal(environment, earlier.model):
        raise FrontDoorError(f"The earlier task's model cannot be used. {refused}", 400)
    return earlier.model


async def check_abilities(task: RunTaskRequest | FrontDoorTask, environment: str) -> dict[str, bool] | None:
    """The abilities the new run switches itself (KAN-639), refused before anything is started: what the request
    has different from the server, or what the run it follows switched. None when neither chose any: the server's
    settings then apply as they are."""
    from_phone = bool(getattr(task, "from_phone", False))
    benchmark = bool(getattr(task, "benchmark", None)) or get_settings().is_benchmark_run
    choice, inherited = task.abilities, False
    if choice is None and task.follow_up_of and not from_phone and not benchmark:
        try:
            earlier = await asyncio.to_thread(follow_up.load_ended, task.follow_up_of, environment, runs_root())
        except follow_up.FollowUpError as exc:
            raise FrontDoorError(error_for_api(exc), exc.status) from exc
        choice, inherited = abilities.own_choice(earlier), True
    if not choice:
        return None
    if from_phone:
        raise FrontDoorError("A task from a phone uses the settings of this computer.", 400)
    if benchmark:
        raise FrontDoorError("A benchmark run uses the settings of this computer.", 400)
    where: dict[str, Any] = {
        "environment": environment, "model": await check_model(task, environment),
        "mode": resolve_permission_mode(task.permission_mode).value,
        "on_host": environment != "desktop" or _loops.desktop_runs_on_host(),
    }
    if inherited:
        choice = await asyncio.to_thread(abilities.usable, choice, **where)
        if not choice:
            return None
    refused = await asyncio.to_thread(abilities.refusal, choice, **where)
    if refused:
        raise FrontDoorError(f"The earlier task's choice cannot be used. {refused}" if inherited else refused, 400)
    return choice if inherited else abilities.changed(abilities.resolve(choice, get_settings()))


async def check_dollar_limit(request: RunTaskRequest, environment: str) -> str | None:
    """A model the run would call that Operon has no price for, so its dollar limit may never stop it (KAN-624).
    A limit the caller named itself is refused; the default one starts, and the run says so. ``request`` carries
    the run's resolved model and abilities. A route that brings up a browser first calls it itself too."""
    limit = get_settings().max_task_usd if request.max_cost_usd is None else request.max_cost_usd
    if not limit:
        return None
    from operon.api.scheduler import unpriced_model  # it imports this module

    try:
        with abilities.run_scope(request):
            name = unpriced_model(environment, request.model)
    except ModelRegistryError:
        return None  # a broken model set-up: the start fails with its own error
    if name is not None and request.max_cost_usd:
        raise FrontDoorError(
            f"Operon has no price for the model {mask_for_api(name)!r}, so a dollar limit could not stop the run. "
            "Use a priced model, or send max_cost_usd 0 to start without a limit.", 400,
        )
    return name


async def begin_run(
    request: RunTaskRequest,
    environment: str,
    *,
    auto_run: bool = True,
    loop_factory: Callable[[], AgentLoop] | None = None,
    close_apps_when_done: bool = True,
    files_checked: bool = False,
    refuse_busy: bool = True,
) -> RunResponse:
    """The one place a run is created and started (KAN-200). ``start_task`` (the front door's routes and
    ``operon run``) and the two older routes (``/run-task``, ``/desktop/run-task``) all come here, so they
    share the parallel-slot limit, the failed-start handling and the start announcements.

    ``loop_factory`` builds the shared loop to start on (called after a billed desktop is up); None picks the
    environment's own. ``close_apps_when_done`` (default on) makes a desktop run close the apps it opened
    when it ends; the older routes pass False because their caller grades the screen first and then calls
    ``/desktop/cleanup``. ``files_checked`` says the route already ran ``check_task_files``, which decodes the
    uploads, so it is not run twice. ``refuse_busy`` (default on) raises ``DesktopBusy`` for a desktop start
    while another task has the desktop; ``/desktop/run-task`` passes False (the benchmarks start the next task
    while one still waits). Returns the RunResponse.
    A start URL the policy refuses raises ``StartUrlBlockedError`` (a ValueError) before any run exists."""
    runtime = current_runtime()
    counted = 1 if environment == "desktop" else 0
    if refuse_busy:
        refuse_busy_desktop(environment)  # KAN-645: no await before the count below, so two starts make one run
    runtime.desktop_starts += counted
    try:
        return await _begin_run(
            request, environment, auto_run=auto_run, loop_factory=loop_factory,
            close_apps_when_done=close_apps_when_done, files_checked=files_checked,
        )
    finally:
        runtime.desktop_starts -= counted


async def _begin_run(
    request: RunTaskRequest,
    environment: str,
    *,
    auto_run: bool,
    loop_factory: Callable[[], AgentLoop] | None,
    close_apps_when_done: bool,
    files_checked: bool,
) -> RunResponse:
    choice = await check_abilities(request, environment)
    if choice is not None:
        request = request.model_copy(update={"abilities": choice})
    if not files_checked:
        await check_task_files(request, environment)
    await check_follow_up(request, environment)
    request = request.model_copy(update={"model": await check_model(request, environment)})
    unpriced = await check_dollar_limit(request, environment)  # before a machine or a run
    loop = None
    try:
        if environment == "browser" and _loops.runs_in_parallel(request.mode):
            try:
                loop, response = await _loops.start_parallel_browser_run(request)
            except _loops.RunSlotsFull as exc:
                raise FrontDoorError(error_for_api(exc), 429) from exc
        else:
            if environment == "desktop":
                with abilities.run_scope(request):
                    if get_settings().subtask_planner:
                        check_planner_config(get_settings())  # KAN-396: before a billed machine starts
                await _loops.replace_dead_desktop()  # KAN-607: only a new task replaces a machine
                await _loops.ensure_desktop_provider()  # a billed machine starts off the event loop
            loop = loop_factory() if loop_factory is not None else _loop_for_environment(environment)
            response = await loop.start_run(request)
    except follow_up.FollowUpError as exc:  # changed since the check above; no run was created
        raise FrontDoorError(error_for_api(exc), exc.status) from exc
    except task_files.TaskFilesError as exc:  # changed since the check above; no run was created
        raise FrontDoorError(error_for_api(exc), exc.status) from exc
    except RunStartFailed as exc:
        # KAN-358: the run was saved, so it fails with its cause instead of staying "running".
        detail = await fail_started_run(loop if loop is not None else _loop_for_environment(environment), exc)
        raise FrontDoorError(error_for_api(detail), 500) from exc
    if response.status in TERMINAL:  # no await between the start's return and this look
        # KAN-676: a stop or a step ended the run while the start was still working. It is not put on screen;
        # this closes what the start opened after the stop's own cleanup, and frees a parallel run's slot.
        await _tasks.cleanup_cancelled_run(loop, response.run_id)
        return response
    try:
        close_apps = getattr(loop.executor, "close_apps_when_done", None) if close_apps_when_done else None
        if close_apps is not None:
            # A desktop task leaves the screen as it found it: the apps it opened close when it ends.
            close_apps(response.run_id)
        # KAN-624: saved before the first step, so the status can say it.
        if unpriced is not None and (record := await loop.run_store.get_run(response.run_id)) is not None:
            record.unpriced_model = unpriced
            await loop.run_store.save_state(record)
        current_runtime().run(response.run_id).started_at = time.time()
        _ws_stream.set_active_run(response.run_id, loop=loop)
        _ws_stream.publish_event({
            "type": "run_started",
            "run_id": response.run_id,
            "intent": mask_for_api(request.intent),
            "status": response.status.value,
            "environment": environment,
        })
        if auto_run:
            _tasks.schedule_auto_run(loop, response.run_id, request.max_steps)
    except Exception as exc:
        # KAN-358: a crash after the start saved the run fails it too, and closes what the start opened.
        detail = await fail_saved_run(loop, response.run_id, exc)
        raise FrontDoorError(error_for_api(detail), 500) from exc
    return response


def _action_summary(action) -> str:
    parts = [action.action_type.value]
    ctx = action.target_context
    name = getattr(getattr(ctx, "original_target", None), "primary_name", None) if ctx is not None else None
    if name:
        parts.append(f"'{name}'")
    if action.url:
        parts.append(action.url)
    if action.text:
        parts.append(f"\"{action.text[:80]}\"")
    if action.key:
        parts.append(action.key)
    return " ".join(parts)


def _screenshot(entry: StepLog) -> str:
    """The step's after-image, or its before-image when there is none (a gate pause logs
    no after path because nothing ran; an older run's file may also be missing)."""
    after = entry.after_artifact_path
    return after if after and Path(after).exists() else entry.before_artifact_path


def _checked_by(result) -> str:
    """Who judged the step: the done-check critic, or nobody.

    The full harness's rules are gone (KAN-183). A step nothing checked is ``none``,
    including a failed action the thin harness only reports to the model. ``unchecked``
    stays for an old run whose critic was asked and could not answer (KAN-194)."""
    if result.critic_model_used:
        return "critic"
    if result.unchecked:
        return "none"  # the thin harness: the model judges its own steps
    if result.critic_fallback_reason:
        return "unchecked"
    return "none"


def _own_plan_answer(entry: StepLog) -> str | None:
    """The ANSWER line of the plan in this step's own reply, masked like the plan (KAN-388); none for old rows."""
    answer = getattr(entry, "plan_answer", None)  # saved only with the flag on, shown whatever the flag says now
    if not answer:
        return None
    try:
        needles = default_masker().needles()
    except SecretError:
        return None  # an unreadable stored secret: withhold the text (KAN-376)
    return safe_to_unmark(clip_plan_text(clean_text(safe_to_unmark(answer), needles), MAX_ANSWER_CHARS))


class _MaskedAction:
    """An action seen with its ``text``, ``url`` and ``key`` passed through ``mask``; every other field is the action's."""

    def __init__(self, action, mask: Callable[[str | None], str | None]) -> None:
        self._action = action
        self._mask = mask

    def __getattr__(self, name: str):
        value = getattr(self._action, name)
        return self._mask(value) if name in ("text", "url", "key") else value


class _MaskedStep:
    """One step's raw texts and screenshot path made public (KAN-409): the same masker and secret-step rule
    the step feed and the export use. The keys stay as they were; only their values change."""

    def __init__(self, feed: step_feed.FeedContext, step_index: int) -> None:
        self._feed = feed
        self._step = step_index

    def text(self, value: str | None) -> str | None:
        return step_feed.public_text(self._feed, None if value is None else safe_to_unmark(value))

    def screenshot(self, path: str | None) -> str | None:
        return step_feed.public_screenshot(self._feed, self._step, path)

    def action(self, action, executed) -> str:
        """``_action_summary`` of an action whose text, url and key are masked before the summary cuts the typed
        text to 80 characters (a secret cut in half would no longer match). ``executed`` says when a type was
        stopped by a page dialog before any text was sent (KAN-447)."""
        shown = self.text(_action_summary(_MaskedAction(action, self.text))) or ""
        return f"{shown} (stopped before typing)" if shown and ran_leaves(executed).untyped else shown


def _steps(loop, run_id: str) -> list[dict[str, Any]]:
    return _steps_and_feed(loop, run_id)[0]


def _steps_and_feed(loop, run_id: str) -> tuple[list[dict[str, Any]], step_feed.FeedContext]:
    """The run's steps and the feed context they were built with. It reads the run folder, so an API
    route calls it through ``asyncio.to_thread`` (KAN-192); the context is reused for the secret steps
    and the masker's needles instead of reading those files a second time."""
    placeholders = _legacy_rationales()
    feed = step_feed.feed_context(run_id, loop.run_store.root_dir, _environment_of(run_id))
    try:
        entries = load_run_replay(run_id, root_dir=loop.run_store.root_dir)
    except (FileNotFoundError, OSError):
        return [], feed
    steps = []
    for entry in entries:
        if not isinstance(entry, StepLog):
            continue
        masked = _MaskedStep(feed, entry.step_index)
        for attempt in entry.earlier_attempts:
            # An action the full harness retried within this step: it ran, its check
            # failed, and the step went on with another action (the row after it).
            steps.append({
                "step": entry.step_index,
                "action": masked.action(attempt.action, attempt),
                "action_type": attempt.action.action_type.value,
                "ok": attempt.success,
                "detail": masked.text(attempt.detail),
                "verification": "failure",
                "checked_by": "retried",
                "why": "",
                "text": masked.text(attempt.action.text),
                "screenshot": masked.screenshot(entry.before_artifact_path),
                **step_feed.attempt_fields(feed, attempt),
            })
        why = shown_rationale(entry.policy_decision.rationale, placeholders)
        if entry.executed_action.action.action_type is ActionType.BATCH:
            feed.batch_typed[entry.step_index] = step_feed.batch_typed_values(feed, entry.executed_action)
        steps.append({
            "step": entry.step_index,
            "action": masked.action(entry.executed_action.action, entry.executed_action),
            "action_type": entry.executed_action.action.action_type.value,
            "ok": entry.executed_action.success,
            "detail": masked.text(entry.executed_action.detail),
            "verification": entry.verification_result.status.value,
            "checked_by": _checked_by(entry.verification_result),
            "why": masked.text(why),
            # The full typed text: a STOP carries the task's answer here.
            "text": masked.text(entry.executed_action.action.text),
            # KAN-388: the stripped plan's ANSWER line, for a stop that has no typed answer.
            "plan_answer": _own_plan_answer(entry),
            "screenshot": masked.screenshot(_screenshot(entry)),
            **step_feed.step_fields(feed, entry, why),
        })
        # With the controls as this step's label named them.
        feed.acted[entry.step_index] = (entry.executed_action, feed.controls)
    return steps, feed


async def step_screenshot(run_id: str, step: int) -> Path | None:
    """The image file for one step of a run, or None (KAN-390): the one rule that
    ``step_feed.step_image`` also applies to the ``screenshot_url`` a step carries.

    A read: the run is found the way status and report find it (``drive=False``), so a desktop run
    after a restart never starts its (possibly billed) machine to show a stored thumbnail."""
    loop, _record = await _require_run(run_id, drive=False)  # FrontDoorError 404 for an unknown run
    return await asyncio.to_thread(_step_image_file, run_id, step, loop.run_store.root_dir)


def _step_image_file(run_id: str, step: int, root: Any) -> Path | None:
    try:
        entries = load_run_replay(run_id, root_dir=root)
    except (FileNotFoundError, OSError):
        return None
    rows = [e for e in entries if isinstance(e, StepLog) and e.step_index == step]
    if not rows:
        return None
    feed = step_feed.feed_context(run_id, root, None)
    return step_feed.step_image(rows[-1], feed.run_dir, feed.secret_steps)


def _waiting(loop, record) -> dict[str, Any] | None:
    """What the run waits on from the person, or None when it does not wait."""
    if record.status is not RunStatus.WAITING_FOR_USER:
        return None
    if getattr(record, "in_takeover", False):
        return {"kind": "takeover", "reason": "You are in control. Give control back when you are done."}
    if _cut_off(record):
        reason = getattr(record, "pause_reason", None) or "Interrupted by a restart."
        return {"kind": "interrupted", "gate": None, "reason": mask_for_api(reason)}
    not_ready = getattr(loop, "question_not_ready", None)
    asking = not_ready(record) if callable(not_ready) else None
    if isinstance(asking, str):  # KAN-473: nothing to answer yet
        return {"kind": "asking", "gate": None, "reason": asking}
    if getattr(record, "plan_review", None) == "waiting":  # KAN-393: the plan itself is the status's "plan"
        reason = getattr(record, "pause_reason", None) or "Check the plan."
        return {"kind": "plan", "gate": None, "reason": mask_for_api(reason), "question": record.question_id()}
    if (wait := getattr(record, "give_up_wait", None)) is not None:  # KAN-634: answered with words, or ended
        gave_up: dict[str, Any] = {
            "kind": "gave_up", "gate": None,
            "reason": plain_answer(record.pause_reason), "question": record.question_id(),
        }
        context = current_runtime().peek_run(record.run_id)
        if context is not None and context.give_up_timer is not None and not context.give_up_timer.done():
            # When this process will end it. None after a restart, until it is resumed: nothing would.
            gave_up["until"] = datetime.fromtimestamp(wait.until, UTC).isoformat()
        return gave_up
    asked = getattr(record, "model_question", None)
    if asked:  # KAN-575: answered with words (``answer``), never approved
        question = {"kind": "question", "gate": None, "reason": mask_for_api(asked), "question": record.question_id()}
        choices = getattr(record, "model_choices", None)
        # KAN-633: a choice masking would change is never put on a button.
        if choices and [mask_for_api(choice) for choice in choices] == choices:
            question["choices"] = list(choices)
        return question
    restore = getattr(loop, "restore_pending_approval", None)
    if callable(restore):
        restore(record)  # after a restart the loop holds nothing until it reads the saved state (KAN-226)
    reason = mask_for_api(getattr(record, "pause_reason", None) or record.hitl_message or "Paused.")
    gate = loop.pending_gate(record.run_id) if hasattr(loop, "pending_gate") else None
    waiting: dict[str, Any] = {
        "kind": "approval" if gate is not None else "needs_you", "gate": gate, "reason": reason,
        "question": record.question_id(),  # KAN-473: a yes sends it back
    }
    category = loop.pending_gate_category(record.run_id) if hasattr(loop, "pending_gate_category") else None
    verdict = loop.pending_gate_verdict(record.run_id) if hasattr(loop, "pending_gate_verdict") else None
    if isinstance(verdict, str) and verdict:
        waiting["verdict"] = verdict  # "deny" is a hard policy block, "confirm" is approvable
    if isinstance(category, str) and category:
        waiting["category"] = category  # KAN-103: only present for a named risk category pause or the intent-check pause (KAN-407)
    held = getattr(record, "pause_action", None)
    if isinstance(held, PauseAction) and (do := mask_for_api(held.do)):  # KAN-584: absent when nothing is known
        waiting["action"] = {"do": do, "yes": mask_for_api(held.yes) or None, "named": held.named}
    return waiting


def _mark_finished(run_id: str) -> float:
    """The run's finish time, noted now the first time it is seen finished."""
    context = current_runtime().run(run_id)
    if context.finished_at is None:
        context.finished_at = time.time()
    return context.finished_at


def _public_screenshot(loop, run_id: str, step: dict[str, Any]) -> str | None:
    """The step's screenshot, or None when it may show a typed secret (the same rule the exports use, KAN-103)."""
    path = step.get("screenshot")
    if not path:
        return None
    try:
        root_dir = loop.run_store.root_dir
    except AttributeError:
        return path  # no run folder to judge (a run kept only in memory)
    try:
        run_dir = safe_run_dir(root_dir, run_id)
    except ValueError:
        return None  # a refused run folder (not a plain name, or linked out of the root): show no screenshot
    try:
        secret = effective_secret_steps(run_dir)
    except SecretError:
        return None  # a stored secret cannot be read: no step can be shown safe (KAN-414)
    except (AttributeError, OSError):
        return path  # no run folder to judge (a run kept only in memory), as before
    is_before = Path(str(path)).name != "after.png"
    return None if screenshot_is_secret(int(step["step"]), is_before, secret) else path


# How long a read of an ended run waits for the queued writes (seconds).
FLUSH_TIMEOUT_S = 5.0


async def _read_run(loop, record) -> tuple[list[dict[str, Any]], step_feed.FeedContext, run_state.Evidence]:
    """The run's steps, their feed context and the state evidence, never older than the record's status (KAN-636).

    A run is marked ended while its last step's row may still be queued, and it can end while these reads run in
    a thread. So an ended run is read after the queued writes, and a run that ended during the read is read again."""
    while True:
        ended = record.status in TERMINAL
        if ended:
            try:  # the writer is shared by every run: a stuck write must not hold up this answer
                await asyncio.wait_for(bg_writer.flush(), FLUSH_TIMEOUT_S)  # flush shields the writes
            except TimeoutError:
                logger.warning("Run %s: its writes are not done; reading what is on disk", record.run_id)
        steps, feed = await asyncio.to_thread(_steps_and_feed, loop, record.run_id)  # KAN-192: reads the run folder
        evidence = await asyncio.to_thread(_state_evidence, loop, record, feed.environment)
        if ended or record.status not in TERMINAL:
            return steps, feed, evidence


async def run_status(run_id: str, *, recent: int = 8) -> dict[str, Any]:
    loop, record = await _require_run(run_id, drive=False)
    steps, feed, evidence = await _read_run(loop, record)
    if record.status in TERMINAL:
        _mark_finished(run_id)
    environment = feed.environment  # resolved in the thread already
    latest = _public_screenshot(loop, run_id, steps[-1]) if steps else None
    return {
        "run_id": record.run_id,
        "intent": mask_for_api(record.intent),
        "environment": environment,
        # A desktop the API streams and drives during a takeover (the Linux desktop
        # executor); a local Windows desktop shows step screenshots instead.
        # /ws/stream carries one run's frames at a time (the active one): a run that no longer owns it
        # reports no live view, so the page shows that run's own screenshots instead of another run's screen.
        "live_view": (environment == "browser" or hasattr(getattr(loop, "executor", None), "live_frame_png"))
        and _ws_stream.active_run_id() == run_id,
        "status": record.status.value,
        "outcome": outcome_label(record),
        "done_checked": done_checked(record),
        "done": record.status in TERMINAL,
        **run_state.state_fields(
            record, evidence, done_checked=done_checked(record), last_step=steps[-1] if steps else None),
        "step_count": record.step_count,
        "max_steps": record.max_steps,
        "permission_mode": resolve_permission_mode(getattr(record, "permission_mode", None)).value,
        "in_takeover": bool(getattr(record, "in_takeover", False)),
        "waiting": _waiting(loop, record),
        "latest_screenshot": latest,
        "recent_steps": steps[-recent:],
        "plan": plan_field(record),
        "files": [mask_for_api(Path(path).name) for path in getattr(record, "task_files", [])],
        "work_folder": mask_for_api(getattr(record, "work_folder", None)),
        # KAN-583: what "Run again" fills the Home page from.
        "start_url": mask_for_api(getattr(record, "start_url", None)),
        "review_plan": getattr(record, "plan_review", None) is not None,
        "follow_up": bool(getattr(record, "follow_up_of", None)),
        "compare_with": getattr(record, "compare_with", None),  # KAN-640
        "model": task_model.view(environment, getattr(record, "model", None)),
        "limit_note": _limit_note(record),
        **await asyncio.to_thread(_abilities_field, loop, record, environment),
    }


def _limit_note(record) -> str | None:
    """That the run's dollar limit may not stop it (KAN-624). Nothing once it has ended."""
    name, limit = getattr(record, "unpriced_model", None), getattr(record, "max_cost_usd", None)
    if not name or not limit or record.status in TERMINAL:
        return None
    return f"Operon has no price for the model {mask_for_api(name)}, so the ${limit:.2f} limit may not stop this task."


def _abilities_field(loop, record, environment: str) -> dict[str, list]:
    """For a run whose task chose them (KAN-639): ``abilities``, what it had on, from its ``settings.json``, and
    ``abilities_changed``, what differed from the server's settings."""
    if getattr(record, "abilities", None) is None:
        return {}
    try:
        path = Path(loop.run_store.root_dir) / record.run_id / "settings.json"
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {
        "abilities": abilities.used(
            saved, environment=environment, model=record.model,
            on_host=_loops.run_was_on_host(environment, saved),
        ),
        "abilities_changed": abilities.named(record.abilities_changed or {}),
    }


def _state_evidence(loop, record, environment: str) -> run_state.Evidence:
    """What says whether the run is still going. Reads the disk: run it in a worker thread."""
    root = getattr(getattr(loop, "run_store", None), "root_dir", None)  # None: a run kept only in memory
    return run_state.gather(record, root, environment=environment, cost_of=_usage_cost)


def _check_environment(loop, record) -> None:
    check = getattr(loop, "check_resume_environment", None)
    if callable(check):
        try:
            check(record)
        except ValueError as exc:  # the run started in another environment provider
            raise FrontDoorError(error_for_api(exc)) from exc


async def _resume(loop, record, *, approve: bool, question: str | None = None, answer: str | None = None) -> None:
    with driving_desktop(record.run_id):
        _check_environment(loop, record)
        try:
            said = {} if answer is None else {"answer": answer}
            await _tasks.resume_and_schedule(
                loop, record.run_id, approve_gated_action=approve, question=question, **said
            )
        except ValueError as exc:
            raise FrontDoorError(error_for_api(exc)) from exc


MAX_PLAN_LINE_CHARS = 500


def _one_spaced(text: str) -> str:
    return " ".join(text.split())


def _edited_plan(record, lines: list[str]) -> tuple[RunningPlan, str] | None:
    """The plan the person sent and the model's note about it, or None when they changed nothing (KAN-393).

    They only ever saw ``plan_field``'s masked and shortened lines, so a line equal to a shown one stands for
    the model's full line, which is kept with its status."""
    sent = [line for line in (_one_spaced(line) for line in lines) if line]
    if not sent:
        raise FrontDoorError("Write at least one step, or ask for a new plan", 422)
    if len(sent) > MAX_STEPS:
        raise FrontDoorError(f"A plan has at most {MAX_STEPS} steps", 422)
    if any(len(line) > MAX_PLAN_LINE_CHARS for line in sent):
        raise FrontDoorError(f"A step is at most {MAX_PLAN_LINE_CHARS} characters", 422)
    original = list(record.running_plan.steps) if record.running_plan is not None else []
    view = plan_field(record)
    shown = [_one_spaced(step["text"]) for step in view["steps"]] if view else []
    if not all(shown):
        raise FrontDoorError("The plan cannot be shown, so it cannot be edited: a stored secret is unreadable. "
                             "Start without changes, or ask for a new plan.")
    unused = list(range(len(shown)))
    kept: list[int | None] = []
    for line in sent:
        match = next((i for i in unused if shown[i] == line), None)
        if match is not None:
            unused.remove(match)
        kept.append(match)
    if kept == list(range(len(original))):
        return None
    steps = [
        original[i] if i is not None else PlanStep(text=line, status="todo")
        for i, line in zip(kept, sent, strict=True)
    ]
    now = next((i for i, step in enumerate(steps) if step.status == "now"), None)
    if now is None:
        now = next((i for i, step in enumerate(steps) if step.status != "done"), None)
    steps = [
        step.model_copy(update={"status": "now" if i == now else "todo" if step.status == "now" else step.status})
        for i, step in enumerate(steps)
    ]
    plan = RunningPlan(steps=steps, answer=None)
    hint = run_control.plan_edit_hint(
        render_plan(plan),
        [line for i, line in zip(kept, sent, strict=True) if i is None],
        [original[i].text for i in unused],
    )
    return plan, hint


async def approve(run_id: str, plan: list[str] | None = None, question: str | None = None) -> dict[str, Any]:
    """Approve what the run paused on (a gate's action, or 'continue' after the model
    asked for help) and keep it going.

    At a plan pause (KAN-393) this OKs the plan, never an action. ``plan`` is the person's version of it:
    when it differs, the held action is dropped and the model decides again from the new plan.

    ``question`` is ``waiting.question`` as the person saw it; a yes for another question is refused."""
    loop, record = await _require_run(
        run_id,  # a yes for another question starts no machine
        drive_if=lambda r: _waits_for_the_person(r) and not _cut_off(r) and (question is None or question == r.question_id()),
    )
    if record.status is not RunStatus.WAITING_FOR_USER:
        raise FrontDoorError(f"Run is {record.status.value}; nothing to approve")
    if getattr(record, "in_takeover", False):
        raise FrontDoorError("You are in control; give control back instead")
    _refuse_cut_off(record)
    try:
        check_question(loop, record, question)  # here too: an edited plan resumes without a yes
    except QuestionChangedError as exc:
        raise FrontDoorError(error_for_api(exc)) from exc
    edited = None
    if plan is not None:
        if getattr(record, "plan_review", None) != "waiting":
            raise FrontDoorError("Run is not waiting on a plan; approve without one")
        edited = _edited_plan(record, plan)
    if edited is None:
        await _resume(loop, record, approve=True, question=question)
    else:
        new_plan, hint = edited
        with driving_desktop(run_id):
            _check_environment(loop, record)  # before the hint: a refusal must leave nothing behind
            async with run_control.attempt_while_waiting(
                loop.run_store, run_id, record, hint, running_plan=new_plan, plan_review="done"
            ):
                await _resume(loop, record, approve=False)
    _ws_stream.publish_event({"type": "control_ack", "action": "approve", "run_id": run_id})
    return await run_status(run_id)


async def resume_interrupted(run_id: str) -> dict[str, Any]:
    """Continue a run a restart interrupted, from the current screen (OPERON_CHECKPOINTS)."""
    if not get_settings().checkpoints:
        raise FrontDoorError("Checkpoints are off (set OPERON_CHECKPOINTS=on)", 404)
    loop, record = await _require_run(run_id, drive_if=lambda r: r.stop_reason is StopReason.INTERRUPTED)
    if record.stop_reason is not StopReason.INTERRUPTED:
        raise FrontDoorError(f"Run is {record.status.value}; it was not interrupted")
    try:
        with driving_desktop(run_id):
            response = await _tasks.resume_interrupted_and_schedule(loop, run_id)
    except ValueError as exc:  # e.g. the run started in another environment provider
        raise FrontDoorError(error_for_api(exc)) from exc
    # A running one is on screen already, unless it was stopped meanwhile: an ended run must not go there.
    if response.status is RunStatus.WAITING_FOR_USER:
        _ws_stream.show_run(run_id, loop)
    return await run_status(run_id)


def runs_root() -> Path:
    """The runs folder the browser loop stores.

    Call this on the API event loop. Building that loop from a worker can race a run start
    and leave the run on a loop the later routes no longer use.
    """
    return Path(_loops.get_agent_loop().run_store.root_dir)


def interrupted_runs(root: Path | None = None) -> list[dict[str, Any]]:
    """Runs a restart interrupted, newest first; empty with OPERON_CHECKPOINTS off."""
    if not get_settings().checkpoints:
        return []
    from operon.store.checkpoints import list_interrupted

    root = Path(root) if root is not None else runs_root()
    return [
        {
            "run_id": s.run_id,
            "intent": mask_for_api(s.intent),
            "environment": s.environment or "browser",
            "step_count": s.step_count,
            "interrupted_from": s.interrupted_from.value if s.interrupted_from else None,
        }
        for s in list_interrupted(root)
    ]


async def decline(
    run_id: str, hint: str | None = None, question: str | None = None, *, same_question: bool = False
) -> dict[str, Any]:
    """Refuse the paused action; the model gets the person's correction instead.

    Words are kept as the person's newest instruction, so they count only for the ``question`` they were
    written for (KAN-473). A bare no is always accepted, except with ``same_question`` (the phone, KAN-557):
    then it too counts only for ``question``, checked again where the run resumes.

    At the model's own question (KAN-575) there is no action to refuse: a note is the answer, and no note
    continues without one."""
    note = (hint or "").strip()
    loop, record = await _require_run(
        run_id,  # words for another question start no machine
        drive_if=lambda r: _waits_for_the_person(r) and not _cut_off(r)
        and (not note or question is None or question == r.question_id()),
    )
    if record.status is not RunStatus.WAITING_FOR_USER:
        raise FrontDoorError(f"Run is {record.status.value}; nothing to decline")
    if getattr(record, "in_takeover", False):
        raise FrontDoorError("You are in control; give control back instead")
    _refuse_cut_off(record)
    bound = question if same_question else None
    if record.model_question or record.give_up_wait is not None:
        if note:
            return await answer(run_id, note, question)
        await _resume(loop, record, approve=False, question=bound)
        _ws_stream.publish_event({"type": "control_ack", "action": "decline", "run_id": run_id})
        return await run_status(run_id)
    if note or same_question:
        try:
            check_question(loop, record, question)  # before the hint: a refusal must leave nothing behind
        except QuestionChangedError as exc:
            raise FrontDoorError(error_for_api(exc)) from exc
    planning = getattr(record, "plan_review", None) == "waiting"
    text = run_control.PLAN_DECLINE_HINT if planning else run_control.DECLINE_HINT
    if note:
        text += f"{run_control.DECLINE_INSTEAD}{note}"
    with driving_desktop(run_id):
        _check_environment(loop, record)  # before the hint: a refusal must leave nothing behind
        async with run_control.attempt_while_waiting(loop.run_store, run_id, record, text):
            await _resume(loop, record, approve=False, question=bound)
    _ws_stream.publish_event({"type": "control_ack", "action": "decline", "run_id": run_id})
    return await run_status(run_id)


# KAN-391: the person's own words, queued as a note for the model's next step. Kept as the person
# typed them (nothing is masked), capped, and never printed or logged here.
MESSAGE_MAX = 1000


async def send_message(run_id: str, note: str) -> dict[str, Any]:
    """Steer a live run: the model reads ``note`` on its next step. Nothing is paused, taken over
    or replaced; the action the model chooses stays its own. It has its own slot, apart from the
    correction a decline or the live view queues, and the model reads both in arrival order.
    A run that gave up and waits takes no next step by itself, so there the words are its answer (KAN-634)."""
    text = (note or "").strip()
    if not text:
        raise FrontDoorError("Type a message first", 422)
    if len(text) > MESSAGE_MAX:
        raise FrontDoorError(f"The message is over {MESSAGE_MAX} characters", 422)
    loop, record = await _require_run(run_id, drive=False)
    if record.status in TERMINAL:
        raise FrontDoorError(f"Run is {record.status.value}; nothing to steer")
    if getattr(record, "in_takeover", False):
        raise FrontDoorError("You are in control; give control back with a note instead")
    if record.status is RunStatus.WAITING_FOR_USER and record.give_up_wait is not None and not _cut_off(record):
        await answer(run_id, text)
    else:
        run_control.queue_note(run_id, text)
    return {"ok": True}


async def answer(run_id: str, text: str, question: str | None = None) -> dict[str, Any]:
    """Reply to the question the model asked (KAN-575), or say what to try after it gave up (KAN-634), and keep
    the run going. The words reach the model as the person's message; nothing is approved. ``question`` is ``waiting.question`` as the person saw it."""
    said = (text or "").strip()
    if not said:
        raise FrontDoorError("Type an answer first", 422)
    if len(said) > MESSAGE_MAX:
        raise FrontDoorError(f"The answer is over {MESSAGE_MAX} characters", 422)
    loop, record = await _require_run(
        run_id,  # an answer to another question starts no machine
        drive_if=lambda r: _waits_for_the_person(r) and not _cut_off(r)
        and (question is None or question == r.question_id()),
    )
    if record.status is not RunStatus.WAITING_FOR_USER:
        raise FrontDoorError(f"Run is {record.status.value}; nothing to answer")
    if getattr(record, "in_takeover", False):
        raise FrontDoorError("You are in control; give control back instead")
    _refuse_cut_off(record)
    if not record.model_question and record.give_up_wait is None:
        raise FrontDoorError("Run is not waiting on a question")
    try:
        check_question(loop, record, question)
    except QuestionChangedError as exc:
        raise FrontDoorError(error_for_api(exc)) from exc
    # The loop queues the words only once nothing can refuse the resume.
    await _resume(loop, record, approve=False, question=question, answer=said)
    _ws_stream.publish_event({"type": "control_ack", "action": "answer", "run_id": run_id})
    return await run_status(run_id)


async def end_gave_up(run_id: str, question: str | None = None) -> dict[str, Any]:
    """End a run that waits after giving up (KAN-634); it ends as the give-up would have. ``question`` is
    ``waiting.question`` as the person saw it."""
    loop, record = await _require_run(
        run_id,
        drive_if=lambda r: _waits_for_the_person(r) and not _cut_off(r)
        and (question is None or question == r.question_id()),
    )
    if record.status is not RunStatus.WAITING_FOR_USER:
        raise FrontDoorError(f"Run is {record.status.value}; nothing to end")
    if getattr(record, "in_takeover", False):
        raise FrontDoorError("You are in control; give control back instead")
    _refuse_cut_off(record)
    if record.give_up_wait is None:
        raise FrontDoorError("Run is not waiting after giving up")
    try:
        await loop.end_gave_up(run_id, question)
    except ValueError as exc:
        raise FrontDoorError(error_for_api(exc)) from exc
    _ws_stream.publish_event({"type": "control_ack", "action": "end", "run_id": run_id})
    return await run_status(run_id)


async def pause(run_id: str) -> dict[str, Any]:
    """Pause the run between steps; ``approve`` (Continue) picks it up again."""
    loop, record = await _require_run(
        run_id, drive_if=lambda r: r.status in {RunStatus.PENDING, RunStatus.RUNNING})
    if record.status not in {RunStatus.PENDING, RunStatus.RUNNING}:
        raise FrontDoorError(f"Run is {record.status.value}; nothing to pause")
    record = await loop.pause_run(run_id)
    record.pause_reason = "Paused by you. Continue when you are ready."
    record.pause_action = None
    await loop.run_store.save_state(record)
    _ws_stream.publish_event({"type": "control_ack", "action": "pause", "run_id": run_id})
    return await run_status(run_id)


async def take_over(run_id: str) -> dict[str, Any]:
    loop, record = await _require_run(run_id)
    if record.status in TERMINAL:
        raise FrontDoorError(f"Run is {record.status.value}; nothing to take over")
    try:
        with driving_desktop(run_id):
            await loop.take_over(run_id)
    except ValueError as exc:
        raise FrontDoorError(error_for_api(exc)) from exc
    _ws_stream.publish_event({"type": "control_ack", "action": "takeover", "run_id": run_id})
    return await run_status(run_id)


async def hand_back(run_id: str, note: str | None = None) -> dict[str, Any]:
    loop, record = await _require_run(run_id, drive_if=_under_the_persons_control)
    if record.status in TERMINAL or not getattr(record, "in_takeover", False):
        raise FrontDoorError("Run is not under your control")
    with driving_desktop(run_id):
        _check_environment(loop, record)  # before the hint and in_takeover change
        try:
            response = await loop.hand_back(run_id, note)
        except ValueError as exc:
            raise FrontDoorError(error_for_api(exc)) from exc
    if response.status is RunStatus.RUNNING:  # a stop can end it while the hand back waits (KAN-490)
        _ws_stream.show_run(run_id, loop)
    _tasks.schedule_auto_run(loop, run_id, record.max_steps)
    _ws_stream.publish_event({"type": "control_ack", "action": "handback", "run_id": run_id})
    return await run_status(run_id)


async def stop(run_id: str, *, by_person: bool = False) -> dict[str, Any]:
    """``by_person``: the person pressed Stop on the page (KAN-580), saved with the run."""
    # A live desktop run waits while a billed start is in flight in this process (something this process launched,
    # including a retry that begins after the first wait), then is re-read from a fresh view and, if it has not
    # finished, cancelled through the driving loop. A browser run, a finished run and an unknown run never wait. A failed
    # start leaves nothing to drive: the saved-run path stops it. A stop never starts a machine.
    loop, record = await _require_run(
        run_id, drive_if=lambda r: r.status not in TERMINAL and not _loops.nothing_started_here(),
        check_environment=False, wait_for_start=True)
    # KAN-696: a run already stopped from its saved state reads as ended, but its save may need repeating.
    stopped_here = run_id in current_runtime().stopped_saved_runs
    if record.status not in TERMINAL or stopped_here:
        if not stopped_here:  # a second stop keeps what the first one said
            record.stopped_by_person = by_person  # saved by the stop's write
        await _tasks.stop_run(loop, run_id)
        if isinstance(loop, _loops._StoredDesktopRuns):
            await bg_writer.flush()  # run_status reads the saved file: let the write land first
    return await run_status(run_id)


async def user_input(run_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """The person's own click or keys during a takeover, sent through the API."""
    loop, record = await _require_run(run_id, drive_if=_under_the_persons_control)
    if record.status in TERMINAL or not getattr(record, "in_takeover", False):
        raise FrontDoorError("Take over first: the agent is in control")
    send = getattr(loop.executor, "user_input", None)
    if send is None:
        raise FrontDoorError("This environment takes input on the screen itself, not through the API")
    try:
        with driving_desktop(run_id):  # KAN-645: a takeover left by an earlier process types on this desktop too
            delivered = await send(
                run_id,
                input_type=str(payload.get("input_type", "click")),
                x_ratio=float(payload.get("x_ratio", 0.0)),
                y_ratio=float(payload.get("y_ratio", 0.0)),
                text=str(payload.get("text", ""))[:2000],
                key=str(payload.get("key", ""))[:40],
                delta_y=int(payload.get("delta_y", 300)),
            )
    except ValueError as exc:
        raise FrontDoorError(error_for_api(exc), 400) from exc
    except EnvironmentUnavailableError as exc:
        raise FrontDoorError(error_for_api(exc), 502) from exc
    if not delivered:
        raise FrontDoorError("The run has no open browser")
    return {"ok": True}


_OUTCOME = {
    RunStatus.SUCCEEDED: "Done",
    RunStatus.FAILED: "Failed",
    RunStatus.CANCELLED: "Stopped",
    RunStatus.WAITING_FOR_USER: "Waiting for you",
    RunStatus.RUNNING: "Still running",
    RunStatus.PENDING: "Not started",
}

# KAN-206: a finished run whose "done" nothing checked (the thin harness takes the model's
# word) is labelled apart from a checked success. The run status stays "succeeded".
UNCHECKED_DONE = "Model says done"


def done_checked(record) -> bool | None:
    """Whether a succeeded run's final "done" was checked: True when something judged it (an
    independent done check that agreed, KAN-208, or the step critic of a run saved before
    KAN-183), False when only the model said so, None for a run that did not succeed or
    kept no verdict. Only the last verdict counts: it is the stop step's, after any check."""
    if record.status is not RunStatus.SUCCEEDED:
        return None
    history = getattr(record, "verification_history", None) or []
    if not history:
        return None
    return not history[-1].unchecked


def outcome_label(record) -> str:
    """The run's outcome in words, for listings, reports and ``operon run``."""
    if done_checked(record) is False:
        return UNCHECKED_DONE
    return _OUTCOME.get(record.status, record.status.value)


def outcome_banner(record) -> dict[str, str]:
    """The finished run's banner (KAN-394): its words come from ``outcome_label``, its tone from the status."""
    outcome = outcome_label(record)
    if record.status is RunStatus.SUCCEEDED:
        return {"text": "Task completed" if outcome == _OUTCOME[RunStatus.SUCCEEDED] else outcome, "tone": "ok"}
    if record.status is RunStatus.FAILED:
        return {"text": "Task failed" if outcome == _OUTCOME[RunStatus.FAILED] else outcome, "tone": "bad"}
    return {"text": outcome, "tone": "stopped" if record.status is RunStatus.CANCELLED else "info"}


def _epoch(moment: datetime | None) -> float | None:
    """A saved time as seconds since 1970, as the pages read ``updated_at``."""
    return None if moment is None else moment.timestamp()


def recent_runs(limit: int = 20, root: Path | None = None, *, from_phone: bool = False) -> list[dict[str, Any]]:
    """The newest runs on this computer, newest first, for listings.

    Reads each run's ``state.json`` under the runs directory, which both loops share.
    ``root`` is resolved on the event loop by the route, so this disk read can run in a worker
    without building the browser loop there. ``from_phone`` lists only runs started from a phone (KAN-557)."""
    from operon.models.state import AgentState

    root = Path(root) if root is not None else runs_root()
    if not root.exists():
        return []
    dirs = sorted(
        (path for path in root.iterdir() if (path / "state.json").is_file()),
        key=lambda path: (path / "state.json").stat().st_mtime,
        reverse=True,
    )
    runs: list[dict[str, Any]] = []
    for run_dir in dirs:
        try:
            state_path = safe_run_dir(root, run_dir.name) / "state.json"
        except ValueError:
            continue  # not a plain name, or a folder linked out of the root: its own page answers 404, so skip it
        try:
            state = AgentState.model_validate_json(state_path.read_text(encoding="utf-8"))
        except Exception:  # one unreadable run must not hide the rest
            continue
        if state.run_id != run_dir.name:
            continue  # a state copied or hand-edited under another folder name
        if from_phone and not state.from_phone:
            continue
        shown = run_state.state_fields(state, run_state.gather(state, root))
        runs.append({
            "run_id": state.run_id,
            "intent": mask_for_api(state.intent),
            "status": state.status.value,
            "outcome": outcome_label(state),
            "done_checked": done_checked(state),
            "done": state.status in TERMINAL,
            "state": shown["state"],
            "state_label": shown["state_label"],
            "over": shown["over"],
            "step_count": state.step_count,
            "cost_usd": _usage_cost(state.run_id),  # None when usage is missing: a gap is not $0 (KAN-177)
            "started_at": _epoch(state.started_at),
            "updated_at": state_path.stat().st_mtime,
        })
        if len(runs) >= limit:
            break
    return runs


def _final_message(steps: list[dict[str, Any]], record) -> str | None:
    """The model's own last word: its STOP text or rationale, else the last pause reason. None for a
    stop with no words from the model (KAN-622), except one that handed over to the person."""
    # A subtask report to the planner model (KAN-396) and a done that was sent back (KAN-442) are not
    # the run's final answer.
    steps = [s for s in steps if s.get("label") not in (REPORTED_LABEL, step_feed.SENT_BACK_LABEL)]
    for step in reversed(steps):
        if step["action_type"] == "stop":
            # The answer of an information task is the STOP text, not the rationale.
            said = step.get("text") or step["why"]
            joined = with_plan_answer(said, step.get("plan_answer"))  # KAN-388: the plan's ANSWER line, once
            if joined:
                return joined
            if said and said.strip():
                return said
            return step["detail"] if step.get("label") == step_feed.WAITING_LABEL else None
    pause = mask_for_api(getattr(record, "pause_reason", None) or record.hitl_message)
    if steps:
        last = steps[-1]
        if last["why"]:
            return last["why"]
        # The last step had no reason (KAN-346): use the model's most recent real words,
        # else the pause reason, else what the last step did.
        earlier = next((s["why"] for s in reversed(steps) if s["why"]), None)
        return earlier or pause or last["detail"]
    return pause


def _usage_cost(run_id: str) -> float | None:
    try:
        from operon.api.run_usage import known_cost, summarize_run_usage

        return known_cost(summarize_run_usage(run_id), 4)
    except Exception:  # a report without cost beats no report
        logger.debug("usage summary failed for %s", run_id, exc_info=True)
        return None


def _cost_and_step_table(run_id: str, final_rows: list[dict[str, Any]], duration: float | None) -> tuple[float | None, dict[str, Any] | None]:
    """The report's total cost and its per-step table (KAN-576), from one reading of the usage files
    and one of run.jsonl."""
    try:
        from operon.api import run_usage

        entries = run_usage.load_entries(run_id)
        parts = run_usage.usage_by_step(run_id, entries)
        cost = run_usage.known_cost(run_usage.total_usage(parts), 4)
    except Exception:  # a report without cost beats no report
        logger.debug("usage summary failed for %s", run_id, exc_info=True)
        return None, None
    try:
        return cost, _step_table(run_usage.step_timing(run_id, parts, entries), final_rows, duration, cost)
    except Exception:
        logger.debug("step table failed for %s", run_id, exc_info=True)
        return cost, None


def _step_table(timing: dict[int | None, dict[str, Any]], final_rows: list[dict[str, Any]], duration: float | None, cost: float | None) -> dict[str, Any]:
    """One row per step, ``other`` for what no step holds, and the total. ``other``'s seconds are the
    run's time outside any step: planning, waiting for the person, the gaps between steps."""
    labels = {row["step"]: row.get("label") or "" for row in final_rows}
    empty: dict[str, Any] = {"seconds": None, "cost_usd": 0.0, "models": [], "calls": 0}
    numbers = sorted(set(labels) | {step for step in timing if step is not None})
    unread = {**empty, "cost_usd": None}  # a row nothing was read for: its cost is unknown, not $0
    rows = [{"step": step, "label": labels.get(step, ""), **timing.get(step, unread)} for step in numbers]
    spent = [row["seconds"] for row in rows]
    outside = None
    if duration is not None and None not in spent:
        left = round(duration - sum(spent), 3)
        outside = left if left > 0 else None
    other = timing.get(None)
    if other is not None or outside is not None:
        other = {**(other or empty), "seconds": outside}
    parts = rows + ([other] if other is not None else [])
    total = {
        "seconds": duration,
        "cost_usd": cost,
        "models": sorted({model for part in parts for model in part["models"]}),
        "calls": sum(part["calls"] for part in parts),
    }
    return {"rows": rows, "other": other, "total": total}


# How long a report waits for a finished run's task and background writes (seconds).
SETTLE_TIMEOUT_S = 15.0


async def settle_run(run_id: str, *, timeout_s: float | None = None) -> bool:
    """Wait for a terminal run to finish writing: its auto-run task (the loop sets the
    status before cleanup and the efficiency save) and the background artifact writes
    (the run log). Bounded, so a hung finalizer cannot hang the caller: on timeout it
    logs a warning, leaves the task running and returns False."""
    limit = SETTLE_TIMEOUT_S if timeout_s is None else timeout_s

    async def _wait() -> None:
        task = _tasks.auto_run_task(run_id)
        if task is not None and not task.done() and task is not asyncio.current_task():
            await asyncio.wait({task})  # unlike wait_for, never cancels the task
        await bg_writer.flush()

    waiter = asyncio.ensure_future(_wait())
    done, _pending = await asyncio.wait({waiter}, timeout=limit)
    if waiter in done:
        if not waiter.cancelled() and waiter.exception() is not None:
            logger.warning("Run %s: settling its writes failed: %r", run_id, waiter.exception())
        return True
    waiter.cancel()
    logger.warning("Run %s did not finish writing within %.1fs; reporting what is on disk", run_id, limit)
    return False


async def build_report(run_id: str, *, acted: dict[int, Any] | None = None) -> dict[str, Any]:
    """A short result report: outcome, what it did, what the person approved or did. ``acted`` is filled with each
    step's executed action and known controls: what it did that the report itself does not carry (KAN-640)."""
    loop, record = await _require_run(run_id, drive=False)
    ended = record.status in TERMINAL
    if ended:
        await settle_run(run_id)
        loop, record = await _require_run(run_id, drive=False)
    steps, feed, evidence = await _read_run(loop, record)
    if acted is not None:
        acted.update(feed.acted)
    status = record.status
    stop_reason = record.stop_reason.value if record.stop_reason is not None else None
    failure_cause = getattr(record, "failure_cause", None)  # KAN-175
    context = current_runtime().peek_run(run_id)
    started = context.started_at if context is not None else None
    finished = context.finished_at if context is not None and status in TERMINAL else None
    if started is not None and status in TERMINAL and finished is None:
        finished = _mark_finished(run_id)
    duration = round(finished - started, 1) if started is not None and finished is not None else None
    if status in TERMINAL and record.started_at is not None and record.ended_at is not None:
        # KAN-257: the saved timestamps outlive a restart; the in-memory context does not.
        duration = round(max(0.0, (record.ended_at - record.started_at).total_seconds()), 1)
    # Rows for actions retried within a step are extras: a step counts once, by its final action.
    final_rows = [step for step in steps if step["checked_by"] != "retried"]
    retries = len(steps) - len(final_rows)
    cost, step_table = await asyncio.to_thread(_cost_and_step_table, run_id, final_rows, duration)  # KAN-192
    if not ended and record.status in TERMINAL:
        return await build_report(run_id, acted=acted)  # KAN-636: it ended during the read, so settle its writes and read again
    failed_steps = sum(1 for step in final_rows if not step["ok"])
    outcome = outcome_label(record)
    approvals = getattr(record, "approval_count", 0)
    takeovers = getattr(record, "takeover_count", 0)
    summary = f"{outcome} after {record.step_count} step{'s' if record.step_count != 1 else ''}"
    if approvals:
        summary += f", {approvals} approval{'s' if approvals != 1 else ''}"
    if takeovers:
        summary += f", {takeovers} takeover{'s' if takeovers != 1 else ''}"
    summary += "."
    if waits := getattr(record, "gave_up_waits", 0):  # KAN-634: only what the run's state proves
        summary += f" Operon gave up and waited for you {waits} time{'s' if waits != 1 else ''}"
        if takeovers:
            summary += f"; you took over {takeovers} time{'s' if takeovers != 1 else ''}"
        summary += "."
    final_message = _final_message(steps, record)
    state = run_state.state_fields(
        record, evidence, done_checked=done_checked(record), last_step=steps[-1] if steps else None)
    card = None
    if status in TERMINAL or state["over"]:  # a task nothing runs any more has a report too (KAN-583)
        card = step_feed.finished_summary(
            feed,
            steps,
            succeeded=status is RunStatus.SUCCEEDED,
            done_checked=done_checked(record),
            final_message=final_message,
            failure_detail=getattr(record, "failure_detail", None) or (stop_reason.replace("_", " ") if stop_reason and status is not RunStatus.SUCCEEDED else None),
        )
    return {
        "run_id": run_id,
        "intent": mask_for_api(record.intent),
        "environment": feed.environment,
        "model": task_model.view(feed.environment, getattr(record, "model", None)),
        "status": status.value,
        "outcome": outcome,
        "done_checked": done_checked(record),
        **state,
        "summary": summary,
        "stop_reason": stop_reason,
        "failure_cause": failure_cause.value if failure_cause is not None else None,
        "failure_detail": mask_for_api(getattr(record, "failure_detail", None)),
        "final_message": None if final_message is None else safe_to_unmark(final_message),
        "banner": outcome_banner(record),
        "summary_card": card,
        "steps": record.step_count,
        "retries": retries,
        "failed_steps": failed_steps,
        "approvals": approvals,
        "takeovers": takeovers,
        "permission_mode": resolve_permission_mode(getattr(record, "permission_mode", None)).value,
        "start_url": mask_for_api(record.start_url),
        "max_steps": record.max_steps,
        "started_at": _epoch(record.started_at),
        "duration_s": duration,
        "cost_usd": cost,
        "step_table": step_table,
        **_loop_flag_field(record),
        **await asyncio.to_thread(_fresh_look_field, loop, run_id),
        **await asyncio.to_thread(_abilities_field, loop, record, feed.environment),
        "run_dir": str(Path(loop.run_store.root_dir) / run_id),
        "plan": plan_field(record),
        "timeline": steps,
    }


def _loop_flag_field(record) -> dict[str, Any]:
    """``loop_flag`` (KAN-85, OPERON_LOOP_FLAG) in words, only for a run that has one."""
    text = loop_flag_text(getattr(record, "loop_flag", None))
    return {"loop_flag": text} if text else {}


def _fresh_look_field(loop, run_id: str) -> dict[str, Any]:
    """``fresh_look`` (KAN-537), the counts of a run that only watched (OPERON_FRESH_LOOK=watch)."""
    root = getattr(getattr(loop, "run_store", None), "root_dir", None)  # None: a run kept only in memory
    summary = None if root is None else fresh_look_summary(Path(root) / run_id)
    return {"fresh_look": summary} if summary else {}


def _fresh_look_line(counts: dict[str, Any]) -> str:
    checked, silent = counts["checked"], counts["no_answer"]
    line = (f"Look again before clicking (watch only): {checked} action{'' if checked == 1 else 's'} checked, "
            f"{counts['would_skip']} would have been skipped")
    if silent:
        line += f", {silent} look{'' if silent == 1 else 's'} gave no answer"
    if counts["typical_ms"] is not None:
        line += (f"; added time typically {counts['typical_ms'] / 1000:.2f} s, "
                 f"slowest {counts['slowest_ms'] / 1000:.2f} s")
    return line


def format_report(report: dict[str, Any]) -> str:
    """The report as plain text, for ``operon run``."""
    lines = [
        f"{report['outcome']}: {report['intent']}",
        report["summary"],
    ]
    note = report.get("state_note") if report.get("state") == run_state.RunState.COULDNT_FINISH.value else None
    quoted = None  # a give-up's reason the note already quotes whole: not printed again
    if note:
        reason = run_state.whole_reason(report.get("failure_detail"))
        quoted = reason if reason and f"“{reason}”" in note["text"] else None
        if not report.get("failure_detail"):  # no "Why" line to point down to
            note = run_state.without_below(note, details=not report.get("stop_reason"))
        lines += [note["title"], note["text"]]  # KAN-635: what happened and what to do, as the Run room says it
    if report.get("final_message") and not (quoted and run_state.whole_reason(report["final_message"]) == quoted):
        lines.append(f"Last word: {plain_answer(report['final_message'])}")
    facts = [f"mode {report['permission_mode']}"]
    if report.get("model"):
        facts.append(f"model {report['model']['name']}")
    if report.get("failed_steps"):
        facts.append(f"{report['failed_steps']} step(s) failed")
    rows = [step for step in report.get("timeline") or [] if step.get("checked_by") != "retried"]
    if rows and all(step.get("checked_by") == "none" for step in rows):
        facts.append("checked by: the model's own done")  # the thin harness (the default) has no step critic
    if report.get("duration_s") is not None:
        facts.append(f"{report['duration_s']}s")
    if report.get("cost_usd") is not None:
        facts.append(f"about ${report['cost_usd']:.4f}")
    elif "cost_usd" in report:
        facts.append("cost not recorded")  # a gap is not $0 (KAN-177)
    if report.get("stop_reason"):
        facts.append(f"stop reason {report['stop_reason']}")
    if report.get("failure_cause"):
        facts.append(f"cause {report['failure_cause']}")
    lines.append(" · ".join(facts))
    if "abilities" in report:
        lines.append(f"Abilities on: {', '.join(report['abilities']) or 'none'}")
    if report.get("failure_detail") and not quoted:
        lines.append(f"Why: {report['failure_detail']}")
    if report.get("loop_flag"):
        lines.append(str(report["loop_flag"]))
    if report.get("fresh_look"):
        lines.append(_fresh_look_line(report["fresh_look"]))
    plan = report.get("plan")
    if plan and plan.get("steps"):
        marks = {"done": "[x]", "now": "[>]", "todo": "[ ]"}
        lines.append("Plan:")
        lines.extend(f"  {marks.get(s['status'], '[ ]')} {s['text']}" for s in plan["steps"])
        if plan.get("answer"):
            lines.append(f"  Answer: {plain_answer(plan['answer'])}")
    lines.append(f"Artifacts: {report['run_dir']}")
    # Model, provider and page text can hold ESC or bidi characters that would rewrite the lines above them.
    return shown_lines("\n".join(lines))
