"""Front-door routes (KAN-89): the run API under ``/app/api``.

These sit behind the API key like every other route. ``operon run --request``, the
benchmark runners and other clients start, follow and report runs through them.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable
from datetime import datetime, timezone
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Path, Query, status
from fastapi.responses import FileResponse, Response
from pydantic import Field, StrictBool

from operon.agent import abilities, task_files
from operon.agent.backends.model_adapter.registry import (
    ModelRegistryError,
    resolve_profile,
)
from operon.agent.policy.trust_gate import (
    default_permission_mode,
    resolve_permission_mode,
)
from operon.api import again, compare, frontdoor, scheduler, stream_tokens
from operon.api.dependencies import checked_run_id, test_safe_mode_enabled
from operon.api.run_export import EXPORT_WITHHELD
from operon.api.runtime import loops as runtime_loops
from operon.api.runtime_config import browser_mode_config, desktop_mode_config
from operon.core.addresses import browser_url_refusal
from operon.core.runtime import current_runtime
from operon.core.secret_text import error_for_api, mask_for_api
from operon.core.settings import get_settings
from operon.core.urls import is_web_url, web_url_refusal
from operon.core.vault import SecretError
from operon.models import task_model
from operon.models.common import MAX_INTENT_CHARS, MAX_MODEL_CHARS, StrictModel
from operon.store.schedules import (
    Schedule,
    ScheduleError,
    ScheduleFileError,
    ScheduleStore,
)

router = APIRouter(prefix="/app/api")


class NoteRequest(StrictModel):
    note: str | None = Field(default=None, max_length=1000)


class ApproveRequest(StrictModel):
    # KAN-393: the person's version of the plan, only at a plan pause. The front door checks the lines.
    plan: list[str] | None = Field(default=None, max_length=100)
    # KAN-473: ``waiting.question`` from the status; a yes for another question is refused.
    question: str | None = Field(default=None, max_length=64)


class DeclineRequest(StrictModel):
    note: str | None = Field(default=None, max_length=1000)
    # KAN-473: ``waiting.question`` from the status; a note written for another question is refused.
    question: str | None = Field(default=None, max_length=64)


class StreamTokenRequest(StrictModel):
    scope: str = Field(default="control", pattern=r"^(view|control)$")


class UserInputRequest(StrictModel):
    input_type: str = Field(pattern=r"^(click|dblclick|type|key|scroll)$")
    x_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    y_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    text: str = Field(default="", max_length=2000)
    key: str = Field(default="", max_length=40)
    delta_y: int = Field(default=300, ge=-5000, le=5000)


def _http(exc: frontdoor.FrontDoorError) -> HTTPException:
    if isinstance(exc, frontdoor.DesktopBusy):
        raise exc  # the app answers it itself, with the other run's id beside the words (server.py)
    headers = {"Retry-After": "5"} if exc.status == 429 else None
    return HTTPException(status_code=exc.status, detail=str(exc), headers=headers)


@router.post("/runs", status_code=status.HTTP_202_ACCEPTED)
async def start(task: frontdoor.FrontDoorTask) -> dict[str, Any]:
    """Start a task in the browser or on the desktop and step it in the background."""
    await _ready(task)
    return await _answered(frontdoor.start_task(task, auto_run=not test_safe_mode_enabled(), files_checked=True))


async def _ready(task: frontdoor.FrontDoorTask) -> None:
    """The checks before a task starts, the same for a new one and one run again (KAN-640)."""
    try:
        frontdoor.refuse_busy_desktop(task.environment)  # KAN-645: before the slow checks
        await frontdoor.check_start(task)
    except frontdoor.FrontDoorError as exc:
        raise _http(exc) from exc
    if task.environment == "browser" and not test_safe_mode_enabled():
        from operon.api.dependencies import ensure_cdp_ready

        await ensure_cdp_ready(mode="observable")


async def _answered(starting: Awaitable[dict[str, Any]]) -> dict[str, Any]:
    """A start's answer, with its refusal as an HTTP error."""
    try:
        return await starting
    except frontdoor.FrontDoorError as exc:
        raise _http(exc) from exc
    except ValueError as exc:  # StartUrlBlockedError and friends
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=error_for_api(exc)) from exc


def _task_models() -> dict[str, str]:
    """The model a new task runs on per environment, chosen as ``build_*_services`` choose it; no backend is
    built. An environment whose model profile cannot be used is left out."""
    models = {}
    for environment, config in (("browser", browser_mode_config()), ("desktop", desktop_mode_config())):
        if config.backend == "computer_use":
            models[environment] = config.primary_model
        elif config.backend == "model":
            try:
                profile = resolve_profile()
            except ModelRegistryError:
                continue
            if environment in profile.environments:
                models[environment] = profile.model
    return models


def _ability_rows(model: str | None = None, permission_mode: str | None = None) -> dict[str, list[dict[str, Any]]]:
    """The abilities of a task per environment (KAN-639), for the model and "Ask me" given, or the defaults."""
    mode = resolve_permission_mode(permission_mode).value
    return {
        name: abilities.options(
            environment=name, model=model, mode=mode,
            on_host=name != "desktop" or runtime_loops.desktop_runs_on_host(),
        )
        for name in frontdoor.ENVIRONMENTS
    }


def _task_files_offered() -> bool:
    """Whether some task may use files or a folder: the setting is on, or a task can switch it on."""
    return get_settings().task_files or any(
        row["id"] == "task_files" and row["available"] for rows in _ability_rows().values() for row in rows)


@router.get("/defaults")
async def defaults(
    model: Annotated[str | None, Query(max_length=MAX_MODEL_CHARS)] = None,
    permission_mode: Annotated[str | None, Query(pattern=r"^(ask|risky|auto)$")] = None,
) -> dict[str, Any]:
    """What a task gets when it names nothing, so the Run room says the real value (KAN-581)."""
    return {
        "permission_mode": default_permission_mode().value,
        "desktop": get_settings().environment,
        "models": _task_models(),  # KAN-584
        "model_choice": {name: task_model.options(name) for name in frontdoor.ENVIRONMENTS},  # KAN-625
        "abilities": await asyncio.to_thread(_ability_rows, model, permission_mode),
    }


@router.get("/task-files")
async def task_files_setting() -> dict[str, Any]:
    """Whether a task may take files or a folder (KAN-397), and the limits."""
    return {
        "on": get_settings().task_files,
        "max_files": task_files.MAX_FILES,
        "max_bytes": task_files.MAX_TOTAL_BYTES,
    }


@router.get("/folders")
async def folders(
    path: str | None = Query(default=None, max_length=4096), for_task: bool = Query(default=False),
) -> dict[str, Any]:
    """The folder picker's listing (KAN-397): the subfolders of one folder, the home folder by default."""
    # ``for_task`` (KAN-639): the person is switching "Use my files or a folder" on for one task.
    if not (get_settings().task_files or (for_task and await asyncio.to_thread(_task_files_offered))):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")
    try:
        return await asyncio.to_thread(task_files.list_folders, path)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=error_for_api(exc)) from exc


@router.get("/runs")
async def list_runs(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
    """The newest runs on this computer, for listings."""
    # Resolve the runs folder on the event loop. The worker only reads the files.
    root = frontdoor.runs_root()
    return {"runs": await asyncio.to_thread(frontdoor.recent_runs, limit, root)}


@router.get("/runs/{run_id}")
async def get_status(run_id: str) -> dict[str, Any]:
    run_id = checked_run_id(run_id)
    try:
        return await frontdoor.run_status(run_id)
    except frontdoor.FrontDoorError as exc:
        raise _http(exc) from exc


@router.get("/runs/{run_id}/report")
async def get_report(run_id: str) -> dict[str, Any]:
    run_id = checked_run_id(run_id)
    try:
        return await frontdoor.build_report(run_id)
    except frontdoor.FrontDoorError as exc:
        raise _http(exc) from exc


@router.get("/runs/{run_id}/compare")
async def get_one_column(run_id: str) -> dict[str, Any]:
    """KAN-640: one ended run as a column of the comparison, while no second run is picked."""
    return await _call(compare.build_single, run_id)


@router.get("/runs/{run_id}/compare/{other_id}")
async def get_comparison(run_id: str, other_id: str) -> dict[str, Any]:
    """KAN-640: two ended runs side by side. Calls no model."""
    return await _call(compare.build_comparison, run_id, checked_run_id(other_id))


@router.get("/runs/{run_id}/compare/{other_id}/download")
async def download_comparison(run_id: str, other_id: str) -> Response:
    """KAN-640: ``comparison.txt`` and both runs' cleaned bundles in one zip."""
    run_id, other_id = checked_run_id(run_id), checked_run_id(other_id)
    try:
        bundle = await compare.build_download(run_id, other_id)
    except frontdoor.FrontDoorError as exc:
        raise _http(exc) from exc
    except FileNotFoundError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found") from None
    except SecretError:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=EXPORT_WITHHELD) from None
    headers = {"Content-Disposition": f'attachment; filename="comparison-{run_id}-{other_id}.zip"'}
    return Response(content=bundle, media_type="application/zip", headers=headers)


class AgainRequest(StrictModel):
    """KAN-640: what the person changes; the rest is the first run's."""

    model: str | None = Field(default=None, min_length=1, max_length=MAX_MODEL_CHARS)
    permission_mode: str | None = Field(default=None, pattern=r"^(ask|risky|auto)$")
    abilities: dict[str, StrictBool] = Field(default_factory=dict, max_length=64)


@router.get("/runs/{run_id}/again")
async def again_box(
    run_id: str,
    model: Annotated[str | None, Query(max_length=MAX_MODEL_CHARS)] = None,
    permission_mode: Annotated[str | None, Query(pattern=r"^(ask|risky|auto)$")] = None,
) -> dict[str, Any]:
    """KAN-640: what the "Run again with changes" box shows. Starts nothing."""
    return await _call(again.box, run_id, model, permission_mode)


@router.post("/runs/{run_id}/again", status_code=status.HTTP_202_ACCEPTED)
async def run_again(run_id: str, body: AgainRequest) -> dict[str, Any]:
    """KAN-640: start the run's task once more with the changes, to compare the two."""
    run_id = checked_run_id(run_id)
    try:
        task, environment = await again.build(run_id, body.model, body.permission_mode, body.abilities)
    except frontdoor.FrontDoorError as exc:
        raise _http(exc) from exc
    runtime = current_runtime()
    # No await between the look and the flag, so a double press starts one run.
    # KAN-645: a desktop task asks only whether the desktop is taken, as any start does.
    if runtime.again_starting or (environment != "desktop" and scheduler._busy(environment)):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=again.BUSY)
    frontdoor.refuse_busy_desktop(environment)
    runtime.again_starting = True
    try:
        await _ready(task)
        return await _answered(frontdoor.start_task(
            task, auto_run=not test_safe_mode_enabled(), files_checked=True, compare_with=run_id))
    finally:
        runtime.again_starting = False


@router.get("/runs/{run_id}/steps/{step}/screenshot")
async def step_screenshot(run_id: str, step: int = Path(ge=1)) -> FileResponse:
    """One step's screenshot for the Run room (KAN-390): 404 when there is none or the step is secret."""
    run_id = checked_run_id(run_id)
    try:
        image = await frontdoor.step_screenshot(run_id, step)
    except frontdoor.FrontDoorError as exc:
        raise _http(exc) from exc
    if image is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="no screenshot for that step")
    return FileResponse(image)


async def _call(fn, run_id: str, *args, **kwargs) -> dict[str, Any]:
    run_id = checked_run_id(run_id)
    try:
        return await fn(run_id, *args, **kwargs)
    except frontdoor.FrontDoorError as exc:
        raise _http(exc) from exc


@router.post("/runs/{run_id}/approve")
async def approve(run_id: str, body: ApproveRequest | None = None) -> dict[str, Any]:
    body = body or ApproveRequest()
    return await _call(frontdoor.approve, run_id, body.plan, body.question)


@router.post("/runs/{run_id}/decline")
async def decline(run_id: str, body: DeclineRequest | None = None) -> dict[str, Any]:
    body = body or DeclineRequest()
    return await _call(frontdoor.decline, run_id, body.note, body.question)


class AnswerRequest(StrictModel):
    text: str = Field(min_length=1, max_length=1000)
    # KAN-473: ``waiting.question`` from the status; an answer to another question is refused.
    question: str | None = Field(default=None, max_length=64)


@router.post("/runs/{run_id}/answer")
async def answer(run_id: str, body: AnswerRequest) -> dict[str, Any]:
    """KAN-575: reply to the model's own question. Never an approval."""
    return await _call(frontdoor.answer, run_id, body.text, body.question)


class EndRequest(StrictModel):
    # ``waiting.question`` from the status, so a press cannot end another wait.
    question: str | None = Field(default=None, max_length=64)


@router.post("/runs/{run_id}/end")
async def end_gave_up(run_id: str, body: EndRequest | None = None) -> dict[str, Any]:
    """KAN-634: end a task that waits after Operon gave up."""
    return await _call(frontdoor.end_gave_up, run_id, body.question if body else None)


@router.get("/interrupted")
async def interrupted() -> dict[str, Any]:
    """Runs a restart interrupted (OPERON_CHECKPOINTS); resume one with its resume-interrupted route."""
    root = frontdoor.runs_root()  # build the loop here; the worker only reads state.json (KAN-192)
    return {"runs": await asyncio.to_thread(frontdoor.interrupted_runs, root)}


@router.post("/runs/{run_id}/resume-interrupted")
async def resume_interrupted(run_id: str) -> dict[str, Any]:
    return await _call(frontdoor.resume_interrupted, run_id)


@router.post("/runs/{run_id}/pause")
async def pause(run_id: str) -> dict[str, Any]:
    return await _call(frontdoor.pause, run_id)


@router.post("/runs/{run_id}/takeover")
async def takeover(run_id: str) -> dict[str, Any]:
    return await _call(frontdoor.take_over, run_id)


@router.post("/runs/{run_id}/handback")
async def handback(run_id: str, body: NoteRequest | None = None) -> dict[str, Any]:
    return await _call(frontdoor.hand_back, run_id, body.note if body else None)


class MessageRequest(StrictModel):
    note: str = Field(min_length=1, max_length=1000)


@router.post("/runs/{run_id}/message")
async def message(run_id: str, body: MessageRequest) -> dict[str, Any]:
    """KAN-391: steer a running run; the note reaches the model on its next step."""
    return await _call(frontdoor.send_message, run_id, body.note)


class StopRequest(StrictModel):
    by_person: bool = False  # KAN-580: the person pressed Stop on the page


@router.post("/runs/{run_id}/stop")
async def stop(run_id: str, body: StopRequest | None = None) -> dict[str, Any]:
    return await _call(frontdoor.stop, run_id, by_person=bool(body and body.by_person))


@router.post("/runs/{run_id}/input")
async def user_input(run_id: str, body: UserInputRequest) -> dict[str, Any]:
    return await _call(frontdoor.user_input, run_id, body.model_dump())


class ScheduleRequest(StrictModel):
    """KAN-556: a task to start later, or every week."""

    intent: str = Field(min_length=1, max_length=MAX_INTENT_CHARS)
    at: str = Field(min_length=1, max_length=40)  # local date and time; an offset is converted to local
    repeat: str = Field(default="once", pattern=r"^(once|weekly)$")
    environment: str = Field(default="browser", pattern=r"^(browser|desktop)$")
    start_url: str | None = Field(default=None, min_length=1, max_length=4096)
    permission_mode: str | None = Field(default=None, pattern=r"^(ask|risky|auto)$")
    max_steps: int = Field(default=25, ge=1, le=200)
    max_cost_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)  # None = OPERON_MAX_TASK_USD
    model: str | None = Field(default=None, min_length=1, max_length=MAX_MODEL_CHARS)  # None = the default then
    abilities: dict[str, StrictBool] | None = Field(default=None, max_length=64)  # KAN-639


def _schedule_view(entry: Schedule) -> dict[str, Any]:
    view = entry.model_dump()
    for name in ("intent", "start_url", "last_error"):
        view[name] = mask_for_api(view[name])
    if choice := abilities.own_choice(entry):  # KAN-639: for the list's "N tools on, M changed"
        view["tools_on"], view["tools_changed"] = abilities.counts(
            choice, environment=entry.environment, model=entry.model, mode=entry.permission_mode,
            on_host=entry.environment != "desktop" or runtime_loops.desktop_runs_on_host(),
        )
    return view


def _file_error(exc: ScheduleFileError) -> HTTPException:
    return HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=error_for_api(exc))


@router.get("/schedules")
async def list_schedules() -> dict[str, Any]:
    try:
        entries = await asyncio.to_thread(ScheduleStore().list)
    except ScheduleFileError as exc:
        raise _file_error(exc) from exc
    return {"schedules": await asyncio.to_thread(lambda: [_schedule_view(entry) for entry in entries])}


@router.post("/schedules", status_code=status.HTTP_201_CREATED)
async def add_schedule(body: ScheduleRequest) -> dict[str, Any]:
    refused = scheduler.refusal(
        body.environment, body.max_cost_usd, body.model, body.abilities, body.permission_mode)
    if refused is None and body.start_url and not is_web_url(body.start_url):
        refused = web_url_refusal(body.start_url, "start_url")
    # KAN-690: a browser task whose page would be refused when it starts is refused now, while the person is here.
    if refused is None and body.start_url and body.environment == "browser":
        refused = await browser_url_refusal(body.start_url, "start_url")
    if refused:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=mask_for_api(refused))
    asked = body.model_dump()
    if body.abilities:  # KAN-639: only what differs from this computer's settings now is the task's choice
        asked["abilities"] = abilities.changed(abilities.resolve(body.abilities, get_settings()))
    try:
        entry = await asyncio.to_thread(ScheduleStore().add, now=datetime.now(timezone.utc), **asked)
    except ScheduleError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=error_for_api(exc)) from exc
    except ScheduleFileError as exc:
        raise _file_error(exc) from exc
    return await asyncio.to_thread(_schedule_view, entry)


@router.delete("/schedules/{schedule_id}")
async def remove_schedule(schedule_id: str = Path(pattern=r"^[0-9a-f]{32}$")) -> dict[str, Any]:
    try:
        removed = await asyncio.to_thread(ScheduleStore().remove, schedule_id)
    except ScheduleFileError as exc:
        raise _file_error(exc) from exc
    if not removed:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No such scheduled task")
    return {"removed": schedule_id}


@router.post("/stream-token")
async def stream_token(body: StreamTokenRequest | None = None) -> dict[str, Any]:
    """A short-lived token for ``/ws/stream`` (subprotocols ``["x-stream-token", token]``)."""
    token = stream_tokens.mint(body.scope if body else "control")
    return {"token": token.token, "scope": token.scope, "expires_at": token.expires_at}
