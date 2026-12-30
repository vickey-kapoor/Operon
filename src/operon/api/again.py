"""Run an ended task again with changes, for the comparison (KAN-640).

The new task is built from the first run's saved record and then goes through the same checks and start as any
task, so there is no second way past them. The person changes only the model, "Ask me" and the tools.
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
from typing import Any

from operon.agent import abilities, task_files
from operon.agent.policy.trust_gate import default_permission_mode
from operon.api import compare, frontdoor, scheduler
from operon.api.runtime import loops as _loops
from operon.core.paths import safe_run_dir
from operon.core.secret_text import REDACTED, WITHHELD, error_for_api, mask_for_api
from operon.core.settings import HELPER_MODELS, get_settings
from operon.models import task_model
from operon.models.common import TaskFile

BUSY = "Another task is running. Wait for it to end, or stop it."
# A row the box never shows: it has no way to attach files, and a first run's files are sent again as they were.
_NOT_IN_THE_BOX = frozenset({"task_files"})


@dataclass(frozen=True)
class _First:
    """What the first run was started with, from its saved record."""

    record: Any
    environment: str
    mode: str
    recorded: dict[str, bool | None]
    run_dir: Any


async def _first(run_id: str) -> _First:
    loop, record = await frontdoor._require_run(run_id, drive=False)
    if record.status not in frontdoor.TERMINAL:
        raise frontdoor.FrontDoorError("That task has not ended yet")
    environment = frontdoor._environment_of(run_id)
    saved = await asyncio.to_thread(compare._saved_settings, loop.run_store.root_dir, run_id)
    recorded = await asyncio.to_thread(
        abilities.recorded, saved, record.abilities, environment=environment, model=record.model,
        on_host=_loops.run_was_on_host(environment, saved),  # what it had: by its own machine
    )
    return _First(
        record=record, environment=environment,
        mode=compare.saved_mode(record, saved) or default_permission_mode().value,
        recorded=recorded, run_dir=safe_run_dir(loop.run_store.root_dir, run_id),
    )


def _on_host(environment: str) -> bool:
    """Whether a run started now would act on this machine: what the new run may have."""
    return environment != "desktop" or _loops.desktop_runs_on_host()


def _cannot_start(first: _First) -> None:
    """What no change in the box can put right."""
    record = first.record
    if record.from_phone:
        raise frontdoor.FrontDoorError("This task was started from a phone. Start it again from the phone.")
    if record.benchmark:
        raise frontdoor.FrontDoorError("A benchmark run cannot be run again here.")
    for text in (record.intent, record.start_url or ""):
        if REDACTED in text or WITHHELD in text:
            raise frontdoor.FrontDoorError(
                "The task's words held a password or key that was not kept. Type the task again with Run again.")


def _first_unusable(first: _First, model: str | None) -> str | None:
    """Why the first run's model cannot run it again, when that is the one that would run; another pick puts it
    right. A picked one is judged by the start's own check."""
    if not model or model != first.record.model or task_model.default_model(first.environment) is None:
        return None
    refused = task_model.refusal(first.environment, model)
    return f"The first run's model cannot be used. {refused}" if refused else None


def _screen_only(environment: str, model: str | None) -> bool:
    return bool(model) and task_model.screen_only(environment, str(model))


def _model_refusal(first: _First, model: str | None) -> str | None:
    """Why ``model`` cannot take over what the first run was given, in what the box can do about it."""
    record = first.record
    used = [words for had, words in ((record.task_files, "files"), (record.work_folder, "a folder")) if had]
    if not used or not _screen_only(first.environment, model):
        return None
    return (f"{task_model.name_of(str(model))} works from the screen only, and the first run used "
            f"{' and '.join(used)}. Pick a Gemini model.")


async def _is_the_set_folder(folder: str) -> bool:
    """Whether OPERON_WORK_FOLDER names ``folder`` now, so a start that picks none works in it."""
    limit = get_settings().file_limit_folder
    return bool(limit) and await asyncio.to_thread(task_files.is_folder, folder, limit)


async def _inputs(first: _First, model: str | None) -> tuple[list[TaskFile], str | None]:
    """The first run's uploaded files, checked unchanged, or its folder. Refused for a ``model`` that works from
    the screen only: the start would leave OPERON_WORK_FOLDER's own folder out without a word (KAN-626)."""
    record = first.record
    if refused := _model_refusal(first, model):
        raise frontdoor.FrontDoorError(refused)
    folder = record.work_folder
    if record.task_files:
        # With files, the start takes only OPERON_WORK_FOLDER's folder: no request may give both.
        if folder and not await _is_the_set_folder(folder):
            raise frontdoor.FrontDoorError(
                "The first run used attached files and the folder OPERON_WORK_FOLDER named then. That setting has "
                "changed, so this run cannot be repeated here. Use Run again and attach the files.")
        try:
            saved = await asyncio.to_thread(
                task_files.saved_again, first.run_dir, record.task_files, record.task_file_digests)
        except task_files.TaskFilesError as exc:
            raise frontdoor.FrontDoorError(error_for_api(exc), exc.status) from exc
        return [TaskFile(name=name, data=base64.b64encode(data).decode("ascii")) for name, data in saved], None
    if folder and await _is_the_set_folder(folder):
        return [], None  # OPERON_WORK_FOLDER's own: the start puts the run in it by itself
    return [], folder


def _repeated(first: _First, model: str | None, mode: str) -> tuple[dict[str, bool], dict[str, bool]]:
    kept, lost = abilities.repeated(
        first.recorded, environment=first.environment, model=model, mode=mode,
        on_host=_on_host(first.environment))
    now = abilities.current(get_settings())
    for name in _NOT_IN_THE_BOX:  # no switch shows it, so what the owner has turned off since stays off
        if kept.get(name) and not now[name]:
            del kept[name]
            lost[name] = True
    return kept, lost


async def build(
    run_id: str, model: str | None, permission_mode: str | None, asked: dict[str, bool],
) -> tuple[frontdoor.FrontDoorTask, str]:
    """The task that runs ``run_id`` again with the changes, and the first run's environment."""
    first = await _first(run_id)
    _cannot_start(first)
    record = first.record
    model = model or record.model
    if refused := _first_unusable(first, model):
        raise frontdoor.FrontDoorError(refused)
    mode = permission_mode or first.mode
    kept, _lost = await asyncio.to_thread(_repeated, first, model, mode)
    choice = {**kept, **asked}
    if asked.get("structure_read") is False:  # clicking by name reads the names too
        choice["structure"] = False
    files, folder = await _inputs(first, model)
    task = frontdoor.FrontDoorTask(
        intent=record.intent, environment=first.environment, start_url=record.start_url,
        permission_mode=mode, max_steps=record.max_steps, review_plan=record.plan_review is not None,
        files=files, work_folder=folder, follow_up_of=record.follow_up_of, model=model,
        abilities=choice,  # empty, never None: a follow-up must not inherit the followed run's choice instead
    )
    return task, first.environment


async def box(run_id: str, model: str | None = None, permission_mode: str | None = None) -> dict[str, Any]:
    """What the "Run again with changes" box shows: the first run's choices, what can change, and why it cannot run."""
    first = await _first(run_id)
    record, environment = first.record, first.environment
    choosable = task_model.default_model(environment) is not None
    first_model = (record.model or task_model.default_model(environment)) if choosable else None
    model = (model or first_model) if choosable else None
    mode = permission_mode or first.mode
    why_not = None
    unusable = _first_unusable(first, model)
    model_why = unusable or _model_refusal(first, model)  # said at the model, where the box can put it right
    try:
        _cannot_start(first)
        if not unusable:  # else the start's own checks would only say it again
            files, folder = ([], None) if model_why else await _inputs(first, model)
            probe = frontdoor.FrontDoorTask(
                intent=record.intent, environment=environment, files=files, work_folder=folder,
                follow_up_of=record.follow_up_of, model=model, permission_mode=mode,
                abilities=(await asyncio.to_thread(_repeated, first, model, mode))[0],
            )
            await frontdoor.check_follow_up(probe, environment)
            await frontdoor.check_model(probe, environment)  # the model picked may have no key saved
            await frontdoor.check_task_files(probe, environment)
    except frontdoor.FrontDoorError as exc:
        why_not = str(exc)
    report = await frontdoor.build_report(run_id)
    return await asyncio.to_thread(
        _box_view, first, first_model, model, mode, why_not, model_why, report["cost_usd"])


def _box_view(
    first: _First, first_model: str | None, model: str | None, mode: str, why_not: str | None,
    model_why: str | None, cost: float | None,
) -> dict[str, Any]:
    environment, record = first.environment, first.record
    kept, lost = _repeated(first, model, mode)
    screen_only = _screen_only(environment, model)
    now = abilities.current(get_settings())
    rows = [
        # ``off_now``: on as in the first run although Operon's settings have it off now, which the box says.
        # ``unpriced``: while it is on, no dollar limit can stop the run.
        {**row, "on": kept.get(row["id"], row["on"]), "off_now": bool(kept.get(row["id"])) and not now[row["id"]],
         "unpriced": row["id"] in HELPER_MODELS and scheduler.unpriced_helper(row["id"])}
        for row in abilities.options(environment=environment, model=model, mode=mode, on_host=_on_host(environment))
        # Only what can work for this task (11357). With a Claude or GPT pick the others stay, grey and with the
        # reason, as on Home.
        if row["id"] not in _NOT_IN_THE_BOX
        and (row["available"] and not row["locked"] or screen_only and not row["available"])
    ]
    # What only the Claude or GPT pick takes away is said by its grey row, not under "Cannot be repeated now".
    greyed: dict[str, bool] = {}
    if screen_only:
        _kept, anyway = _repeated(first, task_model.default_model(environment), mode)
        greyed = {name: on for name, on in lost.items() if name not in anyway}
        lost = {name: on for name, on in lost.items() if name in anyway}
    choices = task_model.options(environment)
    if choices:  # the first run's model is shown and stays picked even when it is offered no more
        listed = {option["id"] for option in choices["options"]}
        choices["options"] += [
            {"id": m, "name": f"{mask_for_api(task_model.name_of(m))} (no longer offered)", "company": None,
             "available": False, "default": False}
            for m in dict.fromkeys((first_model, model)) if m and m not in listed
        ]
    models = [option["id"] for option in choices["options"]] if choices else [model]
    limit = get_settings().max_task_usd
    # The models, and the helpers the run has on with no switch to turn them off (a guard such as the double check).
    # The page adds the switches as they stand (a row's ``unpriced``).
    switches = {row["id"] for row in rows if row["available"] and not row["locked"]}
    fixed = [flag for flag in HELPER_MODELS if kept.get(flag, now[flag]) and flag not in switches]
    no_limit = [m for m in models if not limit or scheduler.unpriced_model(environment, m, helpers=fixed)]
    return {
        "model": first_model, "permission_mode": first.mode, "models": choices, "rows": rows,
        "cannot_repeat": [row["name"] for row in abilities.named(lost)],
        "not_recorded": [row["name"] for row in abilities.named(
            {name: True for name, value in first.recorded.items() if value is None})],
        "cost_usd": cost, "limit_usd": limit or None, "no_limit": no_limit,
        # How many tools the first run had on are now grey: still a change from it.
        "greyed_were_on": sum(on for name, on in greyed.items() if name not in _NOT_IN_THE_BOX),
        "model_why": mask_for_api(model_why),
        "same_folder": bool(record.work_folder) and not why_not, "why_not": mask_for_api(why_not),
        # OPERON_WORK_FOLDER puts a run that picks no folder in its own, which the first run did not work in.
        "new_folder": bool(get_settings().file_limit_folder) and not (record.work_folder or screen_only or why_not),
    }
