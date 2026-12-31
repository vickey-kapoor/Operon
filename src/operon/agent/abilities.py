"""The abilities a task can switch on or off for itself (KAN-639): the one list of them.

A task sends ``{name: on}`` for what it wants different. Only what differs from the server's settings then
(``changed``) is saved as the task's choice; ``changes`` turns it into the settings ``task_settings_scope`` lays over
the server's as they are now, so every other ability follows the server. Without a choice nothing here runs.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from operon.agent.backends.model_adapter.registry import (
    ModelRegistryError,
    resolve_profile,
)
from operon.agent.perception import fresh_look
from operon.agent.policy.trust_gate import resolve_permission_mode
from operon.agent.subtask_planner import PlannerConfigError, check_planner_config
from operon.agent.tools import TOOL_NAMES, enabled_tools
from operon.clients.anthropic import history_is_append_only
from operon.core.settings import (
    HELPER_MODELS,
    TASK_GUARDS,
    Settings,
    get_settings,
    server_settings_scope,
    task_setting_problem,
    task_settings_scope,
)
from operon.core.vault import list_secrets
from operon.models import task_model

logger = logging.getLogger(__name__)

STUCK_MODEL = "gemini-3.8-flash"  # what "Get help when stuck" turns on when the server names no model


@dataclass(frozen=True)
class Ability:
    name: str
    group: str
    label: str
    says: str
    costs_extra: bool = False


_SEEING, _ACTING, _ON_TRACK = "Seeing the screen", "Clicking and typing", "Staying on track"
_CHECKING, _FILES, _SIGNING = "Checking the result", "Files, web and commands", "Signing in"

ABILITIES: tuple[Ability, ...] = (
    Ability("structure_read", _SEEING, "Read buttons by name",
            "Get the list of buttons and fields, not only the picture."),
    Ability("zoom", _SEEING, "Zoom in", "Look closer when the screen is crowded.", True),
    Ability("settle_detect", _SEEING, "Wait for the screen to settle", "Hold on until the page stops moving."),
    Ability("change_note", _SEEING, "Notice what flashes by", "Catch messages that show up and vanish."),
    Ability("smart_capture", _SEEING, "Watch moving screens",
            "Send small pictures of a screen that is changing.", True),
    Ability("structure", _ACTING, "Click by name",
            "Press a button by its name. Also turns on Read buttons by name."),
    Ability("fresh_look", _ACTING, "Look again before clicking", "Skip the click if that spot has changed."),
    Ability("focus_guard", _ACTING, "Check the right window is open",
            "Look again if another program came to the front."),
    Ability("batch_hint", _ACTING, "Do several steps at once",
            "Tell the model it may click, type and press Enter in one go."),
    Ability("ask_user", _ON_TRACK, "Ask me questions", "Stop and ask when something is unclear."),
    Ability("running_plan", _ON_TRACK, "Keep a to-do list", "Write down what is done and what is next."),
    Ability("subtask_planner", _ON_TRACK, "Get a plan from Claude",
            "Claude splits the task into parts, one at a time.", True),
    Ability("stuck_model", _ON_TRACK, "Get help when stuck",
            "A stronger model takes over the step that went wrong.", True),
    Ability("loop_flag", _ON_TRACK, "Notice going in circles", "Tell the model when it is repeating itself."),
    Ability("lessons", _ON_TRACK, "Learn from failed tasks", "Keep a lesson for the next similar task.", True),
    Ability("done_check", _CHECKING, "Second look at the end",
            "Asks again, with the last screen, if the task is really done.", True),
    Ability("done_proof", _CHECKING, "Prove each part", "Point to the step behind each thing it says it did."),
    Ability("intent_check", _CHECKING, "Double-check risky steps", "Asks again if they fit what you wanted.", True),
    Ability("read_file", _FILES, "Read files", "Open text files and PDFs on this computer."),
    Ability("list_dir", _FILES, "Look in folders", "See which files a folder holds."),
    Ability("write_file", _FILES, "Write files", "Save new files and change old ones."),
    Ability("http_get", _FILES, "Fetch web pages", "Get a page's text without opening it on screen."),
    Ability("run_shell", _FILES, "Run commands", "Use this computer's command line."),
    Ability("task_files", _FILES, "Use my files or a folder", "Work with files you attach or one folder you pick."),
    Ability("browser_profile", _SIGNING, "Stay signed in", "Remember website sign-ins between tasks."),
    Ability("secrets", _SIGNING, "Use saved passwords",
            "Fill in passwords you saved with Operon's command line."),
)
_BY_NAME = {ability.name: ability for ability in ABILITIES}

_STRUCTURE = ("structure_read", "structure")
_GEMINI_ONLY = frozenset({*_STRUCTURE, *TOOL_NAMES, "zoom", "stuck_model", "task_files"})
_NO_EFFECT_ON_GUEST = frozenset({"settle_detect", "change_note", "smart_capture", "fresh_look", "focus_guard"})
_GUEST = "This task runs on another machine, which was set up without it."
_NEEDS_GEMINI_KEY = "Needs a Gemini key."


def current(base: Any) -> dict[str, bool]:
    """Every ability as ``base`` (settings) has it."""
    tools = enabled_tools("on" if base.tools is None else base.tools)
    values: dict[str, bool] = {}
    for ability in ABILITIES:
        name = ability.name
        if name in TOOL_NAMES:
            values[name] = name in tools
        elif name == "zoom":
            values[name] = base.zoom != "off"
        elif name == "stuck_model":
            values[name] = bool(base.stuck_model.strip())
        elif name == "structure_read":
            values[name] = base.structure or base.structure_read
        elif name == "fresh_look":  # "watch" never skips, so it is not on; old settings.json files hold a boolean
            values[name] = base.fresh_look in (fresh_look.ON, True)
        else:
            values[name] = bool(getattr(base, name))
    return values


def known(choice: Mapping[str, bool] | None) -> dict[str, bool] | None:
    """A saved choice without the names this version no longer has."""
    return None if choice is None else {name: on for name, on in choice.items() if name in _BY_NAME}


def own_choice(record: Any) -> dict[str, bool] | None:
    """What the task of a saved run or schedule (or a request) switched itself.

    One saved with every value and no record of what changed cannot say what was the task's own: only what narrows
    its power counts (an ability off, a guard on), and the rest follows the server."""
    choice = getattr(record, "abilities", None)
    if not isinstance(choice, dict):
        return None
    if getattr(record, "abilities_changed", choice) is None:  # a request has no such field
        choice = {name: on for name, on in choice.items() if on == (name in TASK_GUARDS)}
    return known(choice)


def resolve(choice: Mapping[str, bool], base: Settings) -> dict[str, bool]:
    """Every ability's value for a task that asks for ``choice``. A name not in the list is left out."""
    values = current(base)
    values.update({name: on for name, on in choice.items() if name in values})
    if choice.get("structure") is True:  # clicking by name reads the names too
        values["structure_read"] = True
    elif choice.get("structure_read") is False:
        values["structure"] = False
    return values


def changes(choice: Mapping[str, bool], base: Settings, mode: str) -> dict[str, Any]:
    """The settings a run with the saved ``choice`` has over ``base``; ``mode`` is its permission mode.

    The safety rules are applied again here, since the server's settings may have changed after the choice was
    saved: what would now be refused stays as the server has it."""
    now, values = current(base), resolve(choice, base)
    diff = {name: on for name, on in values.items() if now[name] != on}
    while True:  # an ability that stands on another is judged on what is left after the refusals, in any order
        made = _allowed(diff, values, now, base)
        after = base.model_copy(update=made)
        unmet = [name for name, on in diff.items() if on and not _stands(name, after, mode)]
        if not unmet:
            return made
        for name in unmet:
            del diff[name]


def _stands(name: str, after: Settings, mode: str) -> bool:
    """Whether what ``name``, switched on by the task, needs is there in ``after``, the settings the run will have."""
    if name == "run_shell":  # someone has to judge a command: the person, or the double check
        return after.trust_gate and (mode != "auto" or after.intent_check)
    if name == "task_files":
        has = current(after)
        return has["read_file"] and has["list_dir"]
    return True


def _allowed(
    diff: Mapping[str, bool], values: Mapping[str, bool], now: Mapping[str, bool], base: Settings,
) -> dict[str, Any]:
    """The settings for ``diff``, the abilities a run has otherwise than the server: what the scope would refuse
    (a guard switched off, a model with no price) is left out."""
    made: dict[str, Any] = {name: on for name, on in diff.items() if name not in _GEMINI_ONLY}
    if "task_files" in diff:
        made["task_files"] = diff["task_files"]
    if any(name in diff for name in _STRUCTURE):
        made["structure"] = values["structure"]
        made["structure_read"] = values["structure_read"]
    if "fresh_look" in diff:
        made["fresh_look"] = fresh_look.ON if diff["fresh_look"] else fresh_look.OFF
    if "zoom" in diff:
        made["zoom"] = "dense" if diff["zoom"] else "off"
    if "stuck_model" in diff:
        made["stuck_model"] = STUCK_MODEL if diff["stuck_model"] else ""
    if any(name in diff for name in TOOL_NAMES):
        after = {**now, **diff}
        made["tools"] = ",".join(name for name in TOOL_NAMES if after[name])
    return {name: value for name, value in made.items() if not task_setting_problem(base, {name: value})}


@dataclass(frozen=True)
class _Where:
    """What says whether an ability can be switched for one task."""

    environment: str
    model: str | None
    mode: str
    on_host: bool  # False: a desktop guest, OSWorld or WAA
    base: Settings


def _server_model_is_append_only(base: Settings, environment: str) -> bool:
    """Whether ``environment`` uses the server's model profile and its model gets no extra pictures, because its
    history may only be added to (KAN-539)."""
    backend = base.desktop_backend if environment == "desktop" else base.browser_backend
    if backend != "model" or not base.model_profile:
        return False
    try:
        profile = resolve_profile(base.model_profile)
    except ModelRegistryError:  # starting a run says what is wrong with it
        return False
    return profile.adapter == "claude_native" and history_is_append_only(profile.model)


def _no_effect(name: str, where: _Where) -> str | None:
    """Why ``name`` does nothing for this task's environment and model, on or off, or None."""
    base, environment = where.base, where.environment
    if environment == "desktop" and not where.on_host and name in _NO_EFFECT_ON_GUEST:
        return "Does nothing for a task on another machine."
    if name == "browser_profile" and environment != "browser":
        return "Only when Operon works in a browser."
    if name == "focus_guard" and not (environment == "desktop" and sys.platform == "win32"):
        return "Only when Operon works on your Windows desktop."
    default = task_model.default_model(environment)
    model = where.model or default
    provider = task_model.provider_of(environment, model) if default and model else None
    if name in _GEMINI_ONLY and provider != "gemini":
        return "Needs a Gemini model."
    if name in _STRUCTURE and environment == "desktop" and sys.platform == "darwin":
        return "Browser, Windows or Linux desktop only."
    small = max(base.browser_width, base.browser_height) < base.zoom_min_side
    if name == "zoom" and environment == "browser" and small and base.zoom != "always":
        return f"Only on screens {base.zoom_min_side} pixels or wider. The hidden browser is smaller."
    if name == "smart_capture" and provider == "anthropic":  # a picked Claude gets no extra pictures (KAN-626)
        return "Not with a Claude model."
    if name == "smart_capture" and where.model is None and _server_model_is_append_only(base, environment):
        return "Not with a Claude 5.6 model."
    if name == "batch_hint" and provider == "openai":
        return "Not with a GPT model."
    if name == "stuck_model" and model == (base.stuck_model.strip() or STUCK_MODEL):
        return "The task already runs on that model."
    return None


def _why_not(name: str, on: bool, where: _Where) -> str | None:
    """Why a task cannot turn ``name`` to ``on`` where the server has it the other way, or None."""
    base, guest = where.base, where.environment == "desktop" and not where.on_host
    if guest and name in _NO_EFFECT_ON_GUEST or name in ("browser_profile", "focus_guard"):
        if why := _no_effect(name, where):
            return why
    if name == "browser_profile":
        return "Turned off in Operon's settings." if on else None
    if not on:
        return "Turned on for every task on this computer." if name in TASK_GUARDS else None
    if guest:
        return _GUEST
    if why := _no_effect(name, where):
        return why
    if name == "subtask_planner":
        try:
            check_planner_config(base)
        except PlannerConfigError:
            return "Needs a Claude key on the computer that runs Operon."
    if name in HELPER_MODELS and task_setting_problem(base, {name: True}):
        model = getattr(base, HELPER_MODELS[name][1])
        return f"Operon has no price for the model {model!r}, so a dollar limit could not count it."
    if name in ("lessons", "done_check", "intent_check") and not task_model.key_present("gemini"):
        return _NEEDS_GEMINI_KEY
    if name in ("intent_check", "run_shell", "secrets") and not base.trust_gate:
        return "Needs the safety checks (the trust gate), which are off on this computer."
    if name == "intent_check" and where.mode != "auto":
        return "Only when Ask me is set to Never. It is in Options."
    if name == "secrets" and not list_secrets():
        return "No saved passwords yet (save one with operon secrets)."
    return None


def refusal(
    choice: Mapping[str, bool], *, environment: str, model: str | None, mode: str, on_host: bool,
) -> str | None:
    """Why a task must not start with ``choice``, in plain words, or None. Only what differs from the server's
    setting is judged. Call it outside any task's own settings."""
    unknown = sorted(set(choice) - set(_BY_NAME))
    if unknown:
        return f"Operon has no ability called {unknown[0][:40]!r}."
    base = get_settings()
    now, wanted = current(base), resolve(choice, base)
    where = _Where(environment, model, mode, on_host, base)
    for name, on in wanted.items():
        if on != now[name] and (why := _why_not(name, on, where)):
            return f'"{_BY_NAME[name].label}" cannot be {"turned on" if on else "turned off"} for this task. {why}'
    if wanted["run_shell"] and not now["run_shell"] and mode == "auto" and not wanted["intent_check"]:
        return 'With "Ask me" on Never, "Run commands" also needs "Double-check risky steps" on.'
    if wanted["task_files"] and not now["task_files"] and not (wanted["read_file"] and wanted["list_dir"]):
        return '"Use my files or a folder" needs "Read files" and "Look in folders" on.'
    return None


def usable(
    choice: Mapping[str, bool], *, environment: str, model: str | None, mode: str, on_host: bool,
) -> dict[str, bool]:
    """An inherited ``choice`` without the changes this task cannot have (the list's grey rows): a follow-up has
    no list to put them right in. "Double-check risky steps" chosen for a task with "Ask me" on Never is kept, so
    ``refusal`` stops the follow-up rather than run it unchecked."""
    base = get_settings()
    now = current(base)
    where = _Where(environment, model, mode, on_host, base)
    kept = {
        name: on for name, on in choice.items()
        if name in now and (
            on == now[name]
            or name == "intent_check" and on and mode == "auto"
            or not (_why_not(name, on, where) or _no_effect(name, where)))
    }
    wanted = resolve(kept, base)
    if wanted["run_shell"] and not now["run_shell"] and mode == "auto" and not wanted["intent_check"]:
        kept.pop("run_shell")
    if wanted["task_files"] and not now["task_files"] and not (wanted["read_file"] and wanted["list_dir"]):
        kept.pop("task_files")
    return kept


def repeated(
    values: Mapping[str, bool | None], *, environment: str, model: str | None, mode: str, on_host: bool,
) -> tuple[dict[str, bool], dict[str, bool]]:
    """An earlier run's ``recorded`` values as a task started now can have them (KAN-640): the choice to start
    it with, and what of them it cannot have. A value that was not recorded is in neither."""
    had = {name: on for name, on in values.items() if on is not None}
    kept = usable(had, environment=environment, model=model, mode=mode, on_host=on_host)
    base = get_settings()
    now = current(base)
    where = _Where(environment, model, mode, on_host, base)
    lost = {}
    for name, on in had.items():
        idle = _no_effect(name, where) is not None
        if on and idle or name not in kept and on != now[name] and (on or not idle):
            lost[name] = on
    return kept, lost


def options(*, environment: str, model: str | None, mode: str, on_host: bool) -> list[dict[str, Any]]:
    """The list the page shows: each ability, the server's setting, and whether a task can change it."""
    base = get_settings()
    now = current(base)
    where = _Where(environment, model, mode, on_host, base)
    rows = []
    for ability in ABILITIES:
        name, on = ability.name, now[ability.name]
        why = _why_not(name, not on, where) or _no_effect(name, where)
        locked = name in TASK_GUARDS and on
        note = None
        if why is None and not on:
            if name == "run_shell" and mode == "auto" and not now["intent_check"]:
                note = 'With "Ask me" on Never, it also needs "Double-check risky steps".'
            elif name == "task_files" and not (now["read_file"] and now["list_dir"]):
                note = 'Also needs "Read files" and "Look in folders".'
            elif name == "zoom" and environment == "desktop" and base.zoom != "always":
                note = f"Only on screens {base.zoom_min_side} pixels or wider."
        rows.append({
            "id": name, "group": ability.group, "name": ability.label, "says": ability.says, "on": on,
            "available": why is None, "why_not": why, "note": note,
            "costs_extra": ability.costs_extra, "locked": locked,
        })
    return rows


@contextmanager
def choice_scope(choice: Mapping[str, bool] | None, permission_mode: str | None) -> Iterator[None]:
    """Inside, ``get_settings()`` is what a run with ``choice`` has. Without a choice it changes nothing."""
    if not choice:
        yield
        return
    with server_settings_scope():
        made = changes(choice, get_settings(), resolve_permission_mode(permission_mode).value)
        with task_settings_scope(made):
            yield


def run_scope(record: Any):
    """``choice_scope`` for a run's saved record (or a request) that may hold no choice."""
    return choice_scope(own_choice(record), getattr(record, "permission_mode", None))


def changed(choice: Mapping[str, bool]) -> dict[str, bool]:
    """What ``choice`` has different from the server's settings."""
    with server_settings_scope():
        now = current(get_settings())
    return {name: on for name, on in choice.items() if name in now and now[name] != on}


def named(picked: Mapping[str, bool]) -> list[dict[str, Any]]:
    """``{name: on}`` in the list's order, with each id and the name a person reads."""
    return [{"id": a.name, "name": a.label, "on": picked[a.name]} for a in ABILITIES if a.name in picked]


def counts(
    choice: Mapping[str, bool], *, environment: str, model: str | None, mode: str | None, on_host: bool,
) -> tuple[int, int]:
    """How many abilities a task saved with ``choice`` would have on if it started now, and how many of them
    differ from the server's settings."""
    with server_settings_scope():
        now = current(get_settings())
        with choice_scope(choice, mode):
            seen = get_settings()
            values = current(seen)
    where = _Where(environment, model, "", on_host, seen)
    on = sum(values[a.name] and _no_effect(a.name, where) is None for a in ABILITIES)
    return on, sum(values[name] != now[name] for name in now)


def _as_saved(saved: Mapping[str, Any], base: Settings) -> Settings:
    """``base`` with what a run's ``settings.json`` holds laid over it."""
    return base.model_copy(update={field: saved[env] for field, env in base.env_names().items() if env in saved})


def recorded(
    saved: Mapping[str, Any], choice: Mapping[str, bool] | None, *,
    environment: str, model: str | None, on_host: bool,
) -> dict[str, bool | None]:
    """What a run had on, by id (KAN-640): from its ``settings.json``, which holds what really ran (a safety rule
    may have dropped part of the choice), else from its saved ``choice``; None when neither says, never today's
    setting. One that does nothing for its environment and model was off."""
    base = get_settings()
    seen = _as_saved(saved, base)
    on, names = current(seen), base.env_names()
    where = _Where(environment, model, "", on_host, seen)
    choice = choice or {}
    values: dict[str, bool | None] = {}
    for ability in ABILITIES:
        name = ability.name
        if name in TOOL_NAMES:
            fields: tuple[str, ...] = ("tools",)
        elif name == "structure_read":
            fields = ("structure", "structure_read")
        else:
            fields = (name,)
        if _no_effect(name, where) is not None:
            values[name] = False
        elif all(names[field] in saved for field in fields):
            values[name] = on[name]
        else:
            values[name] = choice.get(name)
    return values


def used(saved: Mapping[str, Any], *, environment: str, model: str | None, on_host: bool) -> list[str]:
    """The names of the abilities a run had on, read from its ``settings.json``; one that does nothing for its
    environment and model is left out, as on the list."""
    seen = _as_saved(saved, get_settings())
    where = _Where(environment, model, "", on_host, seen)
    on = current(seen)
    return [a.label for a in ABILITIES if on[a.name] and _no_effect(a.name, where) is None]
