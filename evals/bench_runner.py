"""What the benchmark runners share (KAN-403): ``evals.osworld`` and ``evals.waa`` are thin adapters over this.
``evals.mind2web`` builds its environment here too, and ``evals.grounding`` reads the model constants.

It holds the model settings every runner passes to ``operon run``, the readers of a run folder, one task
(``run_one``), the shared command line flags and the cost-capped, report-saving loop (``run_suite``).
It runs on Python 3.9 too (WAA's container), imports no ``operon`` and nothing third-party at module level.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

from evals.failure_cause import (
    NO_RUN_BEFORE_LIMIT,
    bench_cause,
    broke_off,
    by_cause,
    no_score,
    no_score_line,
    not_the_models_cause,
    run_cause,
)

# The OSWorld allow-lists come from osworld_models.json, generated from models.yaml (the one catalog of model ids,
# prices and labels, KAN-377) by `python -m operon.models.catalog --write`. This file runs without Operon and
# PyYAML, so it reads the JSON only. To add a model, edit models.yaml and run that command.
_MODELS = json.loads(Path(__file__).with_name("osworld_models.json").read_text(encoding="utf-8"))
# The registry profiles (KAN-168) an OSWorld run may use besides Gemini, with the names runs carry in chat.
# The one allow-list: bench_batch.py reads it from here.
MODEL_LABELS: dict[str, str] = dict(_MODELS["profiles"])
# The Gemini models a run without --model may use (KAN-361), set through OPERON_DESKTOP_MODEL. Default first.
DEFAULT_GEMINI_MODEL: str = _MODELS["default_gemini"]
# Operon's own defaults for the done check (KAN-373) and the intent check (KAN-407); tests/evals pins them to Settings.
DONE_CHECK_MODEL = "gemini-3.5-flash-lite"
INTENT_CHECK_MODEL = "gemini-3.5-flash-lite"  # KAN-407: Operon's own default, never the runner's
LESSON_MODEL = "gemini-3.5-flash-lite"  # KAN-572: Operon's own default
SUBTASK_PLANNER_MODEL = "claude-haiku-5-5"  # KAN-396: Operon's own default, never the runner's
# KAN-516: the planner models OSWorld's --planner may name (Operon takes a priced Claude model only).
PLANNER_MODELS: dict[str, str] = {k: v for k, v in MODEL_LABELS.items() if k.startswith("claude")}
GEMINI_API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
ANTHROPIC_API_BASE_URL = "https://api.anthropic.com/v1/messages"
GEMINI_MODELS: dict[str, str] = dict(_MODELS["gemini"])
# Old Gemini ids Google now serves as another model (KAN-510).
GEMINI_ALIASES: dict[str, str] = dict(_MODELS["gemini_aliases"])
# A Gemini run is named after its model, the default too (KAN-546): a plain "Gemini" meant another model before.
GEMINI_LABELS = dict(GEMINI_MODELS)
# What "operon run" imports only when it runs: each benchmark's machine loads it once before anything is paid for.
# The setup scripts under scripts/ name the same modules (tests/evals/test_waa.py keeps them in step).
OPERON_IMPORTS = ("import operon.cli, operon.api.frontdoor, operon.api.run_usage, operon.environments.osworld, "
                  "operon.executor.tools")
# Ends the error of a run that broke off: what operon printed is in the task log, not in the error.
SEE_TASK_LOG = "see the task log"
RUN_ID_RE = re.compile(r"Run ([0-9a-f]{8}-[0-9a-f-]{27}|[0-9a-f]{8,}) started")


# The first words of a step prompt file when the backend made no model call (replayed approved calls).
NO_MODEL_CALL = "No model call"

# Settings every benchmark runner sets for its ``operon run``, whatever the shell holds: a new runner setting is
# one entry here. KAN-373: the done check keeps Operon's own model default. KAN-401: the registry
# file and the model endpoints too, so a hand-started run never sends a key to an endpoint or reads a registry its
# label does not name. KAN-407: a paid benchmark never makes the intent check's extra call, and never inherits the
# shell's setting of it. KAN-276: tools and structure are off unless a runner's hybrid switch turns them on.
# KAN-396: nor does it take the shell's choice of the planner model; it runs only when OSWorld's --planner asks (KAN-516).
# KAN-516: the running plan is off the same way (--running-plan turns it on).
# KAN-395: the short context changes what the model is sent and no label says so, so it is never inherited.
# KAN-524: nor is the give-up line; only evals.osworld_full turns it on.
# KAN-572: no lesson is written or read, so one task never helps or misleads the next.
# KAN-417: nor does a task go to Vertex AI (the shell's Google project and credentials), or take the shell's change
# note, batch hint, loop flag or screenshot limit.
SHARED_SETTINGS: dict[str, str] = {
    "PYTHONUNBUFFERED": "1",
    "OPERON_AUTO_CONFIRM": "on",
    "OPERON_DONE_CHECK_MODEL": DONE_CHECK_MODEL,
    "OPERON_INTENT_CHECK": "off",
    "OPERON_INTENT_CHECK_MODEL": INTENT_CHECK_MODEL,
    "OPERON_TRUST_CATEGORIES": "off",  # KAN-551: on by default; set, never inherited (run_room_live turns it on)
    "OPERON_LESSONS": "off",
    "OPERON_LESSON_MODEL": LESSON_MODEL,
    "OPERON_SUBTASK_PLANNER": "off",
    "OPERON_SUBTASK_PLANNER_MODEL": SUBTASK_PLANNER_MODEL,
    "OPERON_MODEL_REGISTRY": "",
    "GEMINI_API_BASE_URL": GEMINI_API_BASE_URL,
    "ANTHROPIC_API_BASE_URL": ANTHROPIC_API_BASE_URL,
    "OPENAI_API_BASE_URL": "",
    "OPERON_TOOLS": "off",
    "OPERON_STRUCTURE": "off",
    "OPERON_STRUCTURE_READ": "off",
    "OPERON_SHORT_CONTEXT": "off",
    "OPERON_RUNNING_PLAN": "off",
    "OPERON_GIVE_UP_LINE": "off",
    "OPERON_DONE_PROOF": "off",  # KAN-541: it changes the prompt and how a run ends; --done-proof turns it on
    "OPERON_EXACT_TASK": "off",  # KAN-671: it changes the prompt; --exact-task turns it on
    "OPERON_STUCK_MODEL": "",  # KAN-574: no step goes to a model the label does not name
    "OPERON_ASK_USER": "off",  # KAN-575: nobody can answer a benchmark's question
    "OPERON_WAIT_BEFORE_GIVING_UP": "off",  # KAN-634: nobody can help a benchmark, and its give-up is its result
    "OPERON_BROWSER_PROFILE": "off",  # KAN-573: no task starts with the sign-ins another one left
    # KAN-496: no run records its traffic or sends headers to sites unless its own runner asks.
    "OPERON_BROWSER_HAR_DIR": "",
    "OPERON_BROWSER_EXTRA_HEADERS": "",
    # KAN-550: a benchmark has its own cost cap, step limit and timeout; a normal task's limits are off.
    "OPERON_MAX_TASK_USD": "0",
    "OPERON_MAX_TASK_MINUTES": "0",
    "OPERON_MAX_STEP_SECONDS": "0",
    "OPERON_USE_VERTEX": "off",
    "OPERON_CHANGE_NOTE": "off",
    "OPERON_UNCHANGED_NOTE": "off",
    "OPERON_BATCH_HINT": "off",
    "OPERON_LOOP_FLAG": "off",
    # KAN-537: counts what the stale-click check would skip, for the default decision. It never stops an
    # action and makes no model call.
    "OPERON_FRESH_LOOK": "watch",
    "OPERON_KEEP_SCREENSHOTS": "0",
    # KAN-638: nor the thinking levels, zoom or the other model settings: each is Operon's own default.
    "OPERON_DESKTOP_THINKING": "low",
    "OPERON_BROWSER_THINKING": "low",
    "OPERON_ZOOM": "dense",
    "OPERON_ZOOM_MIN_SIDE": "2000",
    "OPERON_ZOOM_FACTOR": "2.0",
    "OPERON_CLAUDE_ZOOM": "off",
    "OPERON_SMART_CAPTURE": "off",
    "OPERON_GEMINI_SAFETY": "default",
    "OPERON_SETTLE_DETECT": "off",
    "OPERON_CLICK_TEXT": "off",
    "OPERON_SECRETS": "off",  # KAN-638: its hint sends the model the names of this machine's stored secrets
}
# What differs by kind of run: the names of the backend and model settings, and the desktop-only file roots.
_KIND_PREFIX = {"desktop": "OPERON_DESKTOP", "browser": "OPERON_BROWSER"}
_KIND_SETTINGS: dict[str, dict[str, str]] = {"desktop": {"OPERON_ALLOWED_FILE_ROOTS": ""},
                                             # KAN-356: benchmarks and dry runs serve sites on 127.0.0.1
                                             # (Mind2Web, on public sites, turns it off again).
                                             "browser": {"OPERON_BROWSER_ALLOW_PRIVATE": "true",
                                                         "BROWSER_WIDTH": "1920", "BROWSER_HEIGHT": "1080"}}


def use_shared_settings() -> None:
    """``SHARED_SETTINGS`` for a runner that calls the model in its own process (KAN-638)."""
    os.environ.update(SHARED_SETTINGS)


# Saved and printed error texts (KAN-504): the masker matches whole values, so the text is masked before it is cut.
_WITHHELD = "(withheld: the secrets could not be read to mask this text)"  # secret_text.WITHHELD; a test checks it
# Operon's secret settings (core.settings.SECRET_VARIABLES; a test checks it), for a runner without Operon.
_MASKED_SETTINGS = (
    "ANTHROPIC_API_KEY", "API_KEYS", "GEMINI_API_KEY", "GOOGLE_API_KEY", "HITL_WEBHOOK_URL", "OPENAI_API_KEY",
    "OPENWEIGHT_API_KEY", "OPERON_BROWSER_EXTRA_HEADERS", "OPERON_PHONE_NOTIFY_URL",
)


def _secret_text() -> Any:
    """``operon.core.secret_text``, or None. The dashboard import job has no Operon install (only the database driver),
    but that module imports only the standard library at load time, so it is loaded by file path when the package is
    not importable."""
    try:
        from operon.core import secret_text
    except ImportError:
        import importlib.util

        path = Path(__file__).resolve().parents[1] / "src" / "operon" / "core" / "secret_text.py"
        spec = importlib.util.spec_from_file_location("_operon_secret_text", path)
        if spec is None or spec.loader is None:
            return None
        try:
            secret_text = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(secret_text)
        except (OSError, ImportError, SyntaxError):
            return None
    return secret_text


def _environ_values() -> list[str]:
    """The masked settings' values in this process, also stripped and as comma-separated parts, and each extra
    browser header's value on its own."""
    values: list[str] = []
    for name in _MASKED_SETTINGS:
        if raw := os.environ.get(name, ""):
            values.append(raw)
            parts = (raw.strip(), *(part.strip() for part in raw.split(",")))
            values += [part for part in parts if part != raw and len(part) >= 6]  # a short part masks ordinary text
    # The headers are a JSON object; as core.secret_text does, mask each value, decoded (KAN-496).
    headers: Any = None
    with contextlib.suppress(ValueError, RecursionError):  # not JSON: only the raw value and its parts
        headers = json.loads(os.environ.get("OPERON_BROWSER_EXTRA_HEADERS", ""))
    if isinstance(headers, dict):
        for value in headers.values():
            if isinstance(value, str):
                values += [form for form in (value, value.strip()) if len(form) >= 6]
    return values


def _masked(text: str) -> str:
    try:
        from operon.core.secret_text import saved_text
    except ImportError:
        module = _secret_text()
        if module is None:
            return _WITHHELD
        return str(module.clean_text(text, module.build_needles(_environ_values())))
    return saved_text(text)


def cut_text(text: str, limit: int, *, tail: bool = False) -> str:
    """The first ``limit`` characters (the last, with ``tail``) of ``text`` after ALL of it is masked: stored and
    configured secrets and secret shapes. Never raises; if it cannot be masked, it is withheld."""
    try:
        masked = _masked(text)
    except Exception:  # fail closed: callers are except handlers, and the raw text must not get out
        masked = _WITHHELD
    return masked[-limit:] if tail else masked[:limit]


def message_text(exc: BaseException) -> str:
    """The whole message of ``exc``, masked, without the type name. Never raises."""
    try:
        text = str(exc)
    except Exception:  # an exception whose str() raises
        return _WITHHELD
    return cut_text(text, sys.maxsize)


def error_text(exc: BaseException, limit: int = 300) -> str:
    """``"TypeName: message"`` masked and cut to ``limit``. The type name stays when the message is withheld."""
    return f"{type(exc).__name__}: {message_text(exc)[:limit]}"[:limit]


def current_gemini_model(name: str) -> str:
    """The model a run asking for ``name`` really gets (KAN-510). Every runner applies it where it reads its model
    argument, so the environment, the report's model id and label, and the default-model checks name that model."""
    return GEMINI_ALIASES.get(name, name)


def planning_settings(running_plan: bool, planner: str, done_proof: bool = False) -> dict[str, str]:
    """OSWorld's planning switches (KAN-516) and free proof check (KAN-541) as settings that win over the shared ones;
    empty when all are off. ``planner`` is a PLANNER_MODELS id."""
    settings = {"OPERON_RUNNING_PLAN": "on"} if running_plan else {}
    if done_proof:
        settings["OPERON_DONE_PROOF"] = "on"
    if planner:
        settings |= {"OPERON_SUBTASK_PLANNER": "on", "OPERON_SUBTASK_PLANNER_MODEL": planner}
    return settings


def stand_in_urls(url: str) -> dict[str, str]:
    """The three model endpoints pointed at a local stand-in at ``url`` (the Run room dry run, KAN-603)."""
    return {"GEMINI_API_BASE_URL": f"{url}/v1beta/models", "ANTHROPIC_API_BASE_URL": f"{url}/v1/messages",
            "OPENAI_API_BASE_URL": f"{url}/v1/responses"}


def benchmark_env(kind: str, *, extra: dict[str, str], runs_root: str | None, model: str, gemini_model: str,
                  done_check: bool, gemini_base_url: str = "") -> dict[str, str]:
    """The environment of one ``operon run``; ``kind`` is "desktop" or "browser". Every model setting is set, never
    inherited (KAN-361): ``model`` (a registry profile; empty is Gemini) selects the model backend (KAN-168), and a
    Gemini run forces computer_use and an empty profile. ``gemini_model`` empty is the default model.
    ``gemini_base_url`` empty is Google's endpoint. ``extra`` is the runner's own settings and wins."""
    prefix = _KIND_PREFIX[kind]
    chosen = current_gemini_model(gemini_model) or DEFAULT_GEMINI_MODEL
    env = {**os.environ, **({"OPERON_RUNS_ROOT": runs_root} if runs_root else {}),
           **SHARED_SETTINGS, **_KIND_SETTINGS[kind],
           f"{prefix}_BACKEND": "model" if model else "computer_use",
           f"{prefix}_MODEL": chosen,
           "OPERON_MODEL_PROFILE": model,
           "GEMINI_MODEL": chosen,
           # KAN-208: set either way, so a run never inherits the runner's own setting of the done check.
           "OPERON_DONE_CHECK": "on" if done_check else "off"}
    if gemini_base_url:
        env["GEMINI_API_BASE_URL"] = gemini_base_url
    env.update(extra)
    return env


# OSWorld's own words to its agents (mm_agents/prompts.py:18 at OSWorld 61d031b).
PASSWORD_LINE = "My computer's password is '{CLIENT_PASSWORD}', feel free to use it when you need sudo rights."


@dataclass(frozen=True)
class BenchSpec:
    """What tells one desktop benchmark from another."""

    prog: str  # "python -m evals.<prog>", and the prefix of the report file and of the runs and logs folders
    benchmark: str  # the report's "benchmark"
    title: str  # the name in the report's label
    environment: str  # OPERON_ENVIRONMENT, and --env of "operon run"
    url_var: str  # the setting that holds the task VM's address
    platform: str  # OPERON_DESKTOP_PLATFORM
    desktop_min_bytes: int  # the smallest screenshot that counts as a drawn desktop
    hybrid: bool  # has --hybrid, and "hybrid" in its report
    none_reset_is_error: bool  # reset returning None means it failed
    planning: bool = False  # has --running-plan, --planner and --done-proof, and their three fields in its report
    exact_task: bool = False  # has --exact-task, and "exact_task" in its report
    client_password: str = ""  # the task VM's public password: the task ends with PASSWORD_LINE, "password_line" in the report


def operon_command(spec: BenchSpec, instruction: str, max_steps: int, python: str | None = None) -> list[str]:
    if spec.client_password:
        instruction += "\n" + PASSWORD_LINE.format(CLIENT_PASSWORD=spec.client_password)
    return [python or sys.executable, "-m", "operon.cli", "run", "--desktop", "--env", spec.environment,
            "--mode", "auto", "--max-steps", str(max_steps), instruction]


def desktop_env(spec: BenchSpec, url: str, runs_root: str | None = None, model: str = "", done_check: bool = False,
                gemini_model: str = "", extra: dict[str, str] | None = None,
                gemini_base_url: str = "") -> dict[str, str]:
    """``benchmark_env`` for a desktop benchmark on the task VM at ``url``."""
    return benchmark_env("desktop", runs_root=runs_root, model=model, gemini_model=gemini_model, done_check=done_check,
                         gemini_base_url=gemini_base_url,
                         extra={"OPERON_ENVIRONMENT": spec.environment, spec.url_var: url,
                                "OPERON_DESKTOP_PLATFORM": spec.platform, **(extra or {})})


def parse_run_id(output: str) -> str | None:
    match = RUN_ID_RE.search(output)
    return match.group(1) if match else None


def run_cost(run_id: str | None, runs_root: str | Path | None = None) -> float:
    """USD of the model calls a run saved (``step_*/*_usage.json``, ``planner_usage.json``).

    Reads the files directly so this runner needs no Operon import: OSWorld's own
    dependencies (torch pins) and Operon (Python 3.14) may live in different Pythons."""
    if not run_id or runs_root is None:
        return 0.0
    run_dir = Path(runs_root) / run_id
    files = sorted(run_dir.glob("step_*/*_usage.json")) + [run_dir / "planner_usage.json"]
    total = 0.0
    for path in files:
        try:
            total += float(json.loads(path.read_text(encoding="utf-8")).get("estimated_cost_usd") or 0.0)
        except (OSError, ValueError, AttributeError):
            continue
    return total


COST_NOT_RECORDED = "cost not recorded"


def is_unpriced(row: dict[str, Any]) -> bool:
    """Whether a result row's ``cost_usd`` leaves out calls with no known price (KAN-608). The number stays what is
    known, for caps and totals; where a row's cost is shown or stored, it is unknown. The judge's unpriced calls
    (``judge_unpriced_calls``, counted in ``unpriced_calls``) are not part of ``cost_usd``."""
    usage = row.get("usage")
    return bool(row.get("unpriced_model")
                or (_amount(row.get("unpriced_calls")) or 0) > (_amount(row.get("judge_unpriced_calls")) or 0)
                or (isinstance(usage, dict) and _amount(usage.get("unpriced_calls"))))


def cost_text(row: dict[str, Any], digits: int = 3) -> str:
    """A result row's cost as it is printed: never $0 for a cost that is not known."""
    known = row.get("cost_usd") or 0.0
    return COST_NOT_RECORDED if is_unpriced(row) else f"${known:.{digits}f}"


def require_price(model: str, what: str = "model") -> None:
    """Stop before any paid call when Operon has no price for ``model``: its calls would count as $0 (KAN-513)."""
    from operon.models.catalog import catalog
    from operon.models.usage import price_date

    if catalog().price("gemini", model.strip().lower(), price_date()) is None:
        sys.exit(f"No price for {what} {model!r}: its calls would count as $0 and the cost cap could not stop "
                 "the run. Nothing ran.")


def known_cost_text(known: float, missing: int, digits: int = 4, noun: str = "task") -> str:
    """A total as it is printed: the plain figure, or with the gap said when ``missing`` rows have no recorded cost."""
    if not missing:
        return f"${known:.{digits}f}"
    owners = f"{noun}'s" if missing == 1 else f"{noun}s'"
    return f"${known:.{digits}f} known, {missing} {owners} cost not recorded"


def total_cost_text(rows: Iterable[dict[str, Any]], known: float, digits: int = 4, noun: str = "task") -> str:
    """``known_cost_text`` for a total over result ``rows`` (KAN-513)."""
    return known_cost_text(known, sum(map(is_unpriced, rows)), digits, noun)


def unpriced_summary(rows: Iterable[dict[str, Any]]) -> dict[str, int]:
    """A summary's gap key: ``tasks_without_cost``, only when some row's cost is not recorded (KAN-513)."""
    missing = sum(map(is_unpriced, rows))
    return {"tasks_without_cost": missing} if missing else {}


# KAN-521: every cost number of a run, saved per task for later use. One bucket per run, per model and per kind of call.
# ``output_tokens`` excludes thinking: ``thoughts_tokens`` is kept apart (the dashboard's output columns add them).
# ``input_tokens`` is as the provider reports it (Gemini and OpenAI count cache reads in it, Anthropic does not).
# A token field that no call reported is None, never 0; such a call is counted in ``calls_without_tokens``.
# ``calls`` counts billed requests: a usage file's ``request_count``. A file without one (an older Operon) may hold
# several, so it counts as 1 and once in ``calls_without_count``: ``calls`` is then at least that many.
USAGE_KINDS = ("acting", "done_check", "intent_check", "planner", "other")
USAGE_TOKEN_SOURCES = {"input_tokens": "input_tokens", "output_tokens": "output_tokens",
                       "thoughts_tokens": "thoughts_tokens", "cache_read_tokens": "cache_read_input_tokens",
                       "cache_write_tokens": "cache_creation_input_tokens"}
USAGE_COUNTS = ("calls", "unpriced_calls", "calls_without_tokens", "calls_without_count")
_ACTING_FILES = ("computer_use_usage.json", "model_usage.json", "combined_usage.json", "perception_usage.json",
                 "policy_usage.json")
PRICE_FIELDS = ("input", "output", "cache_read", "cache_write")
MAX_USAGE_MODELS = 16  # a report is data: no more model names than this are kept, the rest are "other"
_MODEL_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,79}")
# Prices per million tokens, generated from models.yaml like osworld_models.json (python -m operon.models.catalog --write).
PRICES_FILE = Path(__file__).with_name("model_prices.json")


def _amount(value: Any) -> float | None:
    """A finite number from 0 up, else None (unknown)."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    return value if 0 <= value <= 1e15 else None  # NaN and infinity fail the comparison


def _model_key(name: Any) -> str:
    return name if isinstance(name, str) and _MODEL_ID_RE.fullmatch(name) else "other"


# KAN-543: a model call that may have been billed and returned no usage. ``lost_calls`` is in a bucket or a row only
# when its run recorded it, so a missing field means "not recorded", never 0.
RETRY_OUTCOMES = ("lost", "no usage", "refused", "cut_off", "unusable")
MAX_RETRY_ROWS = 50
_RETRY_AT_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")
_RETRY_REASON_RE = re.compile(r"[A-Za-z0-9_ ]{1,60}")


def clean_retries(value: Any) -> list[dict[str, Any]]:
    """The attempts that gave no answer, rebuilt from known keys and plain values (at most ``MAX_RETRY_ROWS``)."""
    rows: list[dict[str, Any]] = []
    for item in value if isinstance(value, list) else []:
        if len(rows) >= MAX_RETRY_ROWS:
            break
        if not isinstance(item, dict) or item.get("outcome") not in RETRY_OUTCOMES:
            continue
        at, reason, step = item.get("at"), item.get("reason"), _amount(item.get("step"))
        rows.append({"step": None if step is None else int(step),
                     "at": at if isinstance(at, str) and _RETRY_AT_RE.fullmatch(at) else None,
                     "waited_s": _amount(item.get("waited_s")),
                     "reason": reason if isinstance(reason, str) and _RETRY_REASON_RE.fullmatch(reason) else None,
                     "outcome": item["outcome"]})
    return rows


def clean_lost(row: dict[str, Any]) -> dict[str, Any]:
    """The lost-call fields a report's row has, cleaned; a field it lacks stays absent."""
    clean: dict[str, Any] = {}
    if (count := _amount(row.get("lost_calls"))) is not None:
        clean["lost_calls"] = int(count)
    if "lost_call_max_usd" in row:
        clean["lost_call_max_usd"] = _amount(row["lost_call_max_usd"])
    if "model_retries" in row:
        clean["model_retries"] = clean_retries(row["model_retries"])
    return clean


def run_lost(runs_root: str | Path | None, *run_ids: str | None) -> dict[str, Any]:
    """A task row's ``lost_calls``, ``lost_call_max_usd`` and ``model_retries``, from the usage and ``*_retries.json``
    files of its runs; empty when nothing recorded them. Import-free, like ``run_cost``."""
    count, most, retries, recorded = 0, None, [], False
    for run_id in run_ids:
        if not run_id or runs_root is None:
            continue
        run_dir = Path(runs_root) / run_id
        for path in sorted(run_dir.glob("step_*/*_usage.json")) + [run_dir / "planner_usage.json"]:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                lost, cost = _amount(payload.get("lost_calls")), _amount(payload.get("lost_call_max_usd"))
            except (OSError, ValueError, AttributeError):
                continue
            if lost is not None:
                recorded, count = True, count + int(lost)
            if cost is not None:
                most = (most or 0.0) + cost
        for path in sorted(run_dir.glob("step_*/*_retries.json"),
                           key=lambda p: (len(p.parent.name), p.parent.name)):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                step = payload.get("step")
                rows = [{**r, "step": step} for r in payload["retries"] if isinstance(r, dict)]
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
            recorded = True
            retries.extend(rows)
    if not recorded:
        return {}
    return {"lost_calls": count, "lost_call_max_usd": None if most is None else round(most, 6),
            "model_retries": clean_retries(retries)}


def capped_cost(row: dict[str, Any]) -> float:
    """What a task counts against a spending cap: its known cost and the most its lost calls can have cost. Never
    a report's ``cost_usd``, which holds only what is known."""
    return row["cost_usd"] + (_amount(row.get("lost_call_max_usd")) or 0.0)


# KAN-535: a flat estimate of what the one model call in flight when a task was cut off cost. Not a limit: a dearer
# model's call can cost more.
CUT_OFF_RESERVE_USD = 0.25


def call_cut_off(row: dict[str, Any]) -> bool:
    """A task stopped at the time limit or at its cost cap, or with its run still going ("pending" until its first model call is saved):
    its model call in flight leaves no usage. Not the row's ``cut_off`` mark, which says the task never finished."""
    return (row.get("status") == "timed_out" or row.get("failure_cause") == "timeout" or bool(row.get("cost_capped"))
            or row.get("run_status") in ("pending", "running") or NO_RUN_BEFORE_LIMIT in str(row.get("error") or ""))


def add_cut_off_reserve(row: dict[str, Any]) -> None:
    """Record on a row a call lost to a kill, at the flat estimate ``CUT_OFF_RESERVE_USD`` (a dearer model's call can
    cost more): the cap and the report count it, ``cost_usd`` does not. Call it once per row."""
    row["lost_calls"] = int(_amount(row.get("lost_calls")) or 0) + 1
    row["lost_call_max_usd"] = round((_amount(row.get("lost_call_max_usd")) or 0.0) + CUT_OFF_RESERVE_USD, 6)


# A run in one of these states ended on its own, so no model call was in flight, even if its process then hung.
ENDED_BY_ITSELF = ("succeeded", "failed")


def charge_cut_off(row: dict[str, Any]) -> None:
    """``add_cut_off_reserve`` on a task row whose call was cut off (``call_cut_off``) and whose run had not ended."""
    if call_cut_off(row) and row.get("run_status") not in ENDED_BY_ITSELF:
        add_cut_off_reserve(row)


# How often a capped task's spend is read while its process runs.
COST_POLL_S = 5.0


def _running(field: int, value: int) -> list[int]:
    """The live processes whose ``/proc/<pid>/stat`` holds ``value``: field 2 is the process group, 3 the session."""
    found = []
    for entry in Path("/proc").glob("[0-9]*"):
        try:
            fields = (entry / "stat").read_text(encoding="utf-8", errors="replace").rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            continue
        if fields[0] != "Z" and int(fields[field]) == value and int(entry.name) != os.getpid():
            found.append(int(entry.name))
    return found


def kill_until_gone(field: int, value: int) -> None:
    """SIGKILL them until none is left: a kill takes a moment, and the end state is scored right after."""
    if sys.platform == "win32":
        return
    for _attempt in range(500):
        members = _running(field, value)
        if not members:
            return
        for pid in members:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGKILL)
        time.sleep(0.01)


def _signal_group(proc: subprocess.Popen) -> None:
    if sys.platform != "win32":
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
    proc.kill()


@contextlib.contextmanager
def _signals_stop_group() -> Iterator[Callable[[subprocess.Popen], None]]:
    """The child is not in our process group, so a SIGTERM or SIGHUP sent to ours does not reach it: kill its group
    first, then deliver the signal again to the handler that was there before. An ignored signal stays ignored (nohup).
    Yields the call that names the child once it exists. A signal before that (while ``Popen`` runs) is held and
    delivered by that call, or on leaving when there never was a child. Main thread only."""
    if sys.platform == "win32" or threading.current_thread() is not threading.main_thread():
        yield lambda proc: None
        return
    previous: dict[int, Any] = {}
    started: list[subprocess.Popen] = []
    held: list[int] = []

    def stop(number: int, _frame: object) -> None:
        if not started:
            held.append(number)
            return
        _signal_group(started[0])
        signal.signal(number, previous[number])
        os.kill(os.getpid(), number)

    def child_started(proc: subprocess.Popen) -> None:
        started.append(proc)
        while held:
            stop(held.pop(0), None)

    for number in (signal.SIGTERM, signal.SIGHUP):
        handler = signal.getsignal(number)
        if handler is not None and handler != signal.SIG_IGN:
            previous[number] = handler
    try:
        for number in previous:
            signal.signal(number, stop)
        yield child_started
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)
        for number in held:  # Popen raised: there is no child, and the signal is still owed
            os.kill(os.getpid(), number)


def run_in_group(cmd: list[str], *, env: dict[str, str] | None = None, cwd: str | None = None,
                 timeout: float | None = None, stop_when: Callable[[], bool] | None = None,
                 poll_s: float | None = None, **_: Any) -> subprocess.CompletedProcess:
    """A ``subprocess.run`` for one task's ``operon run``: captured text output, no stdin, and its OWN PROCESS GROUP,
    killed whole after it ends, at the time limit, when ``stop_when()`` turns true (asked every ``poll_s``; the result
    is then a normal return) or when this process is interrupted. Not a new session on Python 3.11+: the OSWorld 2.0
    parent stops what is left by session. Output goes to files, so a process it left cannot hold a pipe open."""
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err, _signals_stop_group() as child_started:
        options: dict[str, Any] = {"env": env, "cwd": cwd, "stdin": subprocess.DEVNULL, "stdout": out, "stderr": err}
        if sys.platform != "win32":
            if sys.version_info >= (3, 11):
                options["process_group"] = 0
            else:  # WAA's container: no process_group there
                options["start_new_session"] = True
        deadline = time.monotonic() + (timeout if timeout is not None else math.inf)
        timed_out = False
        proc = subprocess.Popen(cmd, **options)
        try:
            child_started(proc)
            while True:
                left = deadline - time.monotonic()
                if left <= 0:
                    timed_out = True
                    break
                wait = left if stop_when is None else min(left, COST_POLL_S if poll_s is None else poll_s)
                try:
                    proc.wait(None if wait == math.inf else wait)
                    break
                except subprocess.TimeoutExpired:
                    if stop_when is not None and stop_when():
                        break
        finally:
            _signal_group(proc)  # after a normal exit too: nothing it started may outlive the task
            proc.wait()
            kill_until_gone(2, proc.pid)

        def text(handle: Any) -> str:
            handle.seek(0)
            return handle.read().decode("utf-8", "replace")

        if timed_out:
            raise subprocess.TimeoutExpired(cmd, timeout or 0, output=text(out), stderr=text(err))
        return subprocess.CompletedProcess(cmd, proc.returncode, text(out), text(err))


def usd(text: str) -> float:
    """A cost cap's value: 0 (no cap) or a number above 0. "nan" or "inf" would switch a cap off."""
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError(f"must be 0 or a number above 0, not {text!r}")
    return value


def whole_number(text: str) -> int:
    """A ``--limit``: 0 (all) or a number above it. A negative one would cut the list's end and run nearly all of it."""
    if not (text.isascii() and text.isdigit()):
        raise argparse.ArgumentTypeError(f"must be 0 or a whole number above 0, not {text!r}")
    return int(text)


def seconds_above_0(text: str) -> float:
    """A task's time limit. "nan" or "inf" would mean no limit."""
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"must be a number of seconds above 0, not {text!r}")
    return value


def add_task_cap_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-task-cost-usd", type=usd, default=0.0,
                        help="stop one task's operon at this spend (0 = no separate task cap; --max-cost-usd still holds)")


def task_cap(task_max: float, run_cap: float, spent: float) -> float:
    """The most the next task may spend: the smaller of its own cap and what is left of the run's; 0 is no cap."""
    caps = [task_max] if task_max else []
    if run_cap:
        caps.append(max(run_cap - spent, 1e-9))  # never 0, which would read as no cap
    return min(caps, default=0.0)


def _folders(runs_root: str | Path) -> set[str]:
    root = Path(runs_root)
    return {p.name for p in root.iterdir() if p.is_dir()} if root.is_dir() else set()


def spend_since(runs_root: str | Path, before: set[str]) -> float:
    """What the run folders made after ``before`` count against a cap: known cost and the most lost calls cost."""
    new = sorted(_folders(runs_root) - before)
    lost = run_lost(runs_root, *new).get("lost_call_max_usd") or 0.0
    return sum(run_cost(name, runs_root) for name in new) + lost


def task_runner(run: Callable[..., subprocess.CompletedProcess], runs_root: str | None, cap_usd: float,
                hit: list[bool]) -> Callable[..., subprocess.CompletedProcess]:
    """What runs a task's ``operon run``: ``run_in_group``, stopping it at ``cap_usd`` (then ``hit`` is not empty).
    A replaced ``run`` (a test's) is used as it is."""
    if run is not subprocess.run:
        return run
    if not cap_usd or not runs_root:
        return run_in_group
    before = _folders(runs_root)

    def over() -> bool:
        if spend_since(runs_root, before) < cap_usd:
            return False
        hit.append(True)
        return True

    return functools.partial(run_in_group, stop_when=over)


def lost_stop(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """What a ``budget_stop`` adds when lost calls counted against the cap: the most they can have cost and how many
    there were. Empty when none did. ``spent_usd`` beside it stays the known spend."""
    most = sum(_amount(r.get("lost_call_max_usd")) or 0.0 for r in rows)
    if not most:
        return {}
    return {"lost_call_max_usd": round(most, 6), "lost_calls": int(sum(_amount(r.get("lost_calls")) or 0 for r in rows))}


def lost_words(stop: dict[str, Any]) -> str:
    """The words after a "spent $X" message for what counted against the cap beside the known spend: the most the lost
    calls can have cost (``lost_stop``) and a runner's reserve for cut-off tasks. Empty without either."""
    total, parts = 0.0, []
    for money, number, one in (("lost_call_max_usd", "lost_calls", "lost call"),
                               ("reserve_usd", "reserved_count", "cut-off task or run")):
        most, count = _amount(stop.get(money)), _amount(stop.get(number))
        if not most:
            continue
        total += most
        many = one.replace("call", "calls") if one == "lost call" else "cut-off tasks or runs"
        parts.append(many if count is None else f"{int(count)} {one if count == 1 else many}")
    return f" plus up to ${total:.2f} counted for {' and '.join(parts)}" if parts else ""


def lost_summary(results: list[dict[str, Any]]) -> dict[str, int]:
    """``{"lost_calls": n}`` over the rows that recorded it; empty when none did."""
    counts = [n for r in results if (n := _amount(r.get("lost_calls"))) is not None]
    return {"lost_calls": int(sum(counts))} if counts else {}


# KAN-544: a task row's ``timing``: only times, seconds, counts and None, so a public report can carry it.
TIMING_TIMES = ("started_at", "finished_at", "error_at")
TIMING_SECONDS = ("setup_s", "operon_s", "grade_s", "model_call_s", "wait_s", "error_after_s")
TIMING_COUNTS = ("model_calls", "retries", "timeouts", "rate_limits", "error_step")
CALL_FIELDS = ("model_calls", "model_call_s", "retries", "timeouts", "rate_limits", "wait_s")


def utc_text(seconds: float | None = None) -> str:
    """A time as ``YYYY-MM-DDTHH:MM:SSZ`` (UTC); now without ``seconds``."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(seconds))


def clean_timing(value: Any) -> dict[str, Any] | None:
    """A ``timing`` rebuilt from known keys, times and numbers; None when ``value`` is not one."""
    if not isinstance(value, dict):
        return None
    clean: dict[str, Any] = {}
    for key in TIMING_TIMES:
        at = value.get(key)
        clean[key] = at if isinstance(at, str) and _RETRY_AT_RE.fullmatch(at) else None
    for key in TIMING_SECONDS:
        number = _amount(value.get(key))
        clean[key] = None if number is None else round(float(number), 1)
    for key in TIMING_COUNTS:
        number = _amount(value.get(key))
        clean[key] = None if number is None else int(number)
    return clean


def clean_fresh_look(value: Any) -> dict[str, Any] | None:
    """A ``fresh_look`` (KAN-537) rebuilt from known keys, the fixed mode and numbers; None when ``value`` is not one."""
    if not isinstance(value, dict) or value.get("mode") != "watch":
        return None
    clean: dict[str, Any] = {"mode": "watch"}
    for key in ("checked", "would_skip", "no_answer"):
        clean[key] = int(_amount(value.get(key)) or 0)
    for key in ("typical_ms", "slowest_ms"):
        number = _amount(value.get(key))
        clean[key] = None if number is None else round(float(number), 1)
    return clean


def _count_calls(runs_root: str | Path | None, run_ids: Iterable[str | None]) -> dict[str, Any]:
    calls: list[dict[str, Any]] = []
    recorded = False
    for run_id in run_ids:
        if not run_id or runs_root is None:
            continue
        try:
            text = (Path(runs_root) / run_id / "model_calls.jsonl").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        recorded = True
        for line in text.split("\n"):  # not splitlines(), as in read_steps
            try:
                call = json.loads(line)
            except (ValueError, RecursionError):  # also a line nested too deep to read
                continue
            if isinstance(call, dict) and isinstance(call.get("outcome"), str):
                calls.append(call)
    if not recorded:
        return dict.fromkeys(CALL_FIELDS)
    return {"model_calls": len(calls),
            "model_call_s": round(float(sum(_amount(c.get("seconds")) or 0.0 for c in calls)), 1),
            "retries": sum((_amount(c.get("attempt")) or 0) > 1 for c in calls),
            "timeouts": sum(c["outcome"] == "timeout" for c in calls),
            "rate_limits": sum(c["outcome"] == "rate_limit" for c in calls),
            "wait_s": round(float(sum(_amount(c.get("wait_s")) or 0.0 for c in calls)), 1)}


def _last_step(runs_root: str | Path | None, run_ids: Iterable[str | None]) -> int | None:
    numbers = [int(p.name[5:]) for run_id in run_ids if run_id and runs_root is not None
               for p in (Path(runs_root) / run_id).glob("step_*") if p.name[5:].isdecimal() and p.is_dir()]
    return max(numbers, default=None)


def call_counts(runs_root: str | Path | None, run_ids: Iterable[str | None]) -> dict[str, Any]:
    """The model calls of these runs, from their ``model_calls.jsonl``; every count is None when no run has the file
    (not recorded, never 0) or it cannot be counted. A broken line is skipped. Never raises."""
    try:
        return _count_calls(runs_root, run_ids)
    except Exception as exc:  # a timing bug must never cost a task its row or its price
        print(f"warning: the model calls could not be counted: {type(exc).__name__}", file=sys.stderr)
        return dict.fromkeys(CALL_FIELDS)


def last_step(runs_root: str | Path | None, run_ids: Iterable[str | None]) -> int | None:
    """The highest ``step_N`` folder number of these runs; None when there is none. Never raises."""
    try:
        return _last_step(runs_root, run_ids)
    except Exception as exc:  # as in call_counts
        print(f"warning: the last step could not be read: {type(exc).__name__}", file=sys.stderr)
        return None


def task_timing(runs_root: str | Path | None, run_ids: Iterable[str | None], *, started: float | None,
                finished: float | None = None, setup_s: float | None = None, operon_s: float | None = None,
                grade_s: float | None = None, error_at: float | None = None) -> dict[str, Any]:
    """A task row's ``timing``. ``started``, ``finished`` (now without it) and ``error_at`` are ``time.time()``
    values; ``error_at`` is when the runner saw a bench error or a timeout, None for a task with neither. A phase that
    did not happen, or that the runner does not have, is None. Never raises: every field is None instead."""
    try:
        return _timing_of(runs_root, list(run_ids), started, finished, setup_s, operon_s, grade_s, error_at)
    except Exception as exc:  # as in call_counts
        print(f"warning: a task's timing could not be worked out: {type(exc).__name__}", file=sys.stderr)
        return dict.fromkeys((*TIMING_TIMES, *TIMING_SECONDS, *TIMING_COUNTS))


def _timing_of(runs_root: str | Path | None, ids: list[str | None], started: float | None, finished: float | None,
               setup_s: float | None, operon_s: float | None, grade_s: float | None,
               error_at: float | None) -> dict[str, Any]:
    seen = error_at is not None
    return {"started_at": None if started is None else utc_text(started),
            "finished_at": utc_text(finished),
            "setup_s": None if setup_s is None else round(setup_s, 1),
            "operon_s": None if operon_s is None else round(operon_s, 1),
            "grade_s": None if grade_s is None else round(grade_s, 1),
            **call_counts(runs_root, ids),
            "error_at": utc_text(error_at) if seen else None,
            "error_step": last_step(runs_root, ids) if seen else None,
            "error_after_s": round(max(0.0, error_at - started), 1) if seen and started is not None else None}


def _empty_bucket() -> dict[str, Any]:
    return {"calls": 0, **dict.fromkeys(USAGE_TOKEN_SOURCES), "cost_usd": None, "unpriced_calls": 0,
            "calls_without_tokens": 0, "calls_without_count": 0}


def _add_bucket(into: dict[str, Any], bucket: dict[str, Any]) -> None:
    for field, value in bucket.items():
        if field == "cost_usd" and not bucket.get("calls"):
            continue  # the $0 of no calls must not turn unknown costs into $0
        if field == "lost_calls":  # in a bucket only once it was recorded
            into[field] = into.get(field, 0) + value
        elif field in into and value is not None:
            into[field] = value if into[field] is None else into[field] + value


def _clean_bucket(value: Any) -> dict[str, Any] | None:
    """One bucket rebuilt from known keys and finite non-negative numbers; None without a call count."""
    if not isinstance(value, dict) or _amount(value.get("calls")) is None:
        return None
    bucket: dict[str, Any] = {}
    for field in (*USAGE_COUNTS, *USAGE_TOKEN_SOURCES):
        number = _amount(value.get(field))
        bucket[field] = None if number is None else int(number)
    cost = _amount(value.get("cost_usd"))
    bucket["cost_usd"] = None if cost is None else round(float(cost), 8)
    if (lost := _amount(value.get("lost_calls"))) is not None:
        bucket["lost_calls"] = int(lost)
    return bucket


def _new_usage() -> dict[str, Any]:
    return {**_empty_bucket(), "by_model": {}, "by_kind": {}}


def _add_to(table: dict[str, dict[str, Any]], name: str, bucket: dict[str, Any]) -> None:
    if name not in table and len(table) >= MAX_USAGE_MODELS:
        name = "other"
    _add_bucket(table.setdefault(name, _empty_bucket()), bucket)


def _rounded(usage: dict[str, Any]) -> dict[str, Any]:
    for bucket in (usage, *usage["by_model"].values(), *usage["by_kind"].values()):
        if bucket["cost_usd"] is not None:
            bucket["cost_usd"] = round(float(bucket["cost_usd"]), 8)
    return usage


def add_answered(into: dict[str, int], value: Any) -> dict[str, int]:
    """Add an ``answered_by`` (model id to the requests it answered in place of the model asked, KAN-708) to ``into``.
    ``value`` is data: plain model ids (capped in count, the rest "other") and counts from 1."""
    for name, count in (value.items() if isinstance(value, dict) else ()):
        if (number := _amount(count)) is None or number < 1:
            continue
        key = _model_key(name)
        if key not in into and len(into) >= MAX_USAGE_MODELS:
            key = "other"
        into[key] = into.get(key, 0) + int(number)
    return into


def answered_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    """``answered_by`` and ``tasks_with_other_model`` over the rows that have one; empty when none does."""
    total: dict[str, int] = {}
    tasks = 0
    for result in results:
        usage = result.get("usage")
        if found := add_answered({}, usage.get("answered_by") if isinstance(usage, dict) else None):
            add_answered(total, found)
            tasks += 1
    return {"answered_by": total, "tasks_with_other_model": tasks} if total else {}


def answered_names(found: dict[str, Any]) -> str:
    return " and ".join(MODEL_LABELS.get(model, model) for model in found["answered_by"])


def answered_suffix(found: dict[str, Any]) -> str:
    """What a report's label adds for a summary's ``answered_by``; "" without one."""
    return f" · some calls answered by {answered_names(found)}" if found.get("answered_by") else ""


def answered_words(found: dict[str, Any], asked: str) -> str:
    """The sentence for a summary's ``answered_by``; "" when every call was answered by the model asked."""
    if not found.get("answered_by"):
        return ""
    calls, tasks = sum(found["answered_by"].values()), found["tasks_with_other_model"]
    return (f"{calls} model call{'' if calls == 1 else 's'} in {tasks} task{'' if tasks == 1 else 's'} "
            f"{'was' if calls == 1 else 'were'} answered by {answered_names(found)}, not by {asked}")


def clean_usage(value: Any) -> dict[str, Any] | None:
    """A task's ``usage`` read from a report, which is data from an artifact: known keys, finite non-negative numbers,
    plain model ids (capped in count) and the fixed kinds. None when it is not one. A clean value stays the same."""
    total = _clean_bucket(value)
    if total is None:
        return None
    usage: dict[str, Any] = {**total, "by_model": {}, "by_kind": {}}
    for group in ("by_model", "by_kind"):
        rows = value.get(group)
        for name, row in (rows.items() if isinstance(rows, dict) else ()):
            if (bucket := _clean_bucket(row)) is not None:
                key = _model_key(name) if group == "by_model" else name if name in USAGE_KINDS else "other"
                _add_to(usage[group], key, bucket)
    if answered := add_answered({}, value.get("answered_by")):
        usage["answered_by"] = answered
    return _rounded(usage)


def merge_usage(usages: list[dict[str, Any] | None]) -> dict[str, Any] | None:
    """The sum of several ``usage`` values (runs or tasks); None when there is none."""
    known = [u for u in usages if u is not None]
    if not known:
        return None
    total = _new_usage()
    for usage in known:
        _add_bucket(total, {k: v for k, v in usage.items() if k not in ("by_model", "by_kind", "answered_by")})
        if "answered_by" in usage:
            add_answered(total.setdefault("answered_by", {}), usage["answered_by"])
        for group in ("by_model", "by_kind"):
            for name, bucket in usage[group].items():
                _add_to(total[group], name, bucket)
    if not total["calls"] and any(u["cost_usd"] is not None for u in known):
        total["cost_usd"] = 0.0
    return _rounded(total)


def usage_kind(filename: str) -> str:
    """What a usage file's call was for, by the file's name (as operon.api.run_usage reads them)."""
    if filename == "planner_usage.json" or filename.startswith("subtask_planner_"):
        return "planner"
    if filename in ("done_check_usage.json", "intent_check_usage.json"):
        return filename.removesuffix("_usage.json")
    return "acting" if filename in _ACTING_FILES else "other"


def _call_bucket(payload: Any) -> tuple[str, dict[str, Any]] | None:
    """(model, bucket) of one usage file's content; None for one ``run_cost`` cannot read either. A call with no
    estimated cost has an unknown one (None), not $0. The file's requests share its cost and token state."""
    try:
        raw_cost = payload.get("estimated_cost_usd")
        cost = None if raw_cost is None else float(raw_cost or 0.0)
    except (AttributeError, TypeError, ValueError):
        return None
    tokens: dict[str, int | None] = {}
    for field, source in USAGE_TOKEN_SOURCES.items():
        number = _amount(payload.get(source))
        tokens[field] = None if number is None else int(number)
    count = _amount(payload.get("request_count"))
    requests = int(count) if count is not None and count >= 1 else None
    calls = requests or 1
    bucket = {"calls": calls, **tokens, "cost_usd": cost,
              "unpriced_calls": calls if raw_cost is None and any(tokens.values()) else 0,
              "calls_without_tokens": calls if all(v is None for v in tokens.values()) else 0,
              "calls_without_count": int(requests is None)}
    if (lost := _amount(payload.get("lost_calls"))) is not None:
        bucket["lost_calls"] = int(lost)
    return _model_key(payload.get("model")), bucket


def _add_call(usage: dict[str, Any], kind: str, payload: Any) -> None:
    if (call := _call_bucket(payload)) is None:
        return
    model, bucket = call
    _add_bucket(usage, bucket)
    _add_to(usage["by_model"], model, bucket)
    _add_to(usage["by_kind"], kind, bucket)
    if answered := add_answered({}, payload.get("answered_by")):
        add_answered(usage.setdefault("answered_by", {}), answered)


def call_usage(record: Any) -> dict[str, Any]:
    """The ``usage`` of one acting step from its usage record, for a runner with no run folder (grounding).
    A step with no record counts as one call, with its tokens, cost and request count unknown."""
    usage = _new_usage()
    fields = ("model", "estimated_cost_usd", "request_count", "lost_calls", "answered_by",
              *USAGE_TOKEN_SOURCES.values())
    _add_call(usage, "acting", {k: getattr(record, k, None) for k in fields})
    return _rounded(usage)


def run_usage(run_id: str | None, runs_root: str | Path | None = None) -> dict[str, Any] | None:
    """The tokens, calls and USD of a run, from the same files as ``run_cost``, whose total ``cost_usd`` equals
    (KAN-521). None when there is no run; ``cost_usd`` is None when no call has a price. Unreadable files are left
    out (``run_usage_gaps`` counts them). Import-free."""
    if not run_id or runs_root is None:
        return None
    run_dir = Path(runs_root) / run_id
    if not run_dir.is_dir():
        return None
    usage = _new_usage()
    for path in sorted(run_dir.glob("step_*/*_usage.json")) + [run_dir / "planner_usage.json"]:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        _add_call(usage, usage_kind(path.name), payload)
    if not usage["calls"]:
        usage["cost_usd"] = 0.0
    return _rounded(usage)


def run_prices(results: list[dict[str, Any]], started_at: str) -> dict[str, Any]:
    """The list prices of the models a report's tasks called, on the day the run started (USD per million tokens), so
    its token counts can be priced again later. None for a model the price file does not have."""
    day = f"{started_at[:4]}-{started_at[4:6]}-{started_at[6:8]}"
    models = sorted({name for r in results if (usage := r.get("usage")) for name in usage["by_model"]} - {"other"})
    if not models:
        return {}
    try:
        table = json.loads(PRICES_FILE.read_text(encoding="utf-8"))["models"]
    except (OSError, ValueError, KeyError):
        table = {}
    prices: dict[str, Any] = {}
    for model in models:
        entry = table.get(model.lower())
        if entry and (later := entry.get("later")) and day >= later["from"]:
            entry = later
        prices[model] = {**{k: entry.get(k) for k in PRICE_FIELDS}, "on": day} if entry else None
    return prices


def clean_prices(value: Any) -> dict[str, Any] | None:
    """A report's ``prices`` rebuilt like ``clean_usage``; None when it has none."""
    if not isinstance(value, dict):
        return None
    prices: dict[str, Any] = {}
    for model, row in list(value.items())[:MAX_USAGE_MODELS]:
        if _model_key(model) == "other":
            continue
        day = row.get("on") if isinstance(row, dict) else None
        if isinstance(day, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
            prices[model] = {**{k: _amount(row.get(k)) for k in PRICE_FIELDS}, "on": day}
        else:
            prices[model] = None
    return prices


def _no_model_call(step: Path, name: str) -> bool:
    """The step's ``<name>_prompt.txt`` says no model call was made (approved calls replayed), so its
    saved answer has, rightly, no usage file."""
    try:
        with (step / f"{name}_prompt.txt").open(encoding="utf-8") as handle:
            return handle.read(len(NO_MODEL_CALL)) == NO_MODEL_CALL
    except OSError:
        return False


def run_usage_gaps(run_id: str | None, runs_root: str | Path | None = None) -> dict[str, int]:
    """Steps with a saved model response (``*_raw.*``) but no ``*_usage.json``, and usage files that
    cannot be read: calls ``run_cost`` could not count (KAN-177). Import-free, like ``run_cost``."""
    gaps = {"steps_without_usage": 0, "unreadable_usage_files": 0}
    if not run_id or runs_root is None:
        return gaps
    run_dir = Path(runs_root) / run_id
    for step in sorted(run_dir.glob("step_*")):
        names = {raw.name.split("_raw.", 1)[0] for raw in step.glob("*_raw.*")}
        if any(not (step / f"{n}_usage.json").exists() and not _no_model_call(step, n) for n in names):
            gaps["steps_without_usage"] += 1
    for path in sorted(run_dir.glob("step_*/*_usage.json")) + [run_dir / "planner_usage.json"]:
        if not path.exists():
            continue
        try:
            ok = isinstance(json.loads(path.read_text(encoding="utf-8")), dict)
        except (OSError, ValueError):
            ok = False
        gaps["unreadable_usage_files"] += not ok
    return gaps


def find_run_since(runs_root: str | Path | None, since: float) -> str | None:
    """The newest run folder created at or after ``since`` (epoch seconds): the run whose id
    never reached us, for example because the task timed out before the start line was read."""
    if runs_root is None or not Path(runs_root).is_dir():
        return None
    runs = [p for p in Path(runs_root).iterdir() if p.is_dir() and p.stat().st_mtime >= since]
    return max(runs, key=lambda p: p.stat().st_mtime).name if runs else None


def wait_for_desktop(url: str, *, min_bytes: int = 200_000, timeout_s: float = 150.0) -> bool:
    """Block until the VM's screenshot is a drawn desktop: the first frames after boot are a
    ~9 KB blank screen. Returns False on timeout (the task still runs)."""
    import httpx

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            response = httpx.get(f"{url}/screenshot", timeout=15, trust_env=False)
            if response.status_code == 200 and len(response.content) >= min_bytes:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(3)
    return False


def write_task_log(logs_dir: str | None, task_id: str, header: str, stdout: str, stderr: str,
                   started: float | None = None) -> str | None:
    """Save one task's Operon output to ``<logs_dir>/<task id>.log``; None if unset or unwritable. ``started`` (a
    ``time.time()``) is noted under ``header``, on a ``===`` line that readers of the log skip."""
    if not logs_dir:
        return None
    path = Path(logs_dir) / f"{task_id}.log"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        when = "" if started is None else f"=== started_at {utc_text(started)}\n"
        body = f"{header}\n{when}\n=== stdout ===\n{stdout}\n\n=== stderr ===\n{stderr}\n"
        path.write_text(body, encoding="utf-8", errors="replace")
    except OSError as exc:
        print(f"warning: could not write {path}: {message_text(exc)}", file=sys.stderr)
        return None
    return str(path)


def run_state(run_id: str | None, runs_root: str | Path | None = None) -> tuple[str | None, str | None]:
    """``(status, stop_reason)`` from ``<runs_root>/<run_id>/state.json``; (None, None) if unreadable.

    Reads the file directly, like ``run_cost``, so this runner needs no Operon import."""
    if not run_id or runs_root is None:
        return None, None
    try:
        data = json.loads((Path(runs_root) / run_id / "state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None
    if not isinstance(data, dict):
        return None, None
    status, reason = data.get("status"), data.get("stop_reason")
    return (str(status) if status else None), (str(reason) if reason else None)


def run_failure(run_id: str | None, runs_root: str | Path | None = None) -> tuple[str | None, str | None]:
    """``(failure_cause, failure_detail)`` saved in the run's state.json (KAN-175); (None, None) if unreadable."""
    if not run_id or runs_root is None:
        return None, None
    try:
        data = json.loads((Path(runs_root) / run_id / "state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None
    if not isinstance(data, dict):
        return None, None
    cause, detail = data.get("failure_cause"), data.get("failure_detail")
    return (str(cause) if cause else None), (str(detail) if detail else None)


def run_done_checks(run_id: str | None, runs_root: str | Path | None = None) -> dict[str, int]:
    """``done_checks`` saved in the run's state.json (KAN-208): checked, accepted, rejected, error (and proof_notes with OPERON_DONE_PROOF). Import-free."""
    if not run_id or runs_root is None:
        return {}
    try:
        data = json.loads((Path(runs_root) / run_id / "state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    counts = data.get("done_checks") if isinstance(data, dict) else None
    if not isinstance(counts, dict):
        return {}
    return {str(k): v for k, v in counts.items() if isinstance(v, int) and not isinstance(v, bool)}


def run_loop_flag(run_id: str | None, runs_root: str | Path | None = None) -> dict[str, Any] | None:
    """``loop_flag`` saved in the run's state.json (KAN-85, OPERON_LOOP_FLAG): {first_step, pattern, count}; None if the run has none. Import-free.

    Kept in the result row's JSON only: the dashboard stores the row whole and has no column for it."""
    if not run_id or runs_root is None:
        return None
    try:
        data = json.loads((Path(runs_root) / run_id / "state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    flag = data.get("loop_flag") if isinstance(data, dict) else None
    if not isinstance(flag, dict) or not isinstance(flag.get("first_step"), int):
        return None
    return flag


def run_fresh_look(run_id: str | None, runs_root: str | Path | None = None) -> dict[str, Any] | None:
    """``operon.agent.fresh_look_report.fresh_look_summary`` of a run (KAN-537), copied here to stay import-free."""
    if not run_id or runs_root is None:
        return None
    run_dir = Path(runs_root) / run_id

    def read(path: Path) -> dict[str, Any] | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def number(value: Any) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    records = [r for r in map(read, run_dir.glob("step_*/fresh_look.json")) if r is not None]
    if not records and (read(run_dir / "settings.json") or {}).get("OPERON_FRESH_LOOK") != "watch":
        return None
    answered = [r for r in records if number(r.get("changed"))]
    times = [r["look_ms"] for r in records if number(r.get("look_ms"))]
    return {"mode": "watch", "checked": len(answered), "would_skip": sum(r.get("would_skip") is True for r in answered),
            "no_answer": len(records) - len(answered), "typical_ms": median(times) if times else None,
            "slowest_ms": max(times) if times else None}


def run_error_at(error_at: float | None, ended: float, run_id: str | None, runs_root: str | Path | None,
                 *, passed: bool = False) -> float | None:
    """A row's ``timing.error_at``: what the runner saw itself (a bench error, a timeout), else ``ended``, when
    ``operon run`` did, for a failed task whose run saved a failure that is not the model's (KAN-544): Operon ends by
    itself then, so nothing is raised. ``failure_cause.not_the_models_cause`` says which those are."""
    if error_at is not None or passed:
        return error_at
    try:
        state_cause, detail = run_failure(run_id, runs_root)
        ours = not_the_models_cause(run_cause(*run_state(run_id, runs_root), state_cause), detail)
    except Exception as exc:  # as in call_counts
        print(f"warning: the run's failure could not be judged for its timing: {type(exc).__name__}", file=sys.stderr)
        return None
    return ended if ours else None


def failure_cause(*, passed: bool, bench_error: bool, timed_out: bool, run_status: str | None,
                  stop_reason: str | None, state_cause: str | None) -> str | None:
    """The one cause for a non-passing task (evals.failure_cause.bench_cause, which needs no Operon install)."""
    return bench_cause(passed=passed, bench_error=bench_error, run_status=run_status, stop_reason=stop_reason,
                       state_cause=state_cause, timed_out=timed_out)


def error_result(task: dict[str, str], note: str, error: str, *, seconds: int = 0, run_id: str | None = None,
                 cost_usd: float = 0.0, log: str | None = None) -> dict[str, Any]:
    """The result of a task that raised before it could be scored (score 0)."""
    return {"domain": task["domain"], "id": task["id"], "score": 0.0, "passed": False, "run_id": run_id,
            "cost_usd": round(cost_usd, 4), "seconds": seconds, "note": note, "log": log, "status": "error",
            "stop_reason": None, "run_status": None, "error": error, "failure_cause": "bench_error", "usage": None}


def _run_folders(runs_root: str) -> set[str]:
    """The folders of ``runs_root`` in which a run made a step or a plan."""
    root = Path(runs_root)
    if not root.is_dir():
        return set()
    return {p.name for p in root.iterdir() if p.is_dir() and (any(p.glob("step_*")) or (p / "planner_usage.json").is_file())}


# KAN-543: what evals.stopped_cost reads to keep the cost of a task whose process was killed.
STOPPED_NOTE = "now_running.json"


def write_atomically(path: Path, text: str) -> None:
    """``text`` as ``path``, whole or not at all: a kill in the middle leaves the file as it was."""
    partial = path.with_name(f".{path.name}.tmp")
    try:
        partial.write_text(text, encoding="utf-8")
        os.replace(partial, path)
    except OSError:
        with contextlib.suppress(OSError):
            partial.unlink(missing_ok=True)
        raise


@contextlib.contextmanager
def shown_if_unsaved(show: Callable[[], None]) -> Iterator[None]:
    """A report that cannot be saved (a full disk) is said, ``show()`` prints what was paid for, and the error goes
    on (KAN-685)."""
    try:
        yield
    except OSError as exc:
        print(f"::error::the report could not be saved ({type(exc).__name__}: {exc.strerror}); what it held follows",
              flush=True)
        show()
        raise


# What a result row may put in a public log: no free text, as an error or a reason could hold a secret.
PRINTED_KEYS = ("id", "task_id", "domain", "level", "task_type", "run_id", "status", "run_status", "failure_cause",
                "passed", "score", "ungraded", "cut_off", "cost_usd", "seconds", "steps", "usage")


def print_saved(results: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    """The scores and costs of a report that could not be saved, as one line of JSON (KAN-685)."""
    if not results:
        return
    rows = []
    for result in results:
        row = {key: result[key] for key in PRINTED_KEYS if key in result}
        if isinstance(checks := result.get("app_checks"), dict):
            row["app_checks"] = {name: value.get("ok") for name, value in checks.items() if isinstance(value, dict)}
        rows.append(row)
    print(json.dumps({"summary": summary, "results": rows}, separators=(",", ":")), flush=True)


def stopped_row(runs_root: str, new: list[str], row: dict[str, Any], seconds: int,
                started: float | None = None) -> dict[str, Any]:
    """The row of a task that was cut off: the benchmark's own ``row`` with what the run folders ``new`` spent."""
    gaps = [run_usage_gaps(run_id, runs_root) for run_id in new]
    now = time.time()
    return {**row, "timing": task_timing(runs_root, new, started=now - seconds if started is None else started,
                                         finished=now, error_at=now), "run_id": new[-1], "error": "stopped", "cut_off": True, "seconds": seconds,
            "cost_usd": round(sum(run_cost(run_id, runs_root) for run_id in new), 4),
            "usage": merge_usage([run_usage(run_id, runs_root) for run_id in new]),
            **run_lost(runs_root, *new),
            "steps": sum(p.is_dir() for run_id in new for p in (Path(runs_root) / run_id).glob("step_*")),
            **{k: sum(g[k] for g in gaps) for k in gaps[0]}}


@contextlib.contextmanager
def record_stopped_task(runs_root: str, results: list[dict[str, Any]], row: Callable[[str], dict[str, Any]],
                        report: Path | None = None) -> Iterator[None]:
    """A task cut off by Ctrl+C or another ``BaseException`` still gets a row, with what its runs spent so far and
    the step folders they made (KAN-521); the exception goes on, so the run stays incomplete. ``row(run_id)`` makes the benchmark's own row. The
    row is marked ``cut_off``: it was never finished, so a graded score leaves it out.

    A signal that kills the process (SIGKILL, or SIGTERM with no handler) runs none of this. So, given the ``report``
    the run saves beside ``runs_root``, a note of the task is written first, from which ``evals.stopped_cost`` adds
    the row afterwards (KAN-543): the workflow runs it in a step of its own, also after a cancel."""
    before, started, wall = _run_folders(runs_root), time.monotonic(), time.time()
    if report:
        try:
            Path(runs_root).mkdir(parents=True, exist_ok=True)
            write_atomically(Path(runs_root) / STOPPED_NOTE, json.dumps(
                {"report": report.name, "rows": len(results), "before": sorted(before), "started": wall,
                 "row": row("")}))
        except OSError as exc:
            print(f"warning: the note of the running task could not be written, so a killed process would lose its "
                  f"cost: {message_text(exc)}", file=sys.stderr)
    try:
        yield
    except BaseException:
        new = sorted(_run_folders(runs_root) - before)
        if new:
            results.append(stopped_row(runs_root, new, row(new[-1]), round(time.monotonic() - started), wall))
        raise


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    finished = [r for r in results if not r.get("cut_off")]  # a task cut off mid-run is in neither side of the rate
    n = len(finished)
    passed = sum(1 for r in finished if r["passed"])
    by_domain: dict[str, list[int]] = {}
    for r in finished:
        row = by_domain.setdefault(r["domain"], [0, 0])
        row[0] += int(r["passed"])
        row[1] += 1
    errors = sum(1 for r in finished if r.get("status") == "error")
    timed_out = sum(1 for r in finished if r.get("status") == "timed_out")
    return {"tasks": n, "passed": passed, "errors": errors, "timed_out": timed_out,
            "by_cause": by_cause(r.get("failure_cause") for r in finished if not r["passed"]),
            "success_rate": round(passed / n, 3) if n else None if results else 0.0,
            "mean_seconds": round(sum(r.get("seconds", 0) for r in finished) / n, 2) if n else None if results else 0.0,
            "cost_usd": round(sum(r["cost_usd"] for r in results), 4),
            # KAN-177: calls run_cost could not count; evals/dashboard.py flags a run with any.
            "steps_without_usage": sum(r.get("steps_without_usage", 0) for r in results),
            "unreadable_usage_files": sum(r.get("unreadable_usage_files", 0) for r in results),
            **lost_summary(results), **unpriced_summary(results), **answered_summary(results),
            "by_domain": {d: f"{p}/{t}" for d, (p, t) in sorted(by_domain.items())}}


def job_minutes(n_tasks: int, task_timeout_s: float = 1500.0) -> int:
    """Minutes the CI job needs for ``n_tasks``: 30 for setup.sh plus, per task, its timeout and 600 s for
    the VM reset and boot, wait_for_desktop (150 s), the 20 s settle, evaluate and the video render."""
    if n_tasks <= 0:
        return 30
    return 30 + n_tasks * math.ceil((task_timeout_s + 600) / 60)


def operon_model_id(python: str, env: dict[str, str] | None = None,
                    run: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> str | None:
    """The Gemini model a run without ``--model`` uses (KAN-306): the desktop model setting, asked of the Operon
    interpreter with the environment of an ``operon run``. This process (OSWorld's own Python) has no Operon, so
    it never imports it. None when the answer cannot be had; it never raises."""
    # Load the env files an ``operon run`` child loads, before the settings are read (a .env here, then the
    # per-user key file). Not ``operon.cli._load_env``: it also reads the OS credential store, which can prompt or
    # hang, and the model id is never kept there.
    code = (
        "from dotenv import find_dotenv, load_dotenv; "
        "from operon.core.paths import load_user_env; "
        "load_dotenv(find_dotenv(usecwd=True), override=False); load_user_env(); "
        "from operon.core.settings import get_settings; print(get_settings().desktop_model)"
    )
    try:
        done = run([python, "-c", code], env=env, capture_output=True, text=True, timeout=30, check=False)
    except (OSError, ValueError, subprocess.SubprocessError):  # no interpreter, a bad argument, or a timeout
        return None
    if done.returncode != 0:
        return None
    lines = (done.stdout or "").strip().splitlines()
    return lines[-1].strip() or None if lines else None


def checkout_commit(run: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> str | None:
    """The commit of the code this run checked out (KAN-306), or None when git cannot say."""
    try:
        out = run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent.parent, capture_output=True,
                  text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    sha = (out.stdout or "").strip()
    return sha if out.returncode == 0 and re.fullmatch(r"[0-9a-f]{40,64}", sha) else None


def checkout_version() -> str | None:
    """The Operon version of the code this run checked out (KAN-259), read from ``pyproject.toml`` next to the
    commit (this venv never imports Operon), or None when it cannot be read."""
    try:
        import tomllib  # 3.11+; WAA's container runs 3.9
    except ImportError:
        return None

    try:
        data = tomllib.loads((Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(encoding="utf-8"))
        value = data["project"]["version"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return value if isinstance(value, str) and value else None


def cost_cap(parser: argparse.ArgumentParser, value: float | None) -> float:
    """``--max-cost-usd``, or else MAX_RUN_COST_USD; 0 means no cap. Used by the browser benchmarks."""
    if value is not None:
        return value
    try:
        return usd(os.environ.get("MAX_RUN_COST_USD") or "0")
    except argparse.ArgumentTypeError as exc:
        parser.error(f"MAX_RUN_COST_USD {message_text(exc)}. Nothing ran.")


def new_run_folder(base: Path, prefix: str) -> Path:
    """``<base>/<prefix>-<timestamp>[-n]``, made now: a second run into the same out dir cannot overwrite an earlier
    one's files."""
    base.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    name, n = f"{prefix}-{stamp}", 1
    while True:
        try:
            (base / name).mkdir()
            return base / name
        except FileExistsError:
            n += 1
            name = f"{prefix}-{stamp}-{n}"


def run_one(spec: BenchSpec, env: Any, task: dict[str, str], config: dict[str, Any], *, url: Callable[[], str],
            task_env: Callable[[str], dict[str, str]], max_steps: int, timeout_s: float, python: str | None,
            runs_root: str | None, settle_s: float, logs_dir: str | None,
            run: Callable[..., subprocess.CompletedProcess], needs_state: bool = True,
            we_stopped: Callable[[], bool] = lambda: False,
            before_evaluate: Callable[[str | None], None] | None = None, cap_usd: float = 0.0) -> dict[str, Any]:
    """One task. ``url`` is asked after the reset (a VM may only have its address then); ``task_env`` gives the
    environment of ``operon run`` for it. An ``Exception`` in reset, Operon or evaluate is recorded as an error result
    (score 0, the cost and run id so far kept); ``BaseException`` (Ctrl+C) still propagates. So is an ``operon run``
    that broke off (``failure_cause.broke_off``), and the evaluator is not asked. ``needs_state`` is off for a command
    that is not ``operon run`` and saves no state (the OSWorld 2.0 demo's replay). ``we_stopped`` says the caller
    ended the process itself at a cost cap, so its exit code is no crash. ``cap_usd`` (0: none) is the most the task
    may spend before ``operon run`` is stopped (``task_runner``); the end state is still scored.
    ``before_evaluate`` is given the run id after Operon ended by itself (not after a timeout), before the score."""
    started = time.monotonic()
    wall_started = time.time()
    phase = "reset"
    run_id, note, error = None, "", None
    out_text, err_text = "", ""
    timed_out, ran, score = False, False, 0.0
    exit_code = 0
    log = None
    hit: list[bool] = []  # not empty once operon was stopped at cap_usd
    setup_s = operon_s = grade_s = error_at = None
    operon_ended = wall_started
    mark = started  # when the running phase began
    try:
        observation = env.reset(task_config=config)
        if spec.none_reset_is_error and observation is None:
            raise RuntimeError(f"{spec.environment.upper()} reset returned no observation")
        address = url()
        if spec.desktop_min_bytes:  # 0: no desktop to wait for (evals.sanity's browser tasks)
            wait_for_desktop(address, min_bytes=spec.desktop_min_bytes)
        phase = "operon"
        setup_s, mark = time.monotonic() - mark, time.monotonic()
        try:
            ran = True
            operon = task_runner(run, runs_root, cap_usd, hit)
            done = operon(operon_command(spec, task["instruction"], max_steps, python), env=task_env(address),
                          capture_output=True, text=True, timeout=timeout_s, check=False)
            out_text, err_text = done.stdout or "", done.stderr or ""
            run_id = parse_run_id(out_text + err_text)
            exit_code = done.returncode
            note = "operon stopped at the task's cost cap" if hit else f"operon exit {exit_code}"
        except subprocess.TimeoutExpired as exc:
            partial = [(x.decode("utf-8", "replace") if isinstance(x, bytes) else x or "")
                       for x in (exc.stdout, exc.stderr)]
            out_text, err_text = partial
            run_id = parse_run_id("".join(partial))
            timed_out = True
            error_at = time.time()
            note = f"operon timed out after {timeout_s:.0f}s"
        operon_s, operon_ended = time.monotonic() - mark, time.time()
        log = write_task_log(logs_dir, task["id"], note, out_text, err_text, wall_started)
        run_id = run_id or find_run_since(runs_root, wall_started)
        if needs_state and runs_root:
            why = broke_off(None if hit or we_stopped() else exit_code, timed_out, run_state(run_id, runs_root)[0])
            if why:  # the task log holds what it printed; stderr may hold a secret, so none of it is quoted here
                raise RuntimeError(f"{why}; {SEE_TASK_LOG}")
        phase = "evaluate"
        mark = time.monotonic()
        if before_evaluate and not timed_out:
            before_evaluate(run_id)
        time.sleep(settle_s)  # let the apps flush their state to disk before the checker reads it
        score = float(env.evaluate())  # the benchmark's own evaluator decides
        grade_s = time.monotonic() - mark
    except Exception as exc:  # one task's failure must not stop the others
        error_at = error_at or time.time()
        spent_s = time.monotonic() - mark
        if phase == "reset":
            setup_s = spent_s
        elif phase == "operon" and operon_s is None:
            operon_s = spent_s
        elif phase == "evaluate":
            grade_s = spent_s
        error = error_text(exc)
        note = f"{phase} error: {error}"
        score = 0.0
        if ran and not log:
            log = write_task_log(logs_dir, task["id"], note, out_text, err_text, wall_started)
    if ran:
        run_id = run_id or find_run_since(runs_root, wall_started)
    run_status, stop_reason = run_state(run_id, runs_root)
    state_cause, state_detail = run_failure(run_id, runs_root)
    passed = score >= 1.0 and not error
    # A bench error gives bench_error, unless the run itself recorded a cause (the model API died inside Operon).
    cause = failure_cause(passed=passed, bench_error=bool(error) and not state_cause, timed_out=timed_out,
                          run_status=run_status, stop_reason=stop_reason, state_cause=state_cause)
    capped = bool(hit or we_stopped()) and run_status not in ENDED_BY_ITSELF
    if capped and not passed and not error:
        cause = "cost_limit"
    status = "error" if error else "passed" if score >= 1.0 else "timed_out" if timed_out else "failed"
    return {"domain": task["domain"], "id": task["id"], "score": score, "passed": passed,
            "run_id": run_id, "cost_usd": round(run_cost(run_id, runs_root), 4),
            "seconds": round(time.monotonic() - started), "usage": run_usage(run_id, runs_root),
            "note": note, "log": log, "status": status, "stop_reason": stop_reason, "run_status": run_status,
            "error": error or (None if passed else state_detail), "failure_cause": cause,
            **run_usage_gaps(run_id, runs_root), "done_checks": run_done_checks(run_id, runs_root),
            "loop_flag": run_loop_flag(run_id, runs_root), "fresh_look": run_fresh_look(run_id, runs_root),
            **run_lost(runs_root, run_id),
            **({"cost_capped": True} if capped else {}),
            "timing": task_timing(runs_root, [run_id], started=wall_started, setup_s=setup_s, operon_s=operon_s,
                                  grade_s=grade_s,
                                  error_at=run_error_at(error_at, operon_ended, run_id, runs_root, passed=passed))}


def read_steps(run_dir: Path) -> list[dict[str, Any]]:
    """Step rows of a run.jsonl, skipping run_start, run_end and pre_step_failure rows by record_type."""
    try:
        # Not splitlines(): it also breaks a row at characters such as U+2028, which JSON keeps as they are in an answer.
        lines = (run_dir / "run.jsonl").read_text(encoding="utf-8").split("\n")
    except OSError:
        return []
    rows = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and not row.get("record_type") and row.get("executed_action"):
            rows.append(row)
    return rows


def final_answer(row: dict[str, Any], shown: Callable[[str], str] = str) -> str | None:
    """The model's answer on a STOP step: the action's text, else the model's own completion words. The Gemini browser
    backend turns a text-only completion into a STOP without text and keeps the words as the decision's rationale.
    ``shown`` blanks a saved stand-in rationale of an older run (``shown_rationale``, KAN-346, which needs Operon; a
    run made by this checkout saves none)."""
    action = (row.get("executed_action") or {}).get("action") or {}
    stack = [action]
    while stack:
        item = stack.pop()
        if item.get("action_type") == "stop":
            if item.get("text"):
                return str(item["text"])
            rationale = (row.get("policy_decision") or {}).get("rationale")
            return (shown(rationale).strip() or None) if isinstance(rationale, str) else None
        stack.extend(item.get("actions") or [])
    return None


def add_list_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--list", action="store_true", help="print the fixed task list and exit (free)")


def add_run_flags(parser: argparse.ArgumentParser, spec: BenchSpec, *, limit_help: str,
                  job_minutes_help: str, task_cap_flag: bool = True) -> None:
    """The flags both desktop benchmarks take, after their own repo flags; ``--hybrid``, ``--running-plan``,
    ``--planner``, ``--done-proof`` and ``--exact-task`` only if the spec has them. ``task_cap_flag`` off is for a
    runner with its own reserve rule, which gets no ``--max-task-cost-usd``."""
    parser.add_argument("--limit", type=whole_number, default=0, help=limit_help)
    parser.add_argument("--only", default="", help="run only the task whose id starts with this")
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--task-timeout", type=seconds_above_0, default=1500.0, help="seconds per task")
    parser.add_argument("--max-cost-usd", type=usd, default=8.0,
                        help="stop the run at this spend; a task is stopped when it would pass it (0 = no cap)")
    if task_cap_flag:
        add_task_cap_flag(parser)
    parser.add_argument("--operon-python", default=sys.executable,
                        help="Python that has Operon installed (3.14); default: this one")
    parser.add_argument("--model", default="", help="registry model profile (" + ", ".join(MODEL_LABELS)
                        + "); empty = Gemini. Spends that provider's credits: needs Vickey's OK")
    parser.add_argument("--gemini-model", default="", type=current_gemini_model, help="Gemini model for a run without --model ("
                        + ", ".join(GEMINI_MODELS) + "); empty = Operon's default")
    parser.add_argument("--done-check", choices=("on", "off"), default="off",
                        help="OPERON_DONE_CHECK: one independent check of the model's done (KAN-208)")
    if spec.hybrid:
        parser.add_argument("--hybrid", choices=("on", "off"), default="off",
                            help="screen structure, file and shell tools on the task VM, http_get from the runner "
                            "(KAN-276; Gemini only for now; needs KAN-273)")
    if spec.planning:
        parser.add_argument("--running-plan", choices=("on", "off"), default="off",
                            help="OPERON_RUNNING_PLAN: the screen model keeps its own plan (KAN-388)")
        parser.add_argument("--done-proof", choices=("on", "off"), default="off",
                            help="OPERON_DONE_PROOF: the model says which step shows each part, and a free check of its "
                            "done may send it back (KAN-332)")
        parser.add_argument("--planner", default="", help="planner model over the screen model, OPERON_SUBTASK_PLANNER "
                            "(" + ", ".join(PLANNER_MODELS) + "); empty = none. Spends Anthropic credits and needs "
                            "ANTHROPIC_API_KEY: needs Vickey's OK")
    if spec.exact_task:
        parser.add_argument("--exact-task", choices=("on", "off"), default="off",
                            help="OPERON_EXACT_TASK: the model is told to do what the task asks and nothing more "
                            "(KAN-671)")
    parser.add_argument("--job-minutes", action="store_true", help=job_minutes_help)


def pick_tasks(args: argparse.Namespace, subset: list[dict[str, str]]) -> list[dict[str, str]] | None:
    """The tasks ``--only`` and ``--limit`` choose; None when ``--list`` or ``--job-minutes`` printed and is done."""
    tasks = subset
    if args.only:
        tasks = [t for t in tasks if t["id"].startswith(args.only)]
    if args.limit:
        tasks = tasks[: args.limit]
    if args.list:
        for t in tasks:
            print(f"{t['domain']:<20} {t['id']}  {t['instruction'][:80]}")
        return None
    if args.job_minutes:
        print(job_minutes(len(tasks), args.task_timeout))
        return None
    return tasks


def check_model_flags(parser: argparse.ArgumentParser, args: argparse.Namespace, *, unknown_model_end: str = "") -> None:
    """Refuse a model choice that cannot run as asked, before anything starts."""
    planner = getattr(args, "planner", "")  # only a spec with planning has it (KAN-516)
    if planner and planner not in PLANNER_MODELS:
        parser.error(f"--planner must be one of: {', '.join(PLANNER_MODELS)} (or empty for none). Nothing ran.")
    if planner and args.running_plan == "on":
        # The planner model owns the plan, so the running plan would be a label with no effect.
        parser.error("--planner and --running-plan on cannot run together: with a planner model the screen model "
                     "keeps no plan of its own. Drop one. Nothing ran.")
    if args.model and args.model not in MODEL_LABELS:
        parser.error(f"--model must be one of: {', '.join(MODEL_LABELS)} (or empty for Gemini){unknown_model_end}")
    if args.gemini_model and args.gemini_model not in GEMINI_MODELS:
        parser.error(f"--gemini-model must be one of: {', '.join(GEMINI_MODELS)}. Nothing ran.")
    if args.gemini_model and args.model:
        # The model adapter never reads the Gemini model setting, so it would be a label with no effect.
        parser.error(f"--gemini-model is for Gemini runs; --model {args.model} does not read it. Drop one. Nothing ran.")


def read_model_id(args: argparse.Namespace, env: dict[str, str], run: Callable[..., subprocess.CompletedProcess],
                  what: str) -> str | None:
    """KAN-306: asked once, before any task, of the Operon interpreter (this process may have no Operon).
    With --model the profile is already in "model" and the dashboard ignores model_id then, so it is not asked.
    A Gemini run that cannot be asked records the model ``benchmark_env`` sets for it (KAN-510): a report with no
    model id is read by the dashboard as an old run of the old default."""
    if args.model:
        return None
    model_id = operon_model_id(args.operon_python, env, run)
    if model_id is None:
        model_id = args.gemini_model or DEFAULT_GEMINI_MODEL
        print(f"::warning::Could not read the {what} from the Operon interpreter; "
              f"the report records {model_id}, the model this run sets.")
    return model_id


def run_suite(spec: BenchSpec, args: argparse.Namespace, tasks: list[dict[str, str]], *, suite_size: int,
              model_id: str | None, env_factory: Callable[[], Any],
              run_task: Callable[..., dict[str, Any]],
              after_run: Callable[[list[dict[str, Any]], Path, str | None], None] | None = None,
              reserve_usd: float = 0.0, fail_without_score: bool = False,
              stop_before: Callable[[dict[str, str]], bool] | None = None, charge_cut_offs: bool = True,
              amend: Callable[[dict[str, Any]], None] | None = None) -> int:
    """Run the chosen tasks under the cost cap, saving the report after each one.

    ``run_task(env, task, runs_root=..., logs_dir=...)`` runs one task. ``after_run(results, out, git_sha)`` does the
    end-of-run extras: it runs after the final save and before ``env.close``, also after a crash or Ctrl+C.
    ``reserve_usd`` is the most one task may spend, or an estimate of it: with it, a task starts only if the cap can cover it (KAN-497).
    With ``fail_without_score`` it returns 1 when every task broke down; the report is saved either way.
    ``charge_cut_offs`` off is for a runner that counts its own reserve for a cut-off task (``charge_cut_off``).
    Before each task ``args.task_cap_usd`` is set to the most it may spend (``task_cap``), for ``run_one``'s ``cap_usd``.
    ``stop_before(task)`` true ends the run before that task; ``amend(report)`` adds a runner's own fields to every save."""
    done_check = args.done_check == "on"
    git_sha = checkout_commit()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)  # before the machine: a bad --out starts none (KAN-685)
    env = env_factory()
    results: list[dict[str, Any]] = []
    spent = 0.0
    target = out / f"{spec.prog}-{time.strftime('%Y%m%dT%H%M%S')}.json"
    started_at = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())  # the dashboard's run stamp (UTC)

    planned = len(tasks)
    stopped: dict[str, Any] | None = None

    def save(complete: bool = False, *, ended: bool = False) -> dict[str, Any]:
        hybrid = spec.hybrid and args.hybrid == "on"
        running_plan = spec.planning and args.running_plan == "on"
        planner = args.planner if spec.planning else ""
        done_proof = spec.planning and args.done_proof == "on"
        exact_task = spec.exact_task and args.exact_task == "on"
        name = MODEL_LABELS.get(args.model) or GEMINI_LABELS.get(args.gemini_model or DEFAULT_GEMINI_MODEL, "Gemini")
        report = {"benchmark": spec.benchmark, "harness": "thin", "auto_confirm": True,
                  "started_at": started_at, "git_sha": git_sha, "version": checkout_version(),
                  "model": args.model, "model_id": model_id, "done_check": done_check,
                  "fresh_look": SHARED_SETTINGS["OPERON_FRESH_LOOK"],
                  **({"hybrid": hybrid} if spec.hybrid else {}),
                  **({"running_plan": running_plan, "planner": planner, "done_proof": done_proof}
                     if spec.planning else {}),
                  **({"exact_task": exact_task} if spec.exact_task else {}),
                  **({"password_line": True} if spec.client_password else {}),
                  "label": f"{name} · {spec.title}" + (" · hybrid" if hybrid else "")
                  + (" · running plan" if running_plan else "")
                  + (f" · planner {PLANNER_MODELS[planner]}" if planner else "")
                  + (" · exact task" if exact_task else "")
                  + (" · done proof" if done_proof else "")
                  + (" · done check" if done_check else "")
                  + answered_suffix(answered_summary(results)),
                  "summary": summarize(results), "results": results, "prices": run_prices(results, started_at),
                  # KAN-287: the dashboard flags a run that did not finish its planned tasks (live_bench's fields).
                  "tasks_planned": planned, "suite_size": suite_size, "complete": complete, "budget_stop": stopped,
                  "finished_at": utc_text() if ended else None}
        if amend:
            amend(report)
        write_atomically(target, json.dumps(report, indent=1))
        return report

    finished = False  # True only when the loop ends by itself or at the cap; a crash or Ctrl+C leaves it False
    try:
        save()  # before the first task: a killed process leaves a report to add its cost to (KAN-543)
        for task in tasks:
            if args.max_cost_usd and (spent >= args.max_cost_usd or round(spent + reserve_usd, 6) > args.max_cost_usd):
                known, lost = round(sum(r["cost_usd"] for r in results), 6), lost_stop(results)
                print(f"cost cap ${args.max_cost_usd} reached after {total_cost_text(results, known, 2)}{lost_words(lost)}; "
                      f"stopping before {task['id']}")
                stopped = {"limit_usd": args.max_cost_usd, "spent_usd": known, "tasks_run": len(results),
                           "tasks_planned": planned, **lost}
                break
            if stop_before and stop_before(task):
                break
            args.task_cap_usd = task_cap(getattr(args, "max_task_cost_usd", 0.0), args.max_cost_usd, spent)
            started, wall = time.monotonic(), time.time()
            runs_root = str(out / f"{spec.prog}-runs")
            with record_stopped_task(runs_root, results, lambda run_id: error_result(task, "stopped", "stopped",
                                                                                     run_id=run_id), target):
                try:
                    result = run_task(env, task, runs_root=runs_root, logs_dir=str(out / f"{spec.prog}-logs"))
                except Exception as exc:  # keep going with the next task
                    error = error_text(exc)
                    result = error_result(task, f"setup error: {error}", error,
                                          seconds=round(time.monotonic() - started))
                    result["timing"] = task_timing(None, [], started=wall, setup_s=time.monotonic() - started,
                                                   error_at=time.time())
            if result.get("error"):
                print(f"::warning::task {task['id']} errored: {result['error']}", flush=True)
            if charge_cut_offs:
                charge_cut_off(result)
            spent += capped_cost(result)
            results.append(result)
            label = ("ERROR" if result.get("status") == "error" else "TIMEOUT" if result.get("status") == "timed_out"
                     else "PASS" if result["passed"] else "fail")
            print(f"{label} {task['domain']} {task['id'][:8]} {cost_text(result)} {result['seconds']}s", flush=True)
            save()  # after every task: a later failure or Ctrl+C must not lose finished scores
        finished = True
    finally:
        try:
            with shown_if_unsaved(lambda: print_saved(results, summarize(results))):
                save(complete=finished, ended=True)
        finally:
            try:
                if after_run:
                    after_run(results, out, git_sha)
            finally:
                close = getattr(env, "close", None)
                if close:
                    close()
    print(json.dumps(summarize(results), indent=1), f"\nreport: {target}")
    asked = MODEL_LABELS.get(args.model) or model_id or args.model or "Gemini"
    if said := answered_words(answered_summary(results), asked):
        print(f"::warning::{said}")
    if fail_without_score and no_score(results):
        print(f"::error::{no_score_line(results)}")
        return 1
    return 0
