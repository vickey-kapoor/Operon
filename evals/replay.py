"""Record a real Gemini run and replay it through the real loop for free (KAN-167).

**Record.** A paid benchmark run (a batch run, KAN-165) already saves, for each
step, Gemini's answer (``computer_use_raw.json``) and the action Operon then ran
(``run.jsonl``). :func:`record_run` folds one run folder into a small recording: the
task, the settings that shape the loop, every model answer in order and every action
Operon ran. ``python -m evals.live_bench --keep-screens`` writes one per thin-harness
Gemini computer-use task to ``<report>/recordings/<task>.json``, so a batch
artifact carries them.

**Replay.** :func:`replay` runs the recorded task again through the real
``AgentLoop``, the real computer-use backend and the thin harness, with Gemini
replaced by the recorded answers and the screen by a blank frame of the recorded
size. Nothing is paid and nothing is clicked. The loop must run the same actions in
the same order as it did for real; when a code change makes it do something else
with the same model answers, the replay says at which step and what changed.

Recordings that CI replays live in ``evals/recordings/`` (``tests/evals/test_replay.py``).
Add one by copying it there from a batch artifact. Their screenshots are never
kept: a recording holds only the model's text and actions, and how each action ended. Of a tool
call it keeps the tool's name and whether it worked, not what the tool answered (KAN-448).

    python -m evals.replay record .var/runs/<run_id> --task NAME --mode desktop > rec.json
    python -m evals.replay check evals/recordings/*.json

Only thin-harness runs replay (the full harness also asked a Gemini critic, which is not
recorded). A Claude or GPT run (``OPERON_*_BACKEND=model``, KAN-168) replays too (KAN-251,
recording format 2): its per-turn answers are read from the files its backend saves
(``computer_use_turns.json``, ``model_raw.json``) and handed back through a replay client of
the same shape (``answer_format``: gemini, claude, openai_responses, openai_chat). A ``hybrid``
run (a desktop app and a browser on one machine) ran through the desktop loop, so it replays
through the desktop path; the recording keeps the ``hybrid`` label (KAN-178).
A replay patches settle detection's sleep and clock with a fake clock, so any settle
wait during a replay takes no real time (not on a real executor, KAN-249).

A replay says how far the run still matches (``matched_steps`` of ``total_steps``, KAN-250) and,
for a recording that stored its ``model_view`` (the screen size sent, the prompt file and the tool
list), what the model would now see differently. That is information, not a failure: only a paid
run can judge it.

    python -m evals.replay stamp [paths]     # add model_view to recordings that lack one
    python -m evals.replay play REC --osworld-url URL --json   # replay on a real OSWorld desktop
"""

from __future__ import annotations

import argparse
import hashlib
import json
import ntpath
import os
import posixpath
import re
import subprocess
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from PIL import Image

RECORDINGS_DIR = Path(__file__).resolve().parent / "recordings"
FORMAT = 2
FORMATS = (1, 2)  # format 1 (before KAN-251) is Gemini only and has no model_view
ANSWER_FORMATS = ("gemini", "claude", "openai_responses", "openai_chat")
_ADAPTER_FORMATS = {"claude_native": "claude", "openai_native": "openai_responses", "openai_compat": "openai_chat"}
# Settings a recording does not carry: secrets, storage paths, hosts and URLs of the
# machine that ran it, and test-only switches (OPERON_ALLOWED_FILE_ROOTS is kept: it
# decides which file actions need approval). Every other setting the run had (trust gate,
# permission mode, tools, zoom, platform, ...) is restored for the replay. OPERON_ENVIRONMENT
# names the machine's host or provider and is skipped, except for the benchmark machines in
# _WORDING_ENVIRONMENTS, which have their own prompt, launch_app text or app list (KAN-615).
# Any other provider but live has its own platform, which is recorded as
# OPERON_DESKTOP_PLATFORM in place of the host's setting (KAN-621).
_SETTINGS_SKIPPED = re.compile(
    r"(KEY|KEYS|TOKEN|ROOT|DIR|URL|BUNDLE|IMAGE|HOSTS|ORIGINS|VERTEX|TRACE|"
    r"TEST_SAFE_MODE|STRICT_ERRORS|ALLOW_UNAUTHENTICATED|ENVIRONMENT|TIMEOUT|RETAIN_DAYS|TTL_S)$|VERTEX"
)
_WORDING_ENVIRONMENTS = ("osworld", "waa")
# The action fields compared between the recording and the replay. ``modifiers`` are the keys
# held during a click, scroll or drag (KAN-292): a shift-click that turns into a plain click is a
# change in behavior (KAN-313). They are compared by canonical name in any order ("Shift" and
# "shift", ctrl+shift and shift+ctrl read the same), like the executors' own key checks (KAN-315).
# The words of a pause question are the one value not compared as written (see ``_compared``, KAN-666).
_ACTION_FIELDS = (
    "action_type", "x", "y", "x_end", "y_end", "text", "key", "url", "press_enter",
    "clear_before_typing", "scroll_amount", "horizontal", "modifiers", "wait_ms", "tool", "tool_args",
    "target_element_id", "selector", "proof_steps", "choices",
)
# AgentAction fields left out of the comparison: ``actions`` is compared child by child in
# ``compact_action``, and the loop fills in ``target_context`` and ``is_input_zone``.
_ACTION_FIELDS_NOT_COMPARED = frozenset({"target_context", "is_input_zone", "actions"})
_NO_MODEL_CALL = "No model call"
# How far a batch or a type got (KAN-438): saved for each step and given back by the replay on a
# success as much as on a failure, since a batch or type a page dialog stopped is a success.
_PROGRESS_FIELDS = (
    "batch_failed_index", "inner_failed_indexes", "inner_stopped_indexes", "typed_prefix_chars",
    "stopped_before_typing",
)
# Run files from before the typed fields (KAN-344) say this only in the detail text, so a success
# that holds one keeps its detail for the done check to read.
_STOP_MARKS = ("stopped before typing", "inner batch stopped at")
_WINDOWS_PATH = re.compile(r"^[A-Za-z]:[\\/]")
_NO_HOME = {True: r"C:\Users\replay", False: "/home/replay"}  # by "is Windows", for a run that saved no home folder


class RecordingError(ValueError):
    """The run folder cannot be turned into a recording that replays."""


# Settings that make the loop call a model outside the backend's own turn (the done checker at each done,
# the intent check before a risky auto-approved action, the planner model, the lesson after a failed run).
# A recording holds only the backend's answers, so a replay with one on would build a real Gemini client and
# make paid calls (Codex on #498). Found by grepping ``GeminiHttpClient`` and ``AnthropicHttpClient``
# in ``src/operon/agent/loop.py``; the other HTTP calls in the loop (hitl webhook, http_get) are not model calls.
_UNRECORDED_MODEL_CALLS = {
    "OPERON_DONE_CHECK": "the done check",
    "OPERON_INTENT_CHECK": "the intent check",
    "OPERON_SUBTASK_PLANNER": "the planner model",
    "OPERON_LESSONS": "the lesson writer",
}
_ON = frozenset({"1", "true", "on", "yes"})


def message_text(exc: BaseException) -> str:
    """The whole masked message of ``exc``, as ``bench_runner.message_text``: a report helper may not import that module
    (a test in ``tests/ci/test_pr_gate.py``). Never raises; if it cannot be masked, it is withheld (KAN-689)."""
    from operon.core.secret_text import WITHHELD, saved_text

    try:
        return saved_text(str(exc))
    except Exception:  # fail closed: the raw text must not get out
        return WITHHELD


def require_no_unrecorded_model_calls(settings: dict) -> None:
    """Refuse settings that turn on a model call the recording does not capture (raises :class:`RecordingError`)."""
    for name, what in _UNRECORDED_MODEL_CALLS.items():
        if str(settings.get(name) or "").strip().lower() in _ON:
            raise RecordingError(
                f"{name} is on: {what} makes a model call that a recording does not capture, so a replay "
                "would make a real (paid) call. Record and replay runs with it off.")


# The recording modes; a hybrid run used the desktop loop (KAN-178).
MODES = ("browser", "desktop", "hybrid")


def loop_mode(mode: str) -> str:
    """The loop a recording of ``mode`` runs through: hybrid runs used the desktop loop."""
    if mode == "hybrid":
        return "desktop"
    if mode in ("browser", "desktop"):
        return mode
    raise RecordingError(f"unknown recording mode {mode!r}; use browser, desktop or hybrid")


def _profile(name: str):
    """The registry profile ``name`` (a profile missing from models.yaml cannot replay)."""
    from operon.agent.backends.model_adapter.registry import (
        ModelRegistryError,
        resolve_profile,
    )

    try:
        return resolve_profile(name)
    except ModelRegistryError as exc:
        raise RecordingError(f"model profile {name!r} cannot be used to replay: {exc}") from exc


def backend_key_for(mode: str) -> str:
    """The setting that picks the backend of the loop a ``mode`` run goes through."""
    return "OPERON_BROWSER_BACKEND" if loop_mode(mode) == "browser" else "OPERON_DESKTOP_BACKEND"


def model_profile_name(settings: dict, mode: str) -> str | None:
    """The model profile the run used, when the backend of its own loop was ``model``; None for
    Gemini. Only that loop's key counts: a browser backend set to ``model`` does not make a desktop
    run a model run."""
    key = backend_key_for(mode)
    if str(settings.get(key) or "").strip().lower() == "model":
        name = str(settings.get("OPERON_MODEL_PROFILE") or "").strip()
        if not name:
            raise RecordingError(f"{key}=model but the run has no OPERON_MODEL_PROFILE to replay with")
        return name
    return None


def answer_format(settings: dict, mode: str) -> str:
    """The shape of the model's saved answers: ``gemini`` (the default), ``claude``,
    ``openai_responses`` or ``openai_chat``, read from the backend key of the loop ``mode`` runs
    through (a hybrid run uses the desktop loop)."""
    name = model_profile_name(settings, mode)
    if name is None:
        return "gemini"
    adapter = _profile(name).adapter
    if adapter not in _ADAPTER_FORMATS:
        raise RecordingError(f"model profile {name} uses adapter {adapter}, which has no replay client")
    return _ADAPTER_FORMATS[adapter]


# ── record ──────────────────────────────────────────────────────────────────


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _step_logs(run_dir: Path) -> list[dict]:
    path = run_dir / "run.jsonl"
    if not path.is_file():
        raise RecordingError(f"{run_dir}: no run.jsonl")
    steps = []
    # not splitlines(): it also breaks a row at characters such as U+2028, which JSON keeps as they are
    for line in path.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        record = json.loads(line)
        if "step_index" in record and "executed_action" in record:
            steps.append(record)
    return sorted(steps, key=lambda r: r["step_index"])


def compact_action(action: dict | None) -> dict | None:
    """The fields of an action that the replay compares (children of a batch too)."""
    if action is None:
        return None
    out = {k: action[k] for k in _ACTION_FIELDS if action.get(k) is not None}
    if "modifiers" in out:
        from operon.core.held_keys import held_keys_label

        held = out.pop("modifiers")
        if isinstance(held, str):  # a hand-edited "Shift" is one key, not five; "" is none
            held = [held] if held else []
        if not isinstance(held, list) or not all(isinstance(k, str) and k.strip() and "+" not in k for k in held):
            raise RecordingError(f"modifiers must be a list of key names, one key each, not {held!r}")
        if held:  # a hand-edited [] holds no key, like a replay with none
            out["modifiers"] = sorted({held_keys_label([key]) for key in held})  # Shift and Shift_L are one key
    if action.get("actions"):
        out["actions"] = [compact_action(a) for a in action["actions"]]
    return out


def _inside(candidate: Path, run_dir: Path) -> Path | None:
    """``candidate`` when it is a file whose real path lies inside ``run_dir``, else None.

    A path read from run.jsonl is data: a copied or edited run folder can name any file, and
    a symlink inside the folder can point out of it (KAN-410). Real paths on both sides, a
    plain startswith with a trailing separator, like ``safe_run_dir``."""
    base = os.path.realpath(run_dir)
    full = os.path.realpath(candidate)
    if not full.startswith(base.rstrip(os.sep) + os.sep):
        return None
    return Path(full) if os.path.isfile(full) else None


def _local(path: str | None, run_dir: Path) -> Path | None:
    """An artifact path from run.jsonl, kept only inside ``run_dir`` (KAN-410). The folder may
    have been copied out of the runs root, e.g. into a benchmark artifact, and a Windows
    run's paths may be read on Linux, so the ``step_*`` part is looked up again inside it."""
    if not path:
        return None
    original = Path(path)
    found = _inside(original, run_dir)
    if found is not None:
        return found
    parts = PureWindowsPath(path).parts if "\\" in path else original.parts
    for i, part in enumerate(parts):
        if part.startswith("step_"):
            found = _inside(run_dir.joinpath(*parts[i:]), run_dir)
            if found is not None:
                return found
    return None


def recordable_settings(settings: dict) -> dict[str, str]:
    """The run's settings as environment values, without the machine-specific ones."""
    out: dict[str, str] = {}
    for name, value in settings.items():
        if (
            value is None
            or value == "<set>"
            or name in ("harness_profile_resolved", "operon_version", "code_commit", "code_modified",
                        "prompt_fingerprint")
            or (_SETTINGS_SKIPPED.search(name)
                and not (name == "OPERON_ENVIRONMENT" and value in _WORDING_ENVIRONMENTS))
        ):
            continue
        if isinstance(value, bool):
            out[name] = "true" if value else "false"
        elif isinstance(value, (list, tuple)):
            out[name] = ",".join(str(v) for v in value)
        else:
            out[name] = str(value)
    machine = str(settings.get("OPERON_ENVIRONMENT") or "")
    if machine not in ("", "live", *_WORDING_ENVIRONMENTS):
        from operon.environments import get_provider

        try:
            out["OPERON_DESKTOP_PLATFORM"] = get_provider(machine).platform()
        except ValueError:  # an unknown name: the recorded setting is all there is
            pass
    return out


def _planned_controls(action: Any) -> set[tuple[str, str]]:
    """The ``(id, op)`` pairs the model's own ``act_on_controls`` calls name, nested batches included."""
    if not isinstance(action, dict):
        return set()
    if action.get("action_type") == "batch":
        children = action.get("actions")
        return {pair for child in children for pair in _planned_controls(child)} if isinstance(children, list) else set()
    args = action.get("tool_args")
    items = args.get("actions") if action.get("tool") == "act_on_controls" and isinstance(args, dict) else None
    return {
        (str(item.get("id", "")).strip(), str(item.get("op", "")).strip().lower())
        for item in (items if isinstance(items, list) else []) if isinstance(item, dict)
    }


def recordable_tool_outputs(executed: dict) -> list[dict]:
    """What a recording keeps of the tool calls a step ran (KAN-448): each tool's name and whether it worked.

    Never the answer itself: it can hold a file, a command's output or a page, so be long or hold a secret. The
    done check (``agent/done_proof.py``) reads one more thing, the ``a1 click: ok`` lines of ``act_on_controls``;
    those are written again from the ids and ops the model asked for, without the note after them."""
    from operon.agent.done_proof import _STRUCTURE_OK

    planned = _planned_controls(executed.get("action"))
    kept = []
    for output in executed.get("tool_outputs") or []:
        lines = []
        if output["tool"] == "act_on_controls":
            found = [(m.group(1), m.group(2).lower()) for m in _STRUCTURE_OK.finditer(output.get("output") or "")]
            lines = [f"{cid} {op}: ok" for cid, op in found if (cid, op) in planned]
        kept.append({"tool": output["tool"], "ok": bool(output["ok"]), "output": "\n".join(lines)})
    return kept


# How ``executor/batch_detail.py`` starts the detail of a batch (nested ones too) that failed on a tool call.
_FAILED_ON_TOOL = re.compile(r"(?:Batch failed on batch: )*Batch failed on tool: ")


def recordable_detail(executed: dict) -> str:
    """The step's detail, without the answer of a failed tool call it quotes (KAN-448).

    The done check reads two things there, both kept: whether the call was refused before it ran, and, in a run
    file without the typed field, where a nested batch stopped."""
    from operon.agent.done_proof import _fail_indexes, _refused_before_running

    detail = executed.get("detail") or "done"
    if executed.get("success", True):
        return detail  # a tool that worked says only "ran"
    failed = _FAILED_ON_TOOL.match(detail)
    if failed is None and (executed.get("action") or {}).get("action_type") != "tool":
        return detail
    start = failed.group() if failed else ""
    refused = _refused_before_running({**executed, "detail": detail[len(start):]})
    marks = "".join(f"; inner batch failed at {index}" for index in _fail_indexes(executed)) if failed else ""
    return f"{start}the tool call failed{'; nothing was done' if refused else ''}{marks}"


def logged_steps(run_dir: Path) -> list[dict]:
    """Each logged step's action and execution outcome, as the replay compares them."""
    steps = []
    for step in _step_logs(Path(run_dir)):
        executed = step.get("executed_action") or {}
        origin = (step.get("perception") or {}).get("monitor_origin") or [0, 0]
        steps.append({
            "step": step["step_index"],
            "action": compact_action(executed.get("action")),
            "success": bool(executed.get("success", True)),
            "detail": recordable_detail(executed),
            "failure_category": executed.get("failure_category"),
            **{name: executed.get(name) for name in _PROGRESS_FIELDS},
            # Only on a step that ran a tool, so every other step is recorded as before.
            **({"tool_outputs": outputs} if (outputs := recordable_tool_outputs(executed)) else {}),
            # The captured monitor's origin (a secondary monitor's is not 0, 0).
            "monitor_origin": [int(origin[0]), int(origin[1])],
        })
    return steps


def _run_folders(host: dict, settings: dict, steps: list[dict]) -> dict[str, str]:
    """Where the run's own folder and Operon's folders were on the run's machine (KAN-707), as its path strings.

    Read from the run's own files, never from this machine: the run folder from its logged screenshot, the rest
    from its folder settings or, for one not set, from where ``operon.core.paths`` puts it."""
    pure: type[PurePath] = PureWindowsPath if host.get("os") == "nt" else PurePosixPath
    home = pure(host.get("home") or _NO_HOME[pure is PureWindowsPath])
    cwd = pure(host.get("cwd") or home)

    def setting(name: str) -> PurePath | None:
        value = pure(settings[name]) if settings.get(name) else None
        # A "~" stays as written: the guard expands it for some of its checks and not for others.
        return value if value is None or value.parts[:1] == ("~",) else cwd / value

    run = next((folder.parent for step in steps if step.get("before_artifact_path")
                for folder in (cwd / step["before_artifact_path"]).parents if folder.name.startswith("step_")), None)
    config = setting("OPERON_CONFIG_DIR") or home / ".operon"
    runtime = setting("OPERON_RUNTIME_ROOT")
    if runtime is None and run is not None and (run.parent.parent.name == ".var" or run.parent.parent == config):
        runtime = run.parent.parent  # <checkout>/.var/runs/<run id>, or <config>/runs/<run id> for a pip install
    if runtime is None:  # the same two places: a checkout has a commit
        runtime = cwd / ".var" if settings.get("code_commit", "unknown") else config
    folders = {
        "run": run,
        "config": config,
        "runtime": runtime,
        "runs": setting("OPERON_RUNS_ROOT") or runtime / "runs",
        "browser_artifacts": setting("OPERON_BROWSER_ARTIFACTS_ROOT") or runtime / "browser-artifacts",
        "desktop_artifacts": setting("OPERON_DESKTOP_ARTIFACTS_ROOT") or runtime / "desktop-artifacts",
        "har": setting("OPERON_BROWSER_HAR_DIR"),
    }
    return {name: str(folder) for name, folder in folders.items() if folder is not None}


def _run_host(run_dir: Path, steps: list[dict]) -> dict:
    """The operating system the run's file paths follow and its home folder: from the
    run's ``host.json``, or, for an older run, guessed from its logged paths (a Windows
    run may be recorded from a folder copied to Linux)."""
    if (run_dir / "host.json").is_file():
        return _read_json(run_dir / "host.json")
    paths = [str((s.get("perception_debug") or {}).get("raw_response_artifact_path") or "") for s in steps]
    if any(_WINDOWS_PATH.match(p) for p in paths):
        system = "nt"
    elif any(p.startswith("/") for p in paths):
        system = "posix"
    else:  # relative paths: recorded where it ran
        system = os.name
    return {"os": system, "home": str(Path.home()) if system == os.name else None}


def _step_answers(fmt: str, step_dir: Path) -> list[dict]:
    """The model answers one step's folder holds for a Claude or GPT run, in order. A step
    with no answer file made no model call (a held GPT action run after approval)."""
    if fmt == "claude":
        turns, raw = step_dir / "computer_use_turns.json", step_dir / "computer_use_raw.json"
        if turns.is_file():  # every turn of the step, zoom turns included
            saved = _read_json(turns)
            return list(saved) if isinstance(saved, list) else [saved]  # a withheld file is one object
        return [_read_json(raw)] if raw.is_file() else []
    raw = step_dir / "model_raw.json"
    return [_read_json(raw)] if raw.is_file() else []


def _gate_urls(run_dir: Path) -> list[str | None]:
    """The page URLs the trust gate judged before each action (logged only when it has
    a domain allowlist), in order."""
    path = run_dir / "trust_gate_urls.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line).get("url") for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _unmasked(answers: Any, step_index: int | None, what: str = "model answer") -> Any:
    """``answers`` as read from a step's files, refused when a secret was masked in them or they were
    withheld (KAN-426): replaying such an answer would show a difference the run never had."""
    from operon.core.secret_text import REDACTED, WITHHELD

    saved = json.dumps(answers, ensure_ascii=False)
    if REDACTED in saved or WITHHELD in saved:
        raise RecordingError(
            f"{'' if step_index is None else f'step {step_index}: '}the saved {what} has a secret masked or was withheld, "
            "so this run cannot be recorded")
    return answers


def record_run(run_dir: Path, *, task: str, mode: str, intent: str | None = None,
               outcome: str | None = None) -> dict:
    """One run folder as a replayable recording (raises :class:`RecordingError`)."""
    run_dir = Path(run_dir)
    run_mode = loop_mode(mode)
    settings = _read_json(run_dir / "settings.json") if (run_dir / "settings.json").is_file() else {}
    require_no_unrecorded_model_calls(recordable_settings(settings))
    fmt = answer_format(settings, run_mode)
    profile_name = model_profile_name(settings, run_mode)
    # New runs record the profile they resolved to; older ones only the raw env, where an
    # unset value meant the full harness for Gemini computer use (the json backend and any
    # other value never replay either).
    backend_key = backend_key_for(run_mode)
    backend = (settings.get(backend_key) or "computer_use").lower()
    resolved = (settings.get("harness_profile_resolved") or "").lower()
    requested = (settings.get("OPERON_HARNESS_PROFILE") or "").lower()
    if resolved:
        thin = resolved == "thin" and backend != "json"
    else:
        thin = backend in ("computer_use", "model") and requested == "thin"
    if not thin:
        raise RecordingError(
            "only thin-harness runs replay (the full harness's critic is not recorded); runs saved "
            "before the thin default must have OPERON_HARNESS_PROFILE=thin to replay")
    state = _read_json(run_dir / "state.json") if (run_dir / "state.json").is_file() else {}
    steps = _step_logs(run_dir)
    if not steps:
        raise RecordingError(f"{run_dir}: no completed steps")
    turns: list[dict] = []
    size: tuple[int, int] | None = None
    for step in steps:
        frame = _local(step.get("before_artifact_path"), run_dir)
        if fmt == "gemini":
            debug = step.get("perception_debug") or {}
            raw = _local(debug.get("raw_response_artifact_path"), run_dir)
            prompt = _local(debug.get("prompt_artifact_path"), run_dir)
            if raw is None or prompt is None:
                raise RecordingError(f"step {step['step_index']}: the model answer was not saved")
            if not prompt.read_text(encoding="utf-8").startswith(_NO_MODEL_CALL):
                # Every answer of the step (retries and zoom included) when the client
                # listed them; otherwise the step's one answer.
                answers = _inside(raw.parent / "computer_use_answers.json", run_dir)
                saved = _unmasked(_read_json(answers if answers is not None else raw), step["step_index"])
                turns.extend(saved if answers is not None else [saved])
        elif frame is None:
            raise RecordingError(f"step {step['step_index']}: no screenshot to find the step's folder from")
        else:
            turns.extend(_unmasked(_step_answers(fmt, frame.parent), step["step_index"]))
        if size is None and frame is not None:
            with Image.open(frame) as image:
                size = image.size
    if size is None:
        raise RecordingError(f"{run_dir}: no screenshot to take the screen size from")
    host = _run_host(run_dir, steps)
    recording = {
        "format": FORMAT,
        "answer_format": fmt,
        "model_profile": profile_name,
        "task": task,
        "mode": mode,
        "intent": intent or state.get("intent") or "",
        "outcome": outcome,
        "status": state.get("status"),
        "stop_reason": state.get("stop_reason"),
        "max_steps": state.get("max_steps"),
        "permission_mode": state.get("permission_mode"),
        "screen": {"width": size[0], "height": size[1]},
        "settings": recordable_settings(settings),
        "host": {**host, "folders": _unmasked(_run_folders(host, settings, steps), None, "folder list")},
        # The folder the run worked in: picked for it, or OPERON_WORK_FOLDER (KAN-693).
        "work_folder": _unmasked(state.get("work_folder"), None, "work folder"),
        "gate_urls": _gate_urls(run_dir),
        "turns": turns,
        # run.jsonl is masked too (KAN-433): a "[secret]" logged action is not what ran.
        "steps": [_unmasked(step, step["step"], "step log") for step in logged_steps(run_dir)],
    }
    kept = recordable_settings(settings)
    with loop_environment(kept):
        recording["model_view"] = model_view(mode, kept, size)
    return recording


# ── what the model sees (KAN-250) ───────────────────────────────────────────


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git_sha() -> str | None:
    try:
        out = subprocess.run(  # a fixed command, no shell
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent, capture_output=True,
            text=True, timeout=10, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None if out.returncode == 0 else None


def _prompt_file(fmt: str, environment: str) -> Path:
    from operon.api.runtime.services import _claude_prompt_name, desktop_prompt_name
    from operon.core.paths import prompts_dir

    if fmt == "gemini":
        return prompts_dir() / ("browser_computer_use_prompt.txt" if environment == "browser" else desktop_prompt_name())
    if fmt == "claude":
        return prompts_dir() / _claude_prompt_name(environment)
    return prompts_dir() / "model_adapter_task_prompt.txt"


def _sent_size(fmt: str, profile_name: str | None, width: int, height: int) -> list[int]:
    """The screenshot size the backend sends for a ``width`` x ``height`` screen."""
    if fmt == "claude":
        from operon.agent.backends.browser_claude_computer_use import _MAX_LONG_EDGE

        ratio = min(1.0, _MAX_LONG_EDGE / max(width, height))
        return [width, height] if ratio >= 1.0 else [max(1, round(width * ratio)), max(1, round(height * ratio))]
    if fmt in ("openai_responses", "openai_chat") and profile_name:
        from operon.agent.backends.model_adapter.images import target_size

        return list(target_size(width, height, _profile(profile_name).image))
    return [width, height]


def _gemini_declarations(environment: str) -> list[dict]:
    """The function declarations the Gemini backend really sends, built with no client and no key:
    the services' own list (the desktop launcher, the enabled tools, the offered structure
    tools) plus the ``give_up`` function the backend appends, and ``ask_user``
    with ``OPERON_ASK_USER`` on."""
    from operon.agent import structure
    from operon.agent.ask_user import GEMINI_DECLARATION, ask_user_on
    from operon.agent.backends.browser_computer_use import GIVE_UP_FUNCTION
    from operon.agent.backends.desktop_computer_use import launch_app_function
    from operon.agent.tools import enabled_tools, function_declarations

    out: list[dict] = [launch_app_function()] if environment == "desktop" else []
    out += function_declarations(enabled_tools())
    if structure.structure_enabled():
        out += structure.function_declarations()
    return [*out, GIVE_UP_FUNCTION, *([GEMINI_DECLARATION] if ask_user_on() else [])]


def _gemini_skill_text() -> str:
    """The extra prompt text the Gemini backend adds: the enabled tools' notes and, with a
    structure switch on, the offered structure tools' note."""
    from operon.agent import structure
    from operon.agent.tools import enabled_tools, skill_text

    return skill_text(enabled_tools()) + (structure.structure_skill_text() if structure.structure_enabled() else "")


def _backend_tools(fmt: str, profile_name: str | None, environment: str) -> list[dict] | None:
    """The tool list the backend for ``fmt`` really sends, built with no model call and no key
    (KAN-245): Gemini's function declarations are not what a Claude or GPT run was offered.
    None when this backend's list cannot be built offline ("not recorded", never "changed")."""
    try:
        if fmt == "claude":
            from operon.agent.ask_user import CLAUDE_TOOL, ask_user_on
            from operon.clients.anthropic_computer_use import (
                COMPUTER_TOOLSET,
                COMPUTER_TOOLSET_WITH_ZOOM,
                NAVIGATE_TOOL,
                launch_app_tool,
                zoom_enabled,
            )

            custom = launch_app_tool() if environment == "desktop" else NAVIGATE_TOOL
            asks = [CLAUDE_TOOL] if ask_user_on() else []
            return [COMPUTER_TOOLSET_WITH_ZOOM if zoom_enabled() else COMPUTER_TOOLSET, custom, *asks]
        if fmt == "openai_responses":
            from operon.agent.backends.model_adapter.openai_native import _custom_tools

            return [{"type": "computer"}, *_custom_tools(environment)]
        if fmt == "openai_chat" and profile_name:
            from operon.agent.backends.model_adapter.actions import CoordinateMapper
            from operon.agent.backends.model_adapter.formats import get_format
            from operon.agent.backends.model_adapter.formats.base import PromptContext

            # A format's tools() reads only the environment; the rest is a blank stand-in.
            ctx = PromptContext(
                intent="", environment="desktop" if environment == "desktop" else "browser",
                mapper=CoordinateMapper("pixels", 1, 1, 1, 1), task_prompt="")
            tools = get_format(_profile(profile_name).parser).tools(ctx)
            return list(tools or [])
    except Exception:  # a list that cannot be built offline is "not recorded"
        return None
    return None


def _tool_name(tool: dict) -> str:
    return str(tool.get("name") or (tool.get("function") or {}).get("name") or tool.get("type"))


def model_view(mode: str, settings: dict, screen: Any) -> dict:
    """What the model is given, in a form that is cheap to compare (KAN-250): the screen size and the
    size sent, the prompt template file (hashed as a file, not as the rendered text) and the tool
    list. Call it inside :func:`loop_environment` so the recorded settings (platform, tools) apply."""
    from operon.agent.ask_user import ask_user_instruction
    from operon.agent.batch_hint import batch_instruction
    from operon.agent.done_proof import proof_instruction
    from operon.agent.exact_task import exact_task_instruction
    from operon.agent.give_up_line import give_up_instruction
    from operon.agent.running_plan import plan_prompt_note
    from operon.core.settings import get_settings

    environment = loop_mode(mode)
    fmt = answer_format(settings, environment)
    profile_name = model_profile_name(settings, environment)
    width, height = (screen if isinstance(screen, (tuple, list)) else (screen["width"], screen["height"]))
    prompt = _prompt_file(fmt, environment)
    # Line endings are not content: a Windows checkout reads the same prompt.
    prompt_bytes = prompt.read_bytes().replace(b"\r\n", b"\n")
    if fmt == "gemini":
        declarations: list[dict] | None = _gemini_declarations(environment)
    else:
        declarations = _backend_tools(fmt, profile_name, environment)
    tools = None if declarations is None else {
        "names": [_tool_name(d) for d in declarations],
        "sha256": _sha(json.dumps(declarations, sort_keys=True, default=str).encode("utf-8")),
    }
    prompt_record = {"file": prompt.name, "sha256": _sha(prompt_bytes)}
    if fmt == "gemini":
        prompt_record["extra_sha256"] = _sha(_gemini_skill_text().replace("\r\n", "\n").encode("utf-8"))
    # Every backend appends this line to its instructions; it is empty unless OPERON_DONE_PROOF is on,
    # so a recording made with it off keeps the same fingerprint.
    proof = proof_instruction()
    if proof:
        prompt_record["proof_sha256"] = _sha(proof.replace("\r\n", "\n").encode("utf-8"))
    # And the exact-task line (KAN-671, OPERON_EXACT_TASK), appended with the proof line; empty when off.
    exact = exact_task_instruction()
    if exact:
        prompt_record["exact_task_sha256"] = _sha(exact.replace("\r\n", "\n").encode("utf-8"))
    # Same for the batch hint (KAN-85, OPERON_BATCH_HINT): appended wherever the proof line is, empty when off.
    batch = batch_instruction()
    if batch:
        prompt_record["batch_sha256"] = _sha(batch.replace("\r\n", "\n").encode("utf-8"))
    # And the running-plan note (KAN-388, OPERON_RUNNING_PLAN): empty when off.
    if get_settings().running_plan:
        prompt_record["plan_sha256"] = _sha(plan_prompt_note().replace("\r\n", "\n").encode("utf-8"))
    # And the give-up line (KAN-524, OPERON_GIVE_UP_LINE): only the native Claude and GPT backends append it.
    give_up = give_up_instruction() if fmt in ("claude", "openai_responses") else ""
    if give_up:
        prompt_record["give_up_sha256"] = _sha(give_up.replace("\r\n", "\n").encode("utf-8"))
    # And the ask_user line (KAN-575, OPERON_ASK_USER): empty when off; of the chat formats only neutral tools has it.
    asks = fmt != "openai_chat" or bool(profile_name and _profile(profile_name).parser == "neutral_tools")
    ask_line = ask_user_instruction() if asks else ""
    if ask_line:
        prompt_record["ask_user_sha256"] = _sha(ask_line.replace("\r\n", "\n").encode("utf-8"))
    view = {
        "screen": [int(width), int(height)],
        "sent": _sent_size(fmt, profile_name, int(width), int(height)),
        "prompt": prompt_record,
        "tools": tools,
        # OPERON_KEEP_SCREENSHOTS (KAN-85) changes how many screenshots each request holds; 0 = all.
        "keep_screenshots": get_settings().keep_screenshots,
        "computed_at": _git_sha(),
    }
    # OPERON_SHORT_CONTEXT (KAN-395): written only when on, so a recording made with it off is unchanged.
    if get_settings().short_context:
        view["short_context"] = True
    return view


def model_view_changes(old: dict | None, new: dict) -> list[str] | None:
    """Plain sentences for what the model would now see differently; None when ``old`` was not recorded."""
    if not isinstance(old, dict):
        return None
    out: list[str] = []
    judge = "only a paid run can judge this"
    if old.get("sent") != new["sent"] or old.get("screen") != new["screen"]:
        was, now = old.get("sent"), new["sent"]
        out.append(f"the model would now see the screen at {now[0]}x{now[1]} instead of "
                   f"{'x'.join(map(str, was)) if was else '?'}; {judge}")
    old_prompt = old.get("prompt") or {}
    if old_prompt.get("file") != new["prompt"]["file"]:
        out.append(f"the model would now see a different prompt file ({old_prompt.get('file')} -> "
                   f"{new['prompt']['file']}); {judge}")
    elif old_prompt.get("sha256") != new["prompt"]["sha256"]:
        out.append(f"the model would now see a different prompt ({new['prompt']['file']} changed); {judge}")
    elif "extra_sha256" in old_prompt and "extra_sha256" in new["prompt"] \
            and old_prompt["extra_sha256"] != new["prompt"]["extra_sha256"]:
        out.append(f"the model would now see different tool notes added to the prompt; {judge}")
    elif old_prompt.get("proof_sha256") != new["prompt"].get("proof_sha256"):
        out.append(f"the model would now see a different done-proof instruction; {judge}")
    elif old_prompt.get("exact_task_sha256") != new["prompt"].get("exact_task_sha256"):
        out.append(f"the model would now see a different exact-task line; {judge}")
    elif old_prompt.get("batch_sha256") != new["prompt"].get("batch_sha256"):
        out.append(f"the model would now see a different batch hint; {judge}")
    elif old_prompt.get("plan_sha256") != new["prompt"].get("plan_sha256"):
        out.append(f"the model would now see a different running-plan note; {judge}")
    elif old_prompt.get("give_up_sha256") != new["prompt"].get("give_up_sha256"):
        out.append(f"the model would now see a different give-up line; {judge}")
    elif old_prompt.get("ask_user_sha256") != new["prompt"].get("ask_user_sha256"):
        out.append(f"the model would now see a different ask_user line; {judge}")
    # A recording from before this field was kept every screenshot (0).
    if old.get("keep_screenshots", 0) != new.get("keep_screenshots", 0):
        out.append(f"the model would now be sent a different number of earlier screenshots "
                   f"({old.get('keep_screenshots', 0)} -> {new.get('keep_screenshots', 0)}, 0 is all); {judge}")
    if old.get("short_context", False) != new.get("short_context", False):
        state = "condensed" if new.get("short_context") else "whole"
        out.append(f"the model would now be sent its earlier turns {state} (OPERON_SHORT_CONTEXT); {judge}")
    old_tools, new_tools = old.get("tools") or {}, new.get("tools")
    # null means "not recorded" (the backend's list cannot be built offline), never "changed"
    if new_tools is not None and ("tools" not in old or old["tools"] is not None) and old_tools.get("sha256") != new_tools["sha256"]:
        was, now = old_tools.get("names") or [], new_tools["names"]
        added, removed = [n for n in now if n not in was], [n for n in was if n not in now]
        detail = "; ".join(x for x in (f"added {', '.join(added)}" if added else "",
                                       f"removed {', '.join(removed)}" if removed else "") if x)
        out.append(f"the model would now be offered different tools ({detail or 'a description changed'}); {judge}")
    return out


# ── replay ──────────────────────────────────────────────────────────────────


class ReplayClient:
    """Stands in for ``GeminiComputerUseHttpClient``: each turn is the next recorded answer."""

    def __init__(self, turns: list[dict], *, environment: str, function_declarations: list[dict]) -> None:
        self._turns = list(turns)
        self.environment = environment
        self.function_declarations = function_declarations
        self.used = 0
        self.extra_turns = 0
        self.answers: list[dict] = []  # as the HTTP client keeps them, so replayed steps save them too

    async def generate_turn(self, *, contents: list[dict]) -> dict:
        if self.used < len(self._turns):
            self.used += 1
            self.answers.append(self._turns[self.used - 1])
            return self._turns[self.used - 1]
        # The loop asked for more answers than the real run did: stop it.
        self.extra_turns += 1
        return {
            "perception": {"summary": "replay ended", "page_hint": "unknown", "visible_elements": [], "confidence": 0.0},
            "action": {"action_type": "wait", "wait_ms": 1000},
            "rationale": "no recorded answer left",
            "confidence": 0.0,
            "active_subgoal": "replay ended",
            "model_content": {"parts": [{"text": "The replay has no more recorded answers."}]},
        }

    async def run_step(self, *, prompt: str, screenshot_path: str) -> dict:
        return await self.generate_turn(contents=[])

    @staticmethod
    def build_function_response_content(*, function_name, screenshot_path, current_url, error=None) -> dict:
        response: dict[str, Any] = {"url": current_url} if current_url else {}
        if error:
            response["error"] = error
        return {
            "role": "user",
            "parts": [
                {"function_response": {"name": function_name, "response": response}},
                {"inline_data": {"mime_type": "image/png", "data": ""}},
            ],
        }

    def latest_usage(self):
        return None


_ENDED = "The replay has no more recorded answers."


class _AnswerQueue:
    """The recorded answers of one run, in order; asking for more is counted, not served."""

    def __init__(self, turns: list[dict]) -> None:
        self._turns = list(turns)
        self.used = 0
        self.extra_turns = 0

    def next(self) -> dict | None:
        if self.used < len(self._turns):
            self.used += 1
            return self._turns[self.used - 1]
        self.extra_turns += 1  # the loop asked for more answers than the real run did: stop it
        return None


class ClaudeReplayClient(_AnswerQueue):
    """Stands in for ``AnthropicComputerUseHttpClient``: each turn is the next recorded response."""

    def __init__(self, turns: list[dict], *, model: str = "replay") -> None:
        super().__init__(turns)
        from operon.clients.anthropic_computer_use import zoom_enabled

        self.model = model
        self.zoom = zoom_enabled()  # the recorded OPERON_CLAUDE_ZOOM, as the real client reads it

    async def generate_turn(self, *, system: str, messages: list[dict]) -> dict:
        return self.next() or {"content": [{"type": "text", "text": _ENDED}], "stop_reason": "end_turn"}

    def latest_usage(self):
        return None


class ResponsesReplayClient(_AnswerQueue):
    """Stands in for ``OpenAIResponsesClient``; ``previous_response_id`` is ignored."""

    async def create(self, *, input_items, tools, previous_response_id=None, instructions=None) -> dict:
        return self.next() or {
            "id": "replay-ended", "status": "completed",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": _ENDED}]}],
        }

    def latest_usage(self):
        return None


class ChatReplayClient(_AnswerQueue):
    """Stands in for ``OpenAICompatClient``."""

    async def chat(self, messages, *, tools) -> dict:
        return self.next() or {"choices": [{"message": {"role": "assistant", "content": _ENDED}, "finish_reason": "stop"}]}

    def latest_usage(self):
        return None


class ReplayExecutor:
    """A blank screen of the recorded size. Each action ends the way it did in the real
    run (``outcomes``, in execution order; success once they run out), and the trust
    gate sees the pages it saw then (``gate_urls``, in order)."""

    def __init__(self, width: int, height: int, frames_dir: Path, outcomes: list[dict] | None = None,
                 gate_urls: list[str | None] | None = None) -> None:
        self.width, self.height = width, height
        self.frames_dir = frames_dir
        self.actions: list[Any] = []
        self._outcomes = list(outcomes or [])
        self._gate_urls = list(gate_urls or [])
        self._n = 0
        # The shade of the last captured screen while nothing has run since; None after an action.
        self._seen: int | None = None

    def _frame(self, shade: int | None = None) -> str:
        self._n += 1
        path = self.frames_dir / f"frame_{self._n}.png"
        # A different shade each time, so screen-diff checks see a change.
        Image.new("RGB", (self.width, self.height), ((shade or self._n) * 37 % 256, 90, 120)).save(path)
        return str(path)

    async def capture(self):
        from operon.models.capture import CaptureFrame

        # The monitor the real run captured for the step about to run.
        left, top = (self._outcomes[0].get("monitor_origin") or [0, 0]) if self._outcomes else (0, 0)
        # A step that only paused ran nothing, so the next one sees the same screen: the recording holds no pixels,
        # and an approved action must not read them as changed (KAN-538).
        if self._seen is None:
            self._seen = self._n + 1
        return CaptureFrame(artifact_path=self._frame(self._seen), width=self.width, height=self.height,
                            monitor_left=int(left), monitor_top=int(top))

    async def execute(self, action):
        from operon.models.execution import ExecutedAction, ToolOutput

        self.actions.append(action)
        self._seen = None
        outcome = self._outcomes.pop(0) if self._outcomes else {}
        progress = {name: outcome.get(name) for name in _PROGRESS_FIELDS}  # None in older recordings
        # Which tools worked, as the done check reads them (KAN-448); None in older recordings.
        progress["tool_outputs"] = [ToolOutput(**out) for out in outcome.get("tool_outputs") or []] or None
        if outcome.get("success", True):
            recorded = str(outcome.get("detail") or "")
            detail = recorded if any(mark in recorded.lower() for mark in _STOP_MARKS) else "replayed"
            return ExecutedAction(action=action, success=True, detail=detail, artifact_path=self._frame(), **progress)
        return ExecutedAction(
            action=action, success=False, detail=outcome.get("detail") or "failed in the real run",
            artifact_path=self._frame(), failure_category=outcome.get("failure_category"),
            **progress,
        )

    async def context_reset(self) -> None:
        return None

    async def session_reset(self, start_url: str | None = None) -> None:
        return None

    async def get_current_url(self) -> str | None:
        return None

    async def screen_address(self, run_id: str) -> str | None:
        return None  # the loop's own read (KAN-538): it must not use up the gate's recorded pages

    async def current_url_for_run(self, run_id: str) -> str | None:
        return self._gate_urls.pop(0) if self._gate_urls else None


@dataclass
class ReplayResult:
    task: str
    ok: bool
    message: str
    status: str = ""
    recorded: list[dict | None] = field(default_factory=list)
    replayed: list[dict | None] = field(default_factory=list)
    turns_used: int = 0  # recorded model answers the replay asked for
    turns_recorded: int = 0
    matched_steps: int = 0  # leading steps that did what the real run did (KAN-250)
    total_steps: int = 0  # steps of the real run
    model_view_changes: list[str] | None = None  # None: the recording did not store its model view


def _describe(action: dict | None) -> str:
    if action is None:
        return "nothing"
    parts = [str(action.get("action_type"))]
    if "x" in action and "y" in action:
        parts.append(f"at ({action['x']}, {action['y']})")
    for key in ("text", "key", "url", "tool", "modifiers"):
        if key in action:
            parts.append(f"{key}={action[key]!r}")
    if action.get("actions"):
        parts.append("[" + "; ".join(_describe(a) for a in action["actions"]) + "]")
    return " ".join(parts)


def _field_changes(want: dict, got: dict, prefix: str = "") -> list[str]:
    """The fields that differ, a batch child's by its 1-based position (``actions[2].press_enter``)."""
    names = []
    for key in sorted(want.keys() | got.keys()):
        a, b = want.get(key), got.get(key)
        if a == b:
            continue
        if key == "actions" and isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            for i, (x, y) in enumerate(zip(a, b), 1):
                if isinstance(x, dict) and isinstance(y, dict):
                    names += _field_changes(x, y, f"{prefix}actions[{i}].")
                elif x != y:
                    names.append(f"{prefix}actions[{i}]")
        else:
            names.append(prefix + key)
    return names


def _differing_fields(want: dict | None, got: dict | None) -> str:
    """`` (differs in press_enter)`` when the two descriptions read the same, else ""."""
    if want is None or got is None or _describe(want) != _describe(got):
        return ""
    names = _field_changes(want, got)
    return f" (differs in {', '.join(names)})" if names else ""


def _compared(action: dict | None) -> dict | None:
    """The view of an action that ``compare`` judges: a pause question's words are replaced by a
    stand-in (batch children too), so a wording-only change does not fail every saved run that
    paused (KAN-666; the words are checked by the normal pause tests). A pause that lost its
    question still differs."""
    if action is None:
        return None
    view = dict(action)
    if view.get("action_type") == "wait_for_user" and view.get("text"):
        view["text"] = "(a question)"
    if view.get("actions"):
        view["actions"] = [_compared(child) for child in view["actions"]]
    return view


def _ending(matched: int, total: int) -> str:
    return f" It matches up to step {matched} of {total}."


def compare(task: str, recorded: list[dict | None], replayed: list[dict | None], *, extra_turns: int = 0,
            status: str = "", recorded_ok: list[bool] | None = None,
            replayed_ok: list[bool] | None = None) -> ReplayResult:
    """Compare the real run's actions with the replay's. With ``recorded_ok`` and ``replayed_ok`` (a
    real desktop, KAN-249) a step also has to end the way it did (succeed or fail)."""
    total = len(recorded)

    def result(ok: bool, message: str, matched: int) -> ReplayResult:
        return ReplayResult(task, ok, message, status, recorded, replayed, matched_steps=matched, total_steps=total)

    for index, (want, got) in enumerate(zip(recorded, replayed, strict=False), 1):
        want_view, got_view = _compared(want), _compared(got)
        if want_view != got_view:
            return result(
                False,
                f"{task}: step {index}: the real run did {_describe(want)}, but this code now does "
                f"{_describe(got)} with the same model answer{_differing_fields(want_view, got_view)}."
                + _ending(index - 1, total), index - 1)
        if recorded_ok is not None and replayed_ok is not None and index <= len(replayed_ok) \
                and recorded_ok[index - 1] != replayed_ok[index - 1]:
            def did(ok: bool) -> str:
                return "succeeded" if ok else "failed"

            return result(
                False,
                f"{task}: step {index}: {_describe(want)} {did(recorded_ok[index - 1])} in the real run but "
                f"{did(replayed_ok[index - 1])} now." + _ending(index - 1, total), index - 1)
    if len(replayed) < total:
        return result(
            False,
            f"{task}: the run now ends after {len(replayed)} step(s) (status {status or '?'}); the real run "
            f"took {total}, next {_describe(recorded[len(replayed)])}." + _ending(len(replayed), total),
            len(replayed))
    if len(replayed) > total or extra_turns:
        more = replayed[total] if len(replayed) > total else None
        return result(
            False,
            f"{task}: the run no longer ends where the real run did after {total} step(s); "
            f"it asked the model for more" + (f" and did {_describe(more)}." if more else ".") + _ending(total, total),
            total)
    return result(True, f"{task}: matches all {total} steps", total)


async def _no_sleep(*_args: Any, **_kwargs: Any) -> None:
    return None


class _ReplayClock:
    """Settle detection's clock during a replay: a sleep only moves the clock forward,
    so any settle wait in a replay takes no real time."""

    def __init__(self) -> None:
        self.now = 0.0

    def time(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += max(0.0, float(seconds))


def executed_outcomes(steps: list[dict]) -> list[dict]:
    """The execution outcomes of the recorded steps that reached the executor (a pause
    for the person is logged as a step but never executed)."""
    return [s for s in steps if (s.get("action") or {}).get("action_type") != "wait_for_user"]


def resumes_in(recording: dict) -> int:
    """How many pauses the real run was resumed from: all of them, unless it ended
    waiting at its last one (the benchmark's approval budget ran out)."""
    pauses = sum(1 for s in recording["steps"] if (s.get("action") or {}).get("action_type") == "wait_for_user")
    return pauses - 1 if pauses and recording.get("status") == "waiting_for_user" else pauses


# On a real desktop the real run waited for the model before every step; a replay has its answers at once, so an app that
# was still opening missed the first keys (KAN-667).
STEP_PAUSE_S = 5.0


@dataclass
class LoopRun:
    run_dir: Path
    status: str
    actions: list[dict | None]
    extra_turns: int
    turns_used: int = 0
    steps: list[dict] = field(default_factory=list)  # logged steps, with each one's success


async def run_turns(turns: list[dict], *, mode: str, intent: str, width: int, height: int, root: Path,
                    max_steps: int, outcomes: list[dict] | None = None, permission_mode: str | None = None,
                    resumes_allowed: int = 10, gate_urls: list[str | None] | None = None,
                    fmt: str = "gemini", profile: str | None = None, executor: Any = None,
                    step_pause_s: float = 0.0) -> LoopRun:
    """Drive the real thin-harness loop with ``turns`` as the model's answers on a blank
    screen, in run folders under ``root`` (the caller sets the environment). A ``hybrid``
    ``mode`` runs through the desktop loop. ``fmt`` is the shape of the answers (``answer_format``);
    ``profile`` the model profile of a Claude or GPT run. A given ``executor`` (a real desktop, KAN-249)
    replaces the blank screen."""
    import asyncio

    from operon.agent.backends.browser_computer_use import BrowserComputerUseBackend
    from operon.agent.backends.desktop_computer_use import (
        DESKTOP_ENVIRONMENT,
        DesktopComputerUseBackend,
        launch_app_function,
    )
    from operon.agent.loop import AgentLoop
    from operon.agent.perception.capture import ScreenCaptureService
    from operon.agent.policy.thin import OwnDoneVerifier, ThinPolicy, ThinRecovery
    from operon.agent.tools import enabled_tools, function_declarations
    from operon.api.runtime.services import desktop_prompt_name
    from operon.core.contracts.perception import Environment
    from operon.core.paths import prompts_dir
    from operon.models.common import RunStatus, RunTaskRequest, StepRequest
    from operon.store.background_writer import bg_writer
    from operon.store.memory import FileBackedMemoryStore
    from operon.store.run_store import FileBackedRunStore

    mode = loop_mode(mode)
    (root / "frames").mkdir(parents=True, exist_ok=True)
    # The replay client and executor stand in for the real ones by shape, not by type.
    if executor is None:
        executor = ReplayExecutor(width, height, root / "frames", outcomes, gate_urls)
    tools = enabled_tools()
    backend: Any
    client: Any
    if fmt != "gemini":
        from operon.agent.backends.model_adapter.registry import ModelRegistryError
        from operon.api.runtime.services import build_model_backend

        if fmt not in ANSWER_FORMATS or not profile:
            raise RecordingError(f"cannot replay answer format {fmt!r} (profile {profile!r})")
        resolved = _profile(profile)
        if fmt == "claude":
            client = ClaudeReplayClient(turns, model=resolved.model)
        elif fmt == "openai_responses":
            client = ResponsesReplayClient(turns)
        else:
            client = ChatReplayClient(turns)
        try:  # the clients are given, so no constructor reads a key
            backend = build_model_backend(mode, executor=executor, profile=resolved, client=client)
        except ModelRegistryError as exc:
            raise RecordingError(f"model profile {profile!r} cannot replay in {mode}: {exc}") from exc
        environment = Environment.BROWSER if mode == "browser" else Environment.DESKTOP
    elif mode == "browser":
        client = ReplayClient(turns, environment="ENVIRONMENT_BROWSER", function_declarations=function_declarations(tools))
        backend = BrowserComputerUseBackend(
            client=client, prompt_path=prompts_dir() / "browser_computer_use_prompt.txt",
            browser_runtime=executor, tools=tools,
        )
        environment = Environment.BROWSER
    elif mode == "desktop":
        client = ReplayClient(turns, environment=DESKTOP_ENVIRONMENT,
                              function_declarations=[launch_app_function(), *function_declarations(tools)])
        backend = DesktopComputerUseBackend(client=client, prompt_path=prompts_dir() / desktop_prompt_name(), tools=tools)
        environment = Environment.DESKTOP
    else:  # loop_mode() allows nothing else
        raise RecordingError(f"unknown loop mode {mode!r}")
    run_store = FileBackedRunStore(root / "runs")
    memory_store = FileBackedMemoryStore(root / "memory")
    loop = AgentLoop(
        capture_service=ScreenCaptureService(executor=executor, root_dir=run_store.root_dir),
        perception_service=backend,
        run_store=run_store,
        policy_service=ThinPolicy(backend),
        executor=executor,
        verifier_service=OwnDoneVerifier(),
        recovery_manager=ThinRecovery(),
        memory_store=memory_store,
        environment=environment,
    )
    terminal = {RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELLED}
    # KAN-550: a replay follows the recording to its end, so no dollar or time limit.
    run = await loop.start_run(RunTaskRequest(intent=intent, max_steps=max_steps, permission_mode=permission_mode,
                                              max_cost_usd=0, max_minutes=0, max_step_seconds=0))
    status, steps, resumes = run.status, 0, 0
    while steps < max_steps and status not in terminal:
        if step_pause_s:
            await asyncio.sleep(step_pause_s)
        response = await loop.step_run(StepRequest(run_id=run.run_id))
        steps, status = response.step_count, response.status
        if status is RunStatus.WAITING_FOR_USER:
            waiting = await run_store.get_run(run.run_id)
            if waiting is not None and waiting.give_up_wait is not None:  # KAN-634: the run gave up here
                if client.used >= len(turns):  # nobody helped: the recording ends at the wait
                    break
                # A person helped. Their words are not recorded, and any words let the run go on.
                await loop.resume_run(run.run_id, answer="Go on.")
                status = RunStatus.RUNNING
                continue
            if resumes >= resumes_allowed:  # the real run stopped at this pause
                break
            resumes += 1
            await loop.resume_run(run.run_id)
            status = RunStatus.RUNNING
        if client.extra_turns:
            break
    await bg_writer.flush()
    logged = logged_steps(Path(run_store.root_dir) / run.run_id)
    return LoopRun(
        run_dir=Path(run_store.root_dir) / run.run_id,
        status=status.value,
        # The logged steps, as a recording reads them (a pause is a step too).
        actions=[s["action"] for s in logged],
        extra_turns=client.extra_turns,
        turns_used=client.used,
        steps=logged,
    )


@contextmanager
def loop_environment(settings: dict | None = None, *, real_time: bool = False):
    """The environment a replay runs in: the recorded run's settings (trust gate,
    permission mode, tools, zoom, ...) and no real waits or alerts. On a real desktop
    (``real_time``) sleeps and the settle clock stay real, since the screen needs the time."""
    from operon.core.settings import _REMOVED_FULL_HARNESS_VARS, get_settings

    # Recordings made before the Full harness was removed (KAN-183) still carry its variables.
    env = {
        k: str(v) for k, v in (settings or {}).items()
        if v is not None and k not in _REMOVED_FULL_HARNESS_VARS
    }
    env["OPERON_TEST_SAFE_MODE"] = "true"
    env.setdefault("OPERON_FRESH_LOOK", "off")  # a recording without it takes no extra look (KAN-537)
    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, {}))  # restores anything popped below
        # A setting the run did not have must not leak in from this machine.
        for name in recordable_settings(get_settings().effective()):
            os.environ.pop(name, None)
        # Nor may this machine's provider, which would pick the platform over the recording (KAN-621).
        os.environ.pop("OPERON_ENVIRONMENT", None)
        stack.enter_context(patch.dict(os.environ, env))
        # This patches the asyncio module's sleep (loop.asyncio is that module), so every
        # asyncio.sleep in the process is a no-op while the replay runs.
        if not real_time:
            stack.enter_context(patch("operon.agent.loop.asyncio.sleep", _no_sleep))
            # Settle detection (KAN-110) waits and times on its own hooks: a fake clock, so
            # its max_s timeout passes at once instead of in real seconds (KAN-178).
            clock = _ReplayClock()
            stack.enter_context(patch("operon.agent.perception.settle._sleep", clock.sleep))
            stack.enter_context(patch("operon.agent.perception.settle._clock", clock.time))
        stack.enter_context(patch("operon.agent.hitl.notify_desktop", lambda **_: None))
        stack.enter_context(patch("operon.agent.hitl.post_hitl_webhook", _no_sleep))
        stack.enter_context(patch("operon.agent.hitl.send_phone_notice", lambda *_a, **_k: None))
        stack.enter_context(patch("operon.agent.hitl.start_escalation_timer", _no_sleep))
        yield


@contextmanager
def recorded_path_rules(host: dict | None, work_folder: str | None = None):
    """Judge file paths the way the recording's machine did (Windows, Linux or Mac), whichever machine replays:
    the file guard gets that machine's home and working folder, the run's own folder and Operon's own folders
    from the recording, and nothing is looked up on this machine's disk. A Windows run's paths are compared as
    Windows paths (case-insensitive). As on that machine, a tool's relative path is under the home folder, and any
    other relative path (an allowed root, an upload) is under the working directory the run started in.

    ``work_folder`` is the folder saved for that run (KAN-693). It and ``OPERON_WORK_FOLDER`` are taken as the
    recording has them. The run could only start with the folder inside the setting's, so that is not judged
    again: a link may make the two read differently.

    ``host["folders"]`` (KAN-707) is missing in an older recording: then Operon's folders are taken to be in their
    usual places, and the run's own folder stays the replay's. Not saved with a run, so not known here: where links
    on its machine led, a ``.env`` that was a link, and whether an uploaded path was a folder (taken as a file)."""
    if not host:
        yield
        return
    from operon.agent import loop, task_files
    from operon.agent.policy import file_guard
    from operon.core.settings import get_settings

    windows = host.get("os") == "nt"
    pure: type[PurePath] = PureWindowsPath if windows else PurePosixPath
    home = pure(host.get("home") or _NO_HOME[windows])
    cwd = pure(host.get("cwd") or home)
    folders = host.get("folders") or _run_folders(host, {}, [])

    def expanded(path: PurePath) -> PurePath:
        return home.joinpath(*path.parts[1:]) if path.parts[:1] == ("~",) else path

    def resolved(path: PurePath, base: PurePath = cwd) -> PurePath:
        full = str(base / path)
        # "//x" is "/x" to a real lookup, but normpath keeps both slashes.
        return pure(ntpath.normpath(full) if windows else "/" + posixpath.normpath(full).lstrip("/"))

    def setting_path(raw: str) -> PurePath:
        return resolved(expanded(pure(raw.strip())))

    def tool_path(raw: str) -> PurePath:
        return resolved(expanded(pure(raw.strip())), home)

    # ``file_guard``'s ``Path``: every pure method, and the ones that ask the machine answered from the recording.
    recorded_path = type("_RecordedPath", (pure,), {
        "cwd": classmethod(lambda cls: cls(cwd)),
        "expanduser": lambda self: type(self)(expanded(self)),
        "resolve": lambda self: type(self)(resolved(self)),
    })

    def folder(name: str) -> Any:
        return recorded_path(folders[name])

    saved_folder = setting_path(work_folder) if work_folder else None

    def limit_folder() -> PurePath | None:
        limit = get_settings().file_limit_folder
        return (saved_folder or setting_path(limit)) if limit else None

    def under_limit(given: Any) -> Any:
        work = saved_folder or limit_folder()
        return SimpleNamespace(files=[], work_folder=work) if work else given

    def as_recorded(path: PurePath) -> PurePath:
        """The loop hands the guard the run's work folder as this machine's ``Path``."""
        if windows:
            return resolved(pure(str(path))) if _WINDOWS_PATH.match(str(path)) else path
        return path if path.drive else pure(path.as_posix())

    def under(path: PurePath, root: PurePath) -> bool:
        return as_recorded(root) in (as_recorded(path), *as_recorded(path).parents)

    def same_path(first: PurePath, second: PurePath) -> bool:
        one, other = as_recorded(first), as_recorded(second)
        # A Mac's disk (its homes are in /Users) finds a folder in any case, which the real guard asks the disk.
        return one == other or (home.parts[:2] == ("/", "Users") and str(one).casefold() == str(other).casefold())

    def inside(path: PurePath, root: PurePath) -> bool:
        return any(same_path(part, root) for part in (path, *path.parents))

    operon_folders = [folder(name).expanduser().resolve() for name in
                      ("config", "runtime", "runs", "browser_artifacts", "desktop_artifacts", "har") if name in folders]
    stand_ins: dict[str, Any] = {
        "Path": recorded_path,
        "os": SimpleNamespace(name="nt" if windows else "posix", path=SimpleNamespace(isdir=lambda _path: False)),
        "tool_path": tool_path,
        "limit_folder": limit_folder,
        "same_path": same_path,
        "inside": inside,
        "_under": under,
        "operon_folders": lambda: operon_folders,
        "browser_profile_dir": lambda: folder("runtime") / "browser-profile",
        "remote_access_file": lambda: folder("runtime") / "remote-access.json",
        "schedules": SimpleNamespace(default_path=lambda: folder("runtime") / "schedules.json"),
        "paths": SimpleNamespace(
            user_config_dir=lambda: folder("config"), user_env_file=lambda: folder("config") / "operon.env",
            runs_dir=lambda: folder("runs"), dotenv_file=lambda: ""),
    }

    def in_the_runs_folder(check: Any) -> Any:
        return lambda action, **given: check(action, **{**given, "run_dir": folder("run")})

    with ExitStack() as stack:
        for name, stand_in in stand_ins.items():
            stack.enter_context(patch.object(file_guard, name, stand_in))
        stack.enter_context(patch.object(task_files, "under_limit", under_limit))  # the loop saves it on the run
        if "run" in folders:  # the replay's own folder has another name
            for name in ("blocked_file_path", "writes_run_record", "writes_lessons", "writes_own_folders"):
                stack.enter_context(patch.object(loop, name, in_the_runs_folder(getattr(loop, name))))
        yield


async def replay(recording: dict, *, executor: Any = None, compare_outcomes: bool = False,
                 step_pause_s: float = 0.0) -> ReplayResult:
    """Run ``recording`` through the real loop with its recorded answers and compare.

    With ``executor`` (a real desktop such as the OSWorld one, KAN-249) the actions run for real, with
    real waits, and with ``compare_outcomes`` a step matches only when it also succeeds or fails as it
    did in the real run."""
    if recording.get("format") not in FORMATS:
        raise RecordingError(f"unknown recording format {recording.get('format')!r}")
    loop_mode(recording["mode"])
    settings = recording.get("settings") or {}
    require_no_unrecorded_model_calls(settings)
    fmt = recording.get("answer_format") or answer_format(settings, recording["mode"])
    if fmt not in ANSWER_FORMATS:
        raise RecordingError(f"unknown answer format {fmt!r}")
    profile = recording.get("model_profile") or model_profile_name(settings, recording["mode"])
    task = recording["task"]
    # Compacted again, so a hand-edited recording ("Shift" for "shift") compares like a recorded one.
    recorded = [compact_action(s["action"]) for s in recording["steps"]]
    screen = recording["screen"]
    # The real run's own step budget, so a run that ran out of steps ends the same way.
    max_steps = int(recording.get("max_steps") or len(recorded) + 3)
    with (
        tempfile.TemporaryDirectory(prefix="operon-replay-") as tmp,
        loop_environment(settings, real_time=executor is not None),
        recorded_path_rules(recording.get("host"), recording.get("work_folder")),
    ):
        run = await run_turns(
            recording["turns"], mode=recording["mode"], intent=recording["intent"] or task,
            width=int(screen["width"]), height=int(screen["height"]), root=Path(tmp),
            max_steps=max_steps, outcomes=executed_outcomes(recording["steps"]),
            permission_mode=recording.get("permission_mode"),
            resumes_allowed=resumes_in(recording),
            gate_urls=recording.get("gate_urls"),
            fmt=fmt, profile=profile, executor=executor, step_pause_s=step_pause_s,
        )
        changes = None
        if recording.get("model_view") is not None:
            changes = model_view_changes(recording["model_view"], model_view(recording["mode"], settings, screen))
    result = compare(
        task, recorded, run.actions, extra_turns=run.extra_turns, status=run.status,
        recorded_ok=[bool(s.get("success", True)) for s in recording["steps"]] if compare_outcomes else None,
        replayed_ok=[bool(s.get("success", True)) for s in run.steps] if compare_outcomes else None,
    )
    result.turns_used, result.turns_recorded = run.turns_used, len(recording["turns"])
    result.model_view_changes = changes
    return result


# ── stamp (KAN-250) ─────────────────────────────────────────────────────────


def stamp_recording(recording: dict) -> bool:
    """Add the ``model_view`` the recording lacks, computed from its own settings and screen.
    Returns whether it changed. A stamped view is today's, not the one the real run had, so the
    recording says so (``"source": "stamped"``) unless it already has a source."""
    if recording.get("model_view") is not None:
        return False
    settings = recording.get("settings") or {}
    with loop_environment(settings):
        recording["model_view"] = model_view(recording["mode"], settings, recording["screen"])
    recording.setdefault("source", "stamped")
    return True


# ── command line ────────────────────────────────────────────────────────────


def recording_paths(directory: Path = RECORDINGS_DIR) -> list[Path]:
    return sorted(directory.glob("*.json")) if directory.is_dir() else []


def _play(path: Path, url: str, *, as_json: bool) -> int:
    """Replay ``path`` on the OSWorld desktop at ``url`` (real actions, real waits). Prints the result;
    exit 0 when every step matched, 1 when not, 2 when the recording or the desktop could not be used."""
    import asyncio

    out: dict[str, Any] = {"ok": False, "matched_steps": 0, "total_steps": 0, "message": "", "status": "",
                           "model_view_changes": None}
    try:
        recording = _read_json(path)
        # The desktop here is always OSWorld's, and recordings made before KAN-615 do not say so; without it
        # launch_app opens another terminal than the real run got (KAN-667).
        recording["settings"] = {**(recording.get("settings") or {}), "OPERON_ENVIRONMENT": "osworld"}
        with loop_environment(recording["settings"], real_time=True):
            from operon.environments.osworld import OSWorldProvider

            # Built under the recording's settings, so its tools are the ones the real run had.
            executor = OSWorldProvider(url=url).build_executor()
            result = asyncio.run(replay(recording, executor=executor, compare_outcomes=True,
                                        step_pause_s=STEP_PAUSE_S))
        out.update(ok=result.ok, matched_steps=result.matched_steps, total_steps=result.total_steps,
                   message=result.message, status=result.status, model_view_changes=result.model_view_changes)
        code = 0 if result.ok else 1
    except (RecordingError, OSError, ValueError, KeyError) as exc:
        out["message"] = f"cannot replay {path.name}: {message_text(exc)}"
        code = 2
    if as_json:
        print(json.dumps(out))
    else:
        print(("ok    " if out["ok"] else "FAIL  ") + out["message"])
    return code


def main(argv: list[str] | None = None) -> int:
    import asyncio

    parser = argparse.ArgumentParser(prog="python -m evals.replay", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    rec = sub.add_parser("record", help="print one run folder as a recording")
    rec.add_argument("run_dir", type=Path)
    rec.add_argument("--task", required=True)
    rec.add_argument("--mode", choices=MODES, default="desktop")
    chk = sub.add_parser("check", help="replay recordings; exit 1 if any no longer matches")
    chk.add_argument("paths", nargs="*", type=Path)
    stp = sub.add_parser("stamp", help="add the model view to recordings that lack one")
    stp.add_argument("paths", nargs="*", type=Path)
    ply = sub.add_parser("play", help="replay one recording on a real OSWorld desktop (the actions run for real)")
    ply.add_argument("recording", type=Path)
    ply.add_argument("--osworld-url", required=True)
    ply.add_argument("--json", action="store_true", help="print one JSON object instead of a line")
    args = parser.parse_args(argv)
    if args.cmd == "stamp":
        for path in args.paths or recording_paths():
            data = _read_json(path)
            try:
                changed = stamp_recording(data)
            except RecordingError as exc:
                print(f"FAIL  {path}: {message_text(exc)}")
                return 1
            if changed:
                path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            print(("stamped " if changed else "already stamped ") + path.name)
        return 0
    if args.cmd == "play":
        return _play(args.recording, args.osworld_url, as_json=args.json)
    if args.cmd == "record":
        try:
            print(json.dumps(record_run(args.run_dir, task=args.task, mode=args.mode), indent=2))
        except RecordingError as exc:
            print(f"cannot record: {message_text(exc)}", file=sys.stderr)
            return 1
        return 0
    failed = 0
    for path in args.paths or recording_paths():
        try:
            result = asyncio.run(replay(_read_json(path)))
        except RecordingError as exc:
            print(f"FAIL  {path}: {message_text(exc)}")
            failed += 1
            continue
        print(("ok    " if result.ok else "FAIL  ") + result.message)
        for note in result.model_view_changes or []:
            print(f"NOTE  {result.task}: {note}")
        failed += not result.ok
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
