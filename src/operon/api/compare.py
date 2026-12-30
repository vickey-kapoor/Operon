"""Compare two saved runs side by side, and the download of that comparison (KAN-640).

Both columns come from ``frontdoor.build_report``, so numbers, masking and hidden pictures are the report's own,
and the download holds the runs' cleaned export bundles. Nothing here calls a model or starts a machine.
"""

from __future__ import annotations

import asyncio
import json
import re
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal
from io import BytesIO
from math import dist
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from operon.agent import abilities
from operon.agent.done_proof import step_outcome
from operon.agent.pause_words import shown_lines
from operon.agent.structure import ACT_ON_CONTROLS, STRUCTURE_TOOL_NAMES, clean_args
from operon.agent.tools import argument_names
from operon.api import frontdoor, run_state, step_feed
from operon.api.observer import build_run_bundle
from operon.api.runtime import loops as _loops
from operon.core.answer_text import plain_answer
from operon.core.secret_text import REDACTED, WITHHELD
from operon.core.settings import Settings
from operon.models.policy import ActionType, AgentAction

CAVEAT = "One run each can be luck."
DIFFER = "From here they differ"
OUTSIDE_STEPS = "Includes time outside its steps, such as waiting for you"
_OUTSIDE_STEPS_S = 30.0
_SAME_SPOT_PX = 30
_ASK_ME = {"risky": "Before risky steps", "ask": "Before every step", "auto": "Never"}
_NOT_RECORDED = "Not recorded"
_SPOT_WORDS = re.compile(r" to \(-?\d+, -?\d+\)| \(-?\d+, -?\d+\)")  # ``plainLabel`` in runroom.js


def _cents(cost: float | None) -> int | None:
    """The cost as the page shows it, in whole cents (``toFixed(2)`` rounds the float's exact value)."""
    return None if cost is None else int(Decimal(cost).quantize(Decimal("0.01"), ROUND_HALF_UP) * 100)


def _seconds(seconds: float | None) -> int | None:
    return None if seconds is None else int(seconds + 0.5)


def _saved_settings(root: Any, run_id: str) -> dict[str, Any]:
    try:
        saved = json.loads((Path(root) / run_id / "settings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return saved if isinstance(saved, dict) else {}


# The actions whose ``text`` is what they did; elsewhere it is a summary, a question, an answer or an output path.
_TEXT_IS_INPUT = frozenset({
    ActionType.TYPE, ActionType.SELECT, ActionType.LAUNCH_APP, ActionType.WRITE_CLIPBOARD,
    ActionType.UPLOAD_FILE, ActionType.UPLOAD_FILE_NATIVE,
})


def _mark(leaf: AgentAction, controls: dict[str, tuple[str, str]]) -> tuple:
    """One action as two runs are compared: all of it that changes what the step did, as a step's label leaves
    much out (a batch's names three actions, and is cut when long). As saved, not masked: compared here and never
    sent, logged or zipped. Click spots are compared apart, within 30 px. Left out on purpose: how far a scroll
    went (its direction counts) and how long a wait was (small jitter), selector, target_element_id,
    target_context, proof_steps, is_input_zone and choices."""
    args: dict[str, Any] = dict(leaf.tool_args or {})
    tool = leaf.tool if leaf.action_type is ActionType.TOOL else None
    if tool == ACT_ON_CONTROLS:
        # By what each id named, not the id, which can differ from run to run.
        items = args.get("actions")
        args = {"actions": [
            (item.get("op"), item.get("value"), controls.get(str(item.get("id", "")).strip()))
            for item in (items if isinstance(items, list) else []) if isinstance(item, dict)
        ]}
    elif tool in STRUCTURE_TOOL_NAMES:
        args = clean_args(tool, args)
    elif declared := argument_names(tool or ""):
        args = {name: value for name, value in args.items() if name in declared}  # not the model's words on it
    return (
        leaf.action_type, leaf.text if leaf.action_type in _TEXT_IS_INPUT else None, leaf.key, leaf.url,
        sorted(key.lower() for key in leaf.modifiers or []), bool(leaf.press_enter), bool(leaf.clear_before_typing),
        tool, args if tool else None,
        bool(leaf.horizontal), ((leaf.scroll_amount or 0) > 0) - ((leaf.scroll_amount or 0) < 0),
    )


def _worked_in(environment: str, saved: dict[str, Any]) -> str:
    """Where the run worked, in the words of the Run room's Options."""
    if environment == "browser":
        return "A hidden browser"
    provider = saved.get(Settings.env_names()["environment"])
    if not provider:
        return "A desktop"
    return "This PC's desktop" if provider == "live" else "A separate desktop, not this PC"


def saved_mode(record: Any, saved: dict[str, Any]) -> str | None:
    """The "Ask me" a run had: its own, else what its ``settings.json`` says; None when neither does."""
    mode_field = Settings.env_names()["permission_mode"]
    if record.permission_mode is None and mode_field in saved:
        return saved[mode_field] or "risky"  # as ``default_permission_mode`` read it then
    return record.permission_mode


async def _column(run_id: str) -> dict[str, Any]:
    """One run: its report, and what the report does not say (its saved settings, click spots, time in steps)."""
    acted: dict[int, Any] = {}
    report = await frontdoor.build_report(run_id, acted=acted)
    if not report["over"]:
        raise frontdoor.FrontDoorError("That task has not ended yet")
    loop, record = await frontdoor._require_run(run_id, drive=False)
    environment = report["environment"]
    saved = await asyncio.to_thread(_saved_settings, loop.run_store.root_dir, run_id)
    tools = await asyncio.to_thread(
        abilities.recorded, saved, record.abilities, environment=environment, model=record.model,
        on_host=_loops.run_was_on_host(environment, saved),
    )
    mode = saved_mode(record, saved)

    seconds_of = {row["step"]: row["seconds"] for row in (report["step_table"] or {}).get("rows", [])}
    rows = [step for step in report["timeline"] if step["checked_by"] != "retried"]
    steps, marks = [], []
    for row in rows:
        number = row["step"]
        steps.append({
            "step": number, "label": row["label"], "ok": row["ok"],
            "seconds": _seconds(seconds_of.get(number)), "screenshot_url": row["screenshot_url"],
            "screen_before": row["screen_before"],  # the picture is from before the step
        })
        executed, controls = acted.get(number, (None, {}))
        leaves = step_feed.action_leaves(executed.action) if executed is not None else []  # a batch's own, nested ones too
        marks.append((
            row["action_type"], _SPOT_WORDS.sub("", row["label"] or ""),
            step_outcome(executed) if executed is not None else None,  # how far it got: ok, ran, failed on
            [_mark(leaf, controls) for leaf in leaves],
            [(leaf.x, leaf.y, leaf.x_end, leaf.y_end) for leaf in leaves],
        ))

    duration, active = report["duration_s"], record.active_seconds
    waited = duration is not None and active > 0 and duration - active >= _OUTSIDE_STEPS_S
    took_over = report["takeovers"]
    model = report["model"]
    return {
        "intent_raw": record.intent.strip(),
        "model_id": model["id"] if model else None,
        "tools": tools,
        "worked_in": _worked_in(environment, saved),
        "changed_count": len(record.abilities_changed or {}),
        "marks": marks,
        "shown": {
            "run_id": run_id,
            "intent": report["intent"],
            "environment": environment,
            "started_at": report["started_at"],
            "state": report["state"],
            "state_label": report["state_label"],
            "state_note": report["state_note"],
            "answer": report["final_message"],
            "steps": report["steps"],
            "seconds": _seconds(duration),
            "time_note": OUTSIDE_STEPS if waited else None,
            "cost_usd": report["cost_usd"],
            "takeover_note": None if not took_over else
                f"You took over {'once' if took_over == 1 else f'{took_over} times'}",
            "model": model["name"] if model else None,
            "permission_mode": mode,
            "step_list": steps,
        },
    }


def _tool_changes(first: dict[str, Any], second: dict[str, Any]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """What each column says about its tools: nothing when both runs are recorded and had the same."""
    a, b = first["tools"], second["tools"]
    on = [name for name in b if b[name] and a[name] is False]
    off = [name for name in b if b[name] is False and a[name]]
    missing = any(value is None for value in (*a.values(), *b.values()))
    if not (on or off or missing):
        return [], []

    def count(column: dict[str, Any]) -> list[dict[str, str]]:
        values = column["tools"].values()
        if any(value is None for value in values):
            return [{"label": "Tools", "value": _NOT_RECORDED}]
        total, changed = sum(map(bool, values)), column["changed_count"]
        words = f"{total} tool{'' if total == 1 else 's'} on" + (f", {changed} changed" if changed else "")
        return [{"label": "Tools", "value": words}]

    if not (on or off):
        return count(first), count(second)
    said = []
    for names, way in ((on, "on"), (off, "off")):
        if names:
            labels = ", ".join(row["name"] for row in abilities.named(dict.fromkeys(names, True)))
            said.append({"label": f"Tool{'' if len(names) == 1 else 's'} turned {way}", "value": labels})
    return count(first), said


def _changes(first: dict[str, Any], second: dict[str, Any]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """What was different, per column, as ``{label, value}``; empty lists when nothing was."""
    out: tuple[list[dict[str, str]], list[dict[str, str]]] = ([], [])
    columns = (first, second)
    if first["worked_in"] != second["worked_in"]:
        for said, column in zip(out, columns, strict=True):
            said.append({"label": "Worked in", "value": column["worked_in"]})
    if first["model_id"] != second["model_id"]:
        for said, column in zip(out, columns, strict=True):
            said.append({"label": "Model", "value": column["shown"]["model"] or _NOT_RECORDED})
    if first["shown"]["permission_mode"] != second["shown"]["permission_mode"]:
        for said, column in zip(out, columns, strict=True):
            said.append({"label": "Ask me", "value": _ASK_ME.get(column["shown"]["permission_mode"], _NOT_RECORDED)})
    for said, tools in zip(out, _tool_changes(first, second), strict=True):
        said.extend(tools)
    return out


def _same_step(a: tuple, b: tuple) -> bool:
    """D1: kind of action, label, how far it got, what each action did (``_mark``), and each click spot within 30 px."""
    if a[:4] != b[:4]:
        return False
    for one, other in zip(a[4], b[4], strict=True):
        for start in (0, 2):  # (x, y), then a drag's (x_end, y_end)
            p, q = one[start:start + 2], other[start:start + 2]
            if None in p or None in q:
                if p != q:
                    return False
            elif dist(p, q) > _SAME_SPOT_PX:
                return False
    return True


def _differ_from(a: list[tuple], b: list[tuple]) -> int | None:
    """The position of the first step that differs, in both lists; None when the lists match."""
    for index, (one, other) in enumerate(zip(a, b, strict=False)):
        if not _same_step(one, other):
            return index
    return None if len(a) == len(b) else min(len(a), len(b))


def _same_answer(a: str | None, b: str | None) -> bool:
    """D2: only when the texts match, ignoring case and spaces. A masked or withheld text proves nothing."""
    if not a or not b or any(mark in a + b for mark in (REDACTED, WITHHELD)):
        return False
    return "".join(a.split()).casefold() == "".join(b.split()).casefold()


def _sentence(first: dict[str, Any], second: dict[str, Any], *, different_tasks: bool, same_setup: bool) -> str:
    """The one sentence on the difference, from the numbers as shown (whole cents and seconds)."""
    if different_tasks:
        return "These are two different tasks."
    a, b = first["shown"], second["shown"]
    said = ["Same model and tools."] if same_setup else []
    done = [run["state"] == run_state.RunState.FINISHED.value for run in (a, b)]
    if done != [True, True]:
        said.append({
            (True, False): "The first run finished and the second did not.",
            (False, True): "The second run finished and the first did not.",
            (False, False): "Neither run finished.",
        }[(done[0], done[1])])
        return " ".join(said)
    if _same_answer(a["answer"], b["answer"]):
        said.append("Same answer.")
    parts = []
    if steps := b["steps"] - a["steps"]:
        parts.append(f"took {abs(steps)} step{'' if abs(steps) == 1 else 's'} {'more' if steps > 0 else 'fewer'}")
    if not (a["time_note"] or b["time_note"]) and a["seconds"] is not None and b["seconds"] is not None:
        if seconds := b["seconds"] - a["seconds"]:
            parts.append(f"was {abs(seconds)} second{'' if abs(seconds) == 1 else 's'} "
                         f"{'slower' if seconds > 0 else 'faster'}")
    before, after = _cents(a["cost_usd"]), _cents(b["cost_usd"])
    if before is not None and after is not None and (cents := after - before):
        parts.append(f"cost ${abs(cents) / 100:.2f} {'more' if cents > 0 else 'less'}")
    if parts:
        listed = f"{', '.join(parts[:-1])} and {parts[-1]}" if len(parts) > 1 else parts[0]
        said.append(f"The second run {listed}.")
    else:
        said.append("Both runs finished.")
    return " ".join(said)


async def build_single(run_id: str) -> dict[str, Any]:
    """The same answer with one column, for the page while no second run is picked."""
    column = await _column(run_id)
    return {
        "sentence": "", "caveat": "", "different_tasks": False, "differ_from": None,
        "first": {**column["shown"], "changes": []}, "second": None,
    }


async def build_comparison(run_a: str, run_b: str) -> dict[str, Any]:
    """The comparison of two ended runs; the older one is ``first``, whichever was asked first."""
    if run_a == run_b:
        raise frontdoor.FrontDoorError("Pick two different runs", 400)
    first, second = await _column(run_a), await _column(run_b)
    # A run saved without a start time predates the field: it is the older one.
    if (second["shown"]["started_at"] or 0) < (first["shown"]["started_at"] or 0):
        first, second = second, first
    different_tasks = first["intent_raw"] != second["intent_raw"]
    changes = _changes(first, second)
    every_tool_known = None not in (*first["tools"].values(), *second["tools"].values())
    same_setup = not any(changes) and first["model_id"] is not None and every_tool_known
    return {
        "sentence": _sentence(first, second, different_tasks=different_tasks, same_setup=same_setup),
        "caveat": CAVEAT,
        "different_tasks": different_tasks,
        "differ_from": None if different_tasks else _differ_from(first["marks"], second["marks"]),
        "first": {**first["shown"], "changes": changes[0]},
        "second": {**second["shown"], "changes": changes[1]},
    }


def _amount(cost: float | None) -> str:
    cents = _cents(cost)
    if cost is None or cents is None:
        return "not recorded"
    return "<$0.01" if 0 < cost < 0.005 else f"${cents / 100:.2f}"


def _time(seconds: int | None) -> str:
    if seconds is None:
        return "not recorded"
    return f"{seconds} s" if seconds < 60 else f"{seconds // 60} min {seconds % 60} s"


def comparison_text(data: dict[str, Any]) -> str:
    """The comparison as plain text, ``comparison.txt`` of the download. Every value in ``data`` is masked."""
    first, second = data["first"], data["second"]
    lines = [first["intent"]]
    if data["different_tasks"]:
        lines.append(second["intent"])
    lines += ["", f"{data['sentence']} {data['caveat']}"]
    for heading, run in (("First run", first), ("Second run", second)):
        started = run["started_at"]
        when = "" if started is None else f", {datetime.fromtimestamp(started, UTC):%Y-%m-%d %H:%M} UTC"
        lines += ["", f"{heading} ({run['run_id']}{when})"]
        if data["different_tasks"]:
            lines.append(f"Task: {run['intent']}")
        lines += [f"{change['label']}: {change['value']}" for change in run["changes"]]
        lines.append(run["state_label"])
        if run["answer"]:
            lines.append(f"Answer: {plain_answer(run['answer'])}")
        lines.append(f"Steps: {run['steps']}, time: {_time(run['seconds'])}, cost: {_amount(run['cost_usd'])}")
        lines += [note for note in (run["time_note"], run["takeover_note"]) if note]
        for index, step in enumerate(run["step_list"]):
            if index == data["differ_from"]:
                lines.append(f"  -- {DIFFER} --")
            label = _SPOT_WORDS.sub("", step["label"] or "")
            spent = "" if step["seconds"] is None else f" ({_time(step['seconds'])})"
            lines.append(f"  {step['step']}. {'' if step['ok'] else '[failed] '}{label}{spent}")
    # Model and page text can hold ESC or bidi characters that would rewrite the lines above them.
    return shown_lines("\n".join(lines)) + "\n"


def _zip(text: str, first_id: str, second_id: str) -> bytes:
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as out:
        out.writestr("comparison.txt", text)
        # One after the other, so only one run's files are in memory while it is cleaned.
        for name, run_id in (("first-run.zip", first_id), ("second-run.zip", second_id)):
            out.writestr(name, build_run_bundle(run_id), compress_type=ZIP_STORED)
    return buffer.getvalue()


async def build_download(run_a: str, run_b: str) -> bytes:
    """``comparison.txt`` and both runs' cleaned bundles. Raises ``vault.SecretError`` when they cannot be
    cleaned, and ``FileNotFoundError`` for a run with no saved folder."""
    data = await build_comparison(run_a, run_b)
    return await asyncio.to_thread(_zip, comparison_text(data), data["first"]["run_id"], data["second"]["run_id"])
