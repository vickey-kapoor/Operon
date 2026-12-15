"""The nightly free scorecard and the "better or worse" line (KAN-246, KAN-247).

Every night CI runs the scripted scenarios and the committed replays for $0. ``python -m evals
--scorecard PATH`` folds both into one small JSON file, ``free-scorecard.json``: how many scenarios
passed, how many steps and wasted steps they took, how big the prompt and the images sent to the model
were, and how many replays still match. This module builds, reads and compares that file.

    python -m evals.scorecard compare --tonight A --last B --merges M --out free-score.json

prints one line, for example ``Free score: worse, wasted steps up from 3 to 5 since PR 380``, and writes
the verdict to ``--out`` (the nightly report job puts the line in the run summary, and the dashboard import
stores it, KAN-248).

Standard library only, and it never imports ``evals.harness`` or Operon: the dashboard import (a plain
``python3`` on a GitHub runner) and the nightly report job run it with nothing installed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "operon-free-scorecard"
VERSION = 1
VERDICT_SCHEMA = "operon-free-score"
MAX_BYTES = 256 * 1024
MAX_ROWS = 1000
# Prompt and image sizes count as better or worse only past this share; time per step only when it moves
# past the second one, and never sets the verdict (it depends on the runner).
SIZE_THRESHOLD = 0.05
TIME_THRESHOLD = 0.5
MAX_PRS_IN_LINE = 6
VERDICTS = ("better", "worse", "mixed", "same", "no_baseline", "not_measured")


class ScorecardError(ValueError):
    """The scorecard file is missing a field, has the wrong type or is too large."""


# ---------- sizes of what the model was sent ----------


def request_sizes(requests: list[Any]) -> dict[str, float]:
    """The average size of one model request: characters of text and tool answers, bytes and count of images.

    ``requests`` is what the scripted client saw, one list of Gemini-style contents per model call. Text
    parts and ``function_response`` JSON count as prompt characters; an ``inline_data`` part counts its
    decoded bytes (the base64 text is not measured, so a screenshot is its real size)."""
    chars = size = images = 0
    for request in requests:
        for content in request if isinstance(request, list) else []:
            for part in (content.get("parts") if isinstance(content, dict) else None) or []:
                if not isinstance(part, dict):
                    continue
                if isinstance(part.get("text"), str):
                    chars += len(part["text"])
                if isinstance(part.get("function_response"), dict):
                    chars += len(json.dumps(part["function_response"], sort_keys=True, default=str))
                data = (part.get("inline_data") or {}).get("data") if isinstance(part.get("inline_data"), dict) else None
                if isinstance(data, str) and data:
                    images += 1
                    size += max(0, len(data) * 3 // 4 - (len(data) - len(data.rstrip("="))))
    calls = len(requests)
    if not calls:
        return {"prompt_chars_per_call": 0.0, "image_bytes_per_call": 0.0, "images_per_call": 0.0}
    return {
        "prompt_chars_per_call": round(chars / calls, 1),
        "image_bytes_per_call": round(size / calls, 1),
        "images_per_call": round(images / calls, 2),
    }


def model_view_label(changes: list[str] | None) -> str:
    """A replay's model-view result as the scorecard keeps it: ``same``, ``changed: ...`` or ``not recorded``."""
    if changes is None:
        return "not recorded"
    if not changes:
        return "same"
    return ("changed: " + "; ".join(c.split(";")[0] for c in changes))[:300]


# ---------- build ----------


def _num(value: Any) -> float | int | None:
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _count(value: Any) -> int:
    number = _num(value)
    return int(number) if number is not None else 0


def _weighted(rows: list[dict], field: str, weight: str) -> float | None:
    """The mean of ``field`` over the rows that have it, each counted by its ``weight`` (at least 1)."""
    total = weights = 0.0
    for row in rows:
        value = _num(row.get(field))
        if value is None:
            continue
        w = max(_count(row.get(weight)), 1)
        total += value * w
        weights += w
    return round(total / weights, 3) if weights else None


def build(scenario_rows: list[dict], replay_rows: list[dict], meta: dict) -> dict:
    """The scorecard dict for one night.

    ``scenario_rows``: one dict per scripted scenario (``name``, ``outcome``, ``ok``, ``known_issue``,
    ``steps``, ``wasted_steps``, ``model_calls``, ``seconds_per_step`` and the sizes of
    :func:`request_sizes`). ``replay_rows``: one per replay (``task``, ``ok``, ``matched_steps``,
    ``total_steps``, ``model_view``). ``meta``: ``git_sha``, ``run_id``, ``run_url``, ``event``,
    ``created_at`` (see :func:`ci_meta`), ``tools_chars`` and ``screenshot_px``."""
    per_scenario = [
        {
            "name": str(r["name"]),
            "outcome": str(r.get("outcome", "")),
            "ok": bool(r.get("ok")),
            "steps": _count(r.get("steps")),
            "wasted_steps": _count(r.get("wasted_steps")),
            "model_calls": _count(r.get("model_calls")),
            "seconds_per_step": _num(r.get("seconds_per_step")),
            "prompt_chars_per_call": _num(r.get("prompt_chars_per_call")) or 0,
            "image_bytes_per_call": _num(r.get("image_bytes_per_call")) or 0,
            "images_per_call": _num(r.get("images_per_call")) or 0,
        }
        for r in scenario_rows
    ]
    per_replay = [
        {
            "task": str(r["task"]),
            "ok": bool(r.get("ok")),
            "matched_steps": _count(r.get("matched_steps")),
            "total_steps": _count(r.get("total_steps")),
            "model_view": str(r.get("model_view") or "not recorded"),
        }
        for r in replay_rows
    ]
    sized = [r for r in per_scenario if r["model_calls"]]
    px = meta.get("screenshot_px")
    scenarios = {
        "total": len(per_scenario),
        "passed": sum(r["ok"] for r in per_scenario),
        "false_success": sum(r["outcome"] == "false_success" for r in per_scenario),
        "crash": sum(r["outcome"] == "crash" for r in per_scenario),
        "known_issues": sum(bool(r.get("known_issue")) for r in scenario_rows),
        "steps": sum(r["steps"] for r in per_scenario),
        "wasted_steps": sum(r["wasted_steps"] for r in per_scenario),
        "model_calls": sum(r["model_calls"] for r in per_scenario),
        "seconds_per_step": _weighted(per_scenario, "seconds_per_step", "steps"),
        "prompt_chars_per_call": _weighted(sized, "prompt_chars_per_call", "model_calls"),
        "image_bytes_per_call": _weighted(sized, "image_bytes_per_call", "model_calls"),
        "images_per_call": _weighted(sized, "images_per_call", "model_calls"),
        "tools_chars": _count(meta.get("tools_chars")),
        "screenshot_px": [int(px[0]), int(px[1])] if isinstance(px, (list, tuple)) and len(px) == 2 else None,
    }
    replays = {
        "total": len(per_replay),
        "same": sum(r["ok"] for r in per_replay),
        "matched_steps": sum(r["matched_steps"] for r in per_replay),
        "total_steps": sum(r["total_steps"] for r in per_replay),
        "model_view_changed": sum(r["model_view"].startswith("changed") for r in per_replay),
        "model_view_unknown": sum(r["model_view"] == "not recorded" for r in per_replay),
    }
    run_id = _num(meta.get("run_id"))
    return {
        "schema": SCHEMA,
        "version": VERSION,
        "git_sha": str(meta.get("git_sha") or ""),
        "run_id": int(run_id) if run_id is not None else None,
        "run_url": meta.get("run_url") or None,
        "event": str(meta.get("event") or "local"),
        "created_at": meta.get("created_at") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scenarios": scenarios,
        "replays": replays,
        "per_scenario": per_scenario,
        "per_replay": per_replay,
    }


def ci_meta(environ: dict[str, str] | None = None) -> dict:
    """What GitHub Actions says about this run (empty values off CI)."""
    env = os.environ if environ is None else environ
    run_id = env.get("GITHUB_RUN_ID", "")
    server, repo = env.get("GITHUB_SERVER_URL", ""), env.get("GITHUB_REPOSITORY", "")
    return {
        "git_sha": env.get("GITHUB_SHA", ""),
        "run_id": int(run_id) if run_id.isdigit() else None,
        "run_url": f"{server}/{repo}/actions/runs/{run_id}" if server and repo and run_id.isdigit() else None,
        "event": env.get("GITHUB_EVENT_NAME", "") or "local",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


# ---------- load ----------


def _fail(where: str, what: str) -> ScorecardError:
    return ScorecardError(f"scorecard: {where} {what}")


def _check(obj: Any, where: str, fields: dict[str, Any]) -> None:
    """``fields`` maps a name to ``int``, ``str``, ``bool``, ``number`` or a tuple of those (None allowed by adding ``None``)."""
    if not isinstance(obj, dict):
        raise _fail(where, "is not an object")
    for name, kinds in fields.items():
        kinds = kinds if isinstance(kinds, tuple) else (kinds,)
        value = obj.get(name)
        ok = False
        for kind in kinds:
            if kind is None:
                ok = ok or value is None
            elif kind == "number":
                ok = ok or (isinstance(value, (int, float)) and not isinstance(value, bool))
            elif kind is int:
                ok = ok or (isinstance(value, int) and not isinstance(value, bool))
            else:
                ok = ok or isinstance(value, kind)
        if not ok:
            raise _fail(f"{where}.{name}", f"has the wrong type ({type(value).__name__})")


_SCENARIO_BLOCK = {
    "total": int, "passed": int, "false_success": int, "crash": int, "known_issues": int, "steps": int,
    "wasted_steps": int, "model_calls": int, "seconds_per_step": ("number", None),
    "prompt_chars_per_call": ("number", None), "image_bytes_per_call": ("number", None),
    "images_per_call": ("number", None), "tools_chars": int,
}
_REPLAY_BLOCK = {
    "total": int, "same": int, "matched_steps": int, "total_steps": int, "model_view_changed": int,
    "model_view_unknown": int,
}
_PER_SCENARIO = {
    "name": str, "outcome": str, "ok": bool, "steps": int, "wasted_steps": int, "model_calls": int,
    "seconds_per_step": ("number", None), "prompt_chars_per_call": "number", "image_bytes_per_call": "number",
}
_PER_REPLAY = {"task": str, "ok": bool, "matched_steps": int, "total_steps": int, "model_view": str}


def validate(card: Any) -> dict:
    """``card`` if it is a scorecard of this version with every field the right type, else a :class:`ScorecardError`."""
    _check(card, "file", {
        "schema": str, "version": int, "git_sha": str, "run_id": (int, None), "run_url": (str, None),
        "event": str, "created_at": str,
    })
    if card["schema"] != SCHEMA:
        raise _fail("schema", f"is {card['schema']!r}, not {SCHEMA!r}")
    if card["version"] != VERSION:
        raise _fail("version", f"is {card['version']}, this reader knows {VERSION}")
    _check(card.get("scenarios"), "scenarios", _SCENARIO_BLOCK)
    _check(card.get("replays"), "replays", _REPLAY_BLOCK)
    for key, fields in (("per_scenario", _PER_SCENARIO), ("per_replay", _PER_REPLAY)):
        rows = card.get(key)
        if not isinstance(rows, list) or len(rows) > MAX_ROWS:
            raise _fail(key, f"is not a list of at most {MAX_ROWS} rows")
        for i, row in enumerate(rows):
            _check(row, f"{key}[{i}]", fields)
    return card


def load(path: str | os.PathLike[str]) -> dict:
    """Read and validate a scorecard file (at most 256 KB)."""
    p = Path(path)
    try:
        size = p.stat().st_size
    except OSError as exc:
        raise ScorecardError(f"scorecard: cannot read {p.name}: {exc.strerror or exc}") from exc
    if size > MAX_BYTES:
        raise ScorecardError(f"scorecard: {p.name} is {size} bytes, over the {MAX_BYTES} byte limit")
    try:
        card = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ScorecardError(f"scorecard: {p.name} is not readable JSON: {exc}") from exc
    return validate(card)


# ---------- compare (KAN-247) ----------


def _pct(before: float, after: float) -> float:
    return (after - before) / before if before else (1.0 if after else 0.0)


def _plural(n: int, one: str, many: str) -> str:
    return one if n == 1 else many


def _change(key: str, label: str, before: float, after: float, *, higher_is_better: bool, unit: str = "") -> dict:
    up = after > before
    good = up == higher_is_better
    shown = (lambda v: f"{v:g}") if unit == "" else (lambda v: f"{v:,.0f}{unit}")
    return {
        "metric": key, "label": label, "before": before, "after": after,
        "direction": "better" if good else "worse",
        "text": f"{label} {'up' if up else 'down'} from {shown(before)} to {shown(after)}",
    }


def _by_name(rows: list[dict], key: str) -> dict[str, dict]:
    return {str(r[key]): r for r in rows}


def _mean(rows: list[dict], field: str) -> float | None:
    values = [r[field] for r in rows if isinstance(r.get(field), (int, float)) and not isinstance(r.get(field), bool)]
    return sum(values) / len(values) if values else None


def prs_phrase(merges: list[int]) -> str:
    """``PR 380`` or ``PRs 380, 381`` (the first few, then how many more)."""
    shown = merges[:MAX_PRS_IN_LINE]
    more = len(merges) - len(shown)
    if len(shown) == 1 and not more:
        return f"PR {shown[0]}"
    return "PRs " + ", ".join(str(n) for n in shown) + (f" and {more} more" if more else "")


def compare(last: dict | None, tonight: dict | None, merges: list[int] | None = None, *, reason: str | None = None) -> dict:
    """Is tonight's scorecard better or worse than the last one? Returns the verdict, the changes and one line.

    Only scenarios and replays on both nights (matched by name) are compared. Counts are exact, so any change in
    passed, false successes, crashes, matching replays, steps, wasted steps or model calls counts. Prompt and image
    sizes count only past 5%. Time per step never sets the verdict (it is noted past 50%)."""
    merges = [int(n) for n in (merges or [])]
    if tonight is None:
        why = f" ({reason})" if reason else ""
        return {"verdict": "not_measured", "changes": [], "merges": merges,
                "line": f"Free score: not measured tonight{why}"}
    if last is None:
        return {"verdict": "no_baseline", "changes": [], "merges": merges,
                "line": "Free score: no earlier score to compare"}

    notes: list[str] = []
    changes: list[dict] = []
    old_s, new_s = _by_name(last["per_scenario"], "name"), _by_name(tonight["per_scenario"], "name")
    old_r, new_r = _by_name(last["per_replay"], "task"), _by_name(tonight["per_replay"], "task")
    for what, old, new in (("scenario", old_s, new_s), ("replay", old_r, new_r)):
        added, removed = len(new.keys() - old.keys()), len(old.keys() - new.keys())
        if added or removed:
            notes.append(f"{what} set changed (+{added}/-{removed})")
    both_s = [(old_s[n], new_s[n]) for n in sorted(old_s.keys() & new_s.keys())]
    both_r = [(old_r[n], new_r[n]) for n in sorted(old_r.keys() & new_r.keys())]

    def total(pairs: list[tuple[dict, dict]], pick) -> tuple[int, int]:
        return sum(pick(a) for a, _ in pairs), sum(pick(b) for _, b in pairs)

    counts = (
        ("passed", "scenarios passed", both_s, lambda r: int(r["ok"]), True),
        ("false_success", "false successes", both_s, lambda r: int(r["outcome"] == "false_success"), False),
        ("crash", "crashes", both_s, lambda r: int(r["outcome"] == "crash"), False),
        ("replays_same", "replays matching", both_r, lambda r: int(r["ok"]), True),
        ("matched_steps", "replay steps matching", both_r, lambda r: r["matched_steps"], True),
        ("steps", "steps", both_s, lambda r: r["steps"], False),
        ("wasted_steps", "wasted steps", both_s, lambda r: r["wasted_steps"], False),
        ("model_calls", "model calls", both_s, lambda r: r["model_calls"], False),
    )
    for key, label, pairs, pick, higher in counts:
        before, after = total(pairs, pick)
        if before != after:
            changes.append(_change(key, label, before, after, higher_is_better=higher))

    for key, label, field, unit in (
        ("prompt_chars_per_call", "prompt size per call", "prompt_chars_per_call", " chars"),
        ("image_bytes_per_call", "image size per call", "image_bytes_per_call", " bytes"),
    ):
        sized = [(a, b) for a, b in both_s if a["model_calls"] and b["model_calls"]]
        # call-weighted, like build(): a scenario with many calls counts for more than one with a single call
        before = _weighted([a for a, _ in sized], field, "model_calls")
        after = _weighted([b for _, b in sized], field, "model_calls")
        if before is not None and after is not None and abs(_pct(before, after)) > SIZE_THRESHOLD:
            changes.append(_change(key, label, round(before, 1), round(after, 1), higher_is_better=False, unit=unit))

    # step-weighted, like build(): a scenario with many steps counts for more than one with a single step
    before = _weighted([a for a, _ in both_s], "seconds_per_step", "steps")
    after = _weighted([b for _, b in both_s], "seconds_per_step", "steps")
    if before and after is not None and abs(_pct(before, after)) > TIME_THRESHOLD:
        word = "up" if after > before else "down"
        notes.append(f"time per step {word} from {before:.3f} s to {after:.3f} s (never sets the verdict)")

    better = [c for c in changes if c["direction"] == "better"]
    worse = [c for c in changes if c["direction"] == "worse"]
    verdict = "mixed" if better and worse else "worse" if worse else "better" if better else "same"
    if verdict == "same":
        head = "Free score: same as last night"
    else:
        ordered = (worse[:2] + better[:2]) if verdict == "mixed" else (worse if verdict == "worse" else better)[:3]
        head = f"Free score: {verdict}, " + " and ".join(c["text"] for c in ordered)
        if merges:
            head += f" since {prs_phrase(merges)}"
    line = head + (f" ({'; '.join(notes)})" if notes else "")
    return {"verdict": verdict, "changes": changes, "merges": merges, "line": line}


def parse_merges(text: str) -> list[int]:
    """Pull request numbers from commit subjects like ``Fix: something (#380)``, in order, without repeats."""
    seen: list[int] = []
    for number in re.findall(r"\(#(\d+)\)", text):
        if int(number) not in seen:
            seen.append(int(number))
    return seen


def _load_or_none(path: str | None) -> tuple[dict | None, str | None]:
    if not path or not Path(path).is_file():
        return None, None
    try:
        return load(path), None
    except ScorecardError as exc:
        return None, str(exc)


def run_compare(args: argparse.Namespace) -> int:
    tonight, tonight_error = _load_or_none(args.tonight)
    last, last_error = _load_or_none(args.last)
    merges = parse_merges(Path(args.merges).read_text(encoding="utf-8")) if args.merges and Path(args.merges).is_file() else []
    reason = tonight_error or args.reason
    result = compare(last, tonight, merges, reason=reason)
    if last_error:
        print(f"::warning::The last scorecard was not used: {last_error}", file=sys.stderr)
    card = tonight or {}
    out = {
        "schema": VERDICT_SCHEMA, "version": VERSION, **result,
        "git_sha": card.get("git_sha", ""), "run_id": card.get("run_id"),
        "last_run_id": (last or {}).get("run_id"),
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(result["line"])
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    cmp_ = commands.add_parser("compare", help="print tonight's better-or-worse line and write the verdict file")
    cmp_.add_argument("--tonight", required=True, help="tonight's free-scorecard.json (missing: not measured)")
    cmp_.add_argument("--last", help="the last night's free-scorecard.json (missing: no earlier score)")
    cmp_.add_argument("--merges", help="a file of commit subjects since the last night; (#N) in them are the PRs")
    cmp_.add_argument("--out", required=True, help="where to write free-score.json")
    cmp_.add_argument("--reason", help="why tonight has no scorecard, for the line")
    return run_compare(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
