"""Online-Mind2Web subset (KAN-263): Operon on live websites, graded by Online-Mind2Web's own grader.

    python -m evals.mind2web freeze --dataset Online_Mind2Web.json      # pick the fixed 25 tasks (free)
    python -m evals.mind2web run [--limit 5] [--only <task id prefix>] [--max-cost-usd 4]
    python -m evals.mind2web grade --report <report> --trajectories <dir> --fetch
    python -m evals.mind2web check-grader --grader-dir <dir> --fetch
    python -m evals.mind2web fetch-grader --grader-dir <dir> [--saved-dir <dir>]     # free, no key

Online-Mind2Web (OSU NLP Group, arXiv:2504.01382, CC-BY-4.0 data, MIT code) has 300 tasks on live sites. We run a
FIXED list of 25 (``evals/mind2web_tasks.json``, 7 easy, 12 medium, 6 hard; none needing a login, payment or CAPTCHA),
each in a fresh headless Chromium through Operon's real loop (``operon run --url``, thin harness, auto mode), then write
the official "online-mind2web-v2" trajectory (``result.json`` plus one screenshot per step) and let the OFFICIAL grader
(WebJudge, upstream code unchanged, pinned to one commit and checked by sha256) decide. Operon's own done is not the score.
The grader is not vendored: ``--fetch`` takes a saved copy from ``--saved-dir`` when it matches the pin, else downloads
it at run time (KAN-542), and any hash mismatch aborts before grading.
Running costs real credits (agent model plus the grader model): it is started by hand and needs Vickey's OK.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import http.client
import json
import os
import re
import shutil
import ssl
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
import zlib
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from evals import bench_runner
from evals.bench_runner import (
    DEFAULT_GEMINI_MODEL,
    ENDED_BY_ITSELF,
    GEMINI_LABELS,
    GEMINI_MODELS,
    MODEL_LABELS,
    SHARED_SETTINGS,
    _amount,
    add_task_cap_flag,
    answered_summary,
    benchmark_env,
    capped_cost,
    charge_cut_off,
    checkout_commit,
    checkout_version,
    cost_cap,
    cost_text,
    current_gemini_model,
    cut_text,
    error_text,
    find_run_since,
    lost_stop,
    lost_summary,
    lost_words,
    message_text,
    new_run_folder,
    parse_run_id,
    print_saved,
    read_steps,
    record_stopped_task,
    run_cost,
    run_error_at,
    run_failure,
    run_fresh_look,
    run_lost,
    run_prices,
    run_state,
    run_usage,
    run_usage_gaps,
    seconds_above_0,
    shown_if_unsaved,
    task_cap,
    task_runner,
    task_timing,
    total_cost_text,
    unpriced_summary,
    usd,
    utc_text,
    whole_number,
    write_atomically,
    write_task_log,
)
from evals.failure_cause import (
    bench_cause,
    broke_off,
    by_cause,
    no_score,
    no_score_line,
)
from operon.core.urls import transport_host

TASKS_FILE = Path(__file__).with_name("mind2web_tasks.json")
BENCHMARK = "online-mind2web-subset"
SUITE_SIZE = 25
LEVEL_QUOTA = {"easy": 7, "medium": 12, "hard": 6}
DATASET_REPO = "osunlp/Online-Mind2Web"
DATASET_REVISION = "dad834da5ab5058193b9490371173cec7a41f53c"
LICENSE = "CC-BY-4.0"
ATTRIBUTION = ("Online-Mind2Web tasks (c) OSU NLP Group, CC-BY-4.0: Xue et al., 'An Illusion of Progress? "
               "Assessing the Current State of Web Agents', arXiv:2504.01382")
SELECTION_RULE = (
    "Drop tasks whose text names a login, sign-up, account, checkout, payment, purchase, cart, subscription, booking, "
    "reservation, order or a 'my ...' page; sort the rest by sha256(task_id); keep at most one task per website host; "
    "take the first 7 easy, 12 medium and 6 hard."
)
# Tasks that need a login, an account, money or a person's own data are out (word-bounded, case-insensitive).
EXCLUDE = re.compile(
    r"\b(?:sign[\s-]?in|sign[\s-]?up|log[\s-]?in|register|account|check[\s-]?out|pay|payment|purchase|buy|cart|"
    r"subscribe|book(?:\s+(?:a|an|the|tickets?))|reserve|reservation|order|"
    r"my\s+(?:cart|order|account|profile|home\s+store|wish\s?list|favorites|list))\b",
    re.IGNORECASE,
)

# The official grader, pinned (upstream OSU-NLP-Group/Online-Mind2Web, MIT). Paths are relative to the repo root.
GRADER_REPO = "OSU-NLP-Group/Online-Mind2Web"
GRADER_COMMIT = "1a8db93168d5d7870402b7f453160e1c557153c8"
GRADER_SHA256 = {
    "src/run.py": "c43776619c4a85a86f0c765f6b9d268bd9032324ac121f89e92d92281879fa99",
    "src/utils.py": "57e9252170173f86583ccfbcb3077d76b779c9f8719826efb902242383e94af7",
    "src/methods/agenttrek_eval.py": "2c0d519a8ae74e26727c00fbfa65f03ac12e474d8f3c687cad0f0e95f1fad5d4",
    "src/methods/automomous_eval.py": "cc0d1da04fdbdb1820cfb41f938755a9711af2c8f9c3a6e5802b48dca8987321",
    "src/methods/webjudge_general_eval.py": "9035e921766de7afa424a61377917138eb3e728f6686aaa64f7a31107dd66ec8",
    "src/methods/webjudge_online_mind2web.py": "e3cd499b7c1fc92cbd51d3c4216c95ebab774c2c2cd998c5ad6dad94710780c4",
    "src/methods/webvoyager_eval.py": "55b0dcd87c718674b0cb3393d5e6fda792e0a085885bfad6cab6d999ab209d6e",
    "requirements.txt": "0f444cad578526e56cea4418d89501afaea7419c278f29bb83de2fa95ba6d52d",
    "LICENSE": "93675f9d13697ae98889d703b8fae86a7200623e7ae8d844c9ee2200ad480583",
}
GRADER_MODE = "WebJudge_Online_Mind2Web_eval"
# o4-mini is retired; the official README recommends GPT-6 Luna for WebJudge.
GRADER_MODEL = "gpt-6-luna"
SCORE_THRESHOLD = 3
SCHEMA_VERSION = "online-mind2web-v2"
TASK_TIMEOUT_S = 480.0
GRADER_TIMEOUT_S = 3600.0
GRADER_ATTEMPTS = 3  # the first call plus two more for tasks still without a label
GRADE_BUDGET_S = 1200.0  # all attempts together, well inside the workflow grade job's 30 minutes
FETCH_URL = "https://raw.githubusercontent.com/" + GRADER_REPO + "/{commit}/{path}"


# -- freeze --------------------------------------------------------------------------------------


def host_of(url: str) -> str:
    return (urlparse(url).hostname or "").lower().removeprefix("www.")


def freeze_tasks(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The fixed pick (see SELECTION_RULE): deterministic, no randomness, no model."""
    kept = [r for r in rows if not EXCLUDE.search(str(r["confirmed_task"])) and r.get("level") in LEVEL_QUOTA]
    kept.sort(key=lambda r: hashlib.sha256(str(r["task_id"]).encode("utf-8")).hexdigest())
    left, hosts = dict(LEVEL_QUOTA), set()
    chosen: list[dict[str, Any]] = []
    for r in kept:
        host = host_of(str(r["website"]))
        if left[r["level"]] <= 0 or not host or host in hosts:
            continue
        left[r["level"]] -= 1
        hosts.add(host)
        chosen.append({"task_id": r["task_id"], "confirmed_task": r["confirmed_task"], "website": r["website"],
                       "level": r["level"], "reference_length": r.get("reference_length")})
    order = list(LEVEL_QUOTA)
    chosen.sort(key=lambda t: order.index(t["level"]))  # stable: the hash order stays inside a level
    return chosen


def frozen_document(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    return {"source": DATASET_REPO, "revision": DATASET_REVISION, "license": LICENSE, "attribution": ATTRIBUTION,
            "selection": SELECTION_RULE, "tasks": freeze_tasks(rows)}


def load_tasks(path: Path = TASKS_FILE) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["tasks"]


# -- the run -------------------------------------------------------------------------------------


def operon_command(task: dict[str, Any], max_steps: int, python: str | None = None) -> list[str]:
    return [python or sys.executable, "-m", "operon.cli", "run", "--url", task["website"], "--mode", "auto",
            "--headless", "--max-steps", str(max_steps), task["confirmed_task"]]


def operon_env(runs_root: str | None = None, model: str = "", gemini_model: str = "",
               gemini_base_url: str = "") -> dict[str, str]:
    """The environment of one ``operon run`` (``bench_runner.benchmark_env``, which sets every model setting, never
    inherits one: KAN-361, KAN-373). The Gemini endpoint is passed in as ``gemini_base_url`` (empty = Google's),
    never taken from the shell (KAN-401)."""
    return benchmark_env("browser", runs_root=runs_root, model=model, gemini_model=gemini_model, done_check=False,
                         gemini_base_url=gemini_base_url,
                         # KAN-356: live public sites, so no page may send the browser to the runner's own network.
                         extra={"OPERON_BENCHMARK": "on", "OPERON_BROWSER_ALLOW_PRIVATE": "false"})


def _flatten(action: dict[str, Any], failed: int | None, inner: list[int] | None) -> list[dict[str, Any]]:
    """The leaf actions of a (possibly failed) batch that ran: children before the failed index, nested ones inside out."""
    if action.get("action_type") != "batch":
        return [action]
    children = action.get("actions") or []
    out: list[dict[str, Any]] = []
    for i, child in enumerate(children):
        if failed is not None and i > failed:
            break
        if failed is not None and i == failed:
            # The child that failed did not finish (``step_actions`` adds what a type got in); a nested batch that
            # failed midway ran its earlier children.
            if child.get("action_type") == "batch" and inner:
                out.extend(_flatten(child, inner[-1], inner[:-1]))
            break
        out.extend(_flatten(child, None, None))
    return out


def describe(action: dict[str, Any]) -> str | None:
    """One factual action string, or None for an action that changes nothing (wait, stop, look, hand-over)."""
    kind = action.get("action_type")
    x, y = action.get("x"), action.get("y")
    at = f" ({x}, {y})" if x is not None and y is not None else ""
    # A key held through a click, scroll or drag changes what it does (a ctrl-click opens a background tab, a
    # ctrl-wheel zooms), so it is part of the evidence, worded as the executor's own detail (Codex on #521).
    mods = action.get("modifiers")
    hold = ""
    if isinstance(mods, list) and mods and all(isinstance(k, str) for k in mods):
        from operon.core.held_keys import holding_phrase

        hold = holding_phrase(mods)
    if kind in ("click", "double_click", "triple_click", "right_click", "hover"):
        return f"{kind.replace('_', ' ')}{at}{hold}" if at else None
    if kind == "type":
        return f'type "{action.get("text") or ""}"' + (" and press Enter" if action.get("press_enter") else "")
    if kind == "press_key":
        return f"press_key {action.get('key')}" if action.get("key") else None
    if kind == "hotkey":
        return f"hotkey {action.get('key')}" if action.get("key") else None
    if kind == "navigate":
        return f"navigate {action.get('url')}" if action.get("url") else None
    if kind == "scroll":
        amount = action.get("scroll_amount") or 0
        if action.get("horizontal"):
            return f"scroll {'right' if amount > 0 else 'left'} {abs(amount)}{hold}"
        return f"scroll {'up' if amount > 0 else 'down'} {abs(amount)}{hold}"
    if kind == "drag":
        return f"drag{at} to ({action.get('x_end')}, {action.get('y_end')}){hold}"
    if kind == "select":
        return f'select "{action.get("text") or ""}"'
    return None


def _flatten_stopped(batch: dict[str, Any], indexes: list[int], no_text: bool) -> list[dict[str, Any]]:
    """The leaf actions of a batch a page dialog stopped: children through the stopping index (the stopping child
    ran), the deeper levels of ``indexes`` (inside out, the outer child last) applied inside that child. A type that
    stopped before typing keeps only its focus click."""
    children = batch.get("actions") or []
    if not indexes:
        return _flatten(batch, None, None)
    index = indexes[-1]
    out: list[dict[str, Any]] = []
    for child in children[:index]:
        out.extend(_flatten(child, None, None))
    if index >= len(children):
        return out
    last = children[index]
    if last.get("action_type") == "batch" and indexes[:-1]:
        out.extend(_flatten_stopped(last, indexes[:-1], no_text))
    elif last.get("action_type") == "type" and no_text:
        if last.get("x") is not None and last.get("y") is not None:
            out.append({"action_type": "click", "x": last["x"], "y": last["y"]})
    else:
        out.extend(_flatten(last, None, None))
    return out


def _stop_indexes(executed: dict[str, Any]) -> list[int]:
    """Dialog-stop indexes from the inside out, the outer batch's child last. The executor keeps that outer index in
    ``batch_failed_index`` and only the deeper ones in ``inner_stopped_indexes`` (``executor/batch_detail.py``)."""
    def plain(i: object) -> bool:
        return isinstance(i, int) and not isinstance(i, bool) and i >= 0

    index = executed.get("batch_failed_index")
    if not plain(index):
        return []
    inner = executed.get("inner_stopped_indexes")
    deeper = list(inner) if isinstance(inner, list) and all(plain(i) for i in inner) else []
    return [*deeper, index]


def _typed_anyway(executed: dict[str, Any], typing: dict[str, Any]) -> str:
    """The action string for text a failed type is known to have put in the field, or "". Never says Enter was
    pressed."""
    from operon.agent.task_note import enter_failed, typed_before_failing

    part = typed_before_failing(executed, typing.get("text"))
    if not part:
        return ""
    return f'type "{part}" ({"Enter failed" if enter_failed(executed) else "stopped part-way"})'


def step_actions(row: dict[str, Any]) -> list[str]:
    """The action strings of one run.jsonl step row: only what ran (a failed action and the batch children after a
    failure add nothing, except text a failed type is known to have put in the field (KAN-467); a batch a dialog
    stopped keeps the children through the stopping one). A fresh-look skip ran nothing either."""
    executed = row.get("executed_action") or {}
    action = executed.get("action") or {}
    if not executed.get("success") and action.get("action_type") not in ("batch", "type"):
        return []
    if "stale_target_before_action" in str(executed.get("failure_category") or ""):
        return []
    no_text = executed.get("stopped_before_typing") is True
    broken = ""  # what a failed type still got in
    if executed.get("success"):
        stops = _stop_indexes(executed)
        if action.get("action_type") == "batch" and stops:
            leaves = _flatten_stopped(action, stops, no_text)
        elif action.get("action_type") == "type" and no_text:
            leaves = _flatten_stopped({"actions": [action]}, [0], True)
        else:
            leaves = _flatten(action, None, None)
    elif action.get("action_type") == "type":
        leaves, broken = [], _typed_anyway(executed, action)
    else:
        failed = executed.get("batch_failed_index")
        if failed is None:
            return []
        leaves = _flatten(action, failed, executed.get("inner_failed_indexes"))
        from operon.agent.done_proof import ran_leaves

        leaf = ran_leaves(executed).unfinished
        if leaf and leaf.get("action_type") == "type":
            broken = _typed_anyway(executed, leaf)
    texts = [describe(a) for a in leaves] + [broken]
    return [t for t in texts if t]


def final_answer(row: dict[str, Any]) -> str | None:
    """``bench_runner.final_answer``, with older runs' stand-in rationales blanked. A done that a check sent back is no
    answer: the run went on (KAN-491)."""
    from operon.agent.done_proof import sent_back
    from operon.api.legacy_rationale import shown_rationale

    if sent_back(row.get("verification_result")):
        return None
    return bench_runner.final_answer(row, shown_rationale)


def write_trajectory(task: dict[str, Any], run_dir: Path | None, dest: Path) -> dict[str, Any]:
    """Write ``<dest>/result.json`` (schema v2) and ``<dest>/trajectory/<n>.png`` from a run's saved steps.

    One entry per step, with its screenshot (``after.png``, else ``before.png``) or, when it has neither, a plain grey
    one; a step that ran no action gets the action ``(no action)``. A run with no picture at all and no private step
    gets no entries, so it is not graded. Returns counts for the report; ``screenshots`` counts real pictures only."""
    (dest / "trajectory").mkdir(parents=True, exist_ok=True)
    history: list[dict[str, str]] = []
    answer = None
    steps = read_steps(run_dir) if run_dir else []
    shots: list[Path | None] = []
    for row in steps:
        answer = final_answer(row) or answer
        folder = run_dir / f"step_{row.get('step_index')}"
        shots.append(next((folder / n for n in ("after.png", "before.png") if (folder / n).is_file()), None))
    keep = any(shots)
    if not keep and run_dir:
        from operon.store.private_screens import secret_step_indexes

        keep = bool(secret_step_indexes(run_dir))
    # KAN-598: a private step's pictures are deleted when the run ends, but its action was still taken, so the grader
    # must see it. The grader opens one file per step, hence the grey stand-in.
    for row, shot in zip(steps, shots) if keep else ():
        name = f"{len(history) + 1}.png"
        if shot:
            shutil.copyfile(shot, dest / "trajectory" / name)
        else:
            (dest / "trajectory" / name).write_bytes(tiny_png())
        actions = step_actions(row)
        history.append({"action": "; ".join(actions) if actions else "(no action)", "screenshot": name})
    # Upstream: start from the task's website, not a search engine. The first screenshot already shows it.
    result = {"schema_version": SCHEMA_VERSION, "task_id": task["task_id"], "task": task["confirmed_task"],
              "website": task["website"], "level": task.get("level"), "reference_length": task.get("reference_length"),
              "action_history": history, "agent_final_answer": answer}
    (dest / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return {"steps": len(steps), "screenshots": sum(shot is not None for shot in shots)}


def stderr_tail(text: str, limit: int = 300, hide: Callable[[str], str] | None = None) -> str:
    """The last lines of a process's output, trimmed. The whole output is masked by ``bench_runner.cut_text`` (stored
    vault values, secret settings including each extra browser header, and secret shapes) before anything is cut, then
    by ``hide`` for what else the caller must not keep. If either fails, the output is withheld, never shown unmasked."""
    text = cut_text(text, sys.maxsize)
    if text == bench_runner._WITHHELD:
        return "output withheld (it could not be masked)"
    try:
        if hide:
            text = hide(text)
    except Exception as exc:  # fail closed
        return f"output withheld ({type(exc).__name__})"
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return " | ".join(lines[-3:])[-limit:] or "no output"


def run_one(task: dict[str, Any], *, max_steps: int, timeout_s: float, out: Path, python: str | None = None,
            model: str = "", gemini_model: str = "", gemini_base_url: str = "",
            run: Callable[..., subprocess.CompletedProcess] = subprocess.run, cap_usd: float = 0.0) -> dict[str, Any]:
    """One task in a fresh headless Chromium, stopped once it has spent ``cap_usd`` (0: no cap). An exception is recorded as an error row; Ctrl+C still propagates."""
    started, wall = time.monotonic(), time.time()
    runs_root = str(out / "runs")
    run_id, error, timed_out, out_text, err_text = None, None, False, "", ""
    exit_code: int | None = None
    hit: list[bool] = []
    try:
        Path(runs_root).mkdir(parents=True, exist_ok=True)
        done = task_runner(run, runs_root, cap_usd, hit)(operon_command(task, max_steps, python), env=operon_env(runs_root, model, gemini_model, gemini_base_url),
                   capture_output=True, text=True, timeout=timeout_s, check=False)
        out_text, err_text = done.stdout or "", done.stderr or ""
        exit_code = done.returncode
        run_id = parse_run_id(out_text + err_text)
    except subprocess.TimeoutExpired as exc:
        out_text, err_text = [(x.decode("utf-8", "replace") if isinstance(x, bytes) else x or "") for x in (exc.stdout, exc.stderr)]
        run_id = parse_run_id(out_text + err_text)
        timed_out = True
    except Exception as exc:  # one task's failure must not stop the others
        error = error_text(exc)
    ended = time.time()
    write_task_log(str(out / "logs"), task["task_id"], f"timed_out={timed_out} error={error}", out_text, err_text, wall)
    run_id = run_id or find_run_since(runs_root, wall)
    run_dir = Path(runs_root) / run_id if run_id else None
    lost_steps = 0
    try:
        counts = write_trajectory(task, run_dir, out / "trajectories" / task["task_id"])
    except OSError as exc:
        lost_steps = sum(p.is_dir() for p in run_dir.glob("step_*")) if run_dir else 0
        counts = {"steps": lost_steps, "screenshots": 0}  # KAN-685: the steps that ran, though not copied
        error = error or "trajectory: " + error_text(exc, 300 - len("trajectory: "))
    run_status, stop_reason = run_state(run_id, runs_root)
    state_cause, state_detail = run_failure(run_id, runs_root)
    why = broke_off(None if hit else exit_code, timed_out, run_status)
    if why and not error:
        error = f"{why}: {stderr_tail(err_text or out_text)}" if exit_code else why
    cause = bench_cause(passed=False, bench_error=bool(error) and not state_cause, run_status=run_status,
                        stop_reason=stop_reason, state_cause=state_cause, timed_out=timed_out)
    capped = bool(hit) and run_status not in ENDED_BY_ITSELF
    if capped and not error:
        cause = "cost_limit"
    gaps = run_usage_gaps(run_id, runs_root)
    return {"task_id": task["task_id"], "level": task.get("level"), "website": task["website"], "run_id": run_id,
            "status": "error" if error else "timed_out" if timed_out else "ran", "stop_reason": stop_reason,
            "run_status": run_status, "failure_cause": cause, "error": error or state_detail,
            "cost_usd": round(run_cost(run_id, runs_root), 4), "seconds": round(time.monotonic() - started),
            "steps": counts["steps"], "screenshots": counts["screenshots"], "passed": None, "score": None, **gaps,
            "usage": run_usage(run_id, runs_root), **run_lost(runs_root, run_id),
            "fresh_look": run_fresh_look(run_id, runs_root),
            **({"cost_capped": True} if capped else {}),
            **({"trajectory_lost": True} if lost_steps else {}),
            # No setup phase, and the official grader runs later, over the whole report.
            "timing": task_timing(runs_root, [run_id], started=wall, operon_s=ended - wall,
                                  error_at=run_error_at(ended if error or timed_out else None, ended, run_id,
                                                        runs_root))}


def stopped_result(task: dict[str, Any], run_id: str) -> dict[str, Any]:
    """The row of a task cut off before it finished (``record_stopped_task`` fills in what it spent)."""
    return {"task_id": task["task_id"], "level": task["level"], "website": task["website"],
            "task": task["confirmed_task"], "run_id": run_id, "status": "error", "stop_reason": None,
            "run_status": None, "failure_cause": "bench_error", "steps": 0, "screenshots": 0, "passed": None,
            "score": None}


def save_task_videos(results: list[dict[str, Any]], out: Path, python: str, videos_dir: Path | None = None,
                     run: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> int:
    """One captioned MP4 per finished task: ``<out>/videos/<id prefix>-ran.mp4`` ($0, no model call, never raises).

    Rendered by ``python -m evals.run_video`` under ``python`` (the Operon venv, which has OpenCV). A Mind2Web run is
    graded later, so the file name says only that the task ran, not whether it passed."""
    runs_root = out / "runs"
    repo_root = Path(__file__).resolve().parent.parent
    made = 0
    for r in results:
        short = str(r.get("task_id", ""))[:8]
        target = (videos_dir or out / "videos") / f"{short}-ran.mp4"
        try:
            run_dir = runs_root / str(r.get("run_id") or "")
            if not r.get("run_id") or not run_dir.is_dir():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            cmd = [python, "-m", "evals.run_video", "--run", str(run_dir.resolve()), "--out", str(target.resolve()),
                   "--task", f"{r.get('level', '')}: {short}", "--verdict", str(r.get("status") or "ran")]
            done = run(cmd, cwd=str(repo_root), capture_output=True, text=True, timeout=300)
            if done.returncode == 0:
                made += 1
                continue
            why = cut_text((done.stderr or done.stdout or "").strip(), 200, tail=True)
        except Exception as exc:
            why = message_text(exc)
        try:
            target.unlink(missing_ok=True)  # never leave a truncated MP4 to be uploaded
        except OSError:
            pass
        print(f"::warning::no video for {short}: {why}", flush=True)
    return made


def _num(value: Any) -> float:
    """A number from a result field the run wrote, or 0: a string or other odd value must not stop the summary."""
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else 0


def summarize(results: list[dict[str, Any]], graded: bool = False) -> dict[str, Any]:
    finished = [r for r in results if not r.get("cut_off")]  # a task cut off mid-run is in no count, rate or mean
    n = len(finished)
    summary: dict[str, Any] = {
        "tasks": n, "errors": sum(r.get("status") == "error" for r in finished),
        "timed_out": sum(r.get("status") == "timed_out" for r in finished),
        # spend and usage gaps are over every row: a cut-off task cost money too
        "cost_usd": round(sum(_num(r.get("cost_usd")) for r in results), 4),
        "mean_seconds": round(sum(_num(r.get("seconds")) for r in finished) / n, 2) if n else None if results else 0.0,
        "steps_without_usage": sum(_num(r.get("steps_without_usage")) for r in results),
        "unreadable_usage_files": sum(_num(r.get("unreadable_usage_files")) for r in results), **lost_summary(results),
        **unpriced_summary(results), **answered_summary(results)}
    if graded:
        passed = sum(bool(r.get("passed")) for r in finished)
        by_level = {lv: {"tasks": sum(r.get("level") == lv for r in finished),
                         "passed": sum(r.get("level") == lv and bool(r.get("passed")) for r in finished)}
                    for lv in LEVEL_QUOTA}
        rate = round(passed / n, 3) if n else None if results else 0.0
        summary.update({"passed": passed, "success_rate": rate, "by_level": by_level,
                        "by_cause": by_cause(r.get("failure_cause") for r in finished if not r.get("passed")),
                        "ungraded": [r["task_id"] for r in finished if r.get("ungraded")]})
    return summary


def select_tasks(tasks: list[dict[str, Any]], only: str, limit: int) -> list[dict[str, Any]]:
    if only:
        tasks = [t for t in tasks if t["task_id"].startswith(only)]
    return tasks[:limit] if limit else tasks


def model_label(model: str, gemini_model: str) -> str:
    return MODEL_LABELS.get(model) or GEMINI_LABELS.get(gemini_model or DEFAULT_GEMINI_MODEL, "Gemini")


def cmd_run(args: argparse.Namespace, parser: argparse.ArgumentParser,
            run: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> int:
    all_tasks = load_tasks(Path(args.tasks_file))
    tasks = select_tasks(all_tasks, args.only, args.limit)
    if args.list:
        for t in tasks:
            print(f"{t['level']:<7} {t['task_id'][:8]}  {host_of(t['website']):<28} {t['confirmed_task'][:70]}")
        return 0
    if args.model and args.model not in MODEL_LABELS:
        parser.error(f"--model must be one of: {', '.join(MODEL_LABELS)} (or empty for Gemini). Nothing ran.")
    if args.gemini_model and args.gemini_model not in GEMINI_MODELS:
        parser.error(f"--gemini-model must be one of: {', '.join(GEMINI_MODELS)}. Nothing ran.")
    if args.gemini_model and args.model:
        parser.error(f"--gemini-model is for Gemini runs; --model {args.model} does not read it. Nothing ran.")
    if not tasks:
        parser.error("no task matches --only/--limit. Nothing ran.")
    cap = cost_cap(parser, args.max_cost_usd)
    model_id = None if args.model else (args.gemini_model or DEFAULT_GEMINI_MODEL)
    git_sha = checkout_commit()
    base = Path(args.out_dir)
    out = new_run_folder(base, "mind2web")  # its own folder, so a second run cannot overwrite these trajectories
    name = out.name
    target = out / f"{name}.json"
    started_at = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    run_uid = uuid.uuid4().hex[:12]  # two runs that start in the same second (parallel batch cells) stay apart
    results: list[dict[str, Any]] = []
    state = {"stopped": False}

    def save(complete: bool = False, *, ended: bool = False) -> None:
        report = {"benchmark": BENCHMARK, "harness": "thin", "auto_confirm": True, "started_at": started_at,
                  "fresh_look": SHARED_SETTINGS["OPERON_FRESH_LOOK"],
                  "dataset_revision": DATASET_REVISION, "git_sha": git_sha, "version": checkout_version(),
                  "model": args.model, "model_id": model_id, "run_uid": run_uid,
                  "label": f"{model_label(args.model, args.gemini_model)} · Mind2Web",
                  "max_steps": args.steps, "cost_cap_usd": cap, "tasks_planned": len(tasks), "suite_size": SUITE_SIZE,
                  "gemini_base_url": args.gemini_base_url or None, "grader_base_url": None,
                  "complete": complete, "budget_stop": state["stopped"], "graded": False, "grader": None,
                  "trajectories": str(out / "trajectories"), "summary": summarize(results), "results": results,
                  "prices": run_prices(results, started_at), "finished_at": utc_text() if ended else None}
        write_atomically(target, json.dumps(report, indent=1))

    spent, finished = 0.0, False
    try:
        save()  # before the first task: a killed process leaves a report to add its cost to (KAN-543)
        for task in tasks:
            if cap and spent >= cap:
                state["stopped"] = True
                lost = lost_stop(results)
                known = sum(_amount(r.get("cost_usd")) or 0.0 for r in results)
                print(f"::warning::cost cap ${cap:.2f} reached after {total_cost_text(results, known, 2)}{lost_words(lost)}; "
                      f"stopping before task {task['task_id'][:8]}")
                break
            with record_stopped_task(str(out / "runs"), results, lambda run_id: stopped_result(task, run_id), target):
                result = run_one(task, max_steps=args.steps, timeout_s=args.task_timeout, out=out,
                                 python=args.operon_python, model=args.model, gemini_model=args.gemini_model,
                                 gemini_base_url=args.gemini_base_url, run=run,
                                 cap_usd=task_cap(args.max_task_cost_usd, cap, spent))
            charge_cut_off(result)
            spent += capped_cost(result)
            results.append(result)
            print(f"{result['status'].upper()} {result['level']} {task['task_id'][:8]} {cost_text(result)} {result['seconds']}s",
                  flush=True)
            save()  # after every task: a later failure or Ctrl+C must not lose finished work
        finished = True
    finally:
        try:
            with shown_if_unsaved(lambda: print_saved(results, summarize(results))):
                save(complete=finished, ended=True)
        finally:
            if args.videos:
                save_task_videos(results, out, args.operon_python, videos_dir=base / "videos")  # where the workflow uploads from
    print(json.dumps(summarize(results), indent=1), f"\nreport: {target}")
    if no_score(results):
        print(f"::error::{no_score_line(results)}")
        return 1
    return 0


# -- the official grader -------------------------------------------------------------------------


# The official grader reports no usage itself, so GRADER_LAUNCHER records each reply's (KAN-543). A cost that is not
# known whole is None with a note, never $0 and never a lower sum (KAN-177).
GRADER_COST_NOTE = "not measured: the grader's usage was not recorded"
GRADER_USAGE_ENV = "OPERON_GRADER_USAGE"  # where GRADER_LAUNCHER appends one JSON line per reply
GRADER_USAGE_LOST = "grader usage not recorded ("  # what GRADER_LAUNCHER prints when it cannot append that line
GRADER_BROKE_GAP = "a grader try ended with an error and may have made calls that were not recorded"  # KAN-685
# A longer prompt bills at a higher long-context rate that the price table does not hold (OpenAI's GPT-6 Luna page).
GRADER_LONG_PROMPT_TOKENS = 272_000


class GraderError(Exception):
    """The grader files are missing, changed, or the grader gave no answer."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


GRADER_RETRY_WAITS = (2, 5, 10)  # seconds before the second, third and fourth try of one download
GRADER_RETRY_LIMIT_S = 180  # no retry starts this long after fetch_grader began; every file still gets its first try


def _worth_retrying(error: Exception) -> bool:
    """GitHub busy (5xx, 429), a dropped connection or a timeout; other HTTP answers (404) and bad certificates are final."""
    if isinstance(error, urllib.error.HTTPError):  # first: it is also a URLError
        return error.code == 429 or 500 <= error.code < 600
    # urlopen wraps a certificate failure in a URLError; one while reading the reply arrives as it is.
    if any(isinstance(e, ssl.SSLCertVerificationError) for e in (error, getattr(error, "reason", None))):
        return False
    return isinstance(error, (urllib.error.URLError, TimeoutError, ConnectionError, ssl.SSLError,
                              http.client.IncompleteRead, http.client.BadStatusLine))


def fetch_retrying(fetch: Callable[[str], bytes], url: str, deadline: float, what: str) -> bytes:
    """``fetch(url)``, tried again on a busy or dropped connection with short waits; no retry starts at ``deadline``."""
    for wait in (*GRADER_RETRY_WAITS, None):
        try:
            return fetch(url)
        except (OSError, http.client.IncompleteRead, http.client.BadStatusLine) as error:  # URLError is an OSError
            if wait is None or not _worth_retrying(error) or time.monotonic() + wait >= deadline:
                raise
            print(f"{what} failed ({message_text(error)}); retrying in {wait}s", file=sys.stderr)
            time.sleep(wait)
    raise AssertionError("unreachable")


def _saved_copy(saved_dir: Path, rel: str) -> bytes | None:
    """The saved copy of one pinned file, read once, or None when it cannot be used (KAN-542)."""
    try:
        data = (saved_dir / rel).read_bytes()
    except OSError:
        return None
    if hashlib.sha256(data).hexdigest() != GRADER_SHA256[rel]:
        print(f"saved copy of {rel} does not match its pin; downloading it instead", file=sys.stderr)
        return None
    return data


def fetch_grader(grader_dir: Path, opener: Callable[[str], bytes] | None = None,
                 saved_dir: Path | None = None) -> None:
    """Put the pinned grader files into ``grader_dir``: each from ``saved_dir`` when its saved copy matches the pin,
    else downloaded (raw.githubusercontent.com at one commit). Only the files named in GRADER_SHA256 are read, never
    the folder: an extra file there could shadow a module in a job that holds an API key (KAN-542)."""
    def get(url: str) -> bytes:
        with urllib.request.urlopen(url, timeout=60) as response:
            return response.read()
    deadline = time.monotonic() + GRADER_RETRY_LIMIT_S
    for rel in GRADER_SHA256:
        dest = grader_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        saved = _saved_copy(saved_dir, rel) if saved_dir else None
        if saved is not None:
            dest.write_bytes(saved)  # the very bytes that were checked
            continue
        dest.write_bytes(fetch_retrying(opener or get, FETCH_URL.format(commit=GRADER_COMMIT, path=rel), deadline,
                                        f"grader download of {rel}"))


def verify_grader(grader_dir: Path) -> None:
    """Refuse unless every pinned file is present with its pinned sha256."""
    for rel, want in GRADER_SHA256.items():
        path = grader_dir / rel
        if not path.is_file():
            raise GraderError(f"grader file missing: {rel} (use --fetch). Nothing was graded.")
        if sha256_file(path) != want:
            raise GraderError(f"grader file {rel} does not match its pinned sha256: the grader changed. Nothing was graded.")


def save_grader(grader_dir: Path, saved_dir: Path) -> None:
    """Keep a copy of each pinned file whose saved copy is missing or wrong. Failing to save never ends a run."""
    try:
        for rel, want in GRADER_SHA256.items():
            dest = saved_dir / rel
            if dest.is_file() and sha256_file(dest) == want:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            handle, temp = tempfile.mkstemp(dir=dest.parent)
            try:
                with os.fdopen(handle, "wb") as out:
                    out.write((grader_dir / rel).read_bytes())
                os.replace(temp, dest)  # whole or not at all
            finally:
                Path(temp).unlink(missing_ok=True)
    except OSError as error:
        print(f"warning: the grader files were not saved to {saved_dir} ({message_text(error)})", file=sys.stderr)


def prepare_grader(grader_dir: Path, fetch: bool, saved_dir: Path | None = None) -> None:
    if fetch:
        fetch_grader(grader_dir, saved_dir=saved_dir)
    verify_grader(grader_dir)
    if fetch and saved_dir:
        save_grader(grader_dir, saved_dir)  # only files that passed the check


def grader_output_path(output_dir: Path, model: str) -> Path:
    return output_dir / f"{GRADER_MODE}_{model}_score_threshold_{SCORE_THRESHOLD}_auto_eval_results.json"


# The grader's run.py requires ``--api_key`` and uses it as given: it reads OPENAI_API_KEY only when that argument is
# None, which argparse never lets happen (upstream src/utils.py OpenaiEngine, src/run.py). So the key must reach
# that argument, but not the OS command line, where other processes could read it. This launcher puts the
# key from the environment into sys.argv inside the grader's own process and then runs run.py as __main__.
# It also drops the working folder from sys.path, so the grader imports only from its own src/ and its packages.
# The grader hands its OpenAI client to multiprocessing workers, which works only with the fork start method:
# keep its venv on Python 3.12 (the workflows and the e2e test use `uv venv --python 3.12`; 3.14 uses forkserver).
#
# It also changes how the grader calls GPT-6, in memory only: the pinned files, prompts and scoring stay the official
# ones (KAN-508). Upstream's ``generate`` sends max_tokens=512 and temperature=0. GPT-6 refuses max_tokens (Actions run
# 51585437490) and, at any reasoning effort but "none", temperature
# (https://developers.openai.com/api/docs/guides/latest-model). The effort stays the model's default, medium, which is
# what upstream measured GPT-6 Luna with (its README). Thinking counts against the new limit, so 512 could leave no
# answer: 25,000 is what OpenAI says to reserve (https://developers.openai.com/api/docs/guides/reasoning). Upstream reads
# an empty, cut-off or filtered verdict as a failed task (and such an answer about one screenshot as score 0 for that
# screenshot), so any such answer raises instead: the task gets no label and
# ``grade`` asks again. A task still without a label is marked ``ungraded``, and the dashboard then imports the run as
# cost only, with no score for the run. Any other model is called exactly as upstream does.
#
# Every reply's token counts are also appended to the file named by OPERON_GRADER_USAGE (KAN-543), before the check
# above can raise: a cut-off answer costs money too. Only the model id, the counts and the finish reason are written,
# nothing of the prompt, the answer or the key. A failure to record is printed, never raised, so it cannot change a
# grade. A request that got no answer (timeout, dropped connection) may still be billed, and the client sends it again
# without saying so: each one is recorded with no counts, which leaves the cost unknown. It is seen at httpx's send,
# which is only watched: the client's requests, retries and waits stay its own. A 408 or 504 answer may be billed too,
# and is recorded the same way (KAN-646). Any other error answer (429, other 5xx) is not billed.
# A "sent" line is written before each request goes out and its outcome carries the same id: a request left without one
# (its process was killed, or its reply could not be read) leaves the cost unknown too.
GRADER_LAUNCHER = """\
import json, os, runpy, sys
argv = sys.argv[1:]
argv[argv.index('--api_key') + 1] = os.environ['OPENAI_API_KEY']
sys.argv = argv
sys.path[:] = [os.path.dirname(os.path.abspath(argv[0]))] + [p for p in sys.path if p not in ('', os.getcwd())]
from openai.resources.chat.completions import Completions
official_create = Completions.create
def count(value):
    return value if type(value) is int and value >= 0 else None
def append(row):
    try:
        with open(os.environ['OPERON_GRADER_USAGE'], 'a', encoding='utf-8') as f:
            f.write(json.dumps(row) + '\\n')
    except Exception as error:
        try:
            print(f'grader usage not recorded ({type(error).__name__})', file=sys.stderr, flush=True)
        except Exception:
            pass
waiting = [None]  # the id of the request that got a 2xx and whose reply is not yet recorded
def record(model, reply, sent=None):
    try:
        usage = getattr(reply, 'usage', None)
        details = getattr(usage, 'prompt_tokens_details', None)
        written = getattr(details, 'cache_write_tokens', None)
        if written is None:  # the pinned client keeps a field it does not know in model_extra
            written = (getattr(details, 'model_extra', None) or {}).get('cache_write_tokens')
        choices = getattr(reply, 'choices', None)
        reason = choices[0].finish_reason if choices else None
        row = {'model': str(model), 'prompt_tokens': count(getattr(usage, 'prompt_tokens', None)),
                           'completion_tokens': count(getattr(usage, 'completion_tokens', None)),
                           'cached_tokens': count(getattr(details, 'cached_tokens', None)),
                           'cache_write_tokens': count(written),
                           'finish_reason': reason if isinstance(reason, str) else None}
        if sent:
            row['id'] = sent
        append(row)
    except Exception as error:
        try:
            print(f'grader usage not recorded ({type(error).__name__})', file=sys.stderr, flush=True)
        except Exception:
            pass
TIMEOUT_STATUSES = (408, 504)
def watch_requests():
    try:
        import httpx
        official_send = httpx.Client.send
        def unanswered(request, sent):
            try:
                model = json.loads(request.content).get('model')
            except Exception:
                model = None
            record(model, None, sent)
        def watched_send(self, request, *args, **kwargs):
            if not str(request.url.path).endswith('/chat/completions'):
                return official_send(self, request, *args, **kwargs)
            waiting[0] = None
            sent = os.urandom(8).hex()
            append({'sent': sent})
            try:
                response = official_send(self, request, *args, **kwargs)
            except Exception:
                unanswered(request, sent)
                raise
            if response.status_code in TIMEOUT_STATUSES:  # it may have been served and billed
                unanswered(request, sent)
            elif response.status_code >= 400:  # any other error answer is not billed
                append({'id': sent, 'free': True})
            else:
                waiting[0] = sent
            return response
        httpx.Client.send = watched_send
    except Exception as error:
        print(f'grader usage not recorded ({type(error).__name__})', file=sys.stderr, flush=True)
watch_requests()
def send(self, settings):
    reply = official_create(self, **settings)
    record(settings.get('model'), reply, waiting[0])
    waiting[0] = None
    return reply
def create(self, **settings):
    if not str(settings.get('model')).startswith('gpt-6'):
        return send(self, settings)
    settings.pop('temperature', None)
    if settings.pop('max_tokens', None) is not None:
        settings['max_completion_tokens'] = 25000
    reply = send(self, settings)
    for choice in reply.choices:
        if choice.finish_reason != 'stop' or not choice.message.content:
            raise RuntimeError(f'no complete answer from the grader model (finish_reason {choice.finish_reason})')
    return reply
Completions.create = create
runpy.run_path(argv[0], run_name='__main__')
"""
GPT_6_CALL_CHANGE = ("max_completion_tokens 25000 and no temperature, in place of max_tokens 512 and temperature 0; "
                     "an empty, cut-off or filtered answer gives no label")
KEY_PLACEHOLDER = "from-OPENAI_API_KEY"


# OpenAI settings dropped from the grader's environment. The pinned client (openai 1.68.2, ``OpenAI()``) reads
# OPENAI_BASE_URL, OPENAI_ORG_ID, OPENAI_PROJECT_ID and OPENAI_LOG; the other names are older or Azure spellings,
# dropped too so no version of the client can pick them up. None is taken from the runner's shell; the endpoint
# comes only from ``--grader-base-url`` (KAN-401).
GRADER_OPENAI_NAMES = ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_API_BASE_URL", "OPENAI_API_VERSION", "OPENAI_ORG_ID",
                       "OPENAI_ORGANIZATION", "OPENAI_PROJECT_ID", "OPENAI_LOG")
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


def checked_base_url(text: str) -> str:
    """An endpoint option (``--gemini-base-url``, ``--grader-base-url``): empty means the provider's own. A key
    must not go in clear to another machine, so a plain ``http://`` URL is accepted only for a loopback host, and
    a URL whose host cannot be read the same way by two parsers is refused (KAN-401)."""
    if not text:
        return ""
    if any(c.isspace() for c in text):
        raise argparse.ArgumentTypeError(f"{text!r} has whitespace in it")
    host = transport_host(text)
    scheme = text.split(":", 1)[0].lower()
    if host is None or scheme not in ("http", "https"):
        raise argparse.ArgumentTypeError(f"{text!r} is not a clear http(s) URL")
    if "@" in text:
        # An endpoint needs no login in its URL, and the URL is saved in the report as given.
        raise argparse.ArgumentTypeError("an endpoint URL must not carry a user name or password ('@')")
    if "?" in text or "#" in text or ";" in text or re.search(r"%(3f|23)", text, re.IGNORECASE):
        # A query, fragment or path parameter (also percent-encoded) could carry a token, and the URL is saved in
        # the report as given.
        raise argparse.ArgumentTypeError("an endpoint URL must not carry a query, fragment or parameter ('?', '#', ';')")
    if scheme == "http" and host not in LOOPBACK_HOSTS and host.strip("[]") not in LOOPBACK_HOSTS:
        raise argparse.ArgumentTypeError(f"{text!r} would send the key in clear text; use https, or a loopback host")
    return text


def grader_env(api_key: str, base_url: str = "") -> dict[str, str]:
    """The grader process's environment: the shell's, minus every OpenAI setting that picks an endpoint or an
    account, plus the key and the endpoint the runner was told (KAN-401)."""
    env = {k: v for k, v in os.environ.items() if k not in GRADER_OPENAI_NAMES}
    env["OPENAI_API_KEY"] = api_key
    if base_url:
        env["OPENAI_BASE_URL"] = base_url
    return env


def run_in_own_group(cmd: list[str], *, timeout: float, **kwargs: Any) -> subprocess.CompletedProcess:
    """``subprocess.run`` that, on a timeout, kills the grader and the workers it started, not only the grader:
    upstream's multiprocessing worker would otherwise keep calling OpenAI until the job ends (Fable on #521).
    POSIX only: on Windows it is plain ``subprocess.run``, which kills only the grader (the workflows run on Linux)."""
    if sys.platform == "win32":
        return subprocess.run(cmd, timeout=timeout, **kwargs)
    kwargs.pop("check", None)
    capture = kwargs.pop("capture_output", False)
    if capture:
        kwargs.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    with subprocess.Popen(cmd, start_new_session=True, **kwargs) as proc:
        try:
            out, err = proc.communicate(timeout=timeout)
        except BaseException:
            try:
                os.killpg(proc.pid, 9)
            except OSError:
                pass
            proc.communicate()
            raise
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


def read_labels(output_dir: Path, model: str) -> dict[str, int]:
    """The labels in the grader's output file so far: ``{task_id: predicted_label}``."""
    labels: dict[str, int] = {}
    path = grader_output_path(output_dir, model)
    if path.is_file():
        # KAN-685: a half-written character spoils only its own line
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
                labels[str(row["task_id"])] = int(row["predicted_label"])
            except (ValueError, KeyError, TypeError):
                continue
    return labels


def grader_usage_path(output_dir: Path) -> Path:
    """Next to the output folder, where neither upstream nor ``read_labels`` looks. Every try shares it."""
    return output_dir.parent / f"{output_dir.name}-usage.jsonl"


def grader_spend(path: Path, gaps: list[str]) -> dict[str, Any]:
    """The report's grader keys from the usage lines of every try: ``grader_usage`` (calls and tokens),
    ``grader_cost_usd`` and, when that is None, ``grader_cost_note``. ``gaps`` names what was seen to go unrecorded."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        lines = []
    except (OSError, ValueError):
        lines, gaps = [], [*gaps, "the usage file could not be read"]
    try:
        prices = json.loads(bench_runner.PRICES_FILE.read_text(encoding="utf-8"))["models"]
    except (OSError, ValueError, KeyError):
        prices = {}
    day = time.strftime("%Y-%m-%d", time.gmtime())
    total = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0}
    cost = 0.0
    why = list(gaps)
    sent_ids: set[str] = set()
    answered: set[str] = set()
    for line in lines:
        try:
            row = json.loads(line)
            if "sent" in row:
                sent_ids.add(row["sent"])
                continue
            if "id" in row:
                answered.add(row["id"])
            if "free" in row:
                continue
        except (ValueError, TypeError):
            total["calls"] += 1
            why.append("a usage line could not be read")
            continue
        total["calls"] += 1
        try:
            price = prices.get(str(row["model"]).lower())
            sent, out = row["prompt_tokens"], row["completion_tokens"]
            cached, written = row.get("cached_tokens") or 0, row.get("cache_write_tokens") or 0
        except (ValueError, KeyError, TypeError, AttributeError):
            why.append("a usage line could not be read")
            continue
        if sent is None or out is None:
            why.append("a call has no token count")
            continue
        total["input_tokens"] += sent
        total["output_tokens"] += out  # reasoning tokens included
        total["cache_read_tokens"] += cached
        total["cache_write_tokens"] += written
        if price and (later := price.get("later")) and day >= later["from"]:
            price = later
        if not price or price.get("input") is None or price.get("output") is None:
            why.append("a model has no price")
        elif sent > GRADER_LONG_PROMPT_TOKENS:
            why.append("a prompt was long enough for the long-context rate, which has no price here")
        else:
            # prompt_tokens includes the cached and the written ones, which have their own rates.
            hits = min(cached, sent)
            writes = min(written, sent - hits)
            read_rate = price["input"] if price.get("cache_read") is None else price["cache_read"]
            write_rate = price["input"] if price.get("cache_write") is None else price["cache_write"]
            cost += ((sent - hits - writes) * price["input"] + hits * read_rate + writes * write_rate
                     + out * price["output"]) / 1_000_000
    if lost := len(sent_ids - answered):
        total["calls"] += lost
        why.append("a call was not recorded")
    spend: dict[str, Any] = {"grader_usage": total, "grader_cost_usd": None if why else round(cost, 6)}
    if why:
        spend["grader_cost_note"] = "not measured: " + "; ".join(dict.fromkeys(why))
    return spend


def run_grader(grader_dir: Path, trajectories: Path, output_dir: Path, *, model: str, python: str | None,
               api_key: str, run: Callable[..., subprocess.CompletedProcess] = run_in_own_group,
               notes: list[str] | None = None, timeout: float = GRADER_TIMEOUT_S,
               base_url: str = "", gaps: list[str] | None = None) -> dict[str, int]:
    """Run the official grader once over ``trajectories`` and return ``{task_id: predicted_label}``.

    The key reaches the grader's ``--api_key`` only inside its own process (``GRADER_LAUNCHER``), never the OS
    command line, and is never printed; the grader's own output is scrubbed of it. The scrubbed tail of that
    output is appended to ``notes`` when given, so a run that gives no label can say why. On a timeout it returns
    the labels the grader wrote before it was stopped, with a note. Each reply's usage is appended to
    ``grader_usage_path(output_dir)``; what may have gone unrecorded is added to ``gaps``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [python or sys.executable, "-c", GRADER_LAUNCHER, str(grader_dir / "src" / "run.py"), "--mode", GRADER_MODE,
           "--model", model, "--trajectories_dir", str(trajectories), "--api_key", KEY_PLACEHOLDER,
           "--output_path", str(output_dir), "--num_worker", "1", "--score_threshold", str(SCORE_THRESHOLD)]
    env = {**grader_env(api_key, base_url), GRADER_USAGE_ENV: str(grader_usage_path(output_dir).resolve())}
    try:
        done = run(cmd, env=env, capture_output=True, text=True,
                   timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        if notes is not None:
            notes.append(f"the grader was stopped after {timeout:.0f} s; labels written before that are kept")
        if gaps is not None:
            gaps.append("a grader try was stopped during its calls")
        return read_labels(output_dir, model)
    if gaps is not None and GRADER_USAGE_LOST in (done.stderr or ""):
        gaps.append("a call was not recorded")
    if gaps is not None and done.returncode < 0:  # killed: a call in flight may be billed
        gaps.append("the grader was killed by a signal")
    tail = cut_text(((done.stderr or "") + (done.stdout or "")).replace(api_key, "***"), 600, tail=True)
    if done.returncode != 0:
        raise GraderError(f"the grader exited {done.returncode}: {tail}")
    if notes is not None and tail.strip():
        notes.append(tail)
    return read_labels(output_dir, model)


_TASK_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")  # never a path: no dot, slash or backslash


def frozen_tasks(path: Path = TASKS_FILE) -> dict[str, str]:
    """``{task_id: confirmed_task}`` of the fixed subset in this checkout (the grade job runs main's copy)."""
    return {str(t["task_id"]): str(t["confirmed_task"]) for t in load_tasks(path)}


def frozen_task_ids(path: Path = TASKS_FILE) -> frozenset[str]:
    """The ids of the fixed subset in this checkout (the grade job runs main's copy)."""
    return frozenset(frozen_tasks(path))


def stage_trajectory(source: Path, dest: Path, task_text: str) -> None:
    """Copy one task's trajectory for the grader, with the frozen task text in its result.json: the run job wrote
    that file, not the grader, and the grader judges against its ``task`` (Codex on #521)."""
    shutil.copytree(source, dest, symlinks=True)
    result = dest / "result.json"
    if result.is_file():
        data = json.loads(result.read_text(encoding="utf-8"))
        data["task"] = task_text
        result.write_text(json.dumps(data, indent=1), encoding="utf-8")


def unsafe_trajectory(folder: Path) -> bool:
    """True when a trajectory folder holds a link, or is one: the grade step copies it, so a link could pull a file
    from outside the downloaded artifact into what the grader reads."""
    if folder.is_symlink():
        return True
    return any(p.is_symlink() for p in folder.rglob("*")) if folder.is_dir() else False


_SHOT_NAME = re.compile(r"[0-9]{1,4}\.png")


def trajectory_names_are_plain(folder: Path, task_id: str) -> bool:
    """The grader joins each ``action_history[].screenshot`` to the trajectory folder and opens it, and keys its label
    by the file's ``task_id``: both must be what ``write_trajectory`` writes (``<n>.png`` files in ``trajectory/``, and
    this folder's own id). A missing or unreadable file passes here; the screenshot check below fails it."""
    path = folder / "result.json"
    if not path.is_file():
        return True
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict) or data.get("task_id") != task_id:
        return False
    history = data.get("action_history") or []
    if not isinstance(history, list):
        return False
    for step in history:
        name = step.get("screenshot") if isinstance(step, dict) else None
        if not isinstance(name, str) or not _SHOT_NAME.fullmatch(name) or not (folder / "trajectory" / name).is_file():
            return False
    return True


def ungradable_reason(result: dict[str, Any], trajectories: Path, known_ids: frozenset[str] | None = None) -> str | None:
    """Why a task is failed without grading: its id is not one of the frozen subset's (the report comes from the run
    artifact, which the grader did not write, so its id never becomes a path before this check), its folder
    holds a link, it ran no step, or it took no screenshot."""
    task_id = result.get("task_id")
    if not isinstance(task_id, str) or not _TASK_ID.fullmatch(task_id) or task_id not in (known_ids or frozen_task_ids()):
        return "its task id is not one of the frozen subset's"
    if unsafe_trajectory(trajectories / task_id):
        return "its trajectory folder holds a link"
    if not trajectory_names_are_plain(trajectories / task_id, task_id):
        return "its result.json names another task or a screenshot outside its own folder"
    shots = list((trajectories / task_id / "trajectory").glob("*.png"))
    if result.get("status") == "error" and not result.get("steps"):
        return "the run errored before any step"
    if not shots:
        return "no screenshot was saved"
    return None


GRADE_KEYS = ("passed", "score", "ungraded", "grade_note")


def drop_grades(report: dict[str, Any]) -> None:
    """Make ``report`` ungraded: no ``graded`` flag, grader, grader cost or per-task pass, score or grading note."""
    report["graded"] = False
    report["grader"] = None
    report["grader_base_url"] = None
    for key in ("grader_cost_usd", "grader_cost_note", "grader_usage"):
        report.pop(key, None)
    results = report.get("results")
    if not isinstance(results, list):
        report["results"] = results = []
    for r in results:
        for key in GRADE_KEYS:
            r.pop(key, None)
    report["summary"] = summarize(results)


def save_graded(report_path: Path, report: dict[str, Any], lost: str, keep: dict[str, Any]) -> bool:
    """Save ``report`` whole. If that fails (a full disk), the old one stays and ``keep``, which was paid for, is
    printed to the log instead (KAN-673)."""
    try:
        write_atomically(report_path, json.dumps(report, indent=1))
        return True
    except OSError as exc:
        print(lost)
        print(json.dumps(keep, separators=(",", ":")))
        print(f"error: {message_text(exc)}", file=sys.stderr)
        return False


def cmd_grade(args: argparse.Namespace, parser: argparse.ArgumentParser,
              run: Callable[..., subprocess.CompletedProcess] = run_in_own_group) -> int:
    report_path = Path(args.report)
    # The run job wrote this report, not the grader, so any score in it is not the grader's. Clear
    # it on disk before anything can fail: the workflow keeps the report after a failed grading, and the dashboard
    # must import that as cost only (Codex on #521). A file that is not a Mind2Web report, or that the clearing
    # cannot handle, is removed instead, so nothing the run wrote can pass as graded (Fable and the verifier).
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(report, dict) or report.get("benchmark") != BENCHMARK:
            raise ValueError("it is not an Online-Mind2Web report")
        drop_grades(report)
        try:
            write_atomically(report_path, json.dumps(report, indent=1))
        except OSError:  # KAN-685: the report is removed below, so its costs are printed first
            with contextlib.suppress(Exception):  # a print problem must not stop the removal
                print("the report could not be saved; what it held follows")
                print_saved(report["results"], report["summary"])
            raise
    except Exception as exc:
        report_path.unlink(missing_ok=True)
        print(f"error: the run's report cannot be graded ({message_text(exc)}); it was removed so none of it passes as graded",
              file=sys.stderr)
        return 2
    if no_score(report["results"]):  # nothing to grade: the grader is not fetched or called
        print(f"::error::{no_score_line(report['results'])}")
        return 1
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        parser.error("grade needs OPENAI_API_KEY in the environment (the grader model's key). Nothing was graded.")
    trajectories = Path(args.trajectories)
    grader_dir = Path(args.grader_dir)
    try:
        prepare_grader(grader_dir, args.fetch, Path(args.saved_dir) if args.saved_dir else None)
    except (GraderError, OSError) as exc:
        print(f"error: {message_text(exc)}", file=sys.stderr)
        return 2
    results = report.get("results", [])
    todo = []
    texts = frozen_tasks(Path(args.tasks_file))
    known_ids = frozenset(texts)
    for r in results:
        if r.get("cut_off"):  # never finished: neither passed nor failed, and nothing to ask the grader
            r.update(passed=None, score=None, grade_note="the run was stopped during this task")
            continue
        if r.get("trajectory_lost") and isinstance(r.get("task_id"), str) and r["task_id"] in known_ids:
            # KAN-685: not the model's failure, so it is left without a label
            r.update(passed=False, score=0, ungraded=True, grade_note="its screenshots could not be saved")
            continue
        reason = ungradable_reason(r, trajectories, known_ids)
        if reason:
            r.update(passed=False, score=0, grade_note=f"failed without grading: {reason}")
        else:
            todo.append(r)
    labels: dict[str, int] = {}
    spend: dict[str, Any] = {"grader_usage": {"calls": 0, "input_tokens": 0, "output_tokens": 0,
                                              "cache_read_tokens": 0, "cache_write_tokens": 0},
                             "grader_cost_usd": 0.0}  # nothing to ask the grader: no call
    if todo:
        stage = Path(tempfile.mkdtemp(prefix="mind2web-grade-"))
        gaps: list[str] = []
        try:
            for r in todo:  # the grader reads every folder in its trajectories dir: give it only the gradable ones
                stage_trajectory(trajectories / r["task_id"], stage / "trajectories" / r["task_id"], texts[r["task_id"]])
            deadline = time.monotonic() + GRADE_BUDGET_S
            first_error: Exception | None = None
            try:
                labels = run_grader(grader_dir, stage / "trajectories", stage / "out", model=args.grader_model,
                                    python=args.grader_python, api_key=api_key, run=run,
                                    base_url=args.grader_base_url, gaps=gaps,
                                    timeout=min(GRADER_TIMEOUT_S, deadline - time.monotonic()))
            except GraderError as exc:  # keep what it labelled before it failed, and ask the rest again below
                first_error = exc
                print(f"warning: {cut_text(str(exc).replace(api_key, '***'), sys.maxsize)}", file=sys.stderr)
                labels = read_labels(stage / "out", args.grader_model)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:  # the same, e.g. a full disk (KAN-685)
                first_error = exc
                print(f"warning: {cut_text(str(exc).replace(api_key, '***'), sys.maxsize)}", file=sys.stderr)
                if not isinstance(exc, OSError):  # an OSError may mean the grader never started
                    gaps.append(GRADER_BROKE_GAP)
                try:
                    labels = read_labels(stage / "out", args.grader_model)
                except OSError:
                    labels = {}
            # One error in the grader's single sorted worker leaves every later task without a label (upstream
            # run.py has no per-task error handling), so a task still missing is asked again on its own, in its own
            # folder: a task that always crashes the grader cannot hold back the tasks after it. The output folder
            # is shared, and the grader skips ids already in it (Fable on #521).
            for attempt in range(1, GRADER_ATTEMPTS):
                for r in [r for r in todo if r["task_id"] not in labels]:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        break
                    alone = stage / f"retry{attempt}" / r["task_id"]
                    staged = False
                    try:
                        stage_trajectory(trajectories / r["task_id"], alone / r["task_id"], texts[r["task_id"]])
                        staged = True
                        labels.update(run_grader(grader_dir, alone, stage / "out", model=args.grader_model,
                                                 python=args.grader_python, api_key=api_key, run=run,
                                                 base_url=args.grader_base_url, gaps=gaps,
                                                 timeout=min(GRADER_TIMEOUT_S, left)))
                    except GraderError as exc:  # this task stays without a label; the others still get asked
                        print(f"warning: {cut_text(str(exc).replace(api_key, '***'), sys.maxsize)}", file=sys.stderr)
                    except (OSError, ValueError, subprocess.SubprocessError) as exc:  # the same, e.g. a full disk
                        print(f"warning: {cut_text(str(exc).replace(api_key, '***'), sys.maxsize)}", file=sys.stderr)
                        first_error = first_error or exc  # with no label at all, the grading still fails (KAN-673)
                        if staged and not isinstance(exc, OSError):
                            gaps.append(GRADER_BROKE_GAP)
            if first_error is not None and not labels:  # the grader itself does not work: fail loudly
                raise first_error
            spend = grader_spend(grader_usage_path(stage / "out"), gaps)
            if not spend["grader_usage"]["calls"]:  # the grader was asked, so no line is not no call
                spend.update(grader_cost_usd=None, grader_cost_note=GRADER_COST_NOTE)
        except (GraderError, OSError, ValueError, subprocess.SubprocessError) as exc:
            print(f"error: {cut_text(str(exc).replace(api_key, '***'), sys.maxsize)}", file=sys.stderr)
            spend = grader_spend(grader_usage_path(stage / "out"), gaps)
            if spend["grader_usage"]["calls"]:  # a failed grading still spent money
                report.update(spend)
                save_graded(report_path, report, "the report could not be saved; the grader's spend follows", spend)
            return 3
        finally:
            shutil.rmtree(stage, ignore_errors=True)
    for r in todo:
        label = labels.get(r["task_id"])
        if label is None:
            r.update(passed=False, score=0, ungraded=True, grade_note="the grader returned no label")
        else:
            r.pop("ungraded", None)  # a regrade that now has a label clears an earlier attempt's marker
            r.pop("grade_note", None)
            r.update(passed=label == 1, score=label)
    report["graded"] = True
    report["grader_base_url"] = args.grader_base_url or None
    report["grader"] = {"name": GRADER_MODE, "model": args.grader_model, "commit": GRADER_COMMIT,
                        "score_threshold": SCORE_THRESHOLD}
    if args.grader_model.startswith("gpt-6"):  # how GRADER_LAUNCHER's calls differ from upstream's
        report["grader"]["call_change"] = GPT_6_CALL_CHANGE
    report.update(spend)
    report["summary"] = summarize(results, graded=True)
    grades = {str(r.get("task_id")): None if r.get("ungraded") else r.get("score") for r in results}
    if not save_graded(report_path, report, "the graded report could not be saved; the grades follow",
                       {"grades": grades, **spend}):
        return 3
    s = report["summary"]
    rate = "no score" if s["success_rate"] is None else f"{s['success_rate']:.1%}"
    print(f"graded {s['tasks']} tasks: {s['passed']} passed ({rate}), ungraded {len(s['ungraded'])}")
    return 0


def tiny_png(size: int = 64) -> bytes:
    """A small valid grey PNG made in code (no Pillow needed here)."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    row = b"\x00" + b"\xc8" * size
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(row * size)) + chunk(b"IEND", b""))


def cmd_fetch_grader(args: argparse.Namespace) -> int:
    """Get the pinned grader files and check them: free, and needs no key (KAN-542)."""
    try:
        prepare_grader(Path(args.grader_dir), True, Path(args.saved_dir) if args.saved_dir else None)
    except (GraderError, OSError) as exc:
        print(f"error: {message_text(exc)}", file=sys.stderr)
        return 2
    print(f"grader files ok: {len(GRADER_SHA256)} files in {args.grader_dir} match their pins")
    return 0


def cmd_check_grader(args: argparse.Namespace, parser: argparse.ArgumentParser,
                     run: Callable[..., subprocess.CompletedProcess] = run_in_own_group) -> int:
    """Run the official grader on one tiny bundled one-step trajectory: proves the grader model and key work
    (about $0.002) before any agent spend. Non-zero when it gives no label."""
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        parser.error("check-grader needs OPENAI_API_KEY in the environment. Nothing was graded.")
    grader_dir = Path(args.grader_dir)
    try:
        prepare_grader(grader_dir, args.fetch, Path(args.saved_dir) if args.saved_dir else None)
    except (GraderError, OSError) as exc:
        print(f"error: {message_text(exc)}", file=sys.stderr)
        return 2
    stage = Path(tempfile.mkdtemp(prefix="mind2web-check-"))
    try:
        task = {"task_id": "check0001", "confirmed_task": "Open the example page.", "website": "https://example.com/"}
        folder = stage / "trajectories" / task["task_id"]
        (folder / "trajectory").mkdir(parents=True)
        (folder / "trajectory" / "1.png").write_bytes(tiny_png())
        (folder / "result.json").write_text(json.dumps({
            "schema_version": SCHEMA_VERSION, "task_id": task["task_id"], "task": task["confirmed_task"],
            "action_history": [{"action": "navigate https://example.com/", "screenshot": "1.png"}],
            "agent_final_answer": None}), encoding="utf-8")
        notes: list[str] = []
        try:
            labels = run_grader(grader_dir, stage / "trajectories", stage / "out", model=args.grader_model,
                                python=args.grader_python, api_key=api_key, run=run, notes=notes,
                                base_url=args.grader_base_url)
        except (GraderError, OSError, subprocess.SubprocessError) as exc:
            print(f"error: {cut_text(str(exc).replace(api_key, '***'), sys.maxsize)}", file=sys.stderr)
            return 3
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    if "check0001" not in labels:
        said = f"; its output ends: {notes[-1].strip()}" if notes else ""
        print(f"error: the grader gave no label for the check trajectory{said}", file=sys.stderr)
        return 3
    print(f"grader ok: model {args.grader_model} answered (label {labels['check0001']})")
    return 0


# -- command line --------------------------------------------------------------------------------


def cmd_freeze(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    rows = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    document = frozen_document(rows)
    counts = {lv: sum(t["level"] == lv for t in document["tasks"]) for lv in LEVEL_QUOTA}
    if counts != LEVEL_QUOTA:
        parser.error(f"the dataset gave {counts}, not {LEVEL_QUOTA}. Nothing written.")
    Path(args.out).write_text(json.dumps(document, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(document['tasks'])} tasks to {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evals.mind2web", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    freeze = sub.add_parser("freeze", help="pick the fixed task list from the official dataset (free)")
    freeze.add_argument("--dataset", required=True)
    freeze.add_argument("--out", default=str(TASKS_FILE))
    fetchp = sub.add_parser("fetch-grader", help="get the pinned grader files and check them (free, no key)")
    fetchp.add_argument("--grader-dir", default=".var/mind2web-grader")
    fetchp.add_argument("--saved-dir", default="", help="folder of saved copies of the grader files (KAN-542)")
    runp = sub.add_parser("run", help="run the tasks through Operon and write trajectories (paid: agent model)")
    runp.add_argument("--tasks-file", default=str(TASKS_FILE))
    runp.add_argument("--limit", type=whole_number, default=0)
    runp.add_argument("--only", default="", help="run only tasks whose id starts with this")
    runp.add_argument("--steps", type=int, default=30)
    runp.add_argument("--task-timeout", type=seconds_above_0, default=TASK_TIMEOUT_S, help="seconds per task")
    runp.add_argument("--model", default="", help="registry model profile (" + ", ".join(MODEL_LABELS) + "); empty = Gemini")
    runp.add_argument("--gemini-model", default="", type=current_gemini_model, help="Gemini model for a run without --model (" + ", ".join(GEMINI_MODELS) + ")")
    runp.add_argument("--gemini-base-url", default="", type=checked_base_url, help="Gemini endpoint for the task runs; empty = Google's. Set explicitly, never read from the shell; plain http only for loopback; recorded in the report (KAN-401)")
    runp.add_argument("--max-cost-usd", type=usd, default=None, help="stop starting tasks past this spend (default $MAX_RUN_COST_USD; 0 = no cap)")
    add_task_cap_flag(runp)
    runp.add_argument("--operon-python", default=sys.executable)
    runp.add_argument("--out-dir", default=".var/bench")
    runp.add_argument("--videos", action="store_true", help="write one MP4 per task under <out>/videos")
    runp.add_argument("--list", action="store_true", help="print the chosen tasks and exit (free)")
    for name, helptext in (("grade", "grade a report with the official WebJudge grader (paid: grader model)"),
                           ("check-grader", "prove the grader model and key work on one tiny trajectory")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--grader-dir", default=".var/mind2web-grader")
        p.add_argument("--grader-python", default=None, help="Python with openai==1.68.2, backoff and Pillow")
        p.add_argument("--grader-model", default=GRADER_MODEL)
        grader_help = ("OpenAI endpoint for the grader; empty = OpenAI's. Set explicitly, never read from the shell; "
                       "plain http only for loopback")
        p.add_argument("--grader-base-url", default="", type=checked_base_url,
                       help=grader_help + ("; recorded in the report (KAN-401)" if name == "grade"
                                           else "; this check writes no report (KAN-401)"))
        p.add_argument("--fetch", action="store_true", help="download the pinned grader files first")
        p.add_argument("--saved-dir", default="",
                       help="folder of saved copies of the grader files, used with --fetch (KAN-542)")
        if name == "grade":
            p.add_argument("--report", required=True)
            p.add_argument("--trajectories", required=True)
            p.add_argument("--tasks-file", default=str(TASKS_FILE),
                           help="the frozen task list; only its ids are graded (the report is the run's, not the grader's)")
    return parser


def main(argv: list[str] | None = None, *,
         run: Callable[..., subprocess.CompletedProcess] | None = None) -> int:
    """``run`` replaces the process runner in tests. By default the grader runs through ``run_in_own_group``, so a
    timeout also stops the workers it started (Codex on #521), and Operon tasks through ``subprocess.run``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "freeze":
        return cmd_freeze(args, parser)
    if args.cmd == "fetch-grader":
        return cmd_fetch_grader(args)
    if args.cmd == "run":
        return cmd_run(args, parser, run or subprocess.run)
    if args.cmd == "grade":
        return cmd_grade(args, parser, run or run_in_own_group)
    return cmd_check_grader(args, parser, run or run_in_own_group)


if __name__ == "__main__":
    sys.exit(main())
