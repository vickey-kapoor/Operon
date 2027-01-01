"""WebArena-Verified, shop admin site only (KAN-496): Operon on a local copy of the site, graded by the official checker.

    python -m evals.webarena freeze --dataset webarena-verified.json      # pick the fixed 25 tasks (free)
    python -m evals.webarena run --checker-python <venv>/bin/python [--limit 5] [--only <task id>] [--max-cost-usd 3]

WebArena-Verified (ServiceNow, v1.2.3, Apache-2.0: https://github.com/ServiceNow/webarena-verified) has 812 tasks. We
run a FIXED list of 25 of its shop admin tasks (``evals/webarena_tasks.json``), each on a fresh Docker container of the
official image, in a fresh headless Chromium through Operon's real loop (``operon run --url``, auto mode). The prompt is
upstream's ``examples/prompts/shopping_admin.md`` (Apache-2.0), kept unchanged in ``evals/webarena_prompt.txt``. The
model's last JSON answer and the browser's network log (HAR) go to the OFFICIAL checker, installed in its own venv from
``evals/webarena_checker_requirements.txt``; it needs no model. Operon's own done is not the score. The HAR holds the
login header and cookies: it lives in a private temp folder and is deleted after grading.
One site only, so the result compares only roughly with published scores over all 812 tasks.
A task that fails for a reason that is not the model's (site, start, crash, browser, API key or machine, missing recording, checker)
is left ungraded; two such failures in a row (not a missing recording or a checker crash)
stop the run. A run in which no task got a verdict exits 1: it has no score.
Running costs real credits (the agent model): it is started by hand and needs Vickey's OK.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from evals import mind2web as m
from evals.bench_runner import (
    DEFAULT_GEMINI_MODEL,
    ENDED_BY_ITSELF,
    GEMINI_MODELS,
    MODEL_LABELS,
    SHARED_SETTINGS,
    _amount,
    add_task_cap_flag,
    capped_cost,
    charge_cut_off,
    check_model_flags,
    checkout_commit,
    checkout_version,
    cost_cap,
    cost_text,
    current_gemini_model,
    error_text,
    find_run_since,
    lost_stop,
    lost_words,
    new_run_folder,
    parse_run_id,
    print_saved,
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
    usd,
    utc_text,
    whole_number,
    write_atomically,
    write_task_log,
)
from evals.failure_cause import (
    NOT_THE_MODELS,
    bench_cause,
    broke_off,
    by_cause,
    no_score,
    no_score_line,
    not_the_models_cause,
    run_cause,
    unusable_reply_cause,
)
from operon.core.launch_env import launch_env

TASKS_FILE = Path(__file__).with_name("webarena_tasks.json")
PROMPT_FILE = Path(__file__).with_name("webarena_prompt.txt")
BENCHMARK = "webarena-verified-subset"
SITE = "shopping_admin"
SITE_PLACEHOLDER = "__SHOPPING_ADMIN__"
SUITE_SIZE = 25
TYPE_QUOTA = {"retrieve": 12, "mutate": 11, "navigate": 2}
SOURCE = "ServiceNow/webarena-verified"
LICENSE = "Apache-2.0"
ATTRIBUTION = "WebArena-Verified tasks (c) ServiceNow, Apache-2.0: https://github.com/ServiceNow/webarena-verified"
SELECTION_RULE = (
    "Take the tasks whose sites are exactly ['shopping_admin']; sort them by sha256(task_id); keep at most one task per "
    "intent_template_id; take the first 12 retrieve, 11 mutate and 2 navigate (the task_type of the expected answer)."
)

CHECKER_VERSION = "1.2.3"
EVALUATOR_CHECKSUM = "35c3385b1db4b3378657589f95f50defd4234bd36e5b93d44733fd561b01db4e"
DATA_CHECKSUM = "d65275660814663375028e9017e1f929e3c38321041b125795e2713b52243d30"
CHECKER_TIMEOUT_S = 300.0
NOTE = "One site (shop admin) only: compares only roughly with published scores over all 812 tasks."

IMAGE = ("am1n3e/webarena-verified-shopping_admin"
         "@sha256:d0531dd27ed98d0c459ff9e88118bf2ed8b660b0ed99c38837db46c065a5be13")
CONTAINER = "webarena-shopping-admin"
ADMIN_URL = "http://localhost:7780/admin"
STATUS_URL = "http://127.0.0.1:7781/status"
INIT_LOG = "/tmp/env-ctrl-init.log"
READY_TIMEOUT_S = 240.0
PULL_TIMEOUT_S = 1800.0
# The image's public demo login, sent as a header so the model starts signed in.
DEMO_PASSWORD = "admin1234"
DEMO_LOGIN = "admin:" + DEMO_PASSWORD
EXTRA_HEADERS = json.dumps({"X-M2-Admin-Auto-Login": DEMO_LOGIN})
TASK_TIMEOUT_S = 480.0
INFRA_FAILURES_TO_STOP = 2
Runner = Callable[..., subprocess.CompletedProcess]


# -- freeze --------------------------------------------------------------------------------------


def task_type_of(row: dict[str, Any]) -> str | None:
    """The ``task_type`` of the expected answer, lower case, or None."""
    for item in row.get("eval") or []:
        if item.get("evaluator") == "AgentResponseEvaluator":
            value = (item.get("expected") or {}).get("task_type")
            return value.lower() if isinstance(value, str) else None
    return None


def order_key(task_id: int) -> str:
    return hashlib.sha256(str(task_id).encode("utf-8")).hexdigest()


def freeze_tasks(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The fixed pick (see SELECTION_RULE): deterministic, no randomness, no model, no expected answers kept."""
    kept = sorted((r for r in rows if r.get("sites") == [SITE]), key=lambda r: order_key(r["task_id"]))
    left, templates = dict(TYPE_QUOTA), set()
    chosen: list[dict[str, Any]] = []
    for r in kept:
        kind = task_type_of(r)
        if kind not in left or left[kind] <= 0 or r["intent_template_id"] in templates:
            continue
        left[kind] -= 1
        templates.add(r["intent_template_id"])
        chosen.append({"task_id": r["task_id"], "task_type": kind, "intent_template_id": r["intent_template_id"],
                       "start_urls": r["start_urls"], "intent": r["intent"]})
    return chosen


def frozen_document(rows: Iterable[dict[str, Any]], dataset_sha256: str) -> dict[str, Any]:
    return {"source": SOURCE, "dataset_version": CHECKER_VERSION, "dataset_sha256": dataset_sha256,
            "license": LICENSE, "attribution": ATTRIBUTION, "selection": SELECTION_RULE, "tasks": freeze_tasks(rows)}


def cmd_freeze(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    raw = Path(args.dataset).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != DATA_CHECKSUM:
        parser.error(f"the dataset is not the one of version {CHECKER_VERSION} (sha256 {digest}). Nothing written.")
    document = frozen_document(json.loads(raw.decode("utf-8")), digest)
    counts = {k: sum(t["task_type"] == k for t in document["tasks"]) for k in TYPE_QUOTA}
    if counts != TYPE_QUOTA:
        parser.error(f"the dataset gave {counts}, not {TYPE_QUOTA}. Nothing written.")
    Path(args.out).write_text(json.dumps(document, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(document['tasks'])} tasks to {args.out}")
    return 0


# -- prompt and answer ---------------------------------------------------------------------------

_URL_LOOP = "{% for start_url in START_URLS %}\n  - {{ start_url }}\n{% endfor %}\n"


def start_urls(task: dict[str, Any]) -> list[str]:
    return [u.replace(SITE_PLACEHOLDER, ADMIN_URL) for u in task["start_urls"]]


def render_prompt(task: dict[str, Any]) -> str:
    """Upstream's prompt template, filled in without jinja."""
    template = PROMPT_FILE.read_text(encoding="utf-8")
    urls = "".join(f"  - {u}\n" for u in start_urls(task))
    return template.replace(_URL_LOOP, urls).replace("{{INTENT}}", task["intent"])


def _as_object(text: str) -> dict[str, Any] | None:
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def _brace_spans(text: str) -> list[tuple[int, int]]:
    """The outermost balanced ``{...}`` spans, in order. One pass; braces inside JSON strings do not count. The spans
    never overlap, so parsing all of them stays linear."""
    opens: list[int] = []
    spans: list[tuple[int, int]] = []
    in_string = escaped = False
    for i, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"' or char == "\n":  # a JSON string holds no raw newline
                in_string = False
        elif char == "{":
            opens.append(i)
        elif char == "}" and opens:
            start = opens.pop()
            while spans and spans[-1][0] > start:  # inside this one
                spans.pop()
            spans.append((start, i + 1))
        elif char == '"' and opens:
            in_string = True
    return spans


def extract_object(text: str) -> dict[str, Any] | None:
    """The JSON object in the model's words: the whole text, else the last fenced block, else the last balanced
    ``{...}`` that parses to an object. None when there is none."""
    whole = _as_object(text.strip())
    if whole is not None:
        return whole
    parts = text.split("```")
    for i in range((len(parts) - 1) // 2 * 2 - 1, 0, -2):  # odd parts that have a closing fence
        block = parts[i].strip()
        if block[:4].lower() == "json":
            block = block[4:]
        value = _as_object(block.strip())
        if value is not None:
            return value
    for start, end in reversed(_brace_spans(text)):
        value = _as_object(text[start:end])
        if value is not None:
            return value
    return None


def answer_file_text(answer: str) -> str:
    """What goes into agent_response.json: the JSON object, or else the raw words, so the checker itself fails them."""
    value = extract_object(answer)
    return json.dumps(value, indent=1) if value is not None else answer


def scrub(text: str) -> str:
    """Hide the demo login in anything written to the report or the checker's copies."""
    return text.replace(DEMO_LOGIN, "***").replace(DEMO_PASSWORD, "***")


# -- the site ------------------------------------------------------------------------------------


def http_get(url: str, timeout: float) -> tuple[int, bytes]:
    """``(status, body)`` of a local URL, never through a proxy; status 0 when nothing answered."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=timeout) as response:
            return response.status, response.read(1_000_000)
    except urllib.error.HTTPError as exc:
        return exc.code, b""
    except (OSError, ValueError, http.client.HTTPException):
        return 0, b""


class Site:
    """The shop admin site in its own Docker container, fresh for every task."""

    def __init__(self, run: Runner = subprocess.run, fetch: Callable[[str, float], tuple[int, bytes]] = http_get,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> None:
        self.run, self.fetch, self.sleep, self.clock = run, fetch, sleep, clock

    def _docker(self, *args: str, timeout: float) -> subprocess.CompletedProcess | None:
        try:
            return self.run(["docker", *args], capture_output=True, text=True, timeout=timeout, check=False)
        except (OSError, subprocess.SubprocessError):
            return None

    def ensure_image(self) -> bool:
        """True when the image is on this machine, pulling it first if needed."""
        done = self._docker("image", "inspect", IMAGE, timeout=60)
        if done is not None and done.returncode == 0:
            return True
        done = self._docker("pull", "-q", IMAGE, timeout=PULL_TIMEOUT_S)
        return done is not None and done.returncode == 0

    def remove(self) -> None:
        done = self._docker("rm", "-f", "-v", CONTAINER, timeout=120)
        if done is None:
            print("::warning::could not remove the site container", flush=True)

    def start(self) -> str | None:
        """A fresh container that is ready, or the reason it is not. One deadline covers it all."""
        self.remove()
        deadline = self.clock() + READY_TIMEOUT_S

        def left(limit: float) -> float:
            return max(1.0, min(limit, deadline - self.clock()))

        done = self._docker("run", "-d", "--name", CONTAINER, "-p", "127.0.0.1:7780:80", "-p", "127.0.0.1:7781:8877",
                            IMAGE, timeout=left(120))
        if done is None or done.returncode != 0:
            return "docker run failed"
        waiting = "the control server is not healthy"
        while self.clock() < deadline:
            status, body = self.fetch(STATUS_URL, left(10))
            state = _as_object(body.decode("utf-8", "replace")) if status == 200 else None
            if state is not None and state.get("success") is True:
                log = self._docker("exec", CONTAINER, "cat", INIT_LOG, timeout=left(30))
                if log is None or log.returncode != 0 or not (log.stdout or "").rstrip().endswith("[OK]"):
                    waiting = "the site setup has not finished"
                elif self.fetch(ADMIN_URL, left(60))[0] != 200:
                    waiting = "the admin page does not load"
                else:
                    return None
            self.sleep(2)
        return f"not ready after {READY_TIMEOUT_S:.0f} s: {waiting}"


# -- the official checker ------------------------------------------------------------------------


def checker_bin(checker_python: str) -> str:
    """``webarena-verified`` next to the checker's Python. ``abspath``, not ``resolve``: a venv's python is a link."""
    name = "webarena-verified.exe" if sys.platform == "win32" else "webarena-verified"
    return str(Path(os.path.abspath(checker_python)).parent / name)


_CHECK_CODE = (
    "import importlib.metadata as md, webarena_verified\n"
    "from webarena_verified.core.utils.checksum import compute_data_file_checksum, compute_evaluator_checksum\n"
    "from webarena_verified.types.config import WebArenaVerifiedConfig\n"
    "print(md.version('webarena-verified'))\n"
    "print(compute_evaluator_checksum())\n"
    "print(compute_data_file_checksum(WebArenaVerifiedConfig().test_data_file))\n"
)


def check_checker(checker_python: str, run: Runner = subprocess.run) -> str | None:
    """None when the official checker is installed and is the pinned one, else why not. Run before any model call."""
    try:
        done = run([checker_python, "-c", _CHECK_CODE], env=launch_env(), capture_output=True, text=True,
                   timeout=120, check=False)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return f"the checker's Python does not run ({type(exc).__name__})"
    if done.returncode != 0:
        return "webarena_verified cannot be imported: " + m.stderr_tail(done.stderr or done.stdout or "")
    found = (done.stdout or "").split()[-3:]
    if found != [CHECKER_VERSION, EVALUATOR_CHECKSUM, DATA_CHECKSUM]:
        return f"it is not webarena-verified {CHECKER_VERSION} with the expected code and data"
    if not Path(checker_bin(checker_python)).is_file():
        return "the webarena-verified command is not next to the checker's Python"
    return None


def read_verdict(result: Any, task_id: int) -> dict[str, Any]:
    """The score fields of one task from the official eval_result.json.

    ``passed`` None means the checker did not judge the task. An error status is no judgement, except when only the answer
    check raised: that one reads nothing but the model's answer (a number where a word belongs raises), so the task
    failed, as in the official scoring."""
    def ungraded(why: str) -> dict[str, Any]:
        return {"passed": None, "score": None, "ungraded": True, "grade_note": why}

    if not isinstance(result, dict) or result.get("task_id") != task_id:
        return ungraded("the checker's result file does not describe this task")
    for key, want in (("webarena_verified_version", CHECKER_VERSION),
                      ("webarena_verified_evaluator_checksum", EVALUATOR_CHECKSUM),
                      ("webarena_verified_data_checksum", DATA_CHECKSUM)):
        if result.get(key) != want:
            return ungraded(f"the checker's {key} is not the expected one")
    status, score = result.get("status"), result.get("score")
    parts = [p for p in result.get("evaluators_results") or [] if isinstance(p, dict)]
    failed_parts = ", ".join(str(p.get("evaluator_name")) for p in parts if p.get("status") != "success")
    if status == "error":
        errored = {p.get("evaluator_name") for p in parts if p.get("status") == "error"}
        if errored == {"AgentResponseEvaluator"}:
            return {"passed": False, "score": 0.0, "ungraded": False,
                    "grade_note": "the official checker could not read the answer"}
        return ungraded("the checker reported an error")
    if status not in ("success", "failure", "partial_match") or not isinstance(score, (int, float)):
        return ungraded("the checker gave no status and score")
    passed = status == "success" and score == 1.0
    return {"passed": passed, "score": float(score), "ungraded": False,
            "grade_note": None if passed else f"failed by: {failed_parts or status}"}


def run_checker(task_id: int, answer: str, har: Path, work: Path, checker_python: str, keep: Path,
                run: Runner = subprocess.run) -> dict[str, Any]:
    """Grade one task with the official checker inside the private folder ``work``. Copies of the answer and the result
    (never the HAR) go to ``keep``."""
    folder = work / "checked" / str(task_id)
    folder.mkdir(parents=True)
    (folder / "agent_response.json").write_text(answer_file_text(answer), encoding="utf-8")
    shutil.move(str(har), str(folder / "network.har"))
    config = work / "config.json"
    config.write_text(json.dumps({"environments": {SITE_PLACEHOLDER: {"urls": [ADMIN_URL]}}}), encoding="utf-8")
    command = [checker_bin(checker_python), "eval-tasks", "--config", str(config), "--output-dir", str(folder.parent),
               "--task-ids", str(task_id)]
    why, result = "the checker wrote no readable result", None
    try:
        # launch_env: no model key reaches the checker. Its exit code is not the grade; the result file is.
        done = run(command, env=launch_env(), cwd=str(work), capture_output=True, text=True,
                   timeout=CHECKER_TIMEOUT_S, check=False)
        why += f" (exit {done.returncode}: {m.stderr_tail(done.stderr or done.stdout or '')})"
        result = json.loads((folder / "eval_result.json").read_text(encoding="utf-8"))
    except subprocess.TimeoutExpired:
        why = f"the checker was stopped after {CHECKER_TIMEOUT_S:.0f} s"
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        why = f"{why} ({type(exc).__name__})"
    try:
        keep.mkdir(parents=True, exist_ok=True)
        for name in ("agent_response.json", "eval_result.json"):
            source = folder / name
            if source.is_file():
                (keep / name).write_text(scrub(source.read_text(encoding="utf-8", errors="replace")), encoding="utf-8")
    except OSError as exc:  # the copies are only for reading later: the verdict still counts (KAN-673)
        print(f"::warning::task {task_id}: the checker's files were not copied ({type(exc).__name__})")
    if result is None:
        return {"passed": None, "score": None, "ungraded": True, "grade_note": why}
    return read_verdict(result, task_id)


# -- the run -------------------------------------------------------------------------------------


def operon_command(task: dict[str, Any], max_steps: int, python: str | None = None) -> list[str]:
    return [python or sys.executable, "-m", "operon.cli", "run", "--url", start_urls(task)[0], "--mode", "auto",
            "--headless", "--max-steps", str(max_steps), render_prompt(task)]


def task_env(runs_root: str, har_dir: Path, model: str = "", gemini_model: str = "",
             gemini_base_url: str = "") -> dict[str, str]:
    """Mind2Web's browser benchmark environment, plus the network log and the signed-in header. The shop is on
    localhost, so the browser may open local addresses (KAN-356)."""
    return {**m.operon_env(runs_root, model, gemini_model, gemini_base_url), "OPERON_BROWSER_ALLOW_PRIVATE": "true",
            "OPERON_BROWSER_HAR_DIR": str(har_dir), "OPERON_BROWSER_EXTRA_HEADERS": EXTRA_HEADERS}


def find_har(har_dir: Path, run_id: str | None) -> Path | None:
    named = har_dir / f"{run_id}.har"
    found = [named] if run_id and named.is_file() else sorted(har_dir.glob("*.har"))
    return found[0] if len(found) == 1 and found[0].stat().st_size else None


def final_words(run_dir: Path | None) -> str | None:
    rows = m.read_steps(run_dir) if run_dir else []
    answer = None
    for row in rows:
        answer = m.final_answer(row) or answer
    if answer is None and rows:
        # A model that answers in words before any action gets no stop row (the run ends as model_only_talked): take
        # its last words when they hold an answer object. words_only may be cut short, so the whole reply (the
        # rationale) is read first.
        decision = rows[-1].get("policy_decision") or {}
        if isinstance(decision.get("words_only"), str):
            for words in (decision.get("rationale"), decision["words_only"]):
                if isinstance(words, str) and "status" in (extract_object(words) or {}):
                    return words
    return answer


def _result_base(task: dict[str, Any]) -> dict[str, Any]:
    return {"task_id": str(task["task_id"]), "task_type": task["task_type"], "intent": task["intent"],
            "website": start_urls(task)[0]}


def site_error_result(task: dict[str, Any], why: str, seconds: int) -> dict[str, Any]:
    return {**_result_base(task), "run_id": None, "status": "site_error", "stop_reason": None, "run_status": None,
            "failure_cause": "bench_error", "error": why, "cost_usd": 0.0, "seconds": seconds, "steps": 0,
            "passed": None, "score": None, "ungraded": True, "grade_note": f"the site was not ready: {why}",
            "steps_without_usage": 0, "unreadable_usage_files": 0, "usage": None}


def stopped_result(task: dict[str, Any], run_id: str) -> dict[str, Any]:
    """The row of a task cut off before the checker saw it (``record_stopped_task`` fills in what it spent)."""
    return {**site_error_result(task, "stopped", 0), "run_id": run_id, "status": "error",
            "grade_note": "the run was stopped during this task"}


def run_one(task: dict[str, Any], *, max_steps: int, timeout_s: float, out: Path, checker_python: str,
            python: str | None = None, model: str = "", gemini_model: str = "", gemini_base_url: str = "",
            site: Site | None = None, run: Runner = subprocess.run, cap_usd: float = 0.0) -> dict[str, Any]:
    """One task on a fresh site in a fresh headless Chromium; returns its result. An exception
    of the task is recorded in its result; Ctrl+C still propagates. The site and the private folder are removed.
    ``operon run`` is stopped once it has spent ``cap_usd`` (0: no cap); what it left is still graded."""
    site = site or Site()
    task_id = str(task["task_id"])
    started, began = time.monotonic(), time.time()
    private: Path | None = None
    try:
        why = site.start()
        setup_s = time.monotonic() - started
        if why is not None:
            return {**site_error_result(task, why, round(setup_s)),
                    "timing": task_timing(None, [], started=began, setup_s=setup_s, error_at=time.time())}
        wall = time.time()
        runs_root = str(out / "runs")
        Path(runs_root).mkdir(parents=True, exist_ok=True)
        private = Path(tempfile.mkdtemp(prefix="webarena-"))  # the HAR holds the login header: never under ``out``
        har_dir = private / "har"
        har_dir.mkdir(mode=0o700)  # the browser records nothing in a folder others can open
        run_id, error, timed_out, out_text, err_text = None, None, False, "", ""
        exit_code: int | None = None
        hit: list[bool] = []
        try:
            done = task_runner(run, runs_root, cap_usd, hit)(operon_command(task, max_steps, python),
                       env=task_env(runs_root, har_dir, model, gemini_model, gemini_base_url),
                       capture_output=True, text=True, timeout=timeout_s, check=False)
            out_text, err_text = done.stdout or "", done.stderr or ""
            exit_code = done.returncode
            run_id = parse_run_id(out_text + err_text)
        except subprocess.TimeoutExpired as exc:
            out_text, err_text = [(x.decode("utf-8", "replace") if isinstance(x, bytes) else x or "")
                                  for x in (exc.stdout, exc.stderr)]
            run_id = parse_run_id(out_text + err_text)
            timed_out = True
        except Exception as exc:  # one task's failure must not stop the others
            error = scrub(error_text(exc, sys.maxsize))[:300]
        ended, grade_s = time.time(), None
        write_task_log(str(out / "logs"), task_id, f"timed_out={timed_out} error={error}",
                       scrub(out_text), scrub(err_text), began)
        run_id = run_id or find_run_since(runs_root, wall)
        run_status, stop_reason = run_state(run_id, runs_root)
        state_cause, state_detail = run_failure(run_id, runs_root)
        state_cause = unusable_reply_cause(state_cause, state_detail)
        why = broke_off(None if hit else exit_code, timed_out, run_status)
        capped = bool(hit) and run_status not in ENDED_BY_ITSELF
        if why and not error:
            error = f"{why}: {m.stderr_tail(err_text or out_text, hide=scrub)}" if exit_code else why
        run_dir = Path(runs_root) / run_id if run_id else None
        answer = final_words(run_dir)
        har = find_har(har_dir, run_id)
        # A run that had already ended and then hung while shutting down did not run out of time.
        timed_out = timed_out and run_status not in ("succeeded", "failed")
        ours = not_the_models_cause(run_cause(run_status, stop_reason, state_cause), state_detail)
        missing = "the task timed out" if timed_out else "the model gave no final answer" if answer is None else None
        if capped and (answer is None or har is None):  # stopped by us: no answer, or no network log was written
            missing = "the task was stopped at its cost cap"
        if error or ours:
            detail = " ".join(scrub(state_detail or "").split())[:200]
            why = error or f"the run ended with {ours}" + (f": {detail}" if detail else "")
            verdict = {"passed": None, "score": None, "ungraded": True, "grade_note": f"not graded: {why}"}
        elif missing:  # the model's failure: it wins over a missing network log
            verdict = {"passed": False, "score": 0.0, "ungraded": False,
                       "grade_note": f"failed without grading: {missing}"}
        elif har is None:  # our recording failed, not the model
            verdict = {"passed": None, "score": None, "ungraded": True,
                       "grade_note": "the network log was not written, so the task was not graded"}
        else:
            checked = time.monotonic()
            try:
                verdict = run_checker(task["task_id"], answer, har, private, checker_python,
                                      out / "eval" / task_id, run)
            except Exception as exc:  # a checker crash leaves the task ungraded, not failed
                verdict = {"passed": None, "score": None, "ungraded": True,
                           "grade_note": f"the checker could not be run ({type(exc).__name__})"}
            grade_s = time.monotonic() - checked
        passed = verdict["passed"]
        # A task left without a verdict broke on our side, when Operon ended or when its grading did.
        error_at = run_error_at(ended if error or timed_out else None, ended, run_id, runs_root, passed=passed is True)
        if error_at is None and passed is None:
            error_at = time.time()
        cause = (ours or "bench_error" if passed is None else
                 bench_cause(passed=passed, bench_error=False, run_status=run_status, stop_reason=stop_reason,
                             state_cause=state_cause, timed_out=timed_out))
        if capped and not passed and not error and not ours:
            cause = "cost_limit"
        return {**_result_base(task), "run_id": run_id,
                "status": "error" if error else "timed_out" if timed_out else "ran", "stop_reason": stop_reason,
                "run_status": run_status, "failure_cause": cause, "error": error or state_detail,
                "cost_usd": round(run_cost(run_id, runs_root), 4), "seconds": round(time.monotonic() - started),
                "steps": len(m.read_steps(run_dir)) if run_dir else 0, **verdict,
                **run_usage_gaps(run_id, runs_root), "usage": run_usage(run_id, runs_root),
                **run_lost(runs_root, run_id), **({"cost_capped": True} if capped else {}),
                "fresh_look": run_fresh_look(run_id, runs_root),
                "timing": task_timing(runs_root, [run_id], started=began, setup_s=setup_s, operon_s=ended - wall,
                                      grade_s=grade_s, error_at=error_at)}
    finally:
        if private is not None:
            shutil.rmtree(private, ignore_errors=True)
            if private.exists():
                print("::warning::could not delete a task's private folder (it holds the network log)", flush=True)
        site.remove()


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    finished = [r for r in results if not r.get("cut_off")]  # a task cut off mid-run is in neither side of the rate
    n = len(finished)
    passed = sum(r.get("passed") is True for r in finished)
    ungraded = [r["task_id"] for r in finished if r.get("ungraded")]
    # no score while a finished task is ungraded, or when every task was cut off
    rate = None if ungraded or (results and not n) else round(passed / n, 3) if n else 0.0
    return {**m.summarize(results), "passed": passed, "success_rate": rate,
            "by_type": {k: {"tasks": sum(r["task_type"] == k for r in finished),
                            "passed": sum(r["task_type"] == k and r.get("passed") is True for r in finished)}
                        for k in TYPE_QUOTA},
            "by_cause": by_cause(r.get("failure_cause") for r in finished if r.get("passed") is not True),
            "ungraded": ungraded}


def infrastructure_failure(result: dict[str, Any]) -> bool:
    """True when the task failed for a reason the next task would likely hit too: the site, the start or a crash, the
    model API or the machine."""
    return result["status"] in ("site_error", "error") or result["failure_cause"] in NOT_THE_MODELS


def select_tasks(tasks: list[dict[str, Any]], only: str, limit: int) -> list[dict[str, Any]]:
    if only:
        tasks = [t for t in tasks if str(t["task_id"]) == only]
    return tasks[:limit] if limit else tasks


def cmd_run(args: argparse.Namespace, parser: argparse.ArgumentParser, run: Runner, site: Site | None) -> int:
    tasks = select_tasks(m.load_tasks(Path(args.tasks_file)), args.only, args.limit)
    if args.list:
        for t in tasks:
            print(f"{t['task_type']:<9} {t['task_id']:>4}  {t['intent'][:90]}")
        return 0
    check_model_flags(parser, args, unknown_model_end=". Nothing ran.")
    if not tasks:
        parser.error("no task matches --only/--limit. Nothing ran.")
    if not args.checker_python:
        parser.error("--checker-python is needed (a venv with evals/webarena_checker_requirements.txt). Nothing ran.")
    cap = cost_cap(parser, args.max_cost_usd)
    why = check_checker(args.checker_python, run)
    if why:
        parser.error(f"the official checker is not ready: {why}. Nothing ran.")
    site = site or Site()
    if not site.ensure_image():
        parser.error("the site's Docker image cannot be pulled. Nothing ran.")
    model_id = None if args.model else (args.gemini_model or DEFAULT_GEMINI_MODEL)
    git_sha = checkout_commit()
    base = Path(args.out_dir)
    out = new_run_folder(base, "webarena")
    target = out / f"{out.name}.json"
    started_at = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    run_uid = uuid.uuid4().hex[:12]
    results: list[dict[str, Any]] = []
    state = {"budget_stop": False, "graded": False}

    def save(complete: bool = False, *, ended: bool = False) -> None:
        report = {"benchmark": BENCHMARK, "harness": "thin", "auto_confirm": True, "started_at": started_at,
                  "fresh_look": SHARED_SETTINGS["OPERON_FRESH_LOOK"],
                  "git_sha": git_sha, "version": checkout_version(), "model": args.model, "model_id": model_id,
                  "run_uid": run_uid,
                  "label": f"{m.model_label(args.model, args.gemini_model)} · WebArena-Verified (shop admin)",
                  "site": SITE, "max_steps": args.steps, "cost_cap_usd": cap, "tasks_planned": len(tasks),
                  "suite_size": SUITE_SIZE, "dataset_version": CHECKER_VERSION, "image": IMAGE,
                  "gemini_base_url": args.gemini_base_url or None, "complete": complete,
                  "budget_stop": state["budget_stop"], "graded": state["graded"],
                  "grader": {"name": "webarena-verified", "version": CHECKER_VERSION,
                             "evaluator_checksum": EVALUATOR_CHECKSUM, "data_checksum": DATA_CHECKSUM},
                  "note": NOTE, "summary": summarize(results), "results": results,
                  "prices": run_prices(results, started_at), "finished_at": utc_text() if ended else None}
        write_atomically(target, scrub(json.dumps(report, indent=1)))

    spent, infra_failures, finished = 0.0, 0, False
    try:
        save()  # before the first task: a killed process leaves a report to add its cost to (KAN-543)
        for task in tasks:
            if cap and spent >= cap:
                state["budget_stop"] = True
                lost = lost_stop(results)
                known = sum(_amount(r.get("cost_usd")) or 0.0 for r in results)
                print(f"::warning::cost cap ${cap:.2f} reached after {total_cost_text(results, known, 2)}{lost_words(lost)}; "
                      f"stopping before task {task['task_id']}")
                break
            with record_stopped_task(str(out / "runs"), results, lambda run_id: stopped_result(task, run_id), target):
                result = run_one(task, max_steps=args.steps, timeout_s=args.task_timeout, out=out,
                                 checker_python=args.checker_python, python=args.operon_python,
                                 model=args.model, gemini_model=args.gemini_model,
                                 gemini_base_url=args.gemini_base_url, site=site, run=run,
                                 cap_usd=task_cap(args.max_task_cost_usd, cap, spent))
            charge_cut_off(result)
            spent += capped_cost(result)
            state["graded"] = state["graded"] or result["passed"] is not None
            results.append(result)
            verdict = {True: "PASS", False: "FAIL", None: "UNGRADED"}[result["passed"]]
            print(f"{verdict} {result['status']} {task['task_type']} {task['task_id']} "
                  f"{cost_text(result)} {result['seconds']}s {scrub(result['grade_note'] or '')}", flush=True)
            save()  # after every task: a later failure or Ctrl+C must not lose finished work
            infra_failures = infra_failures + 1 if infrastructure_failure(result) else 0
            if infra_failures >= INFRA_FAILURES_TO_STOP:
                print("::error::two tasks in a row failed for a reason that is not the model's (site, start, crash, "
                      "API or machine); stopping the run")
                break
        else:
            finished = True
        finished = finished or state["budget_stop"]
    finally:
        try:
            with shown_if_unsaved(lambda: print_saved(results, summarize(results))):
                save(complete=finished, ended=True)
        finally:
            if args.videos:  # the video caption reads "level": give it the task type
                m.save_task_videos([{**r, "level": r["task_type"]} for r in results], out, args.operon_python,
                                   videos_dir=base / "videos")
    print(json.dumps(summarize(results), indent=1), f"\nreport: {target}")
    if not state["graded"]:  # no task got a verdict, so the run has no score
        why = no_score_line(results) if no_score(results) else "No task got a verdict, so this run has no score."
        print(f"::error::{why}")
        return 1
    return 1 if infra_failures >= INFRA_FAILURES_TO_STOP else 0


# -- command line --------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evals.webarena", description=(__doc__ or "").split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    freeze = sub.add_parser("freeze", help="pick the fixed task list from the official dataset (free)")
    freeze.add_argument("--dataset", required=True)
    freeze.add_argument("--out", default=str(TASKS_FILE))
    runp = sub.add_parser("run", help="run the tasks through Operon and grade them (paid: agent model)")
    runp.add_argument("--tasks-file", default=str(TASKS_FILE))
    runp.add_argument("--limit", type=whole_number, default=0)
    runp.add_argument("--only", default="", help="run only the task with exactly this id")
    runp.add_argument("--steps", type=int, default=30)
    runp.add_argument("--task-timeout", type=seconds_above_0, default=TASK_TIMEOUT_S, help="seconds per task")
    runp.add_argument("--model", default="", help="registry model profile (" + ", ".join(MODEL_LABELS) + "); empty = Gemini")
    runp.add_argument("--gemini-model", default="", type=current_gemini_model, help="Gemini model for a run without --model (" + ", ".join(GEMINI_MODELS) + ")")
    runp.add_argument("--gemini-base-url", default="", type=m.checked_base_url, help="Gemini endpoint for the task runs; empty = Google's. Never read from the shell; plain http only for loopback")
    runp.add_argument("--max-cost-usd", type=usd, default=None, help="stop starting tasks past this spend (default $MAX_RUN_COST_USD; 0 = no cap)")
    add_task_cap_flag(runp)
    runp.add_argument("--operon-python", default=sys.executable)
    runp.add_argument("--checker-python", default="", help="Python of the venv that holds the official checker")
    runp.add_argument("--out-dir", default=".var/bench")
    runp.add_argument("--videos", action="store_true", help="write one MP4 per task under <out>/videos")
    runp.add_argument("--list", action="store_true", help="print the chosen tasks and exit (free)")
    return parser


def main(argv: list[str] | None = None, *, run: Runner | None = None, site: Site | None = None) -> int:
    """``run`` (Operon and the checker) and ``site`` are replaced in tests."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "freeze":
        return cmd_freeze(args, parser)
    return cmd_run(args, parser, run or subprocess.run, site)


if __name__ == "__main__":
    sys.exit(main())
