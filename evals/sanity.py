"""Fifteen small tasks of our own, on the OSWorld docker desktop and in the Operon app, with real models (KAN-605).

    python -m evals.sanity --list
    python -m evals.sanity run [--model PROFILE] [--planner MODEL] --out DIR --total-cost-usd 1 --osworld-repo ~/OSWorld
    python -m evals.sanity table DIR --models gemini,claude,gpt [--planner MODEL]   # also writes DIR/summary.md
    python -m evals.sanity scrub DIR                                                # before an upload

A stop sign before a paid benchmark, not a score: the dashboard keeps what it cost and never shows it as a result, it
is on no leaderboard and is never compared with OSWorld numbers. The five browser-only tasks (``APP_PAGES``) are typed
into the Operon app's own web page on the runner (``evals.sanity_app``); on the other ten the real ``operon run
--desktop --env osworld`` drives the desktop. Plain code checks the end state, never a model, and the app is judged
too. The tasks, five easy, five medium and five hard, are in ``evals.sanity_tasks``. One ``run`` is one model; the runs that share DIR share one cost cap. It runs in OSWorld's
Python, so it imports no ``operon`` and nothing third-party at module level. Paid: it needs Vickey's OK.
``python -m evals.sanity_free`` is the $0 check of the same path with scripted answers.
``--planner`` puts a planner model over the screen model: a second arm, with its own folders and labels, never compared
with the runs without one. Each desktop task leaves a screen recording and a captioned step video under ``videos/``.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import fnmatch
import json
import math
import os
import random
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from evals import bench_runner, sanity_app, sanity_server
from evals.bench_runner import (
    DEFAULT_GEMINI_MODEL,
    BenchSpec,
    add_list_flag,
    add_run_flags,
    benchmark_env,
    check_model_flags,
    cost_text,
    cut_text,
    desktop_env,
    error_text,
    message_text,
    pick_tasks,
    planning_settings,
    read_model_id,
    run_suite,
)
from evals.failure_cause import (
    NO_RUN_BEFORE_LIMIT,
    NOT_THE_MODELS,
    OS_ERROR_NAMES,
    run_cause,
    unusable_reply_cause,
)
from evals.osworld import make_env
from evals.sanity_tasks import (
    APP_PAGES,
    LEVELS,
    LIMITS,
    SERVER_DIR,
    SERVER_PORT,
    TASKS,
    VM_DIR,
    WORDS,
    app_instruction,
    check,
    limits,
    osworld_config,
    ready,
    why_not,
)

# A drawn desktop, by screenshot size: the blank screen after boot is about 9 KB. The benchmarks' 200 KB is too much
# here: a plain web page or an empty sheet stays below it, and each such task waited 150 s for nothing.
DESKTOP_MIN_BYTES = 20_000
SPEC = BenchSpec(prog="sanity", benchmark="operon-sanity", title="Sanity test", environment="osworld",
                 url_var="OPERON_OSWORLD_URL", platform="linux", desktop_min_bytes=DESKTOP_MIN_BYTES,
                 hybrid=False, none_reset_is_error=True, planning=True)
APP_SPEC = replace(SPEC, desktop_min_bytes=0)  # a browser task has no desktop to wait for
# The three models, in the order they run; "" is Gemini (the catalog's default, DEFAULT_GEMINI_MODEL).
MODELS: dict[str, str] = {
    "gemini": "",
    "claude": "claude-haiku-5-5",
    "gpt": "gpt-6-luna",
}
# The planner models a run may name (Vickey's pick; KAN-605). With one, each task gets PLANNER_TIME_FACTOR times its
# level's time, because a planner call takes up to 90 s of it.
PLANNERS = ("claude-sonnet-5-5",)
PLANNER_TIME_FACTOR = 1.5
# What a task may take besides its own time limit (reset, waits, check), as bench_runner.job_minutes counts it.
TASK_OVERHEAD_S = 600.0
# The screen recording (OSWorld's own guest server). Trouble with it is only a warning, and every wait is bounded.
RECORD_TIMEOUT_S = 15.0
SAVE_TIMEOUT_S = 120.0
RENDER_TIMEOUT_S = 120.0
# The easy tasks' limits; each task has its level's (sanity_tasks.LIMITS).
MAX_STEPS, TASK_TIMEOUT_S = LIMITS["easy"]
ANSWER_TASKS = ("scroll", "contact")  # checked on what the run said
SETTLE_S = 5.0
READY_TIMEOUT_S = 90.0
READY_SETTLE_S = 3.0  # after the window is there, so the app can take input
# A task starts only while this much of the shared cap is left. A task is not stopped midway, so a run can end a
# little over the cap, by at most one task. It is also the charge for calls that may not be counted: once for each
# task that was cut off (``cut_off``), at once, and once for a model's run that is incomplete, killed or has
# uncounted steps (``spent_before``).
# sanity.yml refuses a smaller cap before the Approve. With a planner it is unchanged: a lost planner call is at most
# about $0.10 (8000 output tokens of claude-sonnet-5-5 at $10 a million, and the prompt), inside this with a screen call.
RESERVE_USD = bench_runner.CUT_OFF_RESERVE_USD
# Run states that are an ending; a run still "pending" or "running" was cut off, whatever cut it off.
FINAL_RUN_STATUSES = ("succeeded", "failed", "cancelled", "waiting_for_user")
KEY_NAMES = ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY")
KEY_RE = re.compile(r"\b(sk-|AIza|AQ\.)[A-Za-z0-9_-]{16,}")  # the table step holds no key, so also by shape
LOOPBACK_URL_RE = re.compile(r"http://(127\.0\.0\.1|localhost):\d{1,5}")
# Error types at the start of a perception_failed detail that are the desktop's or the network's, not the model's.
TRANSPORT_ERRORS = frozenset({
    "ConnectError", "ConnectTimeout", "ReadTimeout", "WriteTimeout", "PoolTimeout", "ReadError", "WriteError",
    "RemoteProtocolError", "NetworkError", "HTTPStatusError", "EnvironmentUnavailableError", "UnidentifiedImageError",
}) | OS_ERROR_NAMES

# -- reading the VM -------------------------------------------------------------------------------

PROBE_SCRIPT = f"""\
import base64, json, os, subprocess, urllib.request
d = {VM_DIR!r}
files, total = {{}}, 0
for root, folders, names in os.walk(d):
    folders.sort()
    for name in sorted(names):
        path = os.path.join(root, name)
        if len(files) >= 200 or not os.path.isfile(path):
            continue
        size = os.path.getsize(path)
        if size > 200000 or total + size > 2000000:
            continue
        total += size
        with open(path, 'rb') as f:
            files[os.path.relpath(path, d)] = base64.b64encode(f.read()).decode()
records = {{}}
for name in {sanity_server.RECORD_FILES!r}:
    path = os.path.join({SERVER_DIR!r}, name)
    if os.path.isfile(path) and os.path.getsize(path) <= 200000:
        with open(path, 'rb') as f:
            records[name] = base64.b64encode(f.read()).decode()
server = False
try:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({{}}))
    server = opener.open('http://127.0.0.1:{SERVER_PORT}/ping', timeout=3).status == 200
except OSError:
    pass
windows, windows_error = [], None
try:
    env = dict(os.environ, DISPLAY=os.environ.get('DISPLAY') or ':0')
    done = subprocess.run(['wmctrl', '-l'], capture_output=True, text=True, timeout=10, env=env)
    if done.returncode != 0:
        windows_error = 'exit %d: %s' % (done.returncode, done.stderr.strip()[:200])
    for line in done.stdout.splitlines():
        parts = line.split(None, 3)  # id, desktop, host, title
        if len(parts) == 4:
            windows.append(parts[3])
except (OSError, subprocess.SubprocessError) as exc:
    windows_error = '%s: %s' % (type(exc).__name__, exc)
print(json.dumps({{'files': files, 'records': records, 'server': server, 'windows': windows,
                  'windows_error': windows_error}}))
"""


def probe_vm(url: str, *, transport: Any = None) -> dict[str, Any]:
    """``{"files": {path: bytes}, "records": {name: bytes}, "server": bool, "windows": [title]}`` read from the VM:
    the task folder's files with their paths in it, and what the page server recorded. A transport or guest error, or
    windows that cannot be listed, raise: it is the setup's problem. A file that is not there is only missing."""
    import httpx

    with httpx.Client(timeout=30, trust_env=False, transport=transport) as client:
        response = client.post(f"{url}/execute", json={"command": ["python3", "-c", PROBE_SCRIPT], "shell": False})
    response.raise_for_status()
    reply = response.json()
    if not isinstance(reply, dict) or reply.get("status") == "error" or reply.get("returncode", 0) != 0:
        raise RuntimeError(f"the probe failed on the VM: {cut_text(str(reply), 200)}")
    state = json.loads(reply["output"])
    if state.get("windows_error"):
        raise RuntimeError(f"cannot list the windows on the VM (wmctrl -l): {state['windows_error']}")
    return {**{key: {name: base64.b64decode(data) for name, data in state[key].items()}
               for key in ("files", "records")},
            "server": bool(state["server"]), "windows": [str(title) for title in state["windows"]]}


def _sent_back(row: dict[str, Any]) -> bool:
    """``done_proof.sent_back`` on a saved row, without Operon. Ask only about a stop."""
    check = row.get("verification_result")
    return isinstance(check, dict) and check.get("status") == "uncertain" and check.get("stop_condition_met") is False


def final_words(run_dir: Path | None) -> str | None:
    """The run's answer. A model that answers in words before any action gets no stop row (the run ends as
    model_only_talked), so then its last words are taken, as in ``evals.webarena.final_words``."""
    rows = bench_runner.read_steps(run_dir) if run_dir else []
    answer = None
    stopped_back = False  # the last row is a stop that a check sent back
    for row in rows:
        found = bench_runner.final_answer(row)
        stopped_back = found is not None and _sent_back(row)
        if not stopped_back:
            answer = found or answer
    if answer is None and rows and not stopped_back:
        decision = rows[-1].get("policy_decision") or {}
        if isinstance(decision.get("words_only"), str):
            answer = decision["words_only"] or decision.get("rationale")
    return answer


def start_recording(url: str, *, transport: Any = None) -> bool:
    """Ask the VM to record its screen; False, with a warning, when it cannot. A lost reply is True, with a warning:
    the VM may be recording, so the save step asks for the video (KAN-699)."""
    try:
        import httpx

        with httpx.Client(timeout=RECORD_TIMEOUT_S, trust_env=False, transport=transport) as client:
            try:
                client.post(f"{url}/start_recording").raise_for_status()
            except (httpx.ReadTimeout, httpx.ReadError, httpx.RemoteProtocolError) as exc:
                print("::warning::the reply to the screen recording's start was lost; will try to save it anyway: "
                      f"{error_text(exc, sys.maxsize)}", flush=True)
    except Exception as exc:  # a video is a help only
        print(f"::warning::no screen recording: {error_text(exc, sys.maxsize)}", flush=True)
        return False
    return True


def save_recording(url: str, dest: Path, *, transport: Any = None,
                   clock: Callable[[], float] = time.monotonic) -> bool:
    """Stop the VM's recording and save it whole to ``dest``; False, with a warning, when that fails."""
    partial = dest.with_name(f".{dest.name}.part")
    try:
        import httpx

        dest.parent.mkdir(parents=True, exist_ok=True)
        deadline, size = clock() + SAVE_TIMEOUT_S, 0
        with httpx.Client(timeout=30, trust_env=False, transport=transport) as client, \
                client.stream("POST", f"{url}/end_recording") as response:
            response.raise_for_status()
            with partial.open("wb") as out:
                for chunk in response.iter_bytes():
                    if clock() > deadline:
                        raise TimeoutError(f"not downloaded in {SAVE_TIMEOUT_S:.0f} s")
                    size += out.write(chunk)
        if not size:
            raise ValueError("the recording is empty")
        os.replace(partial, dest)
    except Exception as exc:
        print(f"::warning::the screen recording was not saved: {error_text(exc, sys.maxsize)}", flush=True)
        try:
            partial.unlink(missing_ok=True)
        except OSError:
            pass
        return False
    return True


def step_video(run_dir: Path, target: Path, task_id: str, verdict: str, python: str,
               run: Callable[..., subprocess.CompletedProcess]) -> bool:
    """The captioned video of each step (``evals.run_video``, under Operon's Python); never raises."""
    try:
        if not any(run_dir.glob("step_*/before.png")):
            return False
        target.parent.mkdir(parents=True, exist_ok=True)
        done = run([python, "-m", "evals.run_video", "--run", str(run_dir.resolve()), "--out", str(target.resolve()),
                    "--task", task_id, "--verdict", verdict], cwd=str(Path(__file__).resolve().parent.parent),
                   capture_output=True, text=True, timeout=RENDER_TIMEOUT_S)
        if done.returncode == 0 and target.is_file():
            return True
        why = cut_text((done.stderr or done.stdout or "").strip(), 200, tail=True)
    except Exception as exc:
        why = error_text(exc, sys.maxsize)
    print(f"::warning::no step video for {task_id}: {why}", flush=True)
    try:
        target.unlink(missing_ok=True)  # never a cut-short file
    except OSError:
        pass
    return False


def keep_evidence(env: SanityEnv | AppEnv, out: Path, task_id: str, row: dict[str, Any] | None, runs_root: str, python: str,
                  run: Callable[..., subprocess.CompletedProcess]) -> dict[str, Any]:
    """The row's "video" (relative to ``out``), "steps_video", "steps" and "reason"; ``row`` is None for a task cut off
    by a cancel, whose recording is saved all the same. Called after the check and before the next reset."""
    cut = row is None or bool(row.get("cut_off"))
    row = row or {}
    verdict = "cut-off" if cut else "pass" if row.get("passed") else "fail"
    video = steps_video = None
    if isinstance(env, AppEnv):
        if env.video.is_file():
            video = f"videos/{env.video.name}"
    elif env.recording:
        env.recording = False
        name = f"videos/{task_id}-{verdict}.mp4"
        try:
            if save_recording(env.url, out / name):
                video = name
        except Exception as exc:  # no address: the recording is lost, the task is not
            print(f"::warning::the screen recording was not saved: {error_text(exc, sys.maxsize)}", flush=True)
    steps = 0
    if row.get("run_id"):
        run_dir = Path(runs_root) / str(row["run_id"])
        steps = sum(p.is_dir() for p in run_dir.glob("step_*"))
        name = f"videos/{task_id}-{verdict}-steps.mp4"
        if step_video(run_dir, out / name, task_id, verdict, python, run):
            steps_video = name
    reason = "" if row.get("passed") else fail_reason(row, env.reason)
    return {"video": video or steps_video, "steps_video": steps_video, "steps": steps, "reason": reason,
            "through": "app" if isinstance(env, AppEnv) else "cli"}


def reason_for(task_id: str, state: dict[str, Any], answer: str | None, word: str) -> str:
    """``why_not``, or "" when it breaks: the words are a help, and the verdict stands."""
    try:
        return why_not(task_id, state, answer=answer, word=word)
    except Exception as exc:
        print(f"::warning::no reason for {task_id}: {error_text(exc, sys.maxsize)}", flush=True)
        return ""


def fail_reason(row: dict[str, Any], checked: str) -> str:
    """Why a task did not pass, in plain words: what the check found (``sanity_tasks.why_not``) and how the run ended."""
    ended = str(row.get("error") or row.get("failure_cause") or row.get("stop_reason") or row.get("note") or "")
    if row.get("status") == "error" or not checked:
        return _clean(ended or "no reason saved")
    if row.get("status") == "timed_out":
        return _clean(f"{checked}; the time limit ran out")
    cause = row.get("failure_cause")
    return _clean(checked if cause in (None, "wrong_result", "other") else f"{checked}; the run ended: {cause}")


class SanityEnv:
    """OSWorld's ``DesktopEnv`` for our tasks: its reset sets the task up, and ``evaluate`` is our own check."""

    def __init__(self, env: Any, *, probe: Callable[[str], dict[str, Any]] = probe_vm,
                 choose_word: Callable[[Sequence[str]], str] = random.choice,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> None:
        self.env, self.probe, self.choose_word = env, probe, choose_word
        self.sleep, self.clock = sleep, clock
        self.task_id, self.word, self.since = "", "", 0.0
        self.recording, self.reason = False, ""
        self.runs_root = ""

    @property
    def vm_ip(self) -> str:
        return self.env.vm_ip

    @property
    def server_port(self) -> int:
        return self.env.server_port

    @property
    def url(self) -> str:
        return f"http://{self.vm_ip}:{self.server_port}"

    def reset(self, task_config: dict[str, Any]) -> Any:
        """``task_config`` here is our task (its "id"); OSWorld gets the config built from it."""
        self.task_id = task_config["id"]
        self.recording, self.reason = False, ""
        self.word = self.choose_word(WORDS)
        observation = self.env.reset(task_config=osworld_config(self.task_id, self.word))
        if observation is None:
            return None
        deadline = self.clock() + READY_TIMEOUT_S
        titles: list[str] = []
        while True:
            problem: Exception | None = None
            try:
                state = self.probe(self.url)
                titles = state["windows"]
                if ready(self.task_id, state):
                    break
            except Exception as exc:  # not up yet; raised below if it never is
                problem = exc
            if self.clock() >= deadline:
                if problem is not None:
                    raise problem
                raise RuntimeError(f"the {self.task_id} task was not set up within {READY_TIMEOUT_S:.0f} s; "
                                   f"windows seen: {titles}")
            self.sleep(2)
        if check(self.task_id, state, word=self.word):
            raise RuntimeError(f"the {self.task_id} task already passes right after its setup")
        self.sleep(READY_SETTLE_S)
        self.recording = start_recording(self.url)  # after the setup: the video is the task alone
        self.since = time.time() - 1  # file times can lag the clock a little
        return observation

    def evaluate(self) -> float:
        state = self.probe(self.url)
        answer = None
        if self.task_id in ANSWER_TASKS:
            run_id = bench_runner.find_run_since(self.runs_root, self.since)
            answer = final_words(Path(self.runs_root) / run_id if run_id else None)
        passed = check(self.task_id, state, answer=answer, word=self.word)
        if not passed:
            self.reason = reason_for(self.task_id, state, answer, self.word)
        return 1.0 if passed else 0.0

    def close(self) -> None:
        close = getattr(self.env, "close", None)
        if close:
            close()


# -- the browser tasks, through the app -----------------------------------------------------------


class AppEnv:
    """A browser task's surroundings on the runner: the page server on loopback with a fresh records folder, and the
    same plain-code check as on the desktop. ``run`` stands in for ``operon run`` in ``bench_runner.run_one``."""

    def __init__(self, task_id: str, *, work: Path, video: Path, python: str, runs_root: str, max_steps: int,
                 choose_word: Callable[[Sequence[str]], str] = random.choice,
                 drive: Callable[..., tuple[subprocess.CompletedProcess, dict[str, Any]]] | None = None) -> None:
        self.task_id, self.work, self.video = task_id, work.resolve(), video.resolve()
        self.python, self.runs_root, self.max_steps = python, str(Path(runs_root).resolve()), max_steps
        self.choose_word, self.drive = choose_word, drive or sanity_app.drive_task
        self.word, self.url, self.since = "", "", 0.0
        self.server: Any = None
        self.run_id: str | None = None
        self.died = False
        self.checks: dict[str, Any] = {}
        self.reason = ""

    def reset(self, task_config: dict[str, Any]) -> Any:
        self.word = self.choose_word(WORDS)
        shutil.rmtree(self.work, ignore_errors=True)
        (self.work / "records").mkdir(parents=True)
        self.server = sanity_server.make_server(0, self.word, self.work / "records")
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        if check(self.task_id, self.state(), word=self.word):
            raise RuntimeError(f"the {self.task_id} task already passes right after its setup")
        self.since = time.time() - 1
        return True

    def state(self) -> dict[str, Any]:
        records = self.work / "records"
        return {"files": {}, "records": {name: (records / name).read_bytes()
                                         for name in sanity_server.RECORD_FILES if (records / name).is_file()}}

    def run(self, command: list[str], *, env: dict[str, str], timeout: float,
            **_: Any) -> subprocess.CompletedProcess:
        job = {"instruction": app_instruction(self.task_id, self.url), "max_steps": self.max_steps,
               "timeout_s": timeout, "runs_root": self.runs_root, "work": str(self.work), "video": str(self.video)}
        done, result = self.drive(self.python, job, env={**env, "OPERON_RUNS_ROOT": self.runs_root},
                                  timeout_s=timeout)
        self.died = not result
        self.run_id, self.checks = result.get("run_id"), result.get("app_checks") or {}
        if result.get("timed_out"):
            raise subprocess.TimeoutExpired(done.args, timeout, output=done.stdout, stderr=done.stderr)
        return done

    def evaluate(self) -> float:
        if self.died:  # it could not say what it saw: the setup's problem, not a result
            raise RuntimeError(f"the app driver broke off; {bench_runner.SEE_TASK_LOG}")
        answer = None
        if self.task_id in ANSWER_TASKS:
            run_id = self.run_id or bench_runner.find_run_since(self.runs_root, self.since)
            answer = final_words(Path(self.runs_root) / run_id if run_id else None)
        state = self.state()
        passed = check(self.task_id, state, answer=answer, word=self.word)
        self.reason = "" if passed else reason_for(self.task_id, state, answer, self.word)
        return 1.0 if passed else 0.0

    def close(self) -> None:
        if self.server:
            self.server.shutdown()
            self.server.server_close()
            self.server = None


@contextlib.contextmanager
def cdp_port_held() -> Iterator[None]:
    """OSWorld's docker provider gives its guest's Chrome the first free port from 9222 up each time it starts a VM.
    Operon's browser needs 9222 itself for the app tasks, so it is held while a VM starts and the VM takes another."""
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", sanity_app.CDP_PORT))
            sock.listen()
        except OSError:
            pass  # someone has it already, so the VM will not take it either
        yield


class LazyDesktop:
    """OSWorld's ``DesktopEnv``, booted at the first desktop task: a run of only browser tasks starts no VM."""

    def __init__(self, factory: Callable[[], Any]) -> None:
        self.factory = factory
        self.env: Any = None

    def booted(self) -> Any:
        if self.env is None:
            with cdp_port_held():
                self.env = self.factory()
        return self.env

    def reset(self, task_config: dict[str, Any]) -> Any:
        env = self.booted()
        with cdp_port_held():
            return env.reset(task_config=task_config)

    @property
    def vm_ip(self) -> str:
        return self.booted().vm_ip

    @property
    def server_port(self) -> int:
        return self.booted().server_port

    def close(self) -> None:
        close = getattr(self.env, "close", None)
        if close:
            close()


# -- the run --------------------------------------------------------------------------------------


cut_off = bench_runner.call_cut_off


def uncounted_calls(report: dict[str, Any]) -> bool:
    """Whether the run is not complete or a step has no usage."""
    summary = report.get("summary") or {}
    return (report.get("complete") is not True
            or bool(summary.get("steps_without_usage") or summary.get("unreadable_usage_files")))


def may_cost_more(report: dict[str, Any]) -> bool:
    """Whether a report may miss model calls."""
    return uncounted_calls(report) or any(cut_off(row) for row in report.get("results") or [])


def counted_spend(results: list[dict[str, Any]]) -> float:
    """What these tasks count against the cap: the recorded cost, and ``RESERVE_USD`` for each one cut off."""
    return sum(bench_runner.capped_cost(row) for row in results) + RESERVE_USD * sum(cut_off(row) for row in results)


def arm_folder(name: str, planner: str) -> str:
    """A model's folder in DIR; a run with a planner model has its own, so the two arms are never mixed."""
    return f"{name}-planner-{planner}" if planner else name


def killed_runs(folder: Path) -> set[Path]:
    """The model folders with no report: the process was killed before it saved one."""
    folders = [folder / arm_folder(name, planner) for name in MODELS for planner in ("", *PLANNERS)]
    return {path for path in folders if path.is_dir() and not any(path.glob("sanity-*.json"))}


def reserved(count: int) -> dict[str, Any]:
    """What a ``budget_stop`` adds for ``count`` cut-off tasks or runs that count ``RESERVE_USD`` each against the cap;
    ``spent_usd`` beside it stays the known spend."""
    return {"reserve_usd": round(RESERVE_USD * count, 6), "reserved_count": count} if count else {}


def spent_before(folder: Path) -> float:
    """What the reports already in ``folder`` count against the cap. An unreadable one raises ValueError: it is not zero.

    ``RESERVE_USD`` is added for each task that was cut off, and once for each model folder that was killed
    (``killed_runs``) or has a report with ``uncounted_calls``."""
    total, count = before(folder)
    return total + RESERVE_USD * count


def before(folder: Path) -> tuple[float, int]:
    """``spent_before`` in its two parts: the cost in the reports with their lost calls' maximum, and the number of
    reserves."""
    total = 0.0
    cut = 0
    unsure = killed_runs(folder)
    for path in sorted(folder.rglob("sanity-*.json")):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            summary = report["summary"]
            cost = summary["cost_usd"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"cannot read the cost in {path.name}: {type(exc).__name__}") from exc
        if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(cost) or cost < 0:
            raise ValueError(f"the cost in {path.name} is not a number")
        rows = report.get("results") or []
        total += cost + sum(bench_runner.clean_lost(row).get("lost_call_max_usd") or 0.0 for row in rows)
        cut += sum(cut_off(row) for row in rows)
        if uncounted_calls(report):
            unsure.add(path.parent)
    return total, cut + len(unsure)


def lost_before(folder: Path) -> dict[str, Any]:
    """``bench_runner.lost_stop`` of the rows of the reports already in ``folder`` (read by ``spent_before``)."""
    return bench_runner.lost_stop(rows_before(folder))


def rows_before(folder: Path) -> list[dict[str, Any]]:
    """The task rows of the reports already in ``folder`` (read by ``spent_before``)."""
    return [row for path in folder.rglob("sanity-*.json")
            for row in json.loads(path.read_text(encoding="utf-8")).get("results") or []]


def write_stopped_report(out: Path, args: argparse.Namespace, tasks: list[dict[str, str]], limit: float,
                         spent: float, lost: dict[str, Any] | None = None) -> None:
    """The report of a model that could not start: nothing was left of the shared cap."""
    out.mkdir(parents=True, exist_ok=True)
    report = {"benchmark": SPEC.benchmark, "model": args.model, "summary": bench_runner.summarize([]), "results": [],
              "fresh_look": bench_runner.SHARED_SETTINGS["OPERON_FRESH_LOOK"],
              "planner": args.planner,
              "tasks_planned": len(tasks), "suite_size": len(TASKS), "complete": True,
              "budget_stop": {"limit_usd": limit, "spent_usd": round(spent, 6), "tasks_run": 0,
                              "tasks_planned": len(tasks), **(lost or {})},
              "gemini_base_url": args.gemini_base_url or None,
              # KAN-543: the dashboard records every sanity report's cost ($0 here), so it needs the run's stamp.
              "started_at": time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()), "git_sha": bench_runner.checkout_commit(),
              "version": bench_runner.checkout_version(), "finished_at": bench_runner.utc_text()}
    target = out / f"sanity-{time.strftime('%Y%m%dT%H%M%S')}-no-money-left.json"
    target.write_text(json.dumps(report, indent=1), encoding="utf-8")


def loopback_url(text: str) -> str:
    """``--gemini-base-url``: only the free check's local stand-in, never another machine."""
    if text and not LOOPBACK_URL_RE.fullmatch(text):
        raise argparse.ArgumentTypeError(f"{text!r} is not http://127.0.0.1:<port>")
    return text


def operon_env(url: str, runs_root: str | None, model: str, gemini_base_url: str = "",
               kind: str = "desktop", planner: str = "") -> dict[str, str]:
    """The environment of one task, vision only as every benchmark (``SHARED_SETTINGS``): for ``operon run`` on the
    desktop VM at ``url``, or (``kind`` "browser") for the ``operon serve`` behind the app, which needs no ``url``.
    ``planner`` (a PLANNERS id) puts a planner model over the screen model."""
    extra = planning_settings(False, planner)  # one place for what both kinds get
    if kind == "browser":
        return benchmark_env("browser", runs_root=runs_root, model=model, gemini_model="", done_check=False,
                             gemini_base_url=gemini_base_url,
                             extra={"OPERON_ENVIRONMENT": "live", "BROWSER_HEADLESS": "true", "BROWSER_WIDTH": "1920",
                                    "BROWSER_HEIGHT": "1080", **extra})
    return desktop_env(SPEC, url, runs_root, model, extra=extra, gemini_base_url=gemini_base_url)


def task_seconds(task_id: str, planner: str) -> float:
    """A task's time limit: its level's, longer with a planner model."""
    return limits(task_id)[1] * (PLANNER_TIME_FACTOR if planner else 1.0)


def cmd_run(parser: argparse.ArgumentParser, args: argparse.Namespace, env_factory: Callable[[Path], Any],
            run: Callable[..., subprocess.CompletedProcess], choose_word: Callable[[Sequence[str]], str]) -> int:
    listed, minutes = args.list, args.job_minutes
    args.list = args.job_minutes = False
    args.planner = "" if args.planner == "none" else args.planner
    tasks = pick_tasks(args, TASKS) or []
    if listed:
        print_tasks(tasks)
        return 0
    if minutes:
        print(job_minutes(tasks, args.task_timeout, args.planner))
        return 0
    check_model_flags(parser, args)
    if args.done_check == "on":
        parser.error("the sanity test has no done check; drop --done-check on. Nothing ran.")
    if args.running_plan == "on":
        parser.error("the sanity test has no running plan arm; drop --running-plan on. Nothing ran.")
    if args.done_proof == "on":
        parser.error("the sanity test has no done proof arm; drop --done-proof on. Nothing ran.")
    if args.planner and args.planner not in PLANNERS:
        parser.error(f"--planner is none or {' or '.join(PLANNERS)}. Nothing ran.")
    if args.planner and not os.environ.get("ANTHROPIC_API_KEY", "").strip():
        parser.error("--planner needs ANTHROPIC_API_KEY: without it Operon refuses every task at its start. Nothing ran.")
    if args.model not in MODELS.values() or args.gemini_model not in ("", DEFAULT_GEMINI_MODEL):
        parser.error("the sanity test runs only Gemini's default and the profiles "
                     + " and ".join(m for m in MODELS.values() if m) + ". Nothing ran.")
    total = args.total_cost_usd
    if total is None or not math.isfinite(total) or total <= 0:
        parser.error("--total-cost-usd must be a number above 0. Nothing ran.")
    if not args.osworld_repo and any(t["id"] not in APP_PAGES for t in tasks):
        parser.error("--osworld-repo (or $OSWORLD_REPO) is required to run")
    repo = Path(args.osworld_repo).expanduser()
    folder = Path(args.out)
    name = next(n for n, profile in MODELS.items() if profile == args.model)
    try:
        spent = spent_before(folder)
    except ValueError as exc:
        parser.error(f"{message_text(exc)}; the shared cap cannot be worked out. Nothing ran.")
    arm = arm_folder(name, args.planner)
    args.out = str(folder / arm)
    print(f"model: {name}, planner: {args.planner or 'none'}", flush=True)
    remaining = round(total - spent, 6)
    if remaining < RESERVE_USD:
        total_before, count = before(folder)
        lost = lost_before(folder)
        known = total_before - lost.get("lost_call_max_usd", 0.0)
        lost.update(reserved(count))
        print(f"::warning::{name}: {bench_runner.total_cost_text(rows_before(folder), known, 3)}{bench_runner.lost_words(lost)} of the ${total} cap is spent; "
              "nothing started")
        write_stopped_report(folder / arm, args, tasks, total, known, lost)
        return 0
    args.max_cost_usd = remaining  # never 0 or less: run_suite reads 0 as no cap
    model_id = read_model_id(args, operon_env("http://127.0.0.1", None, args.model, planner=args.planner), run,
                             "sanity model id")
    made: list[SanityEnv] = []

    def make() -> SanityEnv:
        made.append(SanityEnv(LazyDesktop(lambda: env_factory(repo)), choose_word=choose_word))
        return made[0]

    def run_task(env: SanityEnv, task: dict[str, str], *, runs_root: str, logs_dir: str) -> dict[str, Any]:
        env.runs_root = runs_root
        steps, seconds = limits(task["id"])
        steps = args.max_steps if args.max_steps is not None else steps
        seconds = args.task_timeout if args.task_timeout is not None else task_seconds(task["id"], args.planner)
        common = {"max_steps": steps, "timeout_s": seconds, "python": args.operon_python, "runs_root": runs_root,
                  "logs_dir": logs_dir}
        out = Path(args.out)
        row = None
        if task["id"] in APP_PAGES:
            app = AppEnv(task["id"], work=out / f"{SPEC.prog}-app" / task["id"],
                         video=out / "videos" / f"{task['id']}-app.webm", python=args.operon_python,
                         runs_root=runs_root, max_steps=steps, choose_word=choose_word)
            try:
                row = bench_runner.run_one(
                    APP_SPEC, app, task, {"id": task["id"]}, url=lambda: app.url,
                    task_env=lambda url: operon_env(url, runs_root, args.model, args.gemini_base_url, kind="browser",
                                                    planner=args.planner),
                    settle_s=0.0, run=app.run, **common)
            finally:
                app.close()
                kept = keep_evidence(app, out, task["id"], row, runs_root, args.operon_python, run)
            kept["app_checks"] = app.checks
        else:
            try:
                row = bench_runner.run_one(
                    SPEC, env, task, {"id": task["id"]}, url=lambda: env.url,
                    task_env=lambda url: operon_env(url, runs_root, args.model, args.gemini_base_url,
                                                    planner=args.planner),
                    settle_s=SETTLE_S, run=run, **common)
            finally:  # before the next reset, whichever way the task ended
                kept = keep_evidence(env, out, task["id"], row, runs_root, args.operon_python, run)
        return {**row, **kept, "kind": task["kind"], "level": task["level"], "max_steps": steps, "timeout_s": seconds}

    # run_suite's cap counts recorded cost only, so a cut-off task's reserve is checked here before each later task.
    results: list[dict[str, Any]] = []
    stopped: dict[str, Any] | None = None
    late: dict[str, Any] | None = None

    def stop_before(task: dict[str, str]) -> bool:
        nonlocal stopped, late
        seconds = args.task_timeout if args.task_timeout is not None else task_seconds(task["id"], args.planner)
        if args.stop_at and time.time() + seconds + TASK_OVERHEAD_S > args.stop_at:
            print(f"::warning::the job's time limit is near; stopping before {task['id']}")
            late = {"tasks_run": len(results), "tasks_planned": len(tasks)}
            return True
        counted = counted_spend(results)
        if round(counted + RESERVE_USD, 6) <= args.max_cost_usd:
            return False
        known = sum(row["cost_usd"] for row in results)
        lost = {**bench_runner.lost_stop(results), **reserved(sum(cut_off(row) for row in results))}
        print(f"cost cap ${args.max_cost_usd} reached after {bench_runner.total_cost_text(results, known, 2)}{bench_runner.lost_words(lost)}; "
              f"stopping before {task['id']}")
        stopped = {"limit_usd": args.max_cost_usd, "spent_usd": round(known, 6), "tasks_run": len(results),
                   "tasks_planned": len(tasks), **lost}
        return True

    def amend(report: dict[str, Any]) -> None:
        results[:] = report["results"]  # every save, so also the one after each task
        report["gemini_base_url"] = args.gemini_base_url or None  # KAN-401: a stand-in endpoint is named
        if stopped:
            report["budget_stop"] = stopped
        if late:
            report["time_stop"] = late

    try:
        return run_suite(SPEC, args, tasks, suite_size=len(TASKS), model_id=model_id, env_factory=make,
                         run_task=run_task, reserve_usd=RESERVE_USD, fail_without_score=True,
                         stop_before=stop_before, amend=amend, charge_cut_offs=False)
    finally:
        try:
            scrub(Path(args.out))  # this process holds the keys, so their exact values go too
        except OSError as exc:  # the "scrub" step before the upload fails on it, and then nothing is uploaded
            print(f"::warning::the keys could not be taken out: {error_text(exc, sys.maxsize)}", flush=True)


# -- the table ------------------------------------------------------------------------------------


def no_finished_run(row: dict[str, Any]) -> bool:
    """``operon run`` made no run (a missing key, a bad setting) or was cut off before the run ended."""
    return not row.get("run_id") or row.get("run_status") not in FINAL_RUN_STATUSES


def classify(row: dict[str, Any]) -> str:
    """Why a task that did not pass failed: "app" (an app check failed, so it is never put down to the model),
    "setup", "model" or "not clear" (the time limit ran out). The cause is
    read by the shared rules of ``evals.failure_cause``: a run Operon cancelled to wait for a person (nobody can
    answer here) needed a person, and an empty reply is the model's unusable reply."""
    if sanity_app.failed_checks(row):
        return "app"
    status, detail = row.get("status"), str(row.get("error") or "")
    cause = run_cause(row.get("run_status"), row.get("stop_reason"), row.get("failure_cause"))
    cause = unusable_reply_cause(cause, detail)
    if NO_RUN_BEFORE_LIMIT in detail:
        return "not clear"
    if status == "error" or cause in NOT_THE_MODELS:
        return "setup"
    if cause == "perception_failed" and detail.split(":", 1)[0] in TRANSPORT_ERRORS:
        return "setup"
    if status == "timed_out" or cause == "timeout":
        return "not clear"
    if no_finished_run(row):
        return "setup"
    return "model"


_VERDICTS = {"app": "the app's fault", "setup": "looks like the setup", "model": "looks like the model", "not clear": "not clear"}


def _clean(text: str) -> str:
    """One short line for the table: no key, no line break, no table bar."""
    for name in KEY_NAMES:
        if os.environ.get(name):
            text = text.replace(os.environ[name], "[key]")
    text = KEY_RE.sub("[key]", text)
    return " ".join(text.split()).replace("|", "/")[:250]


# Pictures, videos and packed files are left as they are: the VM they show never holds a key.
NOT_TEXT = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4", ".webm", ".ods", ".zip")
REPORTS = ("sanity-*.json", "runroom-*.json", "result.json")  # printed when scrub had to delete one


def without_keys(data: bytes) -> bytes:
    """``data`` with every model key replaced, by its value (where this process holds it) and by its shape."""
    for name in KEY_NAMES:
        if os.environ.get(name):
            data = data.replace(os.environ[name].encode(), b"[key]")
    return re.sub(KEY_RE.pattern.encode(), b"[key]", data)


def print_report(path: Path, clean: bytes) -> None:
    """A report that had to be deleted, on one line of the log (KAN-685)."""
    text = clean.decode("utf-8", "replace")
    try:
        text = json.dumps(json.loads(text), separators=(",", ":"))
    except ValueError:
        text = " ".join(text.split())
    print(f"::warning::{path.name} could not be saved without its keys, so its content was deleted; it follows",
          flush=True)
    print(text, flush=True)


def scrub(folder: Path) -> int:
    """Take every model key out of the text files under ``folder``; returns how many files changed. The repository is
    public, so run it before an upload. A file that cannot be written is deleted, and a deleted report is printed; a
    ``sanity-*.json`` report is left empty, so ``spent_before`` refuses to count it as nothing. One bad file does not
    stop the others; the first OSError is raised at the end, and then nothing is uploaded."""
    changed, failed = 0, None
    for path in list(folder.rglob("*")):  # a list: files are replaced while walking
        try:
            if path.is_symlink() or not path.is_file() or path.suffix.lower() in NOT_TEXT:
                continue
            data = path.read_bytes()
            clean = without_keys(data)
            if clean == data:
                continue
            try:
                sanity_app.write_clean(path, clean)
            except OSError:
                if not path.exists() and any(fnmatch.fnmatch(path.name, name) for name in REPORTS):
                    print_report(path, clean)
                    if fnmatch.fnmatch(path.name, "sanity-*.json"):
                        try:
                            path.touch()  # KAN-685: the delete made room; the next model must not start
                        except OSError:
                            print(f"::error::the cost in {path.name} is not counted against the shared cap", flush=True)
                raise
            changed += 1
        except OSError as exc:
            failed = failed or exc
    if failed:
        raise failed
    return changed


def log_ending(log: Path) -> tuple[str, str]:
    """A task log of ``bench_runner.write_task_log``: its note (how ``operon run`` ended) and the last line Operon
    printed; "" for what is not there."""
    try:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return "", ""
    body = [line.strip() for line in lines[1:]]  # the first line is the note
    return (lines[0] if lines else ""), next((x for x in reversed(body) if x and not x.startswith("=== ")), "")


def load_reports(folder: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """The reports under ``folder``, oldest first, and the names of those that cannot be read."""
    reports, bad = [], []
    for path in sorted(folder.rglob("sanity-*.json"), key=lambda p: (p.name, str(p))):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(report["results"], list) or not isinstance(report["model"], str):
                raise ValueError("not a sanity report")
            reports.append({**report, "folder": path.parent})
        except (OSError, ValueError, KeyError, TypeError):
            bad.append(path.name)
    return reports, bad


def summary_rows(folder: Path, reports: list[dict[str, Any]], names: list[str], planner: str,
                 tasks: list[dict[str, str]]) -> list[str]:
    """One line for each result (model, task, and through the command line or the app), and the failures to look at
    first: the setup's, then the easy tasks'."""
    lines = ["", "### Each result", "",
             "| model | planner | task | kind | level | through | result | reason | steps | cost | seconds | video |",
             "|---" * 12 + "|"]
    failures: list[tuple[int, int, int, str]] = []
    for name in names:
        rows: dict[tuple[str, str], tuple[dict[str, Any], Path]] = {}
        for report in reports:
            if report["model"] != MODELS[name]:
                continue
            for row in report["results"]:
                key = (row["id"], row.get("through") or "cli")
                if row.get("cut_off") and key in rows and not rows[key][0].get("cut_off"):
                    continue
                rows[key] = row, report["folder"]
        for number, task in enumerate(tasks):
            if not any(task_id == task["id"] for task_id, _ in rows):
                failures.append((2, LEVELS.index(task["level"]), number, f"{name} {task['id']}: no result (not run)"))
            for (task_id, through), (row, place) in sorted(rows.items()):
                if task_id != task["id"]:
                    continue
                result = "cut off" if row.get("cut_off") else "pass" if row.get("passed") else "FAIL"
                faults = sanity_app.failed_checks(row)
                why = "" if row.get("passed") else _clean(str(row.get("reason") or row.get("error")
                                                             or row.get("failure_cause") or "no reason saved"))
                if faults:  # a right task in a broken app is not a pass
                    result = f"APP FAIL (task {'passed' if row.get('passed') else result.lower()})"
                    why = "; ".join(part for part in (_clean("; ".join(faults)), why) if part)
                video = row.get("video")
                if video and place.is_relative_to(folder):
                    video = (place.relative_to(folder) / video).as_posix()
                lines.append(
                    f"| {name} | {planner or 'none'} | {task_id} | {task['kind']} | {task['level']} | {through} | "
                    f"{result} | {why} | {row.get('steps', '')} | {cost_text(row)} | "
                    f"{row.get('seconds') or 0} | {_clean(str(video or 'none'))} |")
                if result != "pass":
                    verdict = ("cut off" if result == "cut off" else _VERDICTS["app"] if faults
                               else _VERDICTS[classify(row)])
                    rank = 0 if verdict == _VERDICTS["setup"] else 1
                    failures.append((rank, LEVELS.index(task["level"]), number,
                                     f"{name} {task_id} ({through}): {verdict}: {why}; video "
                                     f"{_clean(str(video or 'none'))}"))
    lines += ["", "### What to look at first", ""]
    lines += [f"{n}. {text}" for n, (*_, text) in enumerate(sorted(failures), 1)] or ["Nothing failed."]
    return lines


def table(folder: Path, names: list[str], level: str = "", through: str = "",
          planner: str = "") -> tuple[str, bool]:
    """The markdown table, and whether every requested model passed every task (of ``level`` and ``through``, when
    given) with no app check failing, of one arm: the runs with ``planner``, or without one."""
    tasks = chosen(level, through)
    every, bad = load_reports(folder)
    reports = [r for r in every if (r.get("planner") or "") == planner]
    cells: dict[tuple[str, str], str] = {}
    notes: list[str] = []
    total, uncounted, ok = 0.0, 0, not bad
    notes += [f"- unreadable report: {name}" for name in bad]
    for report in every:  # money is money, whichever arm spent it
        total += sum(r.get("cost_usd") or 0.0 for r in report["results"])
        uncounted += sum((r.get("steps_without_usage") or 0) + (r.get("unreadable_usage_files") or 0)
                         for r in report["results"])
    for name in names:
        mine = [r for r in reports if r["model"] == MODELS[name]]
        rows: dict[str, dict[str, Any]] = {}
        folders: dict[str, Path] = {}
        for report in mine:  # oldest first: the last result of a task counts, but a cut-off one hides no finished one
            for row in report["results"]:
                if row.get("cut_off") and row["id"] in rows and not rows[row["id"]].get("cut_off"):
                    continue
                rows[row["id"]], folders[row["id"]] = row, report["folder"]
        stopped = any(r.get("budget_stop") for r in mine)
        late = any(r.get("time_stop") for r in mine)
        for task in tasks:
            row = rows.get(task["id"])
            if row is None:
                ok = False
                cells[name, task["id"]] = "skipped" if stopped else "not run" if late else "missing"
                why = ("not run: the cost cap was reached" if stopped else
                       "not run: the job's time limit was near" if late else
                       f"{_VERDICTS['setup']}: there is no result (no report, or the run stopped before this task)")
                notes.append(f"- {name} {task['id']}: {why}")
                continue
            verdict = "cut off" if row.get("cut_off") else "pass" if row.get("passed") else "FAIL"
            faults = sanity_app.failed_checks(row)
            if faults:  # a right task in a broken app is not a pass
                ok = False
                verdict = f"APP FAIL (task {'passed' if row.get('passed') else verdict.lower()})"
                notes.append(f"- {name} {task['id']}: {_VERDICTS['app']}: {_clean('; '.join(faults))}")
            cells[name, task["id"]] = f"{verdict} {cost_text(row)} {row.get('seconds') or 0}s"
            if faults:
                continue
            if row.get("cut_off"):  # never finished: neither passed nor failed, so no cause to name
                ok = False
                notes.append(f"- {name} {task['id']}: the run was stopped during this task")
                continue
            if not row.get("passed"):
                ok = False
                reason = (row.get("error") or row.get("failure_cause") or row.get("stop_reason") or row.get("note")
                          or "no reason saved")
                error = str(row.get("error") or "")
                if no_finished_run(row) and (not error or bench_runner.SEE_TASK_LOG in error):
                    note, last = log_ending(folders[task["id"]] / f"{SPEC.prog}-logs" / f"{task['id']}.log")
                    reason = f"{note}: {last}" if last else error or str(row.get("note"))
                checked = f" ({_clean(str(row['reason']))})" if row.get("reason") else ""
                notes.append(f"- {name} {task['id']}: {_VERDICTS[classify(row)]}: {_clean(str(reason))}{checked}")
    lines = ["## Sanity test (fifteen tasks of our own; a stop sign, not a score)", "",
             f"Planner model: {planner or 'none'}.", "",
             f"Run through the Operon app's own page: {', '.join(APP_PAGES)}. The others: `operon run` on the desktop.",
             "",
             "| task | kind | level | " + " | ".join(names) + " |", "|---" * (len(names) + 3) + "|"]
    lines += [f"| {t['id']} | {t['kind']} | {t['level']} | " + " | ".join(cells[n, t["id"]] for n in names) + " |"
              for t in tasks]
    lines.append("")
    for name in names:
        passed = []
        for one in LEVELS:
            ids = [t["id"] for t in tasks if t["level"] == one]
            if ids:
                good = sum(cells[name, task_id].startswith("pass ") for task_id in ids)
                passed.append(f"{good} of {len(ids)} {one}")
        lines.append(f"{name} passed {', '.join(passed)} tasks.")
    if len(every) > len(reports):
        lines.append(f"{len(every) - len(reports)} report(s) of the other arm (planner or not) are not in this table.")
    if notes:
        lines += ["", *notes]
    rows = [row for report in every for row in report["results"]]
    lines += ["", f"Total cost: {bench_runner.total_cost_text(rows, total, 3)}"]
    if uncounted:
        lines.append(f"Some calls could not be counted ({uncounted} steps had no usage data), so the cost may be more.")
    elif bad or killed_runs(folder) or any(may_cost_more(r) for r in every):
        lines.append("A run or task was cut off, so some calls may not be counted and the real cost may be higher.")
    if count := bench_runner.lost_summary(rows).get("lost_calls"):
        most = bench_runner.lost_stop(rows).get("lost_call_max_usd")
        lines.append(f"{count} model call(s) may have been billed and returned no usage, so the real cost may be higher"
                     + (f" by up to ${most:.2f}." if most else "."))
    lines += summary_rows(folder, reports, names, planner, tasks)
    return "\n".join(lines) + "\n", ok


# -- the command line -----------------------------------------------------------------------------


def chosen(level: str = "", through: str = "") -> list[dict[str, str]]:
    """The tasks of ``level`` that run through ``through`` ("app" or "desktop"); "" is all."""
    return [t for t in TASKS if level in ("", t["level"])
            and through in ("", "app" if t["id"] in APP_PAGES else "desktop")]


def job_minutes(tasks: Sequence[dict[str, str]], task_timeout: float | None = None, planner: str = "") -> int:
    """Minutes a CI job needs for one model to run ``tasks``, as ``bench_runner.job_minutes`` counts them, each task
    with its own time limit unless ``task_timeout`` is given."""
    setup = bench_runner.job_minutes(0)
    return setup + sum(bench_runner.job_minutes(1, task_timeout or task_seconds(t["id"], planner)) - setup for t in tasks)


def print_tasks(tasks: Sequence[dict[str, str]]) -> None:
    for t in tasks:
        steps, seconds = limits(t["id"])
        where = "app" if t["id"] in APP_PAGES else "desktop"
        print(f"{t['id']:<9} {t['kind']:<13} {t['level']:<7} {where:<8} {steps} steps, {seconds:.0f} s  "
              f"{t['instruction']}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evals.sanity", description=(__doc__ or "").split("\n")[0])
    add_list_flag(parser)
    sub = parser.add_subparsers(dest="command")
    runp = sub.add_parser("run", help="run one model on the fifteen tasks (paid)")
    add_list_flag(runp)
    add_run_flags(runp, SPEC, task_cap_flag=False, limit_help="run only the first N tasks",
                  job_minutes_help="print the CI job timeout in minutes for the chosen tasks and exit (free)")
    runp.set_defaults(max_steps=None, task_timeout=None)  # None: each task's own (its level's)
    runp.add_argument("--total-cost-usd", type=float, help="the cap shared by every model's run into --out")
    runp.add_argument("--osworld-repo", default=os.environ.get("OSWORLD_REPO", ""), help="path to an OSWorld checkout")
    runp.add_argument("--gemini-base-url", default="", type=loopback_url,
                      help="a local stand-in for Gemini (evals.sanity_free); loopback http only")
    runp.add_argument("--out", default=".var/sanity")
    runp.add_argument("--stop-at", type=float, default=0.0,
                      help="start no task that could still run at this time (seconds since 1970); 0 = no limit")
    tablep = sub.add_parser("table", help="print the results of the runs in a folder (free)")
    tablep.add_argument("folder")
    tablep.add_argument("--models", default=",".join(MODELS), help="which of " + ", ".join(MODELS) + " were run")
    tablep.add_argument("--level", default="", help="only the tasks of this level: " + ", ".join(LEVELS))
    tablep.add_argument("--through", default="", choices=("", "app", "desktop"), help="only the tasks run this way")
    tablep.add_argument("--planner", default="", help="the runs with this planner model; none or empty = without one")
    scrubp = sub.add_parser("scrub", help="take model keys out of a folder's text files (free)")
    scrubp.add_argument("folder")
    return parser


def main(argv: list[str] | None = None, *, env_factory: Callable[[Path], Any] = make_env,
         run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
         choose_word: Callable[[Sequence[str]], str] = random.choice) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        return cmd_run(parser, args, env_factory, run, choose_word)
    if args.command == "table":
        names = [n.strip() for n in args.models.split(",") if n.strip()]
        if not names or any(n not in MODELS for n in names):
            parser.error("--models takes " + ", ".join(MODELS))
        if args.level not in ("", *LEVELS):
            parser.error("--level takes " + ", ".join(LEVELS))
        planner = "" if args.planner == "none" else args.planner
        if planner not in ("", *PLANNERS):
            parser.error("--planner takes none or " + ", ".join(PLANNERS))
        text, ok = table(Path(args.folder), names, args.level, args.through, planner)
        print(text, end="")
        try:
            Path(args.folder).mkdir(parents=True, exist_ok=True)
            (Path(args.folder) / "summary.md").write_text(text, encoding="utf-8")
        except OSError as exc:
            print(f"::warning::summary.md was not written: {message_text(exc)}", file=sys.stderr)
        return 0 if ok else 1
    if args.command == "scrub":
        print(f"keys taken out of {scrub(Path(args.folder))} files")
        return 0
    if args.list:
        print_tasks(TASKS)
        return 0
    parser.error("choose run, table or scrub")


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
