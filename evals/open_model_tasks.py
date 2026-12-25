"""GUI-Owl 1.5 2B does the five sanity tasks on a free GitHub runner (KAN-527 step 2; Vickey, 2026-12-24).

    python -m evals.open_model_tasks serve --dir MODELS
    python -m evals.open_model_tasks run --round 1 --dir MODELS --out DIR --osworld-repo ~/OSWorld
    python -m evals.open_model_tasks table DIR

A free trial, not a benchmark, a score or a decision to use open models. ``serve`` starts llama.cpp on 127.0.0.1 (the
model files come from ``evals.open_model_speed``). ``run`` does the tasks of ``evals.sanity`` once: the real
``operon run --desktop --env osworld`` with a one-profile model registry pointing at that server and a fake Gemini key,
so nothing paid is called. It runs in OSWorld's Python, so it imports no ``operon`` and nothing third-party at module
level. ``run`` exits 0 when the round was measured, even if every task failed; 1 when the setup stopped a task from
being measured.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from evals import bench_runner
from evals import open_model_speed as speed
from evals import sanity as s
from evals.osworld import make_env

MODEL = "gui-owl-1.5-2b"
TITLE = "GUI-Owl 1.5 2B"
MAX_PIXELS = 1280 * 720  # the picture size step 1 found fast enough
# 15 steps at about 50 to 70 s each.
TASK_TIMEOUT_S = 1200.0
FAKE_KEY = "fake-test-key"
SPEC = replace(s.SPEC, prog="open-model-tasks", benchmark="operon-open-model-tasks",
               title="Open model on the sanity tasks")
# What `operon run` prints when it must ask a person and there is none; it then stops the run itself.
PAUSED = "Waiting for you, but there is no terminal to ask:"
RATIONALE_CHARS = 200
Run = Callable[..., subprocess.CompletedProcess]


def registry_profile() -> dict[str, Any]:
    """Our one profile: the shipped qwen3-vl-32b one (same model family), at this server and picture size, no price.
    A test compares the two field by field."""
    return {"adapter": "openai_compat", "parser": "neutral_tools", "model": MODEL,
            "base_url": f"http://127.0.0.1:{speed.PORT}/v1", "coords": "relative_1000",
            "image": {"resize": "smart", "factor": 32, "max_pixels": MAX_PIXELS}, "history_screens": 3,
            "environments": ["desktop"], "notes": "Free trial (KAN-527): llama.cpp on this machine."}


def write_registry(folder: Path) -> Path:
    """The registry file for ``OPERON_MODEL_REGISTRY`` (JSON, which is YAML too)."""
    folder.mkdir(parents=True, exist_ok=True)
    path = (folder / "registry.yaml").resolve()
    path.write_text(json.dumps({MODEL: registry_profile()}, indent=2) + "\n", encoding="utf-8")
    return path


def operon_env(url: str, runs_root: str | None, registry: Path) -> dict[str, str]:
    """The environment of one ``operon run``: the sanity test's, with our model and no real key."""
    return bench_runner.desktop_env(SPEC, url, runs_root, MODEL, registry=str(registry), extra={
        "OPERON_PLANNER": "off", "GEMINI_API_KEY": FAKE_KEY, "ANTHROPIC_API_KEY": "", "OPENAI_API_KEY": "",
        "OPENWEIGHT_API_KEY": ""})


# -- the model server -----------------------------------------------------------------------------


class Server:
    """llama-server in Docker, started again at most once in a round."""

    def __init__(self, folder: Path, *, docker: Run = subprocess.run, ready: Callable[[str], bool] = speed.healthy,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep) -> None:
        self.folder, self.docker, self.ready = folder, docker, ready
        self.clock, self.sleep = clock, sleep
        self.restarted = False

    def start(self) -> float:
        """Start it with the prompt cache on and wait until the model is loaded; returns the seconds it took."""
        self.docker(["docker", "rm", "-f", speed.SERVER], capture_output=True, text=True, check=False, timeout=120)
        started = self.clock()
        speed._docker(self.docker, speed.server_args(self.folder, MODEL, cache=True))
        loaded = speed.wait_until_loaded(run=self.docker, ready=self.ready, clock=self.clock, sleep=self.sleep,
                                         started=started)
        if loaded is None:
            raise speed.CannotMeasure("llama-server ran out of memory while loading")
        return loaded

    def down(self) -> str | None:
        """None while it runs, else how it stopped."""
        try:
            state = speed.server_state(self.docker)
        except (speed.CannotMeasure, ValueError, OSError, subprocess.SubprocessError):
            return "llama-server is gone"
        if state["running"]:
            return None
        return "llama-server ran out of memory" if state["oom"] else f"llama-server stopped (exit {state['exit_code']})"

    def last_lines(self) -> str:
        """The end of the server's log: artifacts cannot be read everywhere, so it goes to the job log."""
        try:
            done = self.docker(["docker", "logs", "--tail", "30", speed.SERVER], capture_output=True, text=True,
                               check=False, timeout=60)
        except (OSError, subprocess.SubprocessError):
            return ""
        return (done.stdout or "") + (done.stderr or "")

    def ensure(self) -> None:
        why = self.down()
        if why is None:
            return
        if self.restarted:
            raise speed.CannotMeasure(f"{why} again; not restarted a second time")
        self.restarted = True
        print(f"::warning::{why}; starting it again", flush=True)
        self.start()


# -- one task -------------------------------------------------------------------------------------


def read_trace(run_dir: Path) -> tuple[list[str], list[float]]:
    """One line per step of the run (what the model did and said) and the seconds each step took."""
    try:
        lines = (run_dir / "run.jsonl").read_text(encoding="utf-8").split("\n")
    except OSError:
        return [], []
    steps: list[str] = []
    seconds: list[float] = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        number = row.get("step_index")
        if row.get("record_type") == "pre_step_failure":
            steps.append(f"{number}. no action: {s._clean(str(row.get('error_message')))[:RATIONALE_CHARS]}")
            continue
        executed = row.get("executed_action")
        if row.get("record_type") or not executed:
            continue
        action = executed.get("action") or {}
        where = f" at ({action['x']}, {action['y']})" if action.get("x") is not None else ""
        failed = "" if executed.get("success") else " (failed)"
        # The typed text, pressed key or final answer: a tool call often comes with no words.
        given = " ".join(str(action[k]) for k in ("text", "key") if action.get(k))
        typed = f" {s._clean(given)[:RATIONALE_CHARS]!r}" if given else ""
        took = row.get("step_latency_ms")
        if isinstance(took, (int, float)):
            seconds.append(round(took / 1000, 1))
        said = str((row.get("policy_decision") or {}).get("rationale") or "")
        steps.append(f"{number}. {action.get('action_type')}{where}{typed}{failed}: {s._clean(said)[:RATIONALE_CHARS]}")
    return steps, seconds


def paused_for_a_person(log: Path) -> str | None:
    """Why Operon stopped to ask a person, from the task log; None when it did not."""
    try:
        text = log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return next((line.split(PAUSED, 1)[1].strip() for line in text.splitlines() if PAUSED in line), None)


def judge(row: dict[str, Any], down: str | None, paused: str | None) -> tuple[str, str]:
    """``(verdict, why)`` of a task that did not pass; the verdict is "setup", "model" or "not clear"."""
    if down:
        return "setup", down
    if paused is not None:
        # The run is saved as cancelled, which would read as the setup's fault; the model's own actions led here.
        return "not clear", f"Operon paused to ask a person, and there is none: {paused}"
    detail = str(row.get("error") or "")
    reason = detail or str(row.get("failure_cause") or row.get("stop_reason") or row.get("note") or "no reason saved")
    if row.get("failure_cause") == "api_error" and "request failed" in detail:
        return "not clear", f"the model server is up but gave no answer (most likely too slow): {reason}"
    return s.classify(row), reason


# -- the commands ---------------------------------------------------------------------------------


def cmd_run(args: argparse.Namespace, env_factory: Callable[[Path], Any], run: Run, server: Server,
            choose_word: Callable[[Sequence[str]], str]) -> int:
    folder = Path(args.out) / f"round-{args.round}"
    registry = write_registry(folder)
    repo = Path(args.osworld_repo).expanduser()

    def make() -> s.SanityEnv:
        return s.SanityEnv(env_factory(repo), choose_word=choose_word)

    def run_task(env: s.SanityEnv, task: dict[str, str], *, runs_root: str, logs_dir: str) -> dict[str, Any]:
        server.ensure()
        env.runs_root = runs_root
        row = bench_runner.run_one(
            SPEC, env, task, {"id": task["id"]}, url=lambda: env.url,
            task_env=lambda url: operon_env(url, runs_root, registry),
            max_steps=s.MAX_STEPS, timeout_s=args.task_timeout, python=args.operon_python, runs_root=runs_root,
            settle_s=s.SETTLE_S, logs_dir=logs_dir, run=run)
        down = server.down()
        row["server"] = down or "running"
        if down:
            print(server.last_lines())
        run_id = row.get("run_id")
        row["steps"], row["step_seconds"] = read_trace(Path(runs_root) / run_id) if run_id else ([], [])
        log = Path(logs_dir) / f"{task['id']}.log"
        if not row["passed"]:
            row["verdict"], row["why"] = judge(row, down, paused_for_a_person(log))
        print(f"-- {task['id']}: {'pass' if row['passed'] else row['verdict']}; {row['server']}")
        for line in row["steps"] or [s._clean(s.last_log_line(log) or str(row.get("note")))]:
            print(f"  {line}")
        sys.stdout.flush()
        return row

    args.out = str(folder)
    bench_runner.run_suite(SPEC, args, s.TASKS, suite_size=len(s.TASKS), model_id=MODEL, env_factory=make,
                           run_task=run_task, name=TITLE)
    rows = [row for report in load_reports(folder) for row in report["results"]]
    unmeasured = [row["id"] for row in rows if not row["passed"] and verdict_of(row)[0] == "setup"]
    if unmeasured or len(rows) < len(s.TASKS):
        print(f"::error::could not measure: {', '.join(unmeasured) or 'not every task has a result'}")
        return 1
    return 0


def verdict_of(row: dict[str, Any]) -> tuple[str, str]:
    """A saved row's verdict; a task that raised before it was judged (``error_result``) has none yet."""
    if "verdict" in row:
        return row["verdict"], row["why"]
    return judge(row, None, None)


def load_reports(folder: Path) -> list[dict[str, Any]]:
    """The reports under ``folder``, each with its round (from its ``round-N`` folder); unreadable ones are skipped."""
    reports = []
    for path in sorted(folder.rglob(f"{SPEC.prog}-*.json"), key=lambda p: (p.name, str(p))):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            number = int(path.parent.name.removeprefix("round-"))
            if not isinstance(report["results"], list):
                raise ValueError("no results")
        except (OSError, ValueError, KeyError, TypeError):
            print(f"warning: unreadable report: {path.name}", file=sys.stderr)
            continue
        reports.append({**report, "round": number})
    return reports


def table(folder: Path) -> str | None:
    """The markdown table of every round found, or None when there is none."""
    rounds: dict[int, dict[str, dict[str, Any]]] = {}
    for report in load_reports(folder):
        rounds.setdefault(report["round"], {}).update({row["id"]: row for row in report["results"]})
    if not rounds:
        return None
    numbers = sorted(rounds)
    notes: list[str] = []
    lines = [f"## {TITLE} on the five sanity tasks (a free trial, not a score)", "",
             "| task | " + " | ".join(f"round {n}" for n in numbers) + " |", "|---" * (len(numbers) + 1) + "|"]
    for task in s.TASKS:
        cells = []
        for n in numbers:
            row = rounds[n].get(task["id"])
            if row is None:
                cells.append("missing (setup)")
                notes.append(f"- round {n} {task['id']}: there is no result")
                continue
            what = "pass"
            if not row["passed"]:
                verdict, why = verdict_of(row)
                what = f"FAIL ({verdict})"
                notes.append(f"- round {n} {task['id']}: {what}: {s._clean(why)}")
            cells.append(f"{what}, {row.get('seconds') or 0}s, {len(row.get('steps') or [])} steps")
        lines.append(f"| {task['id']} | " + " | ".join(cells) + " |")
    if notes:
        lines += ["", *notes]
    passed = ", ".join(f"{sum(bool(r['passed']) for r in rounds[n].values())} of {len(s.TASKS)}" for n in numbers)
    seconds = [x for rows in rounds.values() for row in rows.values() for x in row.get("step_seconds") or []]
    median = f"{statistics.median(seconds):.1f}" if seconds else "-"
    lines += ["", f"Passed: {passed}", f"Median seconds per step: {median}",
              "Cost: $0 (the model ran on this runner; no paid service was called)"]
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evals.open_model_tasks", description=(__doc__ or "").split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="start the model server and wait until the model is loaded")
    runp = commands.add_parser("run", help="do the five tasks once")
    for sub in (serve, runp):
        sub.add_argument("--dir", required=True, type=Path, help="folder of the model files")
    runp.add_argument("--round", required=True, type=int)
    runp.add_argument("--out", required=True)
    runp.add_argument("--osworld-repo", default=os.environ.get("OSWORLD_REPO", ""), required=False)
    runp.add_argument("--operon-python", default=sys.executable, help="Python that has Operon installed (3.14)")
    runp.add_argument("--task-timeout", type=float, default=TASK_TIMEOUT_S, help="seconds per task")
    # What bench_runner.run_suite reads. No cost cap: the model is free.
    runp.set_defaults(max_cost_usd=0.0, done_check="off", model=MODEL, gemini_model="")
    tablep = commands.add_parser("table", help="print the results of the rounds in a folder")
    tablep.add_argument("folder", type=Path)
    return parser


def main(argv: list[str] | None = None, *, env_factory: Callable[[Path], Any] = make_env, run: Run = subprocess.run,
         docker: Run = subprocess.run, ready: Callable[[str], bool] = speed.healthy,
         choose_word: Callable[[Sequence[str]], str] = random.choice) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "table":
        text = table(args.folder)
        if text is None:
            print("::error::no report to show")
            return 1
        print(text, end="")
        if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(summary, "a", encoding="utf-8") as stream:
                stream.write(text + "\n")
        return 0
    if args.command == "run" and not args.osworld_repo:
        parser.error("--osworld-repo (or $OSWORLD_REPO) is required to run")
    server = Server(args.dir, docker=docker, ready=ready)
    try:
        if args.command == "serve":
            print(f"llama-server is ready: {TITLE} loaded in {server.start()} s")
            return 0
        return cmd_run(args, env_factory, run, server, choose_word)
    except (speed.CannotMeasure, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"::error::could not measure: {exc}")
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
