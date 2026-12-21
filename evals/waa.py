"""Windows Agent Arena subset (KAN-184): Operon on Microsoft's WAA tasks, scored by WAA's own evaluator.

    python -m evals.waa --list
    python -m evals.waa --waa-repo ~/WindowsAgentArena [--limit 5] [--max-cost-usd 8]

Per task: WAA's ``DesktopEnv`` (from the WAA client container, ``src/win-arena-container/client``) resets the
Windows task VM and sets the task up; Operon (``operon run --desktop --env waa``, thin harness, vision only)
drives that VM from screenshots; then WAA's own evaluator scores the end state. Operon's done-check is not the score.
The task list is fixed in ``evals/waa_subset.json`` (25 tasks, chosen before any run).
It runs inside WAA's client container Python (3.9), so it imports no `operon` package code (only evals.osworld helpers) and uses nothing newer than 3.9.
It needs `httpx` in that Python (WAA's client container has it) and Operon importable by --operon-python.
Costs real credits and needs a running WAA Windows VM: osworld-bench.yml with benchmark=waa starts one on the
OSWorld VM (scripts/waa-vm/waa.sh) and needs Vickey's OK.
Not built yet: ``--videos`` and ``--recordings`` (OSWorld has both), hybrid tools, a batch cell.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from evals.osworld import (
    ANTHROPIC_API_BASE_URL,
    DEFAULT_GEMINI_MODEL,
    DONE_CHECK_MODEL,
    GEMINI_API_BASE_URL,
    GEMINI_LABELS,
    GEMINI_MODELS,
    INTENT_CHECK_MODEL,
    MODEL_LABELS,
    PLANNER_MODEL,
    checkout_commit,
    checkout_version,
    error_result,
    failure_cause,
    find_run_since,
    job_minutes,
    operon_model_id,
    parse_run_id,
    run_cost,
    run_done_checks,
    run_failure,
    run_loop_flag,
    run_state,
    run_usage_gaps,
    summarize,
    wait_for_desktop,
    write_task_log,
)

SUBSET_FILE = Path(__file__).with_name("waa_subset.json")
# WAA's default emulator address, and the port of the server inside the Windows VM.
DEFAULT_EMULATOR_IP = "20.20.20.21"
SERVER_PORT = 5000
# WAA's own runner evaluates at once, but evaluate reads files the apps may still be writing, so wait first.
EVALUATE_SETTLE_S = 5.0
# Smallest PNG that counts as a drawn Windows desktop. NOT measured on WAA: a conservative guess (a blank
# first frame is tiny, a drawn 1920x1200 desktop is far larger); measure it on the first real run.
DESKTOP_MIN_BYTES = 30_000


def load_subset(path: Path = SUBSET_FILE) -> list[dict[str, str]]:
    return json.loads(path.read_text(encoding="utf-8"))["tasks"]


def client_dir(repo: Path) -> Path:
    return repo / "src" / "win-arena-container" / "client"


def task_config(repo: Path, task: dict[str, str]) -> dict[str, Any]:
    path = client_dir(repo) / "evaluation_examples_windows" / "examples" / task["domain"] / f"{task['id']}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def server_url(emulator_ip: str) -> str:
    return f"http://{emulator_ip}:{SERVER_PORT}"


def operon_command(instruction: str, max_steps: int, python: str | None = None) -> list[str]:
    return [python or sys.executable, "-m", "operon.cli", "run", "--desktop", "--env", "waa",
            "--mode", "auto", "--max-steps", str(max_steps), instruction]


def waa_env(url: str, runs_root: str | None = None, model: str = "", done_check: bool = False,
            gemini_model: str = "") -> dict[str, str]:
    """The environment of one ``operon run``. Every model setting is set, never inherited (KAN-361, KAN-373).
    WAA is vision only for now: tools, structure and file roots are off."""
    env = {**os.environ, **({"OPERON_RUNS_ROOT": runs_root} if runs_root else {}),
           "OPERON_ENVIRONMENT": "waa", "OPERON_WAA_URL": url, "OPERON_AUTO_CONFIRM": "on",
           "PYTHONUNBUFFERED": "1", "OPERON_DESKTOP_PLATFORM": "windows"}
    env["OPERON_DESKTOP_MODEL"] = gemini_model or DEFAULT_GEMINI_MODEL
    env["GEMINI_MODEL"] = gemini_model or DEFAULT_GEMINI_MODEL
    env["OPERON_DONE_CHECK_MODEL"] = DONE_CHECK_MODEL
    env["OPERON_PLANNER_MODEL"] = PLANNER_MODEL
    env["OPERON_INTENT_CHECK"] = "off"  # KAN-407: set either way, never inherited
    env["OPERON_INTENT_CHECK_MODEL"] = INTENT_CHECK_MODEL
    env["OPERON_DESKTOP_BACKEND"] = "model" if model else "computer_use"
    env["OPERON_MODEL_PROFILE"] = model
    # The registry file and the endpoints the model keys go to are model settings too (KAN-401).
    env["OPERON_MODEL_REGISTRY"] = ""
    env["GEMINI_API_BASE_URL"] = GEMINI_API_BASE_URL
    env["ANTHROPIC_API_BASE_URL"] = ANTHROPIC_API_BASE_URL
    env["OPENAI_API_BASE_URL"] = ""
    env["OPERON_DONE_CHECK"] = "on" if done_check else "off"
    env["OPERON_TOOLS"] = "off"
    env["OPERON_STRUCTURE"] = "off"
    env["OPERON_ALLOWED_FILE_ROOTS"] = ""
    return env


def run_one(env: Any, task: dict[str, str], config: dict[str, Any], *, url: str, max_steps: int, timeout_s: float,
            python: str | None = None, runs_root: str | None = None, settle_s: float = EVALUATE_SETTLE_S,
            logs_dir: str | None = None, model: str = "", done_check: bool = False, gemini_model: str = "",
            run: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> dict[str, Any]:
    """One task. An ``Exception`` in reset, Operon or evaluate is recorded as an error result (score 0, the
    cost and run id so far kept); ``BaseException`` (Ctrl+C) still propagates."""
    started = time.monotonic()
    wall_started = time.time()
    phase = "reset"
    run_id, note, error = None, "", None
    out_text, err_text = "", ""
    timed_out, ran, score = False, False, 0.0
    log = None
    try:
        if env.reset(task_config=config) is None:
            raise RuntimeError("WAA reset returned no observation")
        wait_for_desktop(url, min_bytes=DESKTOP_MIN_BYTES)
        phase = "operon"
        try:
            ran = True
            done = run(operon_command(task["instruction"], max_steps, python),
                       env=waa_env(url, runs_root, model, done_check, gemini_model),
                       capture_output=True, text=True, timeout=timeout_s, check=False)
            out_text, err_text = done.stdout or "", done.stderr or ""
            run_id = parse_run_id(out_text + err_text)
            note = f"operon exit {done.returncode}"
        except subprocess.TimeoutExpired as exc:
            partial = [(x.decode("utf-8", "replace") if isinstance(x, bytes) else x or "")
                       for x in (exc.stdout, exc.stderr)]
            out_text, err_text = partial
            run_id = parse_run_id("".join(partial))
            timed_out = True
            note = f"operon timed out after {timeout_s:.0f}s"
        log = write_task_log(logs_dir, task["id"], note, out_text, err_text)
        run_id = run_id or find_run_since(runs_root, wall_started)
        phase = "evaluate"
        time.sleep(settle_s)
        score = float(env.evaluate())  # WAA's evaluator decides
    except Exception as exc:  # one task's failure must not stop the others
        error = f"{type(exc).__name__}: {exc}"[:300]
        note = f"{phase} error: {error}"
        score = 0.0
        if ran and not log:
            log = write_task_log(logs_dir, task["id"], note, out_text, err_text)
    if ran:
        run_id = run_id or find_run_since(runs_root, wall_started)
    run_status, stop_reason = run_state(run_id, runs_root)
    state_cause, state_detail = run_failure(run_id, runs_root)
    passed = score >= 1.0 and not error
    cause = failure_cause(passed=passed, bench_error=bool(error) and not state_cause, timed_out=timed_out,
                          run_status=run_status, stop_reason=stop_reason, state_cause=state_cause)
    status = "error" if error else "passed" if score >= 1.0 else "timed_out" if timed_out else "failed"
    return {"domain": task["domain"], "id": task["id"], "score": score, "passed": passed,
            "run_id": run_id, "cost_usd": round(run_cost(run_id, runs_root), 4),
            "seconds": round(time.monotonic() - started),
            "note": note, "log": log, "status": status, "stop_reason": stop_reason, "run_status": run_status,
            "error": error or (None if passed else state_detail), "failure_cause": cause,
            **run_usage_gaps(run_id, runs_root), "done_checks": run_done_checks(run_id, runs_root),
            "loop_flag": run_loop_flag(run_id, runs_root)}


def make_env(repo: Path, emulator_ip: str = DEFAULT_EMULATOR_IP):  # pragma: no cover - needs WAA and a VM
    sys.path.insert(0, str(client_dir(repo)))
    from desktop_env.envs.desktop_env import DesktopEnv
    return DesktopEnv(action_space="pyautogui", screen_size=(1920, 1200), headless=True,
                      require_a11y_tree=False, emulator_ip=emulator_ip, a11y_backend="uia")


def _version() -> str | None:
    try:
        return checkout_version()
    except ImportError:  # tomllib is 3.11+; WAA's container runs 3.9
        return None


def main(argv: list[str] | None = None, *, env_factory: Callable[[Path, str], Any] = make_env,
         run: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> int:
    parser = argparse.ArgumentParser(prog="evals.waa", description=__doc__.split("\n")[0])
    parser.add_argument("--list", action="store_true", help="print the fixed task list and exit (free)")
    parser.add_argument("--waa-repo", default=os.environ.get("WAA_REPO", ""), help="path to a WindowsAgentArena checkout")
    parser.add_argument("--emulator-ip", default=DEFAULT_EMULATOR_IP, help="address of the WAA Windows VM")
    parser.add_argument("--limit", type=int, default=0, help="run only the first N tasks")
    parser.add_argument("--only", default="", help="run only the task whose id starts with this")
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--task-timeout", type=float, default=1500.0, help="seconds per task")
    parser.add_argument("--max-cost-usd", type=float, default=8.0, help="stop starting tasks past this spend")
    parser.add_argument("--operon-python", default=sys.executable,
                        help="Python that has Operon installed (3.14); default: this one")
    parser.add_argument("--model", default="", help="registry model profile (" + ", ".join(MODEL_LABELS)
                        + "); empty = Gemini. Spends that provider's credits: needs Vickey's OK")
    parser.add_argument("--gemini-model", default="", help="Gemini model for a run without --model ("
                        + ", ".join(GEMINI_MODELS) + "); empty = Operon's default")
    parser.add_argument("--done-check", choices=("on", "off"), default="off",
                        help="OPERON_DONE_CHECK: one independent check of the model's done (KAN-208)")
    parser.add_argument("--job-minutes", action="store_true",
                        help="print a job timeout in minutes for the chosen tasks and exit (free)")
    parser.add_argument("--out", default=".var/bench")
    args = parser.parse_args(argv)
    tasks = load_subset()
    suite_size = len(tasks)
    if args.only:
        tasks = [t for t in tasks if t["id"].startswith(args.only)]
    if args.limit:
        tasks = tasks[: args.limit]
    if args.list:
        for t in tasks:
            print(f"{t['domain']:<20} {t['id']}  {t['instruction'][:80]}")
        return 0
    if args.job_minutes:
        print(job_minutes(len(tasks), args.task_timeout))
        return 0
    if args.model and args.model not in MODEL_LABELS:
        parser.error(f"--model must be one of: {', '.join(MODEL_LABELS)} (or empty for Gemini). Nothing ran.")
    if args.gemini_model and args.gemini_model not in GEMINI_MODELS:
        parser.error(f"--gemini-model must be one of: {', '.join(GEMINI_MODELS)}. Nothing ran.")
    if args.gemini_model and args.model:
        parser.error(f"--gemini-model is for Gemini runs; --model {args.model} does not read it. Drop one. Nothing ran.")
    if not args.waa_repo:
        parser.error("--waa-repo (or $WAA_REPO) is required to run. Nothing ran.")
    if importlib.util.find_spec("httpx") is None:
        parser.error("httpx is not installed in this Python (run this inside WAA's client container). Nothing ran.")
    try:
        probe = run([args.operon_python, "-c", "import operon"], capture_output=True, text=True, timeout=60, check=False)
        importable = probe.returncode == 0
    except (OSError, ValueError, subprocess.SubprocessError):
        importable = False
    if not importable:
        parser.error(f"Operon is not importable by --operon-python ({args.operon_python}). Nothing ran.")
    repo = Path(args.waa_repo).expanduser()
    done_check = args.done_check == "on"
    url = server_url(args.emulator_ip)
    model_id = None if args.model else operon_model_id(
        args.operon_python, waa_env(url, None, args.model, done_check, args.gemini_model), run)
    if model_id is None and not args.model:
        print("::warning::Could not read the model id from the Operon interpreter; "
              "the dashboard will show the default model.")
    git_sha = checkout_commit()
    env = env_factory(repo, args.emulator_ip)
    results: list[dict[str, Any]] = []
    spent = 0.0
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"waa-{time.strftime('%Y%m%dT%H%M%S')}.json"
    started_at = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    planned = len(tasks)
    stopped: dict[str, Any] | None = None

    def save(complete: bool = False) -> dict[str, Any]:
        report = {"benchmark": "windows-agent-arena-subset", "harness": "thin", "auto_confirm": True,
                  "started_at": started_at, "git_sha": git_sha, "version": _version(),
                  "model": args.model, "model_id": model_id, "done_check": done_check,
                  "label": f"{MODEL_LABELS.get(args.model) or GEMINI_LABELS.get(args.gemini_model, 'Gemini')}"
                           " · Windows Agent Arena" + (" · done check" if done_check else ""),
                  "summary": summarize(results), "results": results,
                  "tasks_planned": planned, "suite_size": suite_size, "complete": complete, "budget_stop": stopped}
        target.write_text(json.dumps(report, indent=1), encoding="utf-8")
        return report

    finished = False
    try:
        for task in tasks:
            if args.max_cost_usd and spent >= args.max_cost_usd:
                print(f"cost cap ${args.max_cost_usd} reached; stopping before {task['id']}")
                stopped = {"limit_usd": args.max_cost_usd, "spent_usd": round(spent, 6), "tasks_run": len(results),
                           "tasks_planned": planned}
                break
            started = time.monotonic()
            try:
                result = run_one(env, task, task_config(repo, task), url=url, max_steps=args.max_steps,
                                 timeout_s=args.task_timeout, python=args.operon_python,
                                 runs_root=str(out / "waa-runs"), logs_dir=str(out / "waa-logs"),
                                 model=args.model, done_check=done_check, gemini_model=args.gemini_model, run=run)
            except Exception as exc:  # keep going with the next task
                error = f"{type(exc).__name__}: {exc}"[:300]
                result = error_result(task, f"setup error: {error}", error, seconds=round(time.monotonic() - started))
            if result.get("error"):
                print(f"::warning::task {task['id']} errored: {result['error']}", flush=True)
            spent += result["cost_usd"]
            results.append(result)
            save()
            label = ("ERROR" if result.get("status") == "error" else "TIMEOUT" if result.get("status") == "timed_out"
                     else "PASS" if result["passed"] else "fail")
            print(f"{label} {task['domain']} {task['id'][:8]} ${result['cost_usd']:.3f} {result['seconds']}s")
        finished = True
    finally:
        save(complete=finished)
        close = getattr(env, "close", None)
        if close:
            close()
    print(json.dumps(summarize(results), indent=1), f"\nreport: {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
