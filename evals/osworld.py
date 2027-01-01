"""OSWorld-Verified subset (KAN-169): Operon on OSWorld's own tasks, scored by OSWorld.

    python -m evals.osworld --list
    python -m evals.osworld --osworld-repo ~/OSWorld [--limit 5] [--max-cost-usd 8]

Per task: OSWorld's ``DesktopEnv`` boots the Ubuntu task VM and sets the task up; Operon
(``operon run --desktop --env osworld``, thin harness) drives that VM from screenshots;
then OSWorld's own evaluator scores the end state. Operon's done-check is not the score.
``--hybrid on`` (KAN-276, off by default, Gemini only for now) also gives the model screen structure, file
and shell tools on the task VM and ``http_get`` from the runner; it needs the OSWorld tool runner from KAN-273
and stops before any task VM boots without it.
Two more switches, off by default (KAN-516): ``--running-plan on`` has the screen model keep its own plan, and
``--planner <Claude model>`` puts a planner model over the screen model (it spends Anthropic credits and needs
``ANTHROPIC_API_KEY``). Not both.
``--done-proof on`` (KAN-541, off by default) turns on Operon's free proof check of the model's done. It adds no model
call of its own, but a done it sends back costs more steps.
The task list is fixed in ``evals/osworld_subset.json`` (chosen before any run).
Costs real credits: it is started by hand and needs Vickey's OK.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from evals import bench_runner
from evals.bench_runner import (
    DEFAULT_GEMINI_MODEL,
    BenchSpec,
    add_list_flag,
    add_run_flags,
    check_model_flags,
    cut_text,
    desktop_env,
    message_text,
    pick_tasks,
    planning_settings,
    read_model_id,
    run_suite,
)

SUBSET_FILE = Path(__file__).with_name("osworld_subset.json")
# OSWorld's own runner waits 20 s before evaluating (lib_run_single.py): Chrome saves preference
# changes to disk with a delay, and file-based checkers read the stale value if we score at once.
EVALUATE_SETTLE_S = 20.0
SPEC = BenchSpec(prog="osworld", benchmark="osworld-verified-subset", title="OSWorld", environment="osworld",
                 url_var="OPERON_OSWORLD_URL", platform="linux", desktop_min_bytes=200_000,
                 hybrid=True, none_reset_is_error=False, planning=True, exact_task=True,
                 client_password="password")  # public: the docker image's login in OSWorld's README at 61d031b
# KAN-276: the file guard judges a file tool's path on the runner and, for a path the task does not name, waits for a
# person, which auto mode never answers, so the first file call would end the task. The files are the task VM's, so a
# hybrid run allows the home folders and /tmp as the VM spells them, and "~", which the guard reads a relative path
# against (the runner's home, /home/runner, as deep as the VM's /home/user, so both sides judge a path the same).
# Every other path, such as /etc, still waits. The VM is thrown away after each task.
HYBRID_FILE_ROOTS = ("/home", "/tmp", "~")
# KAN-276: the modules that send file and shell tools, and screen structure, to the task VM (KAN-273).
HYBRID_MODULES = ("operon.environments.osworld_tools", "operon.environments.osworld_structure")


def load_subset(path: Path = SUBSET_FILE) -> list[dict[str, str]]:
    return json.loads(path.read_text(encoding="utf-8"))["tasks"]


def task_config(repo: Path, task: dict[str, str]) -> dict[str, Any]:
    path = repo / "evaluation_examples" / "examples" / task["domain"] / f"{task['id']}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def operon_env(server_url: str, runs_root: str | None = None, model: str = "", done_check: bool = False,
               hybrid: bool = False, gemini_model: str = "", running_plan: bool = False,
               planner: str = "", done_proof: bool = False, exact_task: bool = False) -> dict[str, str]:
    """The environment of one ``operon run`` (``bench_runner.benchmark_env``). ``hybrid`` turns on the structure
    tools and the file and shell tools (KAN-276); ``running_plan`` the screen model's own plan, and ``planner`` (a
    Claude model id) the planner model over it (KAN-516). ``done_proof`` turns on the free proof check (KAN-541),
    ``exact_task`` the do-exactly-the-task line (KAN-671)."""
    extra: dict[str, str] = {}
    if hybrid:
        extra |= {"OPERON_TOOLS": "all", "OPERON_STRUCTURE": "on",
                  "OPERON_ALLOWED_FILE_ROOTS": ",".join(HYBRID_FILE_ROOTS)}
    extra |= planning_settings(running_plan, planner, done_proof)
    if exact_task:
        extra["OPERON_EXACT_TASK"] = "on"
    return desktop_env(SPEC, server_url, runs_root, model, done_check, gemini_model, extra)


def run_one(env: Any, task: dict[str, str], config: dict[str, Any], *, max_steps: int, timeout_s: float,
            python: str | None = None, runs_root: str | None = None, settle_s: float = EVALUATE_SETTLE_S,
            logs_dir: str | None = None, model: str = "", done_check: bool = False, hybrid: bool = False,
            gemini_model: str = "", running_plan: bool = False, planner: str = "",
            run: Callable[..., subprocess.CompletedProcess] = subprocess.run, cap_usd: float = 0.0,
            done_proof: bool = False, exact_task: bool = False) -> dict[str, Any]:
    """One task (``bench_runner.run_one``); the VM's address is known after the reset."""
    return bench_runner.run_one(
        SPEC, env, task, config, url=lambda: f"http://{env.vm_ip}:{env.server_port}",
        task_env=lambda url: operon_env(url, runs_root, model, done_check, hybrid, gemini_model, running_plan, planner,
                                        done_proof, exact_task),
        max_steps=max_steps, timeout_s=timeout_s, python=python, runs_root=runs_root, settle_s=settle_s,
        logs_dir=logs_dir, run=run, cap_usd=cap_usd)


def save_task_videos(results: list[dict[str, Any]], out: Path, python: str,
                     run: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> int:
    """One captioned MP4 per finished task (KAN-185): ``<out>/videos/<id prefix>-<pass|fail|cut-off>.mp4``.

    Rendered by ``python -m evals.run_video`` under ``python`` (the venv that runs ``operon run``,
    which has OpenCV), since this script's own venv may not. Never raises."""
    runs_root = out / "osworld-runs"
    repo_root = Path(__file__).resolve().parent.parent
    made = 0
    for r in results:
        short = str(r.get("id", ""))[:8]
        try:
            run_dir = runs_root / str(r.get("run_id") or "")
            if not r.get("run_id") or not run_dir.is_dir():
                continue
            verdict = "cut-off" if r.get("cut_off") else "pass" if r.get("passed") else "fail"
            (out / "videos").mkdir(parents=True, exist_ok=True)
            target = out / "videos" / f"{short}-{verdict}.mp4"
            cmd = [python, "-m", "evals.run_video", "--run", str(run_dir.resolve()), "--out", str(target.resolve()),
                   "--task", f"{r.get('domain', '')}: {short}", "--verdict", verdict]
            done = run(cmd, cwd=str(repo_root), capture_output=True, text=True, timeout=300)
            if done.returncode == 0:
                made += 1
                continue
            why = cut_text((done.stderr or done.stdout or "").strip(), 200, tail=True)
        except Exception as exc:
            why = message_text(exc)
        try:
            target.unlink(missing_ok=True)  # never leave a truncated MP4 to be uploaded
        except Exception:
            pass
        print(f"::warning::no video for {short}: {why}", flush=True)
    return made


def save_recordings(results: list[dict[str, Any]], out: Path, python: str,
                    run: Callable[..., subprocess.CompletedProcess] = subprocess.run, *,
                    git_sha: str | None = None, done_check: bool = False) -> int:
    """One replayable recording per finished task (KAN-249): ``<out>/recordings/osw_<id prefix>.json``.

    Made by ``python -m evals.replay record`` under ``python`` (the Operon venv, so this venv never imports Operon),
    then given an ``osworld`` block (domain, id, score, passed, git sha) that ``evals.osworld_free`` reads to replay
    the task on a free desktop. Never raises; a run that cannot be recorded (a hybrid run, a full-harness run) is
    logged and skipped, as is a task cut off mid-run (``cut_off``: it has no score). A done-check run is skipped whole: the recording holds only the computer-use answers, so
    its replay would call the real done checker (KAN-249)."""
    if done_check:
        return 0
    runs_root = out / "osworld-runs"
    repo_root = Path(__file__).resolve().parent.parent
    made = 0
    for r in results:
        short = str(r.get("id", ""))[:8]
        try:
            run_dir = runs_root / str(r.get("run_id") or "")
            if r.get("cut_off") or not r.get("run_id") or not run_dir.is_dir():
                continue
            cmd = [python, "-m", "evals.replay", "record", str(run_dir.resolve()), "--task", f"osw_{short}",
                   "--mode", "desktop"]
            done = run(cmd, cwd=str(repo_root), capture_output=True, text=True, timeout=300)
            if done.returncode != 0:
                raise RuntimeError(cut_text((done.stderr or done.stdout or "").strip(), 200, tail=True) or f"exit {done.returncode}")
            recording = json.loads(done.stdout)
            recording["osworld"] = {"domain": r.get("domain"), "id": r.get("id"), "score": r.get("score"),
                                    "passed": bool(r.get("passed")), "git_sha": git_sha}
            (out / "recordings").mkdir(parents=True, exist_ok=True)
            (out / "recordings" / f"osw_{short}.json").write_text(json.dumps(recording, indent=2) + "\n",
                                                                   encoding="utf-8")
            made += 1
        except Exception as exc:  # a recording is a bonus; the report stands
            print(f"::warning::no recording for {short}: {cut_text(str(exc), 200)}", flush=True)
    return made


def hybrid_tools_ready(python: str, run: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> bool:
    """True when Operon's Python has the OSWorld tool runner (KAN-273). Without it, Operon's environment check
    refuses ``OPERON_TOOLS=all`` for osworld, so every task would fail; checking first stops before any task VM
    boots. Free: one import, no VM, no model."""
    try:
        done = run([python, "-c", "import " + ", ".join(HYBRID_MODULES)], capture_output=True, text=True,
                   timeout=120, check=False)
    except Exception:  # any failure means not ready
        return False
    return done.returncode == 0


def make_env(repo: Path):  # pragma: no cover - needs OSWorld and a VM
    sys.path.insert(0, str(repo))
    from desktop_env.desktop_env import DesktopEnv

    return DesktopEnv(provider_name="docker", action_space="pyautogui", screen_size=(1920, 1080),
                      headless=True, os_type="Ubuntu", require_a11y_tree=False)


def main(argv: list[str] | None = None, *, env_factory: Callable[[Path], Any] = make_env,
         run: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> int:
    parser = argparse.ArgumentParser(prog="evals.osworld", description=__doc__.split("\n")[0])
    add_list_flag(parser)
    parser.add_argument("--osworld-repo", default=os.environ.get("OSWORLD_REPO", ""), help="path to an OSWorld checkout")
    add_run_flags(parser, SPEC, limit_help="run only the first N tasks (the pilot uses 5)",
                  job_minutes_help="print the CI job timeout in minutes for the chosen tasks and exit (free)")
    parser.add_argument("--videos", action="store_true", help="write one MP4 per task under <out>/videos")
    parser.add_argument("--out", default=".var/bench")
    args = parser.parse_args(argv)

    subset = load_subset()
    tasks = pick_tasks(args, subset)
    if tasks is None:
        return 0
    check_model_flags(parser, args)
    hybrid = args.hybrid == "on"
    if hybrid and args.model:
        # The model adapter (KAN-168) sends no tool or structure declarations, so hybrid would run vision-only.
        parser.error("--hybrid on is Gemini only for now (KAN-276): the model adapter does not give "
                     f"{args.model} the tools or screen structure. Drop --model or --hybrid. Nothing ran.")
    running_plan, planner = args.running_plan == "on", args.planner
    if planner and not os.environ.get("ANTHROPIC_API_KEY", "").strip():
        parser.error("--planner needs ANTHROPIC_API_KEY: without it Operon refuses every task at its start. Nothing ran.")
    if not args.osworld_repo:
        parser.error("--osworld-repo (or $OSWORLD_REPO) is required to run")
    repo = Path(args.osworld_repo).expanduser()
    done_check, done_proof = args.done_check == "on", args.done_proof == "on"
    exact_task = args.exact_task == "on"
    if hybrid and not hybrid_tools_ready(args.operon_python, run):
        parser.error("--hybrid on needs the OSWorld tool runner from KAN-273 (operon.environments.osworld_tools "
                     "and osworld_structure); without it every task would fail Operon's environment check, so "
                     "this stops before any task VM boots. Nothing ran.")
    model_id = read_model_id(
        args, operon_env("http://127.0.0.1", None, args.model, done_check, hybrid, args.gemini_model, running_plan,
                         planner, done_proof, exact_task), run,
        "OSWorld model id")

    def run_task(env: Any, task: dict[str, str], *, runs_root: str, logs_dir: str) -> dict[str, Any]:
        return run_one(env, task, task_config(repo, task), max_steps=args.max_steps, timeout_s=args.task_timeout,
                       python=args.operon_python, runs_root=runs_root, logs_dir=logs_dir, model=args.model,
                       done_check=done_check, hybrid=hybrid, gemini_model=args.gemini_model,
                       running_plan=running_plan, planner=planner, run=run, cap_usd=args.task_cap_usd,
                       done_proof=done_proof, exact_task=exact_task)

    def after_run(results: list[dict[str, Any]], out: Path, git_sha: str | None) -> None:
        if args.videos:
            save_task_videos(results, out, args.operon_python)
        # Recordings feed the free replay, whose expected_score baseline is the default Gemini model (KAN-249, KAN-361):
        # a model profile, a hybrid run, another Gemini model, a running plan, a planner model, the done proof or the
        # exact-task line (both change the prompt) saves none.
        if (not args.model and not hybrid and not running_plan and not planner and not done_proof and not exact_task
                and args.gemini_model in ('', DEFAULT_GEMINI_MODEL)):
            save_recordings(results, out, args.operon_python, git_sha=git_sha, done_check=done_check)

    return run_suite(SPEC, args, tasks, suite_size=len(subset), model_id=model_id,
                     env_factory=lambda: env_factory(repo), run_task=run_task, after_run=after_run,
                     fail_without_score=True)


if __name__ == "__main__":
    sys.exit(main())
