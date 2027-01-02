"""Windows Agent Arena subset (KAN-184): Operon on Microsoft's WAA tasks, scored by WAA's own evaluator.

    python -m evals.waa --list
    python -m evals.waa --waa-repo ~/WindowsAgentArena [--limit 5] [--max-cost-usd 8]

Per task: WAA's ``DesktopEnv`` (from the WAA client container, ``src/win-arena-container/client``) resets the
Windows task VM and sets the task up; Operon (``operon run --desktop --env waa``, thin harness, vision only)
drives that VM from screenshots; then WAA's own evaluator scores the end state. Operon's done-check is not the score.
The task list is fixed in ``evals/waa_subset.json`` (25 tasks, chosen before any run).
It runs inside WAA's client container Python (3.9), so it imports no `operon` package code (only evals.bench_runner) and uses nothing newer than 3.9.
It needs `httpx` in that Python (WAA's client container has it) and Operon importable by --operon-python.
Costs real credits and needs a running WAA Windows VM: waa-bench.yml starts one on the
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
from collections.abc import Callable
from pathlib import Path
from typing import Any

from evals import bench_runner
from evals.bench_runner import (
    OPERON_IMPORTS,
    BenchSpec,
    add_list_flag,
    add_run_flags,
    check_model_flags,
    desktop_env,
    pick_tasks,
    read_model_id,
    run_suite,
)

SUBSET_FILE = Path(__file__).with_name("waa_subset.json")
# WAA's default emulator address, and the port of the server inside the Windows VM.
DEFAULT_EMULATOR_IP = "20.20.20.21"
SERVER_PORT = 5000
# WAA's own runner evaluates at once, but evaluate reads files the apps may still be writing, so wait first.
EVALUATE_SETTLE_S = 5.0
# How long the pages get to load after Chrome is launched with them (WAA's chrome_open_tabs step waited for them).
TABS_LOAD_S = 30
# Characters cmd.exe, which runs WAA's launch steps, does not pass through as text.
CMD_SPECIAL = '&|<>^%"'
# Windows downloads the real Clock app the first time it opens, and every run starts from a fresh copy of Windows. One
# check waits CLOCK_CHECK_S at most (WAA's server stops a command at 120 s) and ends at once when Clock shows its menu.
# If the update fails, the check presses Clock's own "Try again".
CLOCK_CHECK_S = 90
CLOCK_CHECKS = 3
# No double quotes: the script is one argument of a Windows command line.
CLOCK_READY = f"""
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
$element = [System.Windows.Automation.AutomationElement]
$is = [System.Windows.Automation.PropertyCondition]
$window = New-Object $is($element::NameProperty, 'Clock')
$menu = New-Object $is($element::AutomationIdProperty, 'TogglePaneButton')
$retry = New-Object $is($element::AutomationIdProperty, 'RestartButton')
$press = [System.Windows.Automation.InvokePattern]::Pattern
$end = (Get-Date).AddSeconds({CLOCK_CHECK_S})
while ((Get-Date) -lt $end) {{
  $clock = $element::RootElement.FindFirst('Children', $window)
  if (-not $clock) {{ Start-Process 'ms-clock:' }}
  elseif ($clock.FindFirst('Descendants', $menu)) {{ 'Clock is ready'; exit 0 }}
  else {{
    $again = $clock.FindFirst('Descendants', $retry)
    if ($again -and $again.Current.IsEnabled -and -not $again.Current.IsOffscreen) {{ $again.GetCurrentPattern($press).Invoke() }}
  }}
  Start-Sleep 5
}}
'Clock is not ready'; exit 1
"""
# Smallest PNG that counts as a drawn Windows desktop. NOT measured on WAA: a conservative guess (a blank
# first frame is tiny, a drawn 1920x1200 desktop is far larger); measure it on the first real run.
DESKTOP_MIN_BYTES = 30_000
SPEC = BenchSpec(prog="waa", benchmark="windows-agent-arena-subset", title="Windows Agent Arena", environment="waa",
                 url_var="OPERON_WAA_URL", platform="windows", desktop_min_bytes=DESKTOP_MIN_BYTES,
                 hybrid=False, none_reset_is_error=True)


def load_subset(path: Path = SUBSET_FILE) -> list[dict[str, str]]:
    return json.loads(path.read_text(encoding="utf-8"))["tasks"]


def client_dir(repo: Path) -> Path:
    return repo / "src" / "win-arena-container" / "client"


def task_config(repo: Path, task: dict[str, str]) -> dict[str, Any]:
    path = client_dir(repo) / "evaluation_examples_windows" / "examples" / task["domain"] / f"{task['id']}.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    _open_tabs_at_launch(config)
    _close_chrome_before_scoring(config)
    _wait_for_clock(config)
    return config


def _open_tabs_at_launch(config: dict[str, Any]) -> None:
    """Chrome 136+ refuses the debug port on the default profile, so WAA's ``chrome_open_tabs`` step always fails:
    give its URLs to the Chrome launch instead. If that cannot be done safely, leave the steps so the error shows."""
    steps: list[dict[str, Any]] = []
    launch: list[str] | None = None
    opened: list[tuple[list[str], list[str]]] = []
    for step in config.get("config", []):
        if step["type"] == "launch" and step["parameters"]["command"][:1] == ["google-chrome"]:
            launch = step["parameters"]["command"]
        if step["type"] == "chrome_open_tabs":
            urls = step["parameters"]["urls_to_open"]
            if launch is None or any(c.isspace() or c in CMD_SPECIAL for url in urls for c in url):
                return
            opened.append((launch, urls))
            step = {"type": "sleep", "parameters": {"seconds": TABS_LOAD_S}}
        steps.append(step)
    if not opened:
        return
    for command, urls in opened:
        if "--no-first-run" not in command:  # the first-start sign-in page would cover the tabs
            command.append("--no-first-run")
        command.extend(urls)
    config["config"] = steps


def _close_chrome_before_scoring(config: dict[str, Any]) -> None:
    """The cookie scorer reads Chrome's cookie file, which is locked while Chrome runs and gets changes up to 30 s
    late: ask Chrome to close (it saves its cookies), then force whatever is left."""
    evaluator = config.get("evaluator", {})
    result = evaluator.get("result", {})
    results = result if isinstance(result, list) else [result]
    if not any(isinstance(r, dict) and r.get("type") == "cookie_data" for r in results):
        return
    evaluator.setdefault("postconfig", []).extend([
        {"type": "execute", "parameters": {"command": ["taskkill", "/IM", "chrome.exe"]}},
        {"type": "sleep", "parameters": {"seconds": 10}},
        {"type": "execute", "parameters": {"command": ["taskkill", "/IM", "chrome.exe", "/F"]}},
        {"type": "sleep", "parameters": {"seconds": 2}},
    ])


def _wait_for_clock(config: dict[str, Any]) -> None:
    """A task that opens Clock starts after Clock's first-start update, or after the limit."""
    steps = config.get("config", [])
    if any(step["type"] == "launch" and any(part.startswith("ms-clock:") for part in step["parameters"]["command"])
           for step in steps):
        check = {"type": "execute", "parameters": {"command": ["powershell", "-NoProfile", "-Command", CLOCK_READY]}}
        steps.extend([check] * CLOCK_CHECKS)


def server_url(emulator_ip: str) -> str:
    return f"http://{emulator_ip}:{SERVER_PORT}"


def waa_env(url: str, runs_root: str | None = None, model: str = "", done_check: bool = False,
            gemini_model: str = "") -> dict[str, str]:
    """The environment of one ``operon run`` (``bench_runner.benchmark_env``). WAA is vision only for now: tools,
    structure and file roots are off."""
    return desktop_env(SPEC, url, runs_root, model, done_check, gemini_model)


def run_one(env: Any, task: dict[str, str], config: dict[str, Any], *, url: str, max_steps: int, timeout_s: float,
            python: str | None = None, runs_root: str | None = None, settle_s: float = EVALUATE_SETTLE_S,
            logs_dir: str | None = None, model: str = "", done_check: bool = False, gemini_model: str = "",
            run: Callable[..., subprocess.CompletedProcess] = subprocess.run, cap_usd: float = 0.0) -> dict[str, Any]:
    """One task (``bench_runner.run_one``)."""
    return bench_runner.run_one(
        SPEC, env, task, config, url=lambda: url,
        task_env=lambda address: waa_env(address, runs_root, model, done_check, gemini_model),
        max_steps=max_steps, timeout_s=timeout_s, python=python, runs_root=runs_root, settle_s=settle_s,
        logs_dir=logs_dir, run=run, cap_usd=cap_usd)


def make_env(repo: Path, emulator_ip: str = DEFAULT_EMULATOR_IP):  # pragma: no cover - needs WAA and a VM
    sys.path.insert(0, str(client_dir(repo)))
    from desktop_env.envs.desktop_env import DesktopEnv
    return DesktopEnv(action_space="pyautogui", screen_size=(1920, 1200), headless=True,
                      require_a11y_tree=False, emulator_ip=emulator_ip, a11y_backend="uia")


def main(argv: list[str] | None = None, *, env_factory: Callable[[Path, str], Any] = make_env,
         run: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> int:
    parser = argparse.ArgumentParser(prog="evals.waa", description=__doc__.split("\n")[0])
    add_list_flag(parser)
    parser.add_argument("--waa-repo", default=os.environ.get("WAA_REPO", ""), help="path to a WindowsAgentArena checkout")
    parser.add_argument("--emulator-ip", default=DEFAULT_EMULATOR_IP, help="address of the WAA Windows VM")
    add_run_flags(parser, SPEC, limit_help="run only the first N tasks",
                  job_minutes_help="print a job timeout in minutes for the chosen tasks and exit (free)")
    parser.add_argument("--out", default=".var/bench")
    args = parser.parse_args(argv)
    subset = load_subset()
    tasks = pick_tasks(args, subset)
    if tasks is None:
        return 0
    check_model_flags(parser, args, unknown_model_end=". Nothing ran.")
    if not args.waa_repo:
        parser.error("--waa-repo (or $WAA_REPO) is required to run. Nothing ran.")
    if importlib.util.find_spec("httpx") is None:
        parser.error("httpx is not installed in this Python (run this inside WAA's client container). Nothing ran.")
    try:
        probe = run([args.operon_python, "-c", OPERON_IMPORTS], capture_output=True, text=True, timeout=60, check=False)
        importable = probe.returncode == 0
    except (OSError, ValueError, subprocess.SubprocessError):
        importable = False
    if not importable:
        parser.error(f"Operon is not importable by --operon-python ({args.operon_python}). Nothing ran.")
    repo = Path(args.waa_repo).expanduser()
    done_check = args.done_check == "on"
    url = server_url(args.emulator_ip)
    model_id = read_model_id(args, waa_env(url, None, args.model, done_check, args.gemini_model), run, "model id")

    def run_task(env: Any, task: dict[str, str], *, runs_root: str, logs_dir: str) -> dict[str, Any]:
        return run_one(env, task, task_config(repo, task), url=url, max_steps=args.max_steps,
                       timeout_s=args.task_timeout, python=args.operon_python, runs_root=runs_root,
                       logs_dir=logs_dir, model=args.model, done_check=done_check, gemini_model=args.gemini_model,
                       run=run, cap_usd=args.task_cap_usd)

    return run_suite(SPEC, args, tasks, suite_size=len(subset), model_id=model_id,
                     env_factory=lambda: env_factory(repo, args.emulator_ip), run_task=run_task,
                     fail_without_score=True)


if __name__ == "__main__":
    sys.exit(main())
