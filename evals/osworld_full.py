"""OSWorld's official list without Google Drive (360 tasks), run in parts that are never paid for twice (KAN-524).

    python -m evals.osworld_full make-list --osworld-repo ~/OSWorld          # free: rewrites osworld_full.json
    python -m evals.osworld_full run --osworld-repo ~/OSWorld --part 1/4 [--resume <report.json> ...]
    python -m evals.osworld_full run --osworld-repo ~/OSWorld --tasks "6f81754e 358aa0a7" [--resume <report.json> ...]
    python -m evals.osworld_full split --machines 4 --max-cost-usd 8 [--limit 20]  # free: the parts of one run
    python -m evals.osworld_full merge part1.json part2.json ... [--out full.json]

``run`` works like ``evals.osworld`` (the same task VM, ``operon run`` and OSWorld evaluator) and costs real credits:
only with Vickey's OK (from GitHub: osworld-full-bench.yml). The 25-task subset is ``evals.osworld`` and is not touched by this module.
It runs in OSWorld's own Python (3.11), so it never imports ``operon``.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any

from evals import bench_runner, osworld
from evals.bench_runner import message_text
from evals.failure_cause import broke_down, judged_cause

LIST_FILE = Path(__file__).with_name("osworld_full.json")
# The report's file, runs and logs folders keep the "osworld" prefix, which save_task_videos reads.
SPEC = dataclasses.replace(osworld.SPEC, benchmark="osworld-verified-full", title="OSWorld full", hybrid=False,
                           planning=False)
MERGED_BENCHMARK = "osworld-verified-full-merged"
LIST_SOURCE = "xlang-ai/OSWorld evaluation_examples/test_nogdrive.json"
GROUPS = ("ordinary", "proxy", "infeasible", "thunderbird")
SHUFFLE_SEED = 524
# The most machines ``split`` shares one run between (KAN-579).
MAX_MACHINES = 8
# --part k/n has each group and domain within one task of its share when n divides this.
BALANCED_PARTS = 24
# Besides its timeout a task needs this long (VM reset and boot, settle, evaluate, video), as job_minutes assumes.
SETUP_MARGIN_S = 600.0
# A status that carries an evaluator's score; an "error" row has none.
SCORED = ("passed", "failed", "timed_out")
# Parts and resumed runs are joined only when all of these agree.
IDENTITY = ("benchmark", "model", "model_id", "done_check", "max_steps", "task_timeout", "task_list_sha256",
            "osworld_commit", "password_line", "exact_task", "chosen_tasks")
# --tasks: a task id, or at least this many of its first characters (KAN-698).
SHORT_ID = 8


class Refused(ValueError):
    """Why a command cannot run; nothing was run or written."""


def load_list(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or LIST_FILE).read_text(encoding="utf-8"))


def list_hash(tasks: list[dict[str, str]]) -> str:
    return hashlib.sha256(json.dumps(tasks, sort_keys=True).encode("utf-8")).hexdigest()


def checkout_head(repo: Path, run: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> str:
    try:
        done = run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30,
                   check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise Refused(f"could not read the commit of {repo}: {exc}") from exc
    if done.returncode != 0 or not (done.stdout or "").strip():
        raise Refused(f"{repo} is not a git checkout of OSWorld")
    return done.stdout.strip()


def make_list(repo: Path, run: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> dict[str, Any]:
    """The list from an OSWorld checkout: ids, domains, instructions and one group each, in a fixed order.

    The order is stratified by (group, domain): the tasks, sorted by stratum and shuffled inside each, are dealt like
    cards into BALANCED_PARTS positions classes, and each class is shuffled. So ``tasks[k-1::n]`` holds each group and
    domain in proportion (within one task) when n divides BALANCED_PARTS, and the order inside stays mixed."""
    commit = checkout_head(repo, run)
    examples = repo / "evaluation_examples"
    listed = json.loads((examples / "test_nogdrive.json").read_text(encoding="utf-8"))
    strata: dict[tuple[str, str], list[dict[str, str]]] = {}
    for domain in sorted(listed):
        for task_id in sorted(listed[domain]):
            config = json.loads((examples / "examples" / domain / f"{task_id}.json").read_text(encoding="utf-8"))
            groups = [name for name, is_it in (
                ("proxy", config.get("proxy") is True),
                ("infeasible", config["evaluator"].get("func") == "infeasible"),
                ("thunderbird", domain == "thunderbird")) if is_it]
            if len(groups) > 1:
                raise Refused(f"task {task_id} fits more than one group: {', '.join(groups)}")
            group = groups[0] if groups else "ordinary"
            strata.setdefault((group, domain), []).append(
                {"domain": domain, "id": task_id, "instruction": config["instruction"], "group": group})
    rng = random.Random(SHUFFLE_SEED)
    ordered: list[dict[str, str]] = []
    for key in sorted(strata):
        rng.shuffle(strata[key])
        ordered += strata[key]
    classes = [ordered[r::BALANCED_PARTS] for r in range(BALANCED_PARTS)]
    for members in classes:
        rng.shuffle(members)
    return {"source": LIST_SOURCE, "osworld_commit": commit,
            "selection": "every task of test_nogdrive.json (no Google Drive); group: proxy (the task asks for a "
                         "proxy), infeasible (its evaluator is 'infeasible'), thunderbird, else ordinary; order: "
                         f"shuffled with seed {SHUFFLE_SEED}, stratified by group and domain so that --part k/n is "
                         f"balanced when n divides {BALANCED_PARTS}",
            "tasks": [classes[i % BALANCED_PARTS][i // BALANCED_PARTS] for i in range(len(ordered))]}


def parse_part(text: str) -> tuple[int, int]:
    k, sep, n = text.partition("/")
    if not (sep and k.isdigit() and n.isdigit() and 1 <= int(k) <= int(n)):
        raise argparse.ArgumentTypeError("--part is k/n with 1 <= k <= n, for example 2/4")
    return int(k), int(n)


def choose_tasks(listed: list[dict[str, str]], text: str) -> list[dict[str, str]]:
    """The tasks of --tasks, in the list's order: ids separated by spaces, each whole or its first 8+ characters."""
    if not re.fullmatch(r"[a-f0-9 -]+", text):
        raise Refused("--tasks takes task ids (the characters a-f, 0-9 and -) separated by spaces, nothing else")
    wanted = text.split()
    if not wanted:
        raise Refused("--tasks holds only spaces")
    chosen: set[str] = set()
    for word in wanted:
        if len(word) < SHORT_ID:
            raise Refused(f"task id {word} is too short: give at least {SHORT_ID} characters")
        found = [t["id"] for t in listed if t["id"] == word] or [t["id"] for t in listed if t["id"].startswith(word)]
        if not found:
            raise Refused(f"task {word} is not in the list")
        if len(found) > 1:
            raise Refused(f"task id {word} fits {len(found)} tasks: give more of it")
        if found[0] in chosen:
            raise Refused(f"task {word} is given twice")
        chosen.add(found[0])
    return [t for t in listed if t["id"] in chosen]


def model_gave_up(run_id: str | None, runs_root: str | Path | None) -> bool:
    """True when the run ended because the model itself gave up, which OSWorld is told as "FAIL".

    Read from state.json: cause ``model_gave_up`` with stop reason ``completion_unverified``. Operon writes that pair
    only for a stop the model chose (``give_up``, ``fail``, or a final answer that starts "Model gave up: ").
    A step limit, a crash, a safety or word-only stop and an operator stop carry other values."""
    cause, _ = bench_runner.run_failure(run_id, runs_root)
    _, stop_reason = bench_runner.run_state(run_id, runs_root)
    return cause == "model_gave_up" and stop_reason == "completion_unverified"


def operon_env(server_url: str, runs_root: str | None = None, model: str = "", done_check: bool = False,
               gemini_model: str = "", exact_task: bool = False) -> dict[str, str]:
    """``evals.osworld.operon_env`` plus the line that tells the model it may give up (full-list runs only)."""
    return {**osworld.operon_env(server_url, runs_root, model, done_check, gemini_model=gemini_model,
                                 exact_task=exact_task),
            "OPERON_GIVE_UP_LINE": "on"}


def run_one(env: Any, task: dict[str, str], config: dict[str, Any], *, max_steps: int, timeout_s: float,
            python: str | None = None, runs_root: str | None = None,
            settle_s: float = osworld.EVALUATE_SETTLE_S, logs_dir: str | None = None, model: str = "",
            done_check: bool = False, gemini_model: str = "",
            run: Callable[..., subprocess.CompletedProcess] = subprocess.run, cap_usd: float = 0.0,
            exact_task: bool = False) -> dict[str, Any]:
    """One task, telling OSWorld's evaluator "FAIL" when the model gave up (its reset clears the history)."""
    gave_up = False

    def tell_osworld(run_id: str | None) -> None:
        nonlocal gave_up
        if model_gave_up(run_id, runs_root):
            env.action_history.append("FAIL")
            gave_up = True

    result = bench_runner.run_one(
        SPEC, env, task, config, url=lambda: f"http://{env.vm_ip}:{env.server_port}",
        task_env=lambda url: operon_env(url, runs_root, model, done_check, gemini_model, exact_task),
        max_steps=max_steps, timeout_s=timeout_s, python=python, runs_root=runs_root, settle_s=settle_s,
        logs_dir=logs_dir, run=run, cap_usd=cap_usd, before_evaluate=tell_osworld)
    result["gave_up"] = gave_up
    if not result["run_id"] and result["status"] in ("passed", "failed"):
        # Operon never started a run, so nothing was paid for and the evaluator judged an untouched VM.
        error = f"Operon started no run ({result['note']})"
        result.update(status="error", passed=False, score=0.0, error=error, failure_cause="bench_error")
    return result


def read_report(path: str | Path) -> dict[str, Any]:
    try:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Refused(f"cannot read {path}: {exc}") from exc
    if not (isinstance(report, dict) and report.get("benchmark") == SPEC.benchmark
            and isinstance(report.get("results"), list)):
        raise Refused(f"{path} is not a {SPEC.benchmark} report (its benchmark is "
                      f"{report.get('benchmark') if isinstance(report, dict) else None!r})")
    return report


def identity_value(report: dict[str, Any], key: str) -> Any:
    """A report's ``IDENTITY`` field. A report from before ``exact_task`` (KAN-671) ran with it off."""
    return report.get(key, False if key == "exact_task" else None)


def said(key: str, value: Any) -> str:
    """A value of ``check_identity``'s message; a chosen list is kept short."""
    if key != "chosen_tasks":
        return repr(value)
    return f"{len(value)} tasks: {' '.join(str(i)[:SHORT_ID] for i in value)}" if value else "none"


def check_identity(report: dict[str, Any], wanted: dict[str, Any], path: str | Path) -> None:
    """Refuse a report that differs from ``wanted`` in any of the ``IDENTITY`` fields that ``wanted`` holds."""
    differs = [f"{'its chosen tasks are' if key == 'chosen_tasks' else f'{key} is'} "
               f"{said(key, identity_value(report, key))}, not {said(key, wanted[key])}" for key in IDENTITY
               if key in wanted and identity_value(report, key) != wanted[key]]
    if differs:
        raise Refused(f"{path} is from another kind of run: " + "; ".join(differs))


def is_score(row: dict[str, Any]) -> bool:
    """True when the row is a real result, never to be paid for again: it has an evaluator's score and the task did
    not break down (``evals.failure_cause``; OSWorld's evaluator still judges the VM such a run left behind)."""
    return row.get("status") in SCORED and not broke_down(row)


def read_resumed(paths: list[str], wanted: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    reports = [(path, read_report(path)) for path in paths]
    for path, report in reports:
        check_identity(report, wanted, path)
    return reports


def without_scored(tasks: list[dict[str, str]], reports: list[tuple[str, dict[str, Any]]]) -> list[dict[str, str]]:
    done = {r["id"] for _, report in reports for r in report["results"] if is_score(r)}
    return [t for t in tasks if t["id"] not in done]


def free_identity(args: argparse.Namespace, listed: list[dict[str, str]],
                  chosen: list[dict[str, str]] | None = None) -> dict[str, Any]:
    """The ``IDENTITY`` fields that can be known before a run. model_id needs the installed Operon (the run adds it),
    so a free command knows it only from a chosen --gemini-model."""
    identity = {"benchmark": SPEC.benchmark, "model": args.model, "done_check": args.done_check == "on",
                "max_steps": args.max_steps, "task_timeout": args.task_timeout,
                "task_list_sha256": list_hash(listed), "password_line": bool(SPEC.client_password),
                "exact_task": args.exact_task == "on",
                "chosen_tasks": [t["id"] for t in chosen] if chosen else None}
    if args.gemini_model and not args.model:
        identity["model_id"] = args.gemini_model
    return identity


def split(args: argparse.Namespace) -> list[dict[str, Any]]:
    """The parts of one run shared between machines (KAN-579): part k/n runs, of its own tasks, the ones the whole run
    would run, so joined they are that run. The one cost cap is shared by task count, each share rounded down to a cent."""
    data = load_list()
    listed: list[dict[str, str]] = data["tasks"]
    reports = read_resumed(args.resume, {**free_identity(args, listed), "osworld_commit": data["osworld_commit"]})
    remaining = without_scored(listed, reports)[:args.limit or None]
    if not remaining:
        raise Refused("every task already has a score")
    machine = {t["id"]: i % args.machines for i, t in enumerate(listed)}
    counts = Counter(machine[t["id"]] for t in remaining)
    cap_cents = int(Decimal(str(args.max_cost_usd)) * 100)
    parts = []
    for index, tasks in sorted(counts.items()):
        cents = cap_cents * tasks // len(remaining)
        if not cents:
            raise Refused(f"--max-cost-usd {args.max_cost_usd:g} is too low to give each part at least a cent")
        parts.append({"k": index + 1, "part": f"{index + 1}/{args.machines}", "limit": tasks,
                      "max_cost_usd": f"{cents // 100}.{cents % 100:02d}"})
    return parts


def by_group(rows: list[dict[str, Any]]) -> dict[str, str]:
    counts = {g: [0, 0] for g in GROUPS}
    for row in rows:
        if row.get("cut_off"):  # as in the summary: neither passed nor failed
            continue
        counts[row["group"]][0] += int(row["passed"])
        counts[row["group"]][1] += 1
    return {g: f"{p}/{t}" for g, (p, t) in counts.items() if t}


def run_command(args: argparse.Namespace, parser: argparse.ArgumentParser, *,
                env_factory: Callable[[Path], Any], run: Callable[..., subprocess.CompletedProcess]) -> int:
    started = time.monotonic()
    data = load_list()
    listed: list[dict[str, str]] = data["tasks"]
    part = f"{args.part[0]}/{args.part[1]}" if args.part else None
    picked = None
    if args.tasks:
        if args.part or args.only or args.limit:
            parser.error("--tasks is the whole choice: leave out --part, --only and --limit. Nothing ran.")
        picked = choose_tasks(listed, args.tasks)
    tasks = picked or (listed[args.part[0] - 1::args.part[1]] if args.part else listed)
    done_check, exact_task = args.done_check == "on", args.exact_task == "on"
    identity = free_identity(args, listed, picked)
    if args.list or args.job_minutes:  # free: no checkout, so the commit is the list's
        reports = read_resumed(args.resume, {**identity, "osworld_commit": data["osworld_commit"]})
        left = without_scored(tasks, reports)
        if picked and args.list and not left:
            raise Refused("every chosen task already has a score")
        bench_runner.pick_tasks(args, left)
        if picked and args.list:
            print(f"{len(left)} of {len(picked)} chosen tasks to run")
        return 0
    bench_runner.check_model_flags(parser, args)
    if not (math.isfinite(args.max_cost_usd) and args.max_cost_usd > 0):
        parser.error("--max-cost-usd must be above 0: a full-list run always has a cost cap. Nothing ran.")
    worst_s = args.task_timeout + SETUP_MARGIN_S
    if args.max_minutes < 0 or (args.max_minutes and args.max_minutes * 60 < worst_s):
        parser.error(f"--max-minutes cannot cover one task ({worst_s / 60:.0f} minutes at worst). Nothing ran.")
    if not args.osworld_repo:
        parser.error("--osworld-repo (or $OSWORLD_REPO) is required to run")
    repo = Path(args.osworld_repo).expanduser()
    head = checkout_head(repo, run)
    if head != data["osworld_commit"]:
        raise Refused(f"the OSWorld checkout is at {head}, but the list was made at {data['osworld_commit']}")
    examples = repo / "evaluation_examples" / "examples"
    missing = [t["id"] for t in tasks if not (examples / t["domain"] / f"{t['id']}.json").is_file()]
    if missing:
        raise Refused(f"{len(missing)} task files are missing from the checkout, first {missing[0]}")
    model_id = bench_runner.read_model_id(
        args, operon_env("http://127.0.0.1", None, args.model, done_check, args.gemini_model, exact_task), run,
        "OSWorld model id")
    identity.update(model_id=model_id, osworld_commit=head)
    git_sha = bench_runner.checkout_commit()
    reports = read_resumed(args.resume, identity)
    for path, report in reports:
        if report.get("git_sha") != git_sha:
            print(f"::warning::{path} ran Operon at {report.get('git_sha')}, this run is at {git_sha}", flush=True)
    remaining = without_scored(tasks, reports)
    if args.resume:
        print(f"resume: {len(tasks) - len(remaining)} of {len(tasks)} tasks already have a score")
    chosen = bench_runner.pick_tasks(args, remaining) or []
    if not chosen:
        print("No task left to run. Nothing ran.")
        return 0
    groups = {t["id"]: t["group"] for t in listed}
    time_stop: dict[str, Any] | None = None

    def stop_before(task: dict[str, str]) -> bool:
        nonlocal time_stop
        used = time.monotonic() - started
        if not args.max_minutes or args.max_minutes * 60 - used >= worst_s:
            return False
        print(f"time limit: {args.max_minutes:g} minutes cannot cover another task; stopping before {task['id']}")
        time_stop = {"max_minutes": args.max_minutes, "used_minutes": round(used / 60, 1)}
        return True

    def amend(report: dict[str, Any]) -> None:
        for row in report["results"]:
            row["group"] = groups[row["id"]]
            # The workflow passes earlier rows on without their ``error``: this is the cause to judge them by then.
            row["judged_cause"] = judged_cause(row.get("failure_cause"), row.get("error"))
        report["summary"]["by_group"] = by_group(report["results"])
        report.update({k: identity[k] for k in ("max_steps", "task_timeout", "task_list_sha256", "osworld_commit")},
                      part=part, time_stop=time_stop)
        if picked:
            report["chosen_tasks"] = identity["chosen_tasks"]

    def run_task(env: Any, task: dict[str, str], *, runs_root: str, logs_dir: str) -> dict[str, Any]:
        return run_one(env, task, osworld.task_config(repo, task), max_steps=args.max_steps,
                       timeout_s=args.task_timeout, python=args.operon_python, runs_root=runs_root,
                       logs_dir=logs_dir, model=args.model, done_check=done_check,
                       gemini_model=args.gemini_model, run=run, cap_usd=args.task_cap_usd, exact_task=exact_task)

    def after_run(results: list[dict[str, Any]], out: Path, _git_sha: str | None) -> None:
        print("by group:", json.dumps(by_group(results)))
        if args.videos:
            osworld.save_task_videos(results, out, args.operon_python)

    return bench_runner.run_suite(SPEC, args, chosen, suite_size=len(listed), model_id=model_id,
                                  env_factory=lambda: env_factory(repo), run_task=run_task, after_run=after_run,
                                  stop_before=stop_before, amend=amend, fail_without_score=True)


def merge(paths: list[str]) -> dict[str, Any]:
    """Join reports of one kind of run. A task counts once, with its score if any report has one. Reports of a
    chosen list are counted over its tasks only."""
    listed = load_list()["tasks"]
    reports = [read_report(p) for p in paths]
    identity = {key: identity_value(reports[0], key) for key in IDENTITY}
    for path, report in zip(paths, reports):
        check_identity(report, identity, path)
    if identity["task_list_sha256"] != list_hash(listed):
        raise Refused("these reports ran another task list than evals/osworld_full.json")
    if identity["chosen_tasks"]:
        listed = [t for t in listed if t["id"] in identity["chosen_tasks"]]
    tasks = {t["id"]: t for t in listed}
    rows: dict[str, list[dict[str, Any]]] = {}
    seen: set[tuple[str, str]] = set()
    cost = 0.0
    counted: list[dict[str, Any]] = []
    for report in reports:
        for row in report["results"]:
            if row.get("id") not in tasks:
                raise Refused(f"task {row.get('id')} is not in the {'chosen ' if identity['chosen_tasks'] else ''}list")
            if row.get("run_id"):
                if (row["id"], row["run_id"]) in seen:  # the same run given twice
                    continue
                seen.add((row["id"], row["run_id"]))
            cost += float(row.get("cost_usd") or 0.0)
            counted.append(row)
            rows.setdefault(row["id"], []).append(row)
    chosen: list[dict[str, Any]] = []
    for task in listed:
        mine = rows.get(task["id"])
        if not mine:
            continue
        scores = [r for r in mine if is_score(r)]
        if len(scores) > 1:
            raise Refused(f"task {task['id']} has {len(scores)} scores (runs "
                          f"{', '.join(str(r.get('run_id')) for r in scores)}): merge only one of them")
        chosen.append({**(scores[0] if scores else mine[-1]), "group": task["group"]})
    scored = [r for r in chosen if is_score(r)]
    modes = {r.get("fresh_look") for r in reports}  # KAN-537: None in a part saved before the mode was

    def tally(key: str) -> dict[str, str]:
        out: dict[str, list[int]] = {}
        for task in listed:
            out.setdefault(task[key], [0, 0])[1] += 1
        for row in scored:
            out[tasks[row["id"]][key]][0] += int(row["passed"])
        return {name: f"{p}/{t}" for name, (p, t) in sorted(out.items())}

    return {**identity, "benchmark": MERGED_BENCHMARK,
            "git_shas": sorted({str(r.get("git_sha")) for r in reports}),
            "parts": [r.get("part") for r in reports],
            "fresh_look": modes.pop() if len(modes) == 1 else "mixed",
            # Not "summary" and "results": the dashboard import must not read this file, or the cost counts twice.
            "totals": {"listed": len(listed), "scored": len(scored), "passed": sum(bool(r["passed"]) for r in scored),
                       "cost_usd": round(cost, 4), "complete": len(scored) == len(listed),
                       **bench_runner.lost_summary(counted), **bench_runner.unpriced_summary(counted),
                       **bench_runner.answered_summary(counted)},
            "by_domain": tally("domain"), "by_group": tally("group"), "rows": chosen}


def merge_command(args: argparse.Namespace) -> int:
    if args.out and Path(args.out).resolve() in {Path(p).resolve() for p in args.reports}:
        raise Refused("--out names one of the input reports")
    merged = merge(args.reports)
    totals = merged["totals"]
    if len(merged["git_shas"]) > 1:
        print(f"::warning::the parts ran different Operon commits: {', '.join(merged['git_shas'])}")
    chosen = merged["chosen_tasks"]
    head = (("Chosen tasks" if chosen else "Full score") if totals["complete"]
            else f"PARTIAL: {totals['scored']} of {totals['listed']}{' chosen tasks' if chosen else ''}")
    print(f"{head}: passed {totals['passed']} / {totals['listed']}")
    asked = bench_runner.MODEL_LABELS.get(merged["model"]) or merged["model_id"] or "Gemini"
    if said := bench_runner.answered_words(totals, asked):
        print(f"::warning::{said}")
    print("by domain:", json.dumps(merged["by_domain"]))
    print("by group:", json.dumps(merged["by_group"]))
    lost = f", and {totals['lost_calls']} lost call(s) whose cost is not logged" if totals.get("lost_calls") else ""
    cost = bench_runner.known_cost_text(totals["cost_usd"], totals.get("tasks_without_cost", 0), 2)
    print(f"cost of all runs: {cost}{lost}")
    if args.out:
        Path(args.out).write_text(json.dumps(merged, indent=1), encoding="utf-8")
        print(f"merged: {args.out}")
    return 0


def main(argv: list[str] | None = None, *, env_factory: Callable[[Path], Any] = osworld.make_env,
         run: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> int:
    parser = argparse.ArgumentParser(prog="evals.osworld_full", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    repo_help = "path to an OSWorld checkout"
    maker = commands.add_parser("make-list", help="rewrite the task list from an OSWorld checkout (free)")
    maker.add_argument("--osworld-repo", required=True, help=repo_help)
    runner = commands.add_parser("run", help="run tasks of the list (paid)")
    bench_runner.add_list_flag(runner)
    runner.add_argument("--osworld-repo", default=os.environ.get("OSWORLD_REPO", ""), help=repo_help)
    bench_runner.add_run_flags(runner, SPEC, limit_help="run only the first N tasks still without a score",
                               job_minutes_help="print the CI job timeout in minutes for the chosen tasks and exit (free)")
    runner.add_argument("--part", type=parse_part, default=None, help="k/n: only this one of n equal parts")
    runner.add_argument("--tasks", default="",
                        help="run only these: task ids separated by spaces, each a full id or its first 8 or more "
                             "characters")
    runner.add_argument("--resume", action="append", default=[], metavar="REPORT",
                        help="skip tasks that have a score in this report (repeatable)")
    runner.add_argument("--max-minutes", type=float, default=0.0,
                        help="start no task that might not end within this many minutes of the start; 0 = no limit")
    runner.add_argument("--videos", action="store_true", help="write one MP4 per task under <out>/videos")
    runner.add_argument("--out", default=".var/bench")
    splitter = commands.add_parser("split", help="plan one run's parts for several machines (free)")
    splitter.add_argument("--machines", type=int, required=True, help=f"1 to {MAX_MACHINES}")
    splitter.add_argument("--max-cost-usd", type=float, required=True, help="one cap for the whole run")
    splitter.add_argument("--limit", type=int, default=0, help="tasks of the whole run; 0 = all still without a score")
    splitter.add_argument("--resume", action="append", default=[], metavar="REPORT")
    splitter.add_argument("--max-steps", type=int, default=50)
    splitter.add_argument("--task-timeout", type=bench_runner.seconds_above_0, default=1500.0)
    splitter.add_argument("--done-check", choices=("off", "on"), default="off")
    splitter.add_argument("--exact-task", choices=("off", "on"), default="off")
    splitter.add_argument("--model", default="")
    splitter.add_argument("--gemini-model", default="", type=bench_runner.current_gemini_model)
    merger = commands.add_parser("merge", help="join part reports into one score (free)")
    merger.add_argument("reports", nargs="+")
    merger.add_argument("--out", default="")
    args = parser.parse_args(argv)
    try:
        if args.command == "make-list":
            data = make_list(Path(args.osworld_repo).expanduser(), run)
            LIST_FILE.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"wrote {len(data['tasks'])} tasks to {LIST_FILE}")
            return 0
        if args.command == "merge":
            return merge_command(args)
        if args.command == "split":
            bench_runner.check_model_flags(splitter, args)
            if not 1 <= args.machines <= MAX_MACHINES:
                splitter.error(f"--machines must be from 1 to {MAX_MACHINES}. Nothing ran.")
            if not (math.isfinite(args.max_cost_usd) and args.max_cost_usd > 0):
                splitter.error("--max-cost-usd must be above 0: a full-list run always has a cost cap. Nothing ran.")
            if args.limit < 0:
                splitter.error("--limit must be 0 or more. Nothing ran.")
            print(json.dumps({"include": split(args)}))
            return 0
        return run_command(args, runner, env_factory=env_factory, run=run)
    except Refused as exc:
        parser.error(f"{message_text(exc)}. Nothing ran.")


if __name__ == "__main__":
    sys.exit(main())
