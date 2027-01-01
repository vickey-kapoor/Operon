"""What one paid benchmark workflow run cost, from GitHub's own record of the run and its jobs (KAN-521), report or not.

Pure: ``evals.dashboard`` writes the record to the ``run_costs`` table. A number that is not known is None, never 0.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

# The benchmark VM (infra/gcp: operon-osworld, n2-standard-4, us-central1). Its USD per hour is the on-demand list
# price, not checked against a bill (no disk or network): an estimate, stored with each record so it can be redone.
VM_NAME = "operon-osworld (n2-standard-4)"
VM_USD_PER_HOUR = 0.1942
# The job and step names of osworld-vm-start.yml and osworld-vm-stop.yml, and of the jobs that call them.
VM_START_JOB = "Start the Google Cloud VM"
VM_STOP_JOB = "Stop the Google Cloud VM"
VM_START_STEP = "Start the VM"
VM_STOP_STEP = "Stop the VM"
# KAN-471: the start job stops the VM itself when its start fails or is cancelled. The stop job may come a day later (it
# waits for a queued job nothing will run), so the VM's time ends at this step.
VM_START_STOP_STEP = "Stop the VM when the start did not finish"
# The VM of older OSWorld runs (KAN-543): Azure `operon-linux`, Standard_D2s_v4, westus3. Its USD per hour is the Linux
# pay-as-you-go list price, checked 2026-12-26 (KAN-543 comment), not checked against a bill (no disk or network). Its
# time runs from the end of the `az vm start` step to the end of the `az vm deallocate` step.
AZURE_VM_NAME = "Azure VM"
AZURE_VM_USD_PER_HOUR = 0.096
AZURE_START_JOB = "Start the Azure VM"
AZURE_STOP_JOBS = ("Stop the Azure VM", "Deallocate the Azure VM")
AZURE_START_STEP = "Run az vm start"  # a step name begins with its command
AZURE_STOP_STEP = "Run az vm deallocate"
_LINUX_RUNNER = "operon-osworld"  # the runner label of jobs on `operon-linux`, alone or followed by "-<run id>-..."
_VM_JOBS = (VM_START_JOB, VM_STOP_JOB, AZURE_START_JOB, *AZURE_STOP_JOBS)
# A job "Start the <name> VM" of any other machine: its price is not recorded.
_OTHER_VM_START = re.compile(r"^Start the (?!Google Cloud |Azure )(.+) VM\b")
_HOSTED_LABELS = ("ubuntu-", "windows-", "macos-")  # GitHub's own machines, free for this public repo
MAX_JOBS = 500
# The jobs that run paid tasks, one report each, and the jobs that call Mind2Web's grader.
PAID_JOBS = ("Run the OSWorld tasks", "Run one part of the OSWorld full list", "Run the OSWorld 2.0 tasks",
             "Run the Windows Agent Arena tasks", "Run the web tasks", "Run the puzzles", "Run the trick pages", "Run the click-accuracy test",
             "Run the sanity tasks", "Run the live Run room tasks", "Run a split part of the OSWorld full list")
# A matrix job (KAN-579): GitHub adds its values to the name, "... full list (1, 1/4, 2, 0.50)".
SPLIT_JOB = "Run a split part of the OSWorld full list"
# The sanity test's one paid job (one of PAID_JOBS) runs a model in each of these steps and owes a report for each that ran (KAN-543).
SANITY_JOB = "Run the sanity tasks"
SANITY_MODEL_STEPS = ("Run Gemini", "Run Claude", "Run GPT")
GRADER_JOBS = ("Check the grader works", "Grade with the official grader")


def _text(value: Any, limit: int = 200) -> str | None:
    return value[:limit] if isinstance(value, str) and value else None


def _time(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else None


def _step(job: dict, name: str) -> dict | None:
    return next((s for s in job.get("steps") or [] if isinstance(s, dict) and s.get("name") == name), None)


def _job(raw: dict) -> dict:
    """One job of the API's list, with whether it really ran and for how long."""
    steps = [s for s in raw.get("steps") or [] if isinstance(s, dict)]
    conclusion = _text(raw.get("conclusion"), 40)
    started, completed = _time(raw.get("started_at")), _time(raw.get("completed_at"))
    # A skipped job, and one cancelled or refused while it waited for Approve, has no steps: it never ran.
    # A split part (KAN-579) that lost its runner lists no steps but was given one, and may have paid: the workflow's
    # `earlier` job counts it as started too.
    lost = str(raw.get("name")).split(" / ")[-1].startswith(SPLIT_JOB) and bool(raw.get("runner_name"))
    ran = conclusion != "skipped" and (bool(steps) or lost or conclusion == "success" or raw.get("status") == "in_progress")
    # Waiting for Approve is not running: count from the first step when it starts later than the job's own stamp.
    first = _time(steps[0].get("started_at")) if steps else None
    begin = max(started, first) if started and first else started
    seconds: int | None = None
    if ran and begin and completed:
        seconds = max(0, round((completed - begin).total_seconds()))
    elif not ran and completed:
        seconds = 0
    labels = [x for x in raw.get("labels") or [] if isinstance(x, str)]
    attempt = raw.get("run_attempt")
    return {"name": _text(raw.get("name")) or "", "conclusion": conclusion, "started_at": _text(raw.get("started_at"), 40),
            "completed_at": _text(raw.get("completed_at"), 40), "seconds": seconds, "ran": ran, "begin": begin,
            "end": completed, "labels": labels, "steps": steps, "attempt": attempt if isinstance(attempt, int) else 1}


def _leaf(job: dict) -> str:
    return job["name"].split(" / ")[-1]


def _caller(job: dict) -> tuple[str, ...]:
    """The job name without its VM start or stop parts, which a start and its stop share: a batch cell's label."""
    return tuple(p for p in job["name"].split(" / ") if not p.startswith(_VM_JOBS))


def _started_the_vm(job: dict) -> bool:
    if not (job["ran"] and _leaf(job).startswith(VM_START_JOB)):
        return False
    step = _step(job, VM_START_STEP)  # skipped on a dry run, and when an earlier step of the job failed
    return step is None or step.get("conclusion") != "skipped"


def _stopped_the_vm(job: dict) -> bool:
    if not (job["ran"] and job["end"] and _leaf(job).startswith(VM_STOP_JOB)):
        return False
    step = _step(job, VM_STOP_STEP)
    return (step.get("conclusion") if step else job["conclusion"]) == "success"


def _start_stopped_at(job: dict) -> str | None:
    """When a start job's own step stopped the VM (the API's time string), or None when it did not."""
    if not (job["ran"] and _leaf(job).startswith(VM_START_JOB)):
        return None
    step = _step(job, VM_START_STOP_STEP)
    if not step or step.get("conclusion") != "success":
        return None
    at = step.get("completed_at")
    return at if _time(at) else job["completed_at"]


def vm_time(jobs: list[dict]) -> tuple[bool, int | None, str | None]:
    """(a VM was started, the seconds it was on, why that is unknown). ``jobs`` are ``_job`` rows."""
    starts = [j for j in jobs if _started_the_vm(j)]
    if not starts:
        asked = any(_leaf(j).startswith(VM_START_JOB) for j in jobs)
        return False, 0, "the VM was never started" if asked else None
    stops = [j for j in jobs if _stopped_the_vm(j)]
    stops += [{**j, "end": end} for j in jobs if (end := _time(_start_stopped_at(j)))]
    # The earliest stop ends a start, so a stop job after the start's own one adds no time.
    seconds, detail = _seconds_on(starts, stops)
    return True, seconds, detail


def _seconds_on(starts: list[dict], stops: list[dict]) -> tuple[int | None, str | None]:
    """The seconds a VM was on between each start's ``begin`` and its stop's ``end``, or why that is unknown."""
    spans: list[tuple[datetime, datetime]] = []
    for start in starts:
        later = [s["attempt"] for s in starts if _caller(s) == _caller(start) and s["attempt"] > start["attempt"]]
        ends = [
            s["end"] for s in stops
            if _caller(s) == _caller(start) and start["begin"] and s["end"] >= start["begin"]
            # A later attempt's stop ends this start only when that attempt did not start the VM again itself.
            and start["attempt"] <= s["attempt"] < min(later, default=s["attempt"] + 1)
        ]
        if not ends:
            return None, (f"the job '{start['name']}' (attempt {start['attempt']}) started the VM and no job "
                          "completed its stop, so the VM time is unknown")
        spans.append((start["begin"], min(ends)))
    seconds, reached = 0.0, None
    for begin, end in sorted(spans):  # one VM: batch cells that overlap are counted once
        begin = max(begin, reached) if reached else begin
        seconds += max(0.0, (end - begin).total_seconds())
        reached = max(end, reached) if reached else end
    return round(seconds), None


def _command_step(job: dict, command: str) -> dict | None:
    return next((s for s in job["steps"] if str(s.get("name") or "").startswith(command)), None)


def azure_vm_time(jobs: list[dict]) -> tuple[int | None, str | None]:
    """(the seconds the Azure VM was on, why that is unknown), with the Google VM's rules for pairs and re-runs."""
    starts, stops = [], []
    for job in (j for j in jobs if j["ran"]):
        if _leaf(job).startswith(AZURE_START_JOB):
            step = _command_step(job, AZURE_START_STEP)
            if step is None or step.get("conclusion") != "skipped":
                starts.append({**job, "begin": _time(step.get("completed_at")) if step else None})
        elif _leaf(job).startswith(AZURE_STOP_JOBS):
            step = _command_step(job, AZURE_STOP_STEP)
            end = _time(step.get("completed_at")) if step and step.get("conclusion") == "success" else None
            if end:
                stops.append({**job, "end": end})
    return _seconds_on(starts, stops)


def older_vm(jobs: list[dict]) -> tuple[str, int | None, float | None, str | None] | None:
    """(name, seconds, USD per hour, why unknown) of a machine these jobs ran on that is not the Google VM, or None.
    ``jobs`` are ``_job`` rows. What is not known is None: never our VM's price, and never $0."""
    ran = [j for j in jobs if j["ran"]]
    google = any(_started_the_vm(j) for j in jobs)
    azure = [j for j in ran if _leaf(j).startswith(AZURE_START_JOB)
             and (_command_step(j, AZURE_START_STEP) or {}).get("conclusion") != "skipped"]
    other = next((m.group(1) for j in ran if (m := _OTHER_VM_START.match(_leaf(j)))), None)
    if azure and not google and not other:
        # The start step names no machine: only the runner of the task jobs says it was the Linux one.
        # A job whose runner was lost has no steps (not "ran"), and still names the runner it was given to.
        labels = [j["labels"] for j in jobs if j["conclusion"] != "skipped" and j["labels"]
                  and not any(x.startswith(_HOSTED_LABELS) for x in j["labels"])]
        if not labels or not all(any(x == _LINUX_RUNNER or x.startswith(f"{_LINUX_RUNNER}-") for x in found) for found in labels):
            return AZURE_VM_NAME, None, None, "ran on an Azure VM whose size, and so price, is not recorded"
        seconds, detail = azure_vm_time(jobs)
        return AZURE_VM_NAME, seconds, AZURE_VM_USD_PER_HOUR, detail
    if azure or other:
        name = f"{other} VM" if other else AZURE_VM_NAME
        return name, None, None, "ran on more than one machine, or one whose price is not recorded"
    # A label of our own or a just-in-time one is as unknown as "self-hosted"; a job with no label never got a runner.
    if not google and any(j["labels"] and ("self-hosted" in j["labels"]
                          or not any(x.startswith(_HOSTED_LABELS) for x in j["labels"])) for j in ran):
        return "self-hosted runner", None, None, "ran on a self-hosted runner, whose price is not recorded"
    return None


def _reports_owed(job: dict) -> int:
    if _leaf(job) == SANITY_JOB:
        return sum(s.get("name") in SANITY_MODEL_STEPS and s.get("conclusion") != "skipped" for s in job["steps"])
    return int(_leaf(job) in PAID_JOBS or _leaf(job).startswith(f"{SPLIT_JOB} ("))


def run_cost_record(run: dict, jobs: list[dict]) -> dict | None:
    """The ``run_costs`` row of a workflow run, from the API's run object and every job of every attempt
    (``filter=all``). None when no job ran at all, such as an old /bench comment run
    for a comment that was not /bench."""
    run_id = run.get("id")
    if not isinstance(run_id, int) or isinstance(run_id, bool):
        raise ValueError("the run has no numeric id")
    rows: list[dict] = []
    seen = set()
    for job in sorted((_job(j) for j in jobs if isinstance(j, dict)), key=lambda j: j["attempt"]):
        # A re-run of failed jobs lists the others again with the same times: count them once.
        same = (job["name"], job["started_at"], job["completed_at"])
        if same not in seen:
            seen.add(same)
            rows.append(job)
    if all(j["conclusion"] == "skipped" for j in rows):
        return None
    finished = run.get("status") == "completed"
    used_vm, vm_seconds, detail = vm_time(rows)
    name, price = (VM_NAME, VM_USD_PER_HOUR) if used_vm else (None, None)
    older = older_vm(rows)
    if older:
        name, vm_seconds, price, detail = older
    if not finished:
        vm_seconds, detail = None, "the run had not finished"
    ran = [j for j in rows if j["ran"]]
    hosted = [j for j in ran if "self-hosted" not in j["labels"] and any(x.startswith(_HOSTED_LABELS) for x in j["labels"])]
    runner_seconds: int | None = None
    if finished and (not ran or any(j["labels"] for j in ran)) and all(j["seconds"] is not None for j in hosted):
        runner_seconds = sum(j["seconds"] for j in hosted)
    attempt = run.get("run_attempt")
    # For an old /bench comment run or a batch, the run's head commit is not the code its cells measured.
    measured = run.get("event") != "issue_comment" and not str(run.get("path") or "").startswith(".github/workflows/benchmark.yml")
    return {
        "run_id": run_id,
        "workflow": _text(run.get("name")),
        "title": _text(run.get("display_title"), 500),
        "event": _text(run.get("event"), 40),
        "conclusion": _text(run.get("conclusion"), 40),
        "attempt": attempt if isinstance(attempt, int) else None,
        "git_sha": _text(run.get("head_sha"), 64) if measured else None,
        "run_url": _text(run.get("html_url"), 500),
        "created_at": _time(run.get("created_at")),
        "first_job_at": min((j["begin"] for j in ran if j["begin"]), default=None),
        "finished_at": max((j["end"] for j in ran if j["end"]), default=None) if finished else None,
        "vm": name,
        "vm_seconds": vm_seconds,
        "vm_usd_per_hour": price,
        "vm_cost_usd": None if vm_seconds is None else round(vm_seconds / 3600 * (price or 0.0), 4),
        "runner_seconds": runner_seconds,
        # Each execution owes a report: ``rows`` already counts a job listed again by a later attempt once.
        "paid_cells": sum(_reports_owed(j) for j in ran),
        "grader_ran": any(_leaf(j) in GRADER_JOBS for j in ran),
        # ``stopped_vm_at`` is kept for evals.cloud_bill, which has no steps to read it from.
        "jobs": [{k: j[k] for k in ("name", "conclusion", "started_at", "completed_at", "seconds")}
                 | ({"stopped_vm_at": at} if (at := _start_stopped_at(j)) else {}) for j in rows[:MAX_JOBS]],
        "detail": detail,
    }
