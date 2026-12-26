"""What one paid benchmark workflow run cost, from GitHub's own record of the run and its jobs (KAN-521), report or not.

The sanity test (``sanity.yml``) gets no record: ``dashboard-data.yml`` does not follow it.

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
# The VM of older runs (KAN-543), whose price is not recorded: a job "Start the <name> VM" other than Google's.
_OTHER_VM_START = re.compile(r"^Start the (?!Google Cloud )(.+) VM\b")
_HOSTED_LABELS = ("ubuntu-", "windows-", "macos-")  # GitHub's own machines, free for this public repo
MAX_JOBS = 500
# The jobs that run paid tasks, one report each, and the jobs that call Mind2Web's grader.
PAID_JOBS = ("Run the OSWorld tasks", "Run one part of the OSWorld full list", "Run the OSWorld 2.0 tasks",
             "Run the Windows Agent Arena tasks", "Run the web tasks", "Run the puzzles", "Run the click-accuracy test")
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
    ran = conclusion != "skipped" and (bool(steps) or conclusion == "success" or raw.get("status") == "in_progress")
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
    return tuple(p for p in job["name"].split(" / ") if not p.startswith((VM_START_JOB, VM_STOP_JOB)))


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


def vm_time(jobs: list[dict]) -> tuple[bool, int | None, str | None]:
    """(a VM was started, the seconds it was on, why that is unknown). ``jobs`` are ``_job`` rows."""
    starts = [j for j in jobs if _started_the_vm(j)]
    if not starts:
        asked = any(_leaf(j).startswith(VM_START_JOB) for j in jobs)
        return False, 0, "the VM was never started" if asked else None
    stops = [j for j in jobs if _stopped_the_vm(j)]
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
            return True, None, (f"the job '{start['name']}' (attempt {start['attempt']}) started the VM and no job "
                                "completed its stop, so the VM time is unknown")
        spans.append((start["begin"], min(ends)))
    seconds, reached = 0.0, None
    for begin, end in sorted(spans):  # one VM: batch cells that overlap are counted once
        begin = max(begin, reached) if reached else begin
        seconds += max(0.0, (end - begin).total_seconds())
        reached = max(end, reached) if reached else end
    return True, round(seconds), None


def other_vm(jobs: list[dict]) -> str | None:
    """The name of a VM these jobs ran on that is not the Google one, or None. ``jobs`` are ``_job`` rows."""
    for job in jobs:
        found = _OTHER_VM_START.match(_leaf(job)) if job["ran"] else None
        if found:
            return f"{found.group(1)} VM"
    if not any(_started_the_vm(j) for j in jobs) and any(j["ran"] and "self-hosted" in j["labels"] for j in jobs):
        return "self-hosted runner"
    return None


def run_cost_record(run: dict, jobs: list[dict]) -> dict | None:
    """The ``run_costs`` row of a workflow run, from the API's run object and every job of every attempt
    (``filter=all``). None when no job ran at all, such as a comment that was not /bench."""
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
    older = other_vm(rows)
    if older:  # its time at our VM's price would be a made-up number, and no Google start would read as $0
        price = "the older Azure VM" if older == "Azure VM" else f"another machine ({older})"
        vm_seconds, detail = None, f"ran on {price}, whose price is not recorded"
    if not finished:
        vm_seconds, detail = None, "the run had not finished"
    ran = [j for j in rows if j["ran"]]
    hosted = [j for j in ran if "self-hosted" not in j["labels"] and any(x.startswith(_HOSTED_LABELS) for x in j["labels"])]
    runner_seconds: int | None = None
    if finished and (not ran or any(j["labels"] for j in ran)) and all(j["seconds"] is not None for j in hosted):
        runner_seconds = sum(j["seconds"] for j in hosted)
    attempt = run.get("run_attempt")
    # For a /bench comment or a batch, the run's head commit is not the code its cells measured.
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
        "vm": older or (VM_NAME if used_vm else None),
        "vm_seconds": vm_seconds,
        "vm_usd_per_hour": VM_USD_PER_HOUR if used_vm and not older else None,
        "vm_cost_usd": None if vm_seconds is None else round(vm_seconds / 3600 * VM_USD_PER_HOUR, 4),
        "runner_seconds": runner_seconds,
        # Each execution owes a report: ``rows`` already counts a job listed again by a later attempt once.
        "paid_cells": sum(_leaf(j) in PAID_JOBS for j in ran),
        "grader_ran": any(_leaf(j) in GRADER_JOBS for j in ran),
        "jobs": [{k: j[k] for k in ("name", "conclusion", "started_at", "completed_at", "seconds")} for j in rows[:MAX_JOBS]],
        "detail": detail,
    }
