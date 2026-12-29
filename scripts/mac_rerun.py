"""Re-run the macOS jobs of CI that GitHub dropped because no Mac was free.

A dropped job ends "cancelled" with no runner and no steps, and its check run says it was not acquired. A job
cancelled by a newer push looks the same except for that note, so the note decides. Only dropped jobs are re-run
(GitHub also re-runs the jobs that need them; one at a time, see ``dropped_job``), and only in the newest run of its concurrency group: re-running an
older run would cancel the newer one (ci.yml has cancel-in-progress).

A run started or re-run with GITHUB_TOKEN fires no ``workflow_run`` event, so this script waits for what it
re-ran and wakes the PR gate itself, and it keeps sweeping while it waits, so a new drop is not held up.
Anything it cannot read is left alone. Stdlib and ``gh`` only.

    REPO=owner/name python3 scripts/mac_rerun.py [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections.abc import Collection
from datetime import datetime, timedelta, timezone
from typing import Any, NamedTuple
from urllib.parse import quote

import gate_common

WORKFLOW = "ci.yml"
GATE_WORKFLOW = "pr-gate.yml"
JOB_NAME = "Test (macOS, Python 3.14)"
ROOM_JOB_NAME = "Run room tasks (Mac)"  # KAN-603: the Mac leg of the run-room-tasks matrix
JOB_NAMES = (JOB_NAME, ROOM_JOB_NAME)
DROPPED_NOTE = "The job was not acquired by Runner of type hosted"
# A run is re-run only while its attempt is below this (re-runs by hand count). ci.yml's nightly report holds the
# same number as MAC_MAX_ATTEMPTS; a test keeps the two equal.
MAX_ATTEMPTS = 4
WINDOW = timedelta(hours=24)
POLL_S = 60
SWEEP_S = 5 * 60  # sweep again this often while waiting
LIMIT_S = 70 * 60
_REPO_RE = re.compile(r"[\w.-]+/[\w.-]+")
_HTTP_5XX = re.compile(rb"HTTP 5\d\d")


class Unreadable(Exception):
    """GitHub did not give an answer that can be trusted."""


class Missing(Unreadable):
    """GitHub answered HTTP 404."""


class Rerun(NamedTuple):
    run_id: int
    attempt: int  # the attempt that was dropped
    wakes_gate: bool  # its checks belong to a pull request's head


def say(text: str) -> None:
    print(text, flush=True)


def read(path: str) -> Any:
    """One GET as JSON. HTTP 5xx is tried three times."""
    for attempt in (1, 2, 3):
        proc = gate_common.run_gh(["api", path])
        if proc is not None and proc.returncode == 0:
            try:
                return json.loads(proc.stdout.decode("utf-8"))
            except ValueError as exc:  # UnicodeError is one too
                raise Unreadable(f"{path}: not JSON") from exc
        err = proc.stderr if proc is not None else b""
        if b"HTTP 404" in err:
            raise Missing(f"{path}: not found")
        if attempt == 3 or not _HTTP_5XX.search(err):
            break
        time.sleep(attempt * 5)
    raise Unreadable(f"{path}: the call failed")


def post(path: str, *fields: str) -> bool:
    """One POST, never retried: a repeated re-run or dispatch could act twice. The next sweep looks again."""
    args = ["api", "--method", "POST", path]
    for field in fields:
        args += ["-f", field]
    proc = gate_common.run_gh(args)
    return proc is not None and proc.returncode == 0


def read_pages(path: str, key: str) -> list[dict[str, Any]]:
    """Every item of a paged ``{key: [...]}`` answer. A part that cannot be read fails the whole list."""
    items: list[dict[str, Any]] = []
    for page in range(1, 11):
        data = read(f"{path}&page={page}")
        part = data.get(key) if isinstance(data, dict) else None
        if not isinstance(part, list) or not all(isinstance(item, dict) for item in part):
            raise Unreadable(f"{path}: no {key} list")
        items += part
        if len(part) < 100:
            return items
    raise Unreadable(f"{path}: too many {key} to read")


def list_runs(repo: str, now: datetime) -> list[dict[str, Any]]:
    since = (now - WINDOW).strftime("%Y-%m-%dT%H:%M:%SZ")
    runs = read_pages(f"repos/{repo}/actions/workflows/{WORKFLOW}/runs?per_page=100&created=%3E%3D{since}",
                      "workflow_runs")
    for run in runs:
        if gate_common.positive_id(run.get("id")) is None or gate_common.positive_id(run.get("run_number")) is None:
            raise Unreadable("a listed run has no id or number")
    return runs


def _head_repo(run: dict[str, Any]) -> str | None:
    repo = run.get("head_repository")
    name = repo.get("full_name") if isinstance(repo, dict) else None
    return name if isinstance(name, str) else None


def group_of(run: dict[str, Any]) -> tuple[str, ...] | None:
    """The run's concurrency group, the way ci.yml's ``concurrency.group`` derives it."""
    event, branch = run.get("event"), run.get("head_branch")
    if event == "schedule":
        return ("nightly",)
    if not isinstance(branch, str) or not branch:
        return None
    if event == "pull_request":
        # ci.yml groups by PR number; one head branch has one open PR into main, so the branch stands for it.
        return ("pr", _head_repo(run) or "", branch)
    if event in ("push", "workflow_dispatch") and branch == "main":
        return ("main",)
    if event == "workflow_dispatch":
        return ("dispatch", branch)
    return None


def superseded(run: dict[str, Any], runs: list[dict[str, Any]]) -> str | None:
    """Why re-running ``run`` could cancel another run of its concurrency group, or None when it cannot."""
    others = [other for other in runs if other["id"] != run["id"] and group_of(other) == group_of(run)]
    if any(other["run_number"] > run["run_number"] for other in others):
        return "a newer run is in its group"
    if any(other.get("status") != "completed" for other in others):  # an older run that was re-run by hand
        return "another run in its group is not finished"
    return None


def stale_head(repo: str, run: dict[str, Any]) -> str | None:
    """Why the run's commit is no longer current, or None when it still is."""
    branch, sha = str(run["head_branch"]), run.get("head_sha")
    if run.get("event") == "pull_request":
        owner = repo.split("/")[0]
        pulls = read(f"repos/{repo}/pulls?state=open&base=main&head={owner}:{quote(branch, safe='')}&per_page=100")
        if not isinstance(pulls, list):
            raise Unreadable("the pull request list is not a list")
        heads = []
        for pull in pulls:
            head = pull.get("head") if isinstance(pull, dict) else None
            if not isinstance(head, dict):
                raise Unreadable("a pull request has no head")
            if head.get("ref") == branch and _head_repo({"head_repository": head.get("repo")}) == repo:
                heads.append(head.get("sha"))
        if not heads:
            return "its pull request is closed or merged"
        return None if isinstance(sha, str) and sha in heads else "the pull request has a newer head"
    try:
        ref = read(f"repos/{repo}/git/ref/heads/{quote(branch)}")
    except Missing:
        return "its branch is gone"
    target = ref.get("object") if isinstance(ref, dict) else None
    tip = target.get("sha") if isinstance(target, dict) else None
    if not isinstance(tip, str):
        raise Unreadable("the branch has no tip")
    return None if tip == sha else "the branch has a newer commit"


def has_note(repo: str, job_id: int) -> bool:
    notes = read(f"repos/{repo}/check-runs/{job_id}/annotations?per_page=100")
    if not isinstance(notes, list):
        raise Unreadable("the annotations are not a list")
    return any(isinstance(note, dict) and DROPPED_NOTE in str(note.get("message")) for note in notes)


def earlier_copies(repo: str, run_id: int, job: dict[str, Any]) -> list[int]:
    """The ids ``job`` had in earlier attempts of the run.

    A job that a re-run leaves alone is listed again under a new id, with the same times and no annotations.
    """
    if not job.get("started_at"):
        return []
    same = ("name", "started_at", "completed_at", "conclusion", "runner_id", "steps")
    every = read_pages(f"repos/{repo}/actions/runs/{run_id}/jobs?filter=all&per_page=100", "jobs")
    found = [gate_common.positive_id(other.get("id")) for other in every
             if other.get("id") != job.get("id") and all(other.get(key) == job.get(key) for key in same)]
    return [job_id for job_id in found if job_id is not None]


def dropped_id(repo: str, run_id: int, job: dict[str, Any]) -> tuple[int | None, str]:
    """The id of a Mac job that GitHub dropped, or None and why it was not dropped."""
    if job.get("conclusion") != "cancelled":
        return None, f"the Mac job ended {job.get('conclusion')}, not dropped"
    if job.get("runner_id") != 0 or job.get("steps") != []:
        return None, "a runner took the Mac job, so it was not dropped"
    job_id = gate_common.positive_id(job.get("id"))
    if job_id is None:
        raise Unreadable("the Mac job has no id")
    if has_note(repo, job_id) or any(has_note(repo, old) for old in earlier_copies(repo, run_id, job)):
        return job_id, "dropped"
    return None, "the Mac job was cancelled for another reason"


def dropped_job(repo: str, run_id: int) -> tuple[int | None, str]:
    """The id of the one Mac job to re-run, or None and why there is none.

    Only ever one job by its id, so nothing that really failed is re-run; a later sweep takes the next one. The
    job dropped longest ago goes first, so one that is dropped again does not use up the other's attempts.
    """
    jobs = read_pages(f"repos/{repo}/actions/runs/{run_id}/jobs?filter=latest&per_page=100", "jobs")
    mac = [job for job in jobs if job.get("name") in JOB_NAMES]
    if not mac or len({job["name"] for job in mac}) != len(mac):
        return None, "it has no Mac job"
    reasons: list[str] = []
    for job in sorted(mac, key=lambda job: (job.get("conclusion") == "success", str(job.get("started_at")))):
        job_id, why = dropped_id(repo, run_id, job)
        if job_id is not None:
            return job_id, why
        reasons.append(why)
    return None, reasons[0]


def consider(repo: str, run: dict[str, Any], runs: list[dict[str, Any]]) -> tuple[int | None, str]:
    """The job to re-run, or None and the reason to leave this run alone."""
    if _head_repo(run) != repo:
        return None, "it comes from a fork"
    if group_of(run) is None:
        return None, "its concurrency group is unknown"
    why_not = superseded(run, runs)
    if why_not:
        return None, why_not
    attempt = gate_common.positive_id(run.get("run_attempt"))
    if attempt is None:
        raise Unreadable("the run has no attempt number")
    job_id, why = dropped_job(repo, run["id"])
    if job_id is None:
        return None, why
    if attempt >= MAX_ATTEMPTS:
        return None, f"the Mac job was dropped, but this was attempt {attempt}: re-run it by hand"
    stale = stale_head(repo, run)
    if stale:
        return None, stale
    return job_id, "dropped"


def still_current(repo: str, run: dict[str, Any], now: datetime) -> str | None:
    """Read "newest in its group" and "head current" again, right before the write."""
    runs = list_runs(repo, now)
    fresh = next((other for other in runs if other["id"] == run["id"]), None)
    if fresh is None or fresh.get("status") != "completed" or fresh.get("run_attempt") != run.get("run_attempt"):
        return "the run changed while it was being checked"
    return superseded(run, runs) or stale_head(repo, run)


def sweep(repo: str, now: datetime, dry_run: bool, in_flight: Collection[int] = (),
          said: dict[int, str] | None = None) -> tuple[list[Rerun], bool]:
    """Re-run every dropped Mac job that is safe to re-run. The second value is False after a failed write.

    A run in ``in_flight`` was already re-run and has not finished: it is not looked at. ``said`` holds the line
    last printed for each run, so a repeat sweep prints only what changed.
    """
    runs = list_runs(repo, now)
    done: list[Rerun] = []
    fine = True
    left = [run for run in runs if run.get("status") == "completed" and run.get("conclusion") != "success"]
    if not said:
        say(f"{len(runs)} runs of {WORKFLOW} in the last {int(WINDOW.total_seconds() // 3600)} h; "
            f"{len(left)} finished without success.")
    said = {} if said is None else said

    def tell(run_id: int, line: str) -> None:
        if said.get(run_id) != line:
            said[run_id] = line
            say(line)

    for run in left:
        if run["id"] in in_flight:
            continue
        name = f"run {run['id']} ({run.get('event')}, {run.get('head_branch')}, attempt {run.get('run_attempt')})"
        try:
            job_id, why = consider(repo, run, runs)
            if job_id is not None:
                why = still_current(repo, run, now) or why
                if why != "dropped":
                    job_id = None
        except Unreadable as exc:
            tell(run["id"], f"{name}: skipped, could not read: {exc}")
            continue
        if job_id is None:
            tell(run["id"], f"{name}: left alone, {why}")
            continue
        if dry_run:
            tell(run["id"], f"{name}: would re-run job {job_id}")
        elif not post(f"repos/{repo}/actions/jobs/{job_id}/rerun"):
            tell(run["id"], f"{name}: the re-run of job {job_id} was refused or failed")
            fine = False
            continue
        else:
            tell(run["id"], f"{name}: re-ran job {job_id}")
        wakes = run.get("event") == "pull_request" or (group_of(run) or ("",))[0] == "dispatch"
        done.append(Rerun(run["id"], run["run_attempt"], wakes))
    return done, fine


def has_finished(repo: str, item: Rerun) -> bool:
    """Whether the re-run of ``item`` is over. An answer that cannot be read means not yet."""
    try:
        run = read(f"repos/{repo}/actions/runs/{item.run_id}")
    except Unreadable as exc:
        say(f"run {item.run_id}: still waiting, could not read: {exc}")
        return False
    attempt = gate_common.positive_id(run.get("run_attempt")) if isinstance(run, dict) else None
    if attempt is None or attempt <= item.attempt or run.get("status") != "completed":
        return False
    say(f"run {item.run_id}: attempt {attempt} finished, {run.get('conclusion')}")
    return True


def wake_gate(repo: str) -> bool:
    """A re-run by GITHUB_TOKEN fires no workflow_run event, so start the PR gate's sweep."""
    if post(f"repos/{repo}/actions/workflows/{GATE_WORKFLOW}/dispatches", "ref=main"):
        say(f"started {GATE_WORKFLOW} on main")
        return True
    say(f"could not start {GATE_WORKFLOW}; its timer is the backup")
    return False


def run(repo: str, dry_run: bool) -> int:
    """Sweep, then poll what was re-run until it has finished, sweeping again on the way."""
    deadline = time.monotonic() + LIMIT_S
    swept = -float(SWEEP_S)
    waiting: dict[int, Rerun] = {}
    finished: list[Rerun] = []  # since the last sweep
    said: dict[int, str] = {}
    fine = True
    while True:
        over = time.monotonic() >= deadline
        again: set[int] = set()
        if not over and (finished or time.monotonic() - swept >= SWEEP_S):
            swept = time.monotonic()
            try:
                reruns, wrote = sweep(repo, datetime.now(timezone.utc), dry_run, waiting, said)
            except Unreadable as exc:
                say(f"sweep stopped, nothing re-run: {exc}")
                reruns, wrote = [], False
            fine = fine and wrote
            waiting.update((item.run_id, item) for item in reruns)
            again = {item.run_id for item in reruns}
        # One start for everything that just finished; a run that was just re-run again is not finished yet.
        if any(item.wakes_gate and item.run_id not in again for item in finished):
            fine = wake_gate(repo) and fine
        if dry_run or over or not waiting:
            break
        time.sleep(POLL_S)
        finished = [item for item in list(waiting.values()) if has_finished(repo, item)]
        for item in finished:
            del waiting[item.run_id]
    if not dry_run:
        for run_id in waiting:
            say(f"run {run_id}: not finished in time, not waited for any longer")
    return 0 if fine else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Re-run a macOS test job that no Mac picked up.")
    parser.add_argument("--dry-run", action="store_true", help="Only read, and say what would be re-run.")
    args = parser.parse_args(argv)
    repo = os.environ.get("REPO", "")
    if _REPO_RE.fullmatch(repo) is None:
        print("mac re-run: REPO must be owner/name", file=sys.stderr)
        return 2
    return run(repo, args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
