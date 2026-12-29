"""Re-running a macOS test job that no Mac picked up (scripts/mac_rerun.py). Fully offline: a fake ``gh``."""

from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import pytest
import yaml

from tests.ci.conftest import load_script

ROOT = Path(__file__).resolve().parents[2]
WF = ROOT / ".github" / "workflows" / "mac-rerun.yml"
CI: dict[str, Any] = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
mr = load_script("mac_rerun")
REPO = "o/r"
SHA = "a" * 40
NEW = "b" * 40
ROOM = "Run room tasks (Mac)"
NOW = datetime(2026, 12, 25, 12, tzinfo=timezone.utc)


def _run(run_id: int = 1, *, event: str = "pull_request", branch: str = "feat", sha: str = SHA, attempt: int = 1,
         status: str = "completed", conclusion: str | None = "cancelled", repo: str = REPO) -> dict[str, Any]:
    return {"id": run_id, "run_number": run_id, "event": event, "head_branch": branch, "head_sha": sha,
            "run_attempt": attempt, "status": status, "conclusion": conclusion, "head_repository": {"full_name": repo}}


class GitHub:
    """The answers ``gh api`` gives. A run whose Mac job was dropped is the default."""

    def __init__(self, *runs: dict[str, Any]) -> None:
        self.runs = list(runs)
        self.pulls = {"feat": SHA}
        self.refs = {"main": SHA, "feat": SHA}
        self.jobs: dict[int, dict[str, Any]] = {}
        self.room: dict[int, dict[str, Any]] = {}  # a run's "Run room tasks (Mac)" job, only for the runs listed
        self.more: list[dict[str, Any]] = []  # other jobs of every run
        self.other_notes: dict[int, str] = {}  # a job id -> a note that differs from ``notes``
        self.earlier: list[dict[str, Any]] = []  # jobs of earlier attempts, listed only with filter=all
        self.notes = mr.DROPPED_NOTE + " even after multiple attempts"
        self.posts: list[list[str]] = []
        self.gets: list[str] = []
        self.fail: dict[str, bytes] = {}  # a part of a path -> the error text of every call to it
        self.on_get: Any = None
        self.on_post: Any = None

    def job(self, run_id: int) -> dict[str, Any]:
        return {"id": run_id * 10, "name": mr.JOB_NAME, "conclusion": "cancelled", "runner_id": 0, "steps": [],
                **self.jobs.get(run_id, {})}

    def __call__(self, args: list[str], **_: Any) -> subprocess.CompletedProcess[bytes]:
        assert args[0] == "api"
        if args[1:3] == ["--method", "POST"]:
            self.posts.append(args[3:])
            if "post" in self.fail:
                return subprocess.CompletedProcess(args, 1, b"", self.fail["post"])
            if self.on_post:
                self.on_post(args[3])
            return subprocess.CompletedProcess(args, 0, b"", b"")
        path = args[1]
        self.gets.append(path)
        for part, error in self.fail.items():
            if part in path:
                return subprocess.CompletedProcess(args, 1, b"", error)
        if self.on_get:
            self.on_get(path)
        data = self.answer(path)
        if data is None:
            return subprocess.CompletedProcess(args, 1, b"", b"gh: Not Found (HTTP 404)")
        return subprocess.CompletedProcess(args, 0, json.dumps(data).encode(), b"")

    def answer(self, path: str) -> Any:
        if "/workflows/ci.yml/runs?" in path:
            assert re.search(r"created=%3E%3D\d{4}-\d\d-\d\dT", path), path
            return {"workflow_runs": self.runs if path.endswith("&page=1") else []}
        if "/jobs?filter=all" in path:
            return {"jobs": self.earlier}
        if found := re.search(r"/actions/runs/(\d+)/jobs\?filter=latest", path):
            run_id = int(found[1])
            jobs = [{"id": 9999, "name": "Lint", "conclusion": "success"}, self.job(run_id), *self.more]
            if run_id in self.room:
                jobs.append({"id": run_id * 10 + 1, "name": ROOM, "conclusion": "cancelled", "runner_id": 0,
                             "steps": [], **self.room[run_id]})
            return {"jobs": jobs}
        if found := re.search(r"/actions/runs/(\d+)$", path):
            return next(run for run in self.runs if run["id"] == int(found[1]))
        if found := re.search(r"/check-runs/(\d+)/", path):
            return [{"message": self.other_notes.get(int(found[1]), self.notes)}]
        if "/pulls?" in path:
            branch = unquote(path.split("head=o:")[1].split("&")[0])
            sha = self.pulls.get(branch)
            return [] if sha is None else [{"head": {"ref": branch, "sha": sha, "repo": {"full_name": REPO}}}]
        if "/git/ref/heads/" in path:
            sha = self.refs.get(unquote(path.split("/git/ref/heads/")[1]))
            return None if sha is None else {"object": {"sha": sha}}
        raise AssertionError(path)

    def reruns(self) -> list[str]:
        return [post[0] for post in self.posts if post[0].endswith("/rerun")]

    def gate_starts(self) -> list[list[str]]:
        return [post for post in self.posts if "pr-gate.yml" in post[0]]


class Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []
        self.on_sleep: Any = None

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds
        if self.on_sleep:
            self.on_sleep()


@pytest.fixture()
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    fake = Clock()
    monkeypatch.setattr(mr, "time", fake)
    return fake


def _use(monkeypatch: pytest.MonkeyPatch, github: GitHub) -> GitHub:
    monkeypatch.setattr(mr.gate_common, "run_gh", github)
    return github


def _sweep(monkeypatch: pytest.MonkeyPatch, github: GitHub) -> list[Any]:
    _use(monkeypatch, github)
    return mr.sweep(REPO, NOW, False)[0]


def test_only_the_dropped_mac_job_is_posted(monkeypatch: pytest.MonkeyPatch) -> None:
    github = GitHub(_run(7))
    assert [(r.run_id, r.attempt, r.wakes_gate) for r in _sweep(monkeypatch, github)] == [(7, 1, True)]
    assert github.posts == [["repos/o/r/actions/jobs/70/rerun"]]


@pytest.mark.parametrize(
    ("event", "branch", "wakes"),
    [("schedule", "main", False), ("push", "main", False), ("workflow_dispatch", "main", False),
     ("workflow_dispatch", "feat", True), ("pull_request", "feat", True)],
)
def test_each_group_kind_is_re_run(monkeypatch: pytest.MonkeyPatch, event: str, branch: str, wakes: bool) -> None:
    github = GitHub(_run(event=event, branch=branch))
    assert [r.wakes_gate for r in _sweep(monkeypatch, github)] == [wakes]
    assert github.reruns() == ["repos/o/r/actions/jobs/10/rerun"]


def test_the_groups_are_the_ones_ci_derives() -> None:
    def group(event: str, branch: str = "main") -> Any:
        return mr.group_of(_run(event=event, branch=branch))

    assert group("push") == group("workflow_dispatch") == ("main",)
    assert group("schedule") == ("nightly",)
    assert group("workflow_dispatch", "x") == ("dispatch", "x")
    assert group("pull_request", "x") == ("pr", REPO, "x")
    assert group("push", "x") is None and group("release") is None
    # A change to ci.yml's grouping must be looked at here too.
    assert CI["concurrency"]["group"] == (
        "ci-${{ github.event_name == 'schedule' && 'nightly' || "
        "github.event_name == 'workflow_dispatch' && github.ref != 'refs/heads/main' && "
        "format('nightly-dispatch-{0}', github.ref) || github.event.pull_request.number || github.ref }}"
    )
    assert CI["jobs"]["test-macos"]["name"] == mr.JOB_NAME


@pytest.mark.parametrize(
    ("older", "newer"),
    [("push", "workflow_dispatch"), ("pull_request", "pull_request"), ("schedule", "schedule")],
)
def test_a_superseded_run_is_never_re_run(monkeypatch: pytest.MonkeyPatch, older: str, newer: str) -> None:
    branch = "feat" if older == "pull_request" else "main"
    for status in ("completed", "in_progress", "queued"):
        github = GitHub(_run(2, event=newer, branch=branch, status=status, conclusion="success"),
                        _run(1, event=older, branch=branch))
        assert _sweep(monkeypatch, github) == [] and github.posts == []


@pytest.mark.parametrize("status", ["queued", "in_progress"])
def test_an_older_run_someone_re_ran_by_hand_is_not_cancelled(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], status: str,
) -> None:
    github = GitHub(_run(2), _run(1, attempt=2, status=status, conclusion=None))
    _leave(monkeypatch, capsys, github, "another run in its group is not finished")


def test_a_run_in_another_group_does_not_supersede(monkeypatch: pytest.MonkeyPatch) -> None:
    github = GitHub(_run(2, event="schedule", branch="main", conclusion="success"),
                    _run(1, event="push", branch="main"),
                    _run(3, branch="main", repo="someone/fork", conclusion="success"))
    assert [r.run_id for r in _sweep(monkeypatch, github)] == [1]


def _leave(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], github: GitHub, reason: str) -> None:
    assert _sweep(monkeypatch, github) == [] and github.posts == []
    assert reason in capsys.readouterr().out


@pytest.mark.parametrize(
    ("run", "setup", "reason"),
    [
        (_run(repo="someone/fork"), {}, "comes from a fork"),
        (_run(event="release"), {}, "concurrency group is unknown"),
        (_run(attempt=4), {}, "attempt 4: re-run it by hand"),
        (_run(), {"pulls": {}}, "pull request is closed or merged"),
        (_run(), {"pulls": {"feat": NEW}}, "has a newer head"),
        (_run(event="push", branch="main"), {"refs": {"main": NEW}}, "has a newer commit"),
        (_run(event="workflow_dispatch"), {"refs": {}}, "branch is gone"),
        (_run(), {"jobs": {1: {"name": "Test (macOS)"}}}, "has no Mac job"),
        (_run(), {"jobs": {1: {"conclusion": "failure", "runner_id": 5, "steps": [{}]}}}, "ended failure"),
        (_run(), {"jobs": {1: {"runner_id": 5}}}, "a runner took"),
        (_run(), {"jobs": {1: {"steps": [{}]}}}, "a runner took"),
        # A newer push also cancels a job that has no runner: only the note tells the two apart.
        (_run(), {"notes": "Canceling since a higher priority waiting request for ci-1 exists"}, "another reason"),
    ],
)
def test_each_reason_to_leave_a_run_alone(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
                                          run: dict[str, Any], setup: dict[str, Any], reason: str) -> None:
    github = GitHub(run)
    for name, value in setup.items():
        setattr(github, name, value)
    _leave(monkeypatch, capsys, github, reason)


# ---------- KAN-603: the second Mac job, "Run room tasks (Mac)" ----------

GREEN = {"conclusion": "success", "runner_id": 5, "steps": [{}]}


def test_the_room_job_name_is_the_one_ci_gives_its_mac_leg() -> None:
    job = CI["jobs"]["run-room-tasks"]
    (mac,) = [row for row in job["strategy"]["matrix"]["include"] if row["os"].startswith("macos")]
    assert job["name"].replace("${{ matrix.system }}", mac["system"]) == ROOM == mr.ROOM_JOB_NAME
    assert mr.JOB_NAMES == (mr.JOB_NAME, mr.ROOM_JOB_NAME)


def test_a_dropped_room_job_alone_is_re_run(monkeypatch: pytest.MonkeyPatch) -> None:
    github = GitHub(_run())
    github.jobs, github.room = {1: GREEN}, {1: {}}
    assert [r.run_id for r in _sweep(monkeypatch, github)] == [1]
    assert github.reruns() == ["repos/o/r/actions/jobs/11/rerun"]


DROPPED_AT = {"started_at": "2026-01-01T10:00:00Z", "completed_at": "2026-01-01T10:15:00Z"}


def test_both_mac_jobs_dropped_are_re_run_one_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """KAN-603: always one job by id. In attempt 2 GitHub lists the other as a copy with a new id, the same times
    and no annotations, so its note is read from the attempt that dropped it, and the next sweep re-runs it."""
    github = GitHub(_run())
    github.jobs, github.room = {1: dict(DROPPED_AT)}, {1: dict(DROPPED_AT)}
    assert len(_sweep(monkeypatch, github)) == 1
    assert github.posts == [["repos/o/r/actions/jobs/10/rerun"]]

    later = GitHub(_run(attempt=2))
    later.jobs, later.room = {1: GREEN}, {1: {**DROPPED_AT, "id": 12}}
    later.other_notes = {12: ""}
    later.earlier = [{"id": 11, "name": ROOM, "conclusion": "cancelled", "runner_id": 0, "steps": [], **DROPPED_AT}]
    assert len(_sweep(monkeypatch, later)) == 1
    assert later.posts == [["repos/o/r/actions/jobs/12/rerun"]]


@pytest.mark.parametrize(
    "earlier",
    [
        [],
        [{"started_at": "2026-01-01T09:00:00Z"}],  # another drop of the same job, not this one's original
        [{"name": "Lint"}],
    ],
)
def test_a_note_is_only_borrowed_from_the_same_job(
    monkeypatch: pytest.MonkeyPatch, earlier: list[dict[str, Any]]
) -> None:
    github = GitHub(_run(attempt=2))
    github.jobs, github.room, github.other_notes = {1: GREEN}, {1: {**DROPPED_AT, "id": 12}}, {12: ""}
    github.earlier = [
        {"id": 11, "name": ROOM, "conclusion": "cancelled", "runner_id": 0, "steps": [], **DROPPED_AT, **row}
        for row in earlier
    ]
    assert _sweep(monkeypatch, github) == [] and github.posts == []


def test_the_job_dropped_longest_ago_goes_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """A job dropped again must not use up every attempt while the other one waits."""
    github = GitHub(_run(attempt=2))
    github.jobs = {1: {"started_at": "2026-01-01T11:00:00Z"}}
    github.room = {1: dict(DROPPED_AT)}
    _sweep(monkeypatch, github)
    assert github.posts == [["repos/o/r/actions/jobs/11/rerun"]]


@pytest.mark.parametrize(
    "room", [{"conclusion": "failure", "runner_id": 5, "steps": [{}]}, {"runner_id": 5}],
)
def test_a_room_job_that_really_failed_is_never_re_run(monkeypatch: pytest.MonkeyPatch, room: dict[str, Any]) -> None:
    github = GitHub(_run())
    github.room = {1: room}
    _sweep(monkeypatch, github)
    assert github.reruns() == ["repos/o/r/actions/jobs/10/rerun"]  # the test job's drop only
    github = GitHub(_run())
    github.jobs, github.room = {1: GREEN}, {1: room}
    assert _sweep(monkeypatch, github) == [] and github.posts == []


def test_a_room_job_cancelled_by_a_newer_push_is_left(monkeypatch: pytest.MonkeyPatch) -> None:
    github = GitHub(_run())
    github.jobs, github.room, github.other_notes = {1: GREEN}, {1: {}}, {11: "Canceling since a newer request"}
    assert _sweep(monkeypatch, github) == [] and github.posts == []


def test_two_dropped_jobs_keep_the_attempt_limit(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    github = GitHub(_run(attempt=4))
    github.room = {1: {}}
    _leave(monkeypatch, capsys, github, "attempt 4: re-run it by hand")


def test_green_and_unfinished_runs_are_not_looked_at(monkeypatch: pytest.MonkeyPatch) -> None:
    github = GitHub(_run(1, conclusion="success"), _run(2, status="in_progress", conclusion=None, branch="x"))
    assert _sweep(monkeypatch, github) == []
    assert len(github.gets) == 1


def test_attempt_three_is_still_re_run(monkeypatch: pytest.MonkeyPatch) -> None:
    assert [r.attempt for r in _sweep(monkeypatch, GitHub(_run(attempt=3)))] == [3]


@pytest.mark.parametrize("change", ["head", "newer run", "attempt", "gone"])
def test_both_checks_are_read_again_before_the_write(monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    github = GitHub(_run())
    head_reads: list[str] = []

    def on_get(path: str) -> None:
        if "/pulls?" in path:
            head_reads.append(path)
            if change == "head" and len(head_reads) == 2:
                github.pulls = {"feat": NEW}
        elif "/check-runs/" in path:  # after the first look at the runs, before the second
            if change == "newer run":
                github.runs.insert(0, _run(2, status="queued", conclusion=None))
            elif change == "attempt":
                github.runs[0] = _run(attempt=2, status="in_progress", conclusion=None)
            elif change == "gone":
                github.runs = []

    # The first listing is answered before any change: the sweep holds its own copy.
    github.on_get = on_get
    github.runs = list(github.runs)
    assert _sweep(monkeypatch, github) == [] and github.posts == []
    assert sum("/workflows/" in p for p in github.gets) == 2


@pytest.mark.parametrize("part", ["/jobs?", "/check-runs/", "/pulls?"])
def test_an_unreadable_answer_is_never_taken_as_dropped(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], clock: Clock, part: str
) -> None:
    github = GitHub(_run())
    github.fail = {part: b"gh: (HTTP 403)"}
    _leave(monkeypatch, capsys, github, "skipped, could not read")


def test_a_5xx_is_tried_three_times_and_other_errors_once(monkeypatch: pytest.MonkeyPatch, clock: Clock) -> None:
    for error, tries in ((b"gh: (HTTP 502)", 3), (b"gh: (HTTP 403)", 1)):
        github = _use(monkeypatch, GitHub(_run()))
        github.fail = {"/jobs?": error}
        mr.sweep(REPO, NOW, False)
        assert sum("/jobs?" in path for path in github.gets) == tries and github.posts == []


def test_a_run_list_that_cannot_be_read_stops_the_sweep(monkeypatch: pytest.MonkeyPatch, clock: Clock) -> None:
    github = _use(monkeypatch, GitHub(_run()))
    github.fail = {"/workflows/": b"gh: (HTTP 500)"}
    assert mr.run(REPO, False) == 1  # red, so it is seen
    assert github.posts == [] and clock.sleeps == [5, 10]  # the 5xx retries, and no wait


def test_it_waits_for_the_re_run_then_sweeps_again_and_wakes_the_gate_once(
    monkeypatch: pytest.MonkeyPatch, clock: Clock
) -> None:
    github = _use(monkeypatch, GitHub(_run()))

    def on_post(path: str) -> None:
        if path.endswith("/rerun"):
            attempt = github.runs[0]["run_attempt"]
            clock.on_sleep = lambda: github.runs.__setitem__(0, _run(
                attempt=attempt + 1, conclusion="cancelled" if attempt == 1 else "success"))

    github.on_post = on_post
    assert mr.run(REPO, False) == 0
    # Dropped twice: two re-runs, one gate start after the run that was not dropped again.
    assert github.reruns() == ["repos/o/r/actions/jobs/10/rerun"] * 2
    assert github.gate_starts() == [["repos/o/r/actions/workflows/pr-gate.yml/dispatches", "-f", "ref=main"]]
    assert github.posts[-1] == github.gate_starts()[0]
    assert clock.sleeps == [mr.POLL_S, mr.POLL_S]


def test_a_green_completion_starts_a_sweep() -> None:
    """A gate-started run on main fires no workflow_run, so any finished CI run has to look for its drop."""
    text = WF.read_text(encoding="utf-8")
    assert yaml.safe_load(text)[True]["workflow_run"]["types"] == ["completed"]
    assert "workflow_run.conclusion" not in text
    assert mr.WINDOW.total_seconds() == 24 * 3600


def _finish(github: GitHub, run_id: int, conclusion: str = "success") -> None:
    at = next(i for i, item in enumerate(github.runs) if item["id"] == run_id)
    github.runs[at] = {**github.runs[at], "run_attempt": 2, "conclusion": conclusion}


def test_a_new_drop_is_re_run_while_another_re_run_is_in_flight(
    monkeypatch: pytest.MonkeyPatch, clock: Clock, capsys: pytest.CaptureFixture[str]
) -> None:
    github = _use(monkeypatch, GitHub(_run(1)))
    posted_at: dict[str, float] = {}

    def on_post(path: str) -> None:
        posted_at.setdefault(path, clock.now)

    def on_sleep() -> None:
        if clock.now == 2 * mr.POLL_S:  # a drop on main appears; run 1 still lists as completed, attempt 1
            github.runs.insert(0, _run(2, event="push", branch="main"))
        elif clock.now == 20 * mr.POLL_S:
            _finish(github, 1)
        elif clock.now == 30 * mr.POLL_S:
            _finish(github, 2)

    github.on_post, clock.on_sleep = on_post, on_sleep
    assert mr.run(REPO, False) == 0
    assert github.reruns() == ["repos/o/r/actions/jobs/10/rerun", "repos/o/r/actions/jobs/20/rerun"]
    assert posted_at["repos/o/r/actions/jobs/20/rerun"] == mr.SWEEP_S < 20 * mr.POLL_S
    assert len(github.gate_starts()) == 1
    out = capsys.readouterr().out
    assert out.count("finished without success") == 1 and out.count("re-ran job") == 2


def test_the_gate_is_woken_as_each_batch_finishes(monkeypatch: pytest.MonkeyPatch, clock: Clock) -> None:
    github = _use(monkeypatch, GitHub(_run(2, branch="other"), _run(1)))
    github.pulls["other"] = SHA
    woken_at: list[float] = []

    def on_post(path: str) -> None:
        if "pr-gate.yml" in path:
            woken_at.append(clock.now)

    def on_sleep() -> None:
        if clock.now == mr.POLL_S:
            _finish(github, 1)
        elif clock.now == 8 * mr.POLL_S:
            _finish(github, 2)

    github.on_post, clock.on_sleep = on_post, on_sleep
    assert mr.run(REPO, False) == 0
    assert len(github.reruns()) == 2
    assert woken_at == [mr.POLL_S, 8 * mr.POLL_S]


def test_a_repeat_sweep_with_nothing_new_prints_nothing(
    monkeypatch: pytest.MonkeyPatch, clock: Clock, capsys: pytest.CaptureFixture[str]
) -> None:
    github = _use(monkeypatch, GitHub(_run(1), _run(2, branch="gone")))
    assert mr.run(REPO, False) == 0
    out = capsys.readouterr().out
    assert sum("/workflows/" in path for path in github.gets) > 10  # it kept sweeping
    assert out.count("closed or merged") == 1 and out.count("finished without success") == 1


def test_a_re_run_on_main_does_not_wake_the_gate(monkeypatch: pytest.MonkeyPatch, clock: Clock) -> None:
    github = _use(monkeypatch, GitHub(_run(event="push", branch="main")))
    clock.on_sleep = lambda: github.runs.__setitem__(
        0, _run(event="push", branch="main", attempt=2, conclusion="success"))
    assert mr.run(REPO, False) == 0
    assert len(github.reruns()) == 1 and github.gate_starts() == []


def test_waiting_ends_at_the_limit(monkeypatch: pytest.MonkeyPatch, clock: Clock,
                                   capsys: pytest.CaptureFixture[str]) -> None:
    github = _use(monkeypatch, GitHub(_run()))
    assert mr.run(REPO, False) == 0  # the listing never changes: the re-run never shows as finished
    assert clock.now == mr.LIMIT_S == 70 * 60
    assert len(github.reruns()) == 1 and github.gate_starts() == []
    assert "not finished in time" in capsys.readouterr().out


def test_a_refused_re_run_is_reported_and_not_waited_for(monkeypatch: pytest.MonkeyPatch, clock: Clock) -> None:
    github = _use(monkeypatch, GitHub(_run()))
    github.fail = {"post": b"gh: (HTTP 403)"}
    assert mr.run(REPO, False) == 1
    assert len(github.posts) == 1 and clock.sleeps == []


def test_a_dry_run_only_prints(monkeypatch: pytest.MonkeyPatch, clock: Clock,
                               capsys: pytest.CaptureFixture[str]) -> None:
    github = _use(monkeypatch, GitHub(_run()))
    assert mr.run(REPO, True) == 0
    assert github.posts == [] and clock.sleeps == []
    assert "would re-run job 10" in capsys.readouterr().out


def test_a_branch_name_is_passed_as_data(monkeypatch: pytest.MonkeyPatch) -> None:
    branch = "x&y#$(id)/z?"
    github = GitHub(_run(branch=branch))
    github.pulls = {branch: SHA}
    assert len(_sweep(monkeypatch, github)) == 1
    (path,) = {p for p in github.gets if "/pulls?" in p}
    assert "head=o:x%26y%23%24%28id%29%2Fz%3F&" in path


def test_the_workflow_shape() -> None:
    text = WF.read_text(encoding="utf-8")
    doc = yaml.safe_load(text)
    on = doc[True]
    assert set(on) == {"workflow_run", "schedule", "workflow_dispatch"}
    assert on["workflow_run"] == {"workflows": [CI["name"]], "types": ["completed"]}
    assert on["schedule"] == [{"cron": "*/30 * * * *"}]
    assert doc["permissions"] == {} and "secrets." not in text
    (job,) = doc["jobs"].values()
    assert job["permissions"] == {"contents": "read", "actions": "write", "checks": "read", "pull-requests": "read"}
    assert job["concurrency"] == {"group": "mac-rerun", "cancel-in-progress": False}
    assert job["timeout-minutes"] == 80 and mr.LIMIT_S < 80 * 60
    assert job["if"] == "github.ref == 'refs/heads/main'"
    checkout, sweep = job["steps"]
    assert re.fullmatch(r"actions/checkout@[0-9a-f]{40}", checkout["uses"])
    assert checkout["with"] == {"ref": "${{ github.event.repository.default_branch }}", "persist-credentials": False}
    assert sweep["run"] == "python3 scripts/mac_rerun.py"
    assert sweep["env"] == {"REPO": "${{ github.repository }}", "GH_TOKEN": "${{ github.token }}"}


def test_the_gate_sweep_starts_on_the_dispatch_this_script_sends() -> None:
    gate = yaml.safe_load((ROOT / ".github" / "workflows" / mr.GATE_WORKFLOW).read_text(encoding="utf-8"))
    condition = " ".join(gate["jobs"]["sweep"]["if"].split())
    assert condition.startswith("github.ref == 'refs/heads/main' && ( github.event_name == 'workflow_dispatch' ||")
    assert "workflow_dispatch" in gate[True]
