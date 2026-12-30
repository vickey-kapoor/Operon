"""KAN-580: one place decides a run's state, and the list, status and report agree. Offline, no model."""

from __future__ import annotations

import json
import os
import re
import socket
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from operon.api import run_state, step_feed, ws_stream
from operon.api.runtime import loops, tasks
from operon.api.server import app
from operon.core.runtime import current_runtime
from operon.models.common import RunFailureCause, RunStatus, StopReason
from operon.models.state import AgentState
from operon.store.background_writer import bg_writer
from operon.store.checkpoints import mark_interrupted_runs
from operon.store.owner import claim
from tests.fixtures.frontdoor import CLICK_SAVE, build_loop


def _record(status: RunStatus = RunStatus.RUNNING, run_id: str = "r1", **kw) -> AgentState:
    return AgentState(run_id=run_id, intent="x", status=status, **kw)


def _saved(root: Path, record: AgentState, *, age_s: float = 0.0, server_up_s: float = 0.0) -> Path:
    """Write the run as saved ``age_s`` ago, with this server started ``server_up_s`` ago."""
    run_dir = root / record.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "state.json"
    path.write_text(record.model_dump_json(), encoding="utf-8")
    then = time.time() - age_s
    os.utime(path, (then, then))
    current_runtime().started_at = time.time() - server_up_s
    return run_dir


def _fields(record: AgentState, root: Path, **kw) -> dict:
    return run_state.state_fields(record, run_state.gather(record, root), **kw)


@pytest.mark.parametrize(("status", "state", "label", "over"), [
    (RunStatus.SUCCEEDED, "finished", "Finished", True),
    (RunStatus.FAILED, "couldnt_finish", "Couldn't finish", True),
    (RunStatus.CANCELLED, "stopped", "Stopped", True),
    (RunStatus.WAITING_FOR_USER, "needs_you", "Needs you", False),
])
def test_a_saved_ending_or_pause_decides_the_state(tmp_path: Path, status, state, label, over) -> None:
    record = _record(status)
    _saved(tmp_path, record, age_s=10_000)
    got = _fields(record, tmp_path)
    assert (got["state"], got["state_label"], got["over"]) == (state, label, over)


@pytest.mark.parametrize(("interrupted_from", "steps", "state", "over"), [
    (RunStatus.RUNNING, 2, "needs_you", False),
    (RunStatus.WAITING_FOR_USER, 0, "needs_you", False),
    (RunStatus.RUNNING, 0, "never_started", False),
    (RunStatus.PENDING, 0, "never_started", False),
])
def test_an_interrupted_run_needs_you_unless_it_never_started(tmp_path, interrupted_from, steps, state, over) -> None:
    record = _record(RunStatus.WAITING_FOR_USER, stop_reason=StopReason.INTERRUPTED,
                     interrupted_from=interrupted_from, step_count=steps)
    _saved(tmp_path, record, age_s=10_000)
    got = _fields(record, tmp_path)
    assert (got["state"], got["over"]) == (state, over)
    if state == "never_started":
        assert got["state_note"] == {
            "title": "This task never started",
            "text": "Operon closed before the first step was finished. Press Resume to start it."}


def _checkpoints(monkeypatch: pytest.MonkeyPatch, on: bool) -> None:
    monkeypatch.setenv("OPERON_CHECKPOINTS", "on" if on else "off")


@pytest.mark.parametrize("on", [True, False])
def test_a_dead_run_names_the_way_on_that_exists(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on) -> None:
    _checkpoints(monkeypatch, on)
    record = _record(step_count=2)
    _saved(tmp_path, record, age_s=10_000, server_up_s=100)
    assert _fields(record, tmp_path)["state_note"]["text"] == (
        "Restart Operon to resume it, or start it again." if on else "Start it again to finish it.")
    record.step_count = 0
    text = _fields(record, tmp_path)["state_note"]["text"]
    assert text.endswith("Restart Operon to resume it, or start it again." if on else "Nothing was done.")
    if on:  # the promise: the next start's scan flags exactly this run, and a resume is then offered
        assert mark_interrupted_runs(tmp_path, min_age_s=120.0) == ["r1"]


@pytest.mark.parametrize("status", [RunStatus.PENDING, RunStatus.RUNNING])
def test_without_an_owner_file_only_an_old_run_from_before_this_server_is_abandoned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status,
) -> None:
    _checkpoints(monkeypatch, False)
    record = _record(status)
    _saved(tmp_path, record, age_s=10_000, server_up_s=100)
    assert _fields(record, tmp_path)["state"] == "never_started"
    record.step_count = 2
    got = _fields(record, tmp_path)
    assert got["state"] == "couldnt_finish" and got["over"] is True
    assert got["state_note"] == {"title": "Operon closed before this task was done",
                                 "text": "Start it again to finish it."}
    _saved(tmp_path, record, age_s=10_000, server_up_s=20_000)  # saved while this server was up
    assert _fields(record, tmp_path)["state"] == "working"
    _saved(tmp_path, record, age_s=60, server_up_s=1)  # before the server, but just now
    assert _fields(record, tmp_path)["state"] == "working"


def test_a_run_this_process_holds_is_working_however_old_its_file_is(tmp_path: Path) -> None:
    record = _record(RunStatus.PENDING)
    _saved(tmp_path, record, age_s=10_000)
    current_runtime().run("r1").created_here = True
    assert _fields(record, tmp_path)["state"] == "working"
    context = current_runtime().run("r1")
    context.created_here = False
    context.auto_run_task = SimpleNamespace(done=lambda: False)
    assert _fields(record, tmp_path)["state"] == "working"
    context.auto_run_task = SimpleNamespace(done=lambda: True)
    assert _fields(record, tmp_path)["state"] == "never_started"


def test_looking_at_a_run_creates_no_context(tmp_path: Path) -> None:
    record = _record()
    _saved(tmp_path, record, age_s=10_000)
    _fields(record, tmp_path)
    assert current_runtime().peek_run("r1") is None


def test_an_owner_file_decides_over_the_age(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    record = _record(step_count=1)
    run_dir = _saved(tmp_path, record, age_s=10_000)
    claim(run_dir)  # this live process
    assert _fields(record, tmp_path)["state"] == "working"
    _saved(tmp_path, record, age_s=0, server_up_s=100)
    monkeypatch.setattr("operon.store.owner.pid_alive", lambda pid: False)
    assert _fields(record, tmp_path)["state"] == "couldnt_finish"


def test_a_run_kept_only_in_memory_or_with_no_state_file_is_working(tmp_path: Path) -> None:
    current_runtime().started_at = time.time() + 1
    assert _fields(_record(), None)["state"] == "working"
    assert _fields(_record(), tmp_path)["state"] == "working"  # nothing saved to judge by


def _never_started(tmp_path: Path, *, environment: str, cost: float | None) -> str:
    record = _record(RunStatus.PENDING)
    _saved(tmp_path, record, age_s=10_000)
    evidence = run_state.gather(record, tmp_path, environment=environment, cost_of=lambda run_id: cost)
    return run_state.state_fields(record, evidence)["state_note"]["text"]


def test_never_started_claims_only_what_the_run_folder_shows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _checkpoints(monkeypatch, False)
    nothing = "Operon closed before the first step. Nothing was done."
    assert _never_started(tmp_path, environment="browser", cost=0.0) == (
        "Operon closed before the first step. Nothing was done and it cost nothing.")
    assert _never_started(tmp_path, environment="browser", cost=None) == nothing
    assert _never_started(tmp_path, environment="browser", cost=0.02) == nothing
    assert _never_started(tmp_path, environment="desktop", cost=0.0) == nothing
    step = tmp_path / "r1" / "step_1"
    step.mkdir()
    assert _never_started(tmp_path, environment="browser", cost=None) == nothing  # an empty folder is nothing
    (step / "before.png").write_bytes(b"x")
    assert _never_started(tmp_path, environment="browser", cost=0.0) == (
        "Operon closed before the first step was finished.")


@pytest.mark.parametrize(("done_checked", "shot", "text"), [
    (True, True, "A separate check agreed the task was done."),
    (False, True, "Nothing double-checked it, so compare it with the picture."),
    (False, False, "Nothing double-checked it."),
    (None, True, "No check was saved for this task."),
])
def test_the_finished_note_says_who_checked(done_checked, shot, text) -> None:
    got = run_state.state_fields(_record(RunStatus.SUCCEEDED), run_state.Evidence(), done_checked=done_checked,
                                 last_step={"screenshot_url": "/s" if shot else None})
    assert got["state_note"] == {"title": "Finished", "text": text}


def test_the_page_words_every_sentence_about_the_check() -> None:
    """The Run room's ``CHECK_WORDS`` repeats these sentences; a changed one would be shown unworded."""
    script = (Path(run_state.__file__).with_name("runroom") / "runroom.js").read_text(encoding="utf-8")
    table = script[script.index("var CHECK_WORDS = {"):]
    worded = re.findall(r'^\s*"([^"]+)":', table[:table.index("};")], re.MULTILINE)
    said = {run_state._note(run_state.RunState.FINISHED, None, None, checked, shot)["text"]
            for checked, shot in ((True, True), (False, True), (False, False))}
    assert set(worded) == said


def test_every_failure_cause_has_a_note_that_never_quotes_the_error() -> None:
    for cause in RunFailureCause:
        record = _record(RunStatus.FAILED, failure_cause=cause, failure_detail="Traceback zz-raw-zz",
                         max_steps=7)
        note = run_state.state_fields(record, run_state.Evidence())["state_note"]
        assert note["title"] and note["text"], cause
        assert "zz-raw-zz" not in note["title"] + note["text"], cause
        assert "{n}" not in note["text"], cause
    ran_out = _record(RunStatus.FAILED, stop_reason=StopReason.MAX_STEP_LIMIT_REACHED, max_steps=7)
    note = run_state.state_fields(ran_out, run_state.Evidence())["state_note"]
    assert note["title"] == "Operon ran out of steps" and "all 7 steps" in note["text"]
    unknown = run_state.state_fields(_record(RunStatus.FAILED), run_state.Evidence())["state_note"]
    assert unknown["title"] == "Operon couldn't finish this task"


@pytest.mark.parametrize(("cause", "title", "words", "below"), [
    (RunFailureCause.COST_LIMIT, "This task reached its dollar limit", "OPERON_MAX_TASK_USD", None),
    (RunFailureCause.TIME_LIMIT, "This task reached a time limit", "OPERON_MAX_STEP_SECONDS",
     "The exact limit is in the report below."),
    (RunFailureCause.MODEL_GAVE_UP, "Operon gave up on this task", "more detail",
     "What it said is in the report below."),
    (RunFailureCause.RUN_CRASHED, "Operon hit an error of its own", "Try again.",
     "The exact error is in the report below."),
    (RunFailureCause.OTHER, "Operon couldn't finish this task", "word the task differently",
     "Details are in the report below."),
])
def test_a_note_points_below_only_when_the_run_saved_something(cause, title, words, below) -> None:
    def note(**kw) -> dict:
        record = _record(RunStatus.FAILED, failure_cause=cause, **kw)
        return run_state.state_fields(record, run_state.Evidence())["state_note"]

    bare, saved = note(), note(failure_detail="what happened")
    assert bare["title"] == saved["title"] == title
    assert words in bare["text"] and "report below" not in bare["text"]
    assert saved["text"] == (f"{bare['text']} {below}" if below else bare["text"])
    # A bare stop reason gives the summary a line of details, but not the run's own words.
    stopped = note(stop_reason=StopReason.COMPLETION_UNVERIFIED)["text"]
    assert stopped == (saved["text"] if cause is RunFailureCause.OTHER else bare["text"])


async def test_a_follow_up_works_and_leaves_the_ended_run_as_it_was(server) -> None:
    async with _client() as client:
        first = (await client.post("/app/api/runs", json={"intent": "Save the form"})).json()["run_id"]
        await client.post(f"/app/api/runs/{first}/stop", json={"by_person": True})
        await bg_writer.flush()
        before = await _views(client, first)
        started = await client.post("/app/api/runs", json={"intent": "Now close it", "follow_up_of": first})
        assert started.status_code == 202, started.text
        second = started.json()["run_id"]
        await bg_writer.flush()
        status, _report, row = await _views(client, second)
        after = await _views(client, first)
    assert second != first
    for view in (status, row):
        assert (view["state"], view["state_label"], view["over"]) == ("working", "Working", False)
    for old, new in zip(before, after, strict=True):
        assert [new[key] for key in ("state", "state_label", "over")] == ["stopped", "Stopped", True]
        assert old.get("state_note") == new.get("state_note")


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path))
    monkeypatch.setattr(tasks, "schedule_auto_run", lambda loop, run_id, max_steps: None)
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    monkeypatch.setattr(loops, "get_agent_loop", lambda: loop)
    monkeypatch.setattr(loops, "desktop_loop_holds_run", lambda run_id: False)
    monkeypatch.setattr(ws_stream, "publish_event", lambda event: None)
    return loop


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8080")


async def _views(client: httpx.AsyncClient, run_id: str) -> list[dict]:
    status = (await client.get(f"/app/api/runs/{run_id}")).json()
    report = (await client.get(f"/app/api/runs/{run_id}/report")).json()
    rows = (await client.get("/app/api/runs")).json()["runs"]
    return [status, report, next(row for row in rows if row["run_id"] == run_id)]


@pytest.mark.parametrize(("body", "title"), [
    ({"by_person": True}, "You stopped this task"),
    (None, "This task was stopped"),
])
async def test_a_stop_says_who_stopped_and_every_view_agrees(server, tmp_path, body, title) -> None:
    async with _client() as client:
        started = await client.post("/app/api/runs", json={"intent": "Save the form"})
        run_id = started.json()["run_id"]
        stopped = await client.post(f"/app/api/runs/{run_id}/stop", **({"json": body} if body else {}))
        assert stopped.status_code == 200, stopped.text
        await bg_writer.flush()
        status, report, row = await _views(client, run_id)
    saved = AgentState.model_validate_json((tmp_path / run_id / "state.json").read_text(encoding="utf-8"))
    assert saved.stopped_by_person is bool(body)
    assert status["state_note"] == report["state_note"] == {
        "title": title, "text": "Operon had not taken a step yet."}
    for view in (status, report, row):
        assert (view["state"], view["state_label"], view["over"]) == ("stopped", "Stopped", True)
    assert status["outcome"] == row["outcome"] == "Stopped"  # the keys others read are unchanged


async def test_stopping_an_ended_run_does_not_claim_the_person_did_it(server, tmp_path) -> None:
    async with _client() as client:
        run_id = (await client.post("/app/api/runs", json={"intent": "Save the form"})).json()["run_id"]
        await client.post(f"/app/api/runs/{run_id}/stop")
        again = (await client.post(f"/app/api/runs/{run_id}/stop", json={"by_person": True})).json()
    assert again["state_note"]["title"] == "This task was stopped"


def _kill_owner(run_dir: Path) -> None:
    owner = {"pid": 2_000_000_000, "created": 1, "host": socket.gethostname()}  # no such process
    (run_dir / "owner.json").write_text(json.dumps(owner), encoding="utf-8")


@pytest.mark.parametrize("on", [True, False])
async def test_an_abandoned_run_reads_the_same_everywhere_and_is_not_called_done(
    server, tmp_path, monkeypatch: pytest.MonkeyPatch, on,
) -> None:
    _checkpoints(monkeypatch, on)
    run_id = server.run_store.create_run("Save the form").run_id
    if on:
        _kill_owner(tmp_path / run_id)
    then = time.time() - 10_000
    os.utime(tmp_path / run_id / "state.json", (then, then))
    current_runtime().started_at = time.time() - 100
    async with _client() as client:
        status, report, row = await _views(client, run_id)
    for view in (status, report, row):
        assert (view["state"], view["state_label"], view["over"]) == ("never_started", "Never started", True)
        assert view.get("done", False) is False
    assert status["state_note"] == report["state_note"]
    assert status["state_note"]["title"] == "This task never started"


@pytest.mark.parametrize(("steps", "state", "label"), [
    (0, "never_started", "Never started"), (1, "needs_you", "Needs you"),
])
async def test_a_resumed_run_is_working_in_status_and_list(
    server, tmp_path, monkeypatch: pytest.MonkeyPatch, steps, state, label,
) -> None:
    _checkpoints(monkeypatch, True)
    record = server.run_store.create_run("Save the form")
    run_id = record.run_id
    record.status, record.step_count = RunStatus.RUNNING, steps
    await server.run_store.save_state(record)
    await bg_writer.flush()
    _kill_owner(tmp_path / run_id)
    assert mark_interrupted_runs(tmp_path) == [run_id]
    server.run_store._runs.clear()  # as after the restart: read from the flagged file
    async with _client() as client:
        status, _report, row = await _views(client, run_id)
        for view in (status, row):
            assert (view["state"], view["state_label"], view["over"]) == (state, label, False)
        resumed = await client.post(f"/app/api/runs/{run_id}/resume-interrupted")
        assert resumed.status_code == 200, resumed.text
        await bg_writer.flush()
        status, _report, row = await _views(client, run_id)
    for view in (status, row):
        assert (view["state"], view["state_label"], view["over"]) == ("working", "Working", False)


@pytest.mark.parametrize(("detail", "failure", "line"), [
    ("Boom  happened", "ValueError: boom happened.", "Step 1: Clicked failed"),
    ("ValueError: boom happened while saving", "boom happened", "Step 1: Clicked failed"),
    ("no element there", "boom happened", "Step 1: Clicked (no element there)"),
    ("no element there", None, "Step 1: Clicked (no element there)"),
])
def test_the_run_error_is_not_repeated_on_the_failed_step(detail, failure, line) -> None:
    ctx = step_feed.FeedContext("run-x", Path("."), "browser", [], set(), set())
    step = {"step": 1, "action_type": "click", "label": "Clicked", "ok": False, "detail": detail, "text": None}
    card = step_feed.finished_summary(
        ctx, [step], succeeded=False, done_checked=None, final_message=None, failure_detail=failure)
    assert card["could_not"] == [line]


@pytest.mark.parametrize(("error", "reason", "kept"), [
    ("x" * 450 + " button gone", "button gone", True),  # past the cut of the shown error
    ("button gone " + "x" * 450, "button gone", False),
    ("y" * 450, "y" * 450, False),  # the reason starts with the whole shown error
])
def test_a_step_reason_is_dropped_only_when_the_shown_error_holds_it(error, reason, kept) -> None:
    ctx = step_feed.FeedContext("run-x", Path("."), "browser", [], set(), set())
    step = {"step": 1, "action_type": "click", "label": "Clicked", "ok": False, "detail": reason, "text": None}
    card = step_feed.finished_summary(
        ctx, [step], succeeded=False, done_checked=None, final_message=None, failure_detail=error)
    assert card["could_not"] == [f"Step 1: Clicked ({reason})" if kept else "Step 1: Clicked failed"]
