"""KAN-489: the live view is told once that a run ended, whichever way it ended."""

from __future__ import annotations

import asyncio
import json
import shutil
import threading

import pytest
from fastapi import HTTPException

from operon.api import frontdoor, ws_stream
from operon.api.routes import browser, desktop, observer
from operon.api.runtime import loops, tasks
from operon.core.runtime import current_runtime
from operon.models.common import (
    ResumeRequest,
    RunStatus,
    RunTaskRequest,
    StepRequest,
    StopRunRequest,
)
from operon.store import background_writer
from operon.store.background_writer import bg_writer
from operon.store.run_store import FileBackedRunStore
from tests.api.test_give_up_wait_api import _make, _step
from tests.fixtures.frontdoor import CLICK_SAVE, PURCHASE, build_loop

STOPS = {
    "front_door": frontdoor.stop,
    "browser": lambda run_id: browser.stop_run(StopRunRequest(run_id=run_id)),
    "desktop": lambda run_id: desktop.desktop_stop_run(StopRunRequest(run_id=run_id)),
}


@pytest.fixture
def events(monkeypatch):
    sent: list[dict] = []
    monkeypatch.setattr(ws_stream, "publish_event", sent.append)
    return sent


def _endings(events) -> list[tuple[str, str]]:
    return [(e["run_id"], e["status"]) for e in events if e["type"] == "run_completed"]


def _on_screen() -> str | None:
    return current_runtime().stream.active_run_id


def _run(monkeypatch, root, *, kind="browser", max_steps=7, action=CLICK_SAVE):
    """A real loop wired in as the browser or the desktop loop, with one run of it on screen."""
    loop, executor = build_loop(monkeypatch, root, [action])
    monkeypatch.setattr(current_runtime(), "desktop_loop" if kind == "desktop" else "browser_loop", loop)
    run_id = loop.run_store.create_run("Save the form", max_steps=max_steps).run_id
    ws_stream.set_active_run(run_id, loop)
    return loop, executor, run_id


@pytest.mark.parametrize("kind", STOPS)
@pytest.mark.parametrize("in_flight", [False, True], ids=["idle", "step_in_flight"])
async def test_a_stop_announces_once_and_clears_the_screen(monkeypatch, tmp_path, events, kind, in_flight):
    loop, _, run_id = _run(monkeypatch, tmp_path, kind=kind)
    step = None
    if in_flight:
        frame, entered = loop.capture_service.capture.return_value, asyncio.Event()

        async def slow(*args, **kwargs):
            entered.set()
            await asyncio.sleep(0.05)
            return frame

        loop.capture_service.capture.side_effect = slow
        route = desktop.desktop_step_run if kind == "desktop" else browser.step_run
        step = asyncio.create_task(route(StepRequest(run_id=run_id)))
        await entered.wait()

    await STOPS[kind](run_id)
    if step is not None:
        await step

    assert _endings(events) == [(run_id, "cancelled")]
    assert _on_screen() is None


@pytest.mark.parametrize("kind", STOPS)
async def test_a_stop_leaves_another_run_on_screen_and_a_second_stop_says_nothing(
    monkeypatch, tmp_path, events, kind
):
    loop, _, run_id = _run(monkeypatch, tmp_path, kind=kind)
    ws_stream.set_active_run("another-run", loop)

    await STOPS[kind](run_id)
    await STOPS[kind](run_id)

    assert _endings(events) == [(run_id, "cancelled")]
    assert _on_screen() == "another-run"


@pytest.mark.parametrize("kind", ["front_door", "desktop"])
async def test_stopping_a_saved_desktop_run_announces_it(monkeypatch, tmp_path, events, kind):
    """A run an earlier process left behind, with no desktop started in this one."""
    monkeypatch.setenv("OPERON_ENVIRONMENT", "fake-billed")
    monkeypatch.setattr(loops, "FileBackedRunStore",
                        lambda environment=None: FileBackedRunStore(tmp_path, environment=environment))
    monkeypatch.setattr(frontdoor, "stored_environment", lambda run_id: "desktop")
    run_id = FileBackedRunStore(tmp_path, environment="desktop").create_run("Open Notepad").run_id
    ws_stream.set_active_run(run_id)

    await STOPS[kind](run_id)
    await STOPS[kind](run_id)

    assert _endings(events) == [(run_id, "cancelled")]
    assert _on_screen() is None and current_runtime().desktop_loop is None


async def test_a_desktop_step_announces_a_pause(monkeypatch, tmp_path, events):
    _, _, run_id = _run(monkeypatch, tmp_path, kind="desktop", action=PURCHASE)

    response = await desktop.desktop_step_run(StepRequest(run_id=run_id))

    assert response.status is RunStatus.WAITING_FOR_USER
    assert [e["type"] for e in events].count("hitl_required") == 1
    assert _endings(events) == []


async def test_a_desktop_step_announces_an_ending(monkeypatch, tmp_path, events):
    _, _, run_id = _run(monkeypatch, tmp_path, kind="desktop", max_steps=1)
    await desktop.desktop_step_run(StepRequest(run_id=run_id))
    assert _endings(events) == []

    response = await desktop.desktop_step_run(StepRequest(run_id=run_id))  # past the limit

    assert response.status is RunStatus.FAILED
    assert _endings(events) == [(run_id, "failed")]
    assert _on_screen() is None


async def test_the_step_limit_waits_for_the_last_step_and_is_announced_once(monkeypatch, tmp_path, events):
    """The auto-run used to fail the run while its last allowed step was still acting."""
    loop, executor, run_id = _run(monkeypatch, tmp_path, max_steps=1)
    real, acting, seen = executor.execute, asyncio.Event(), []

    async def slow(action):
        acting.set()
        await asyncio.sleep(0.1)
        seen.append(((await loop.run_store.get_run(run_id)).status, _endings(events)))
        return await real(action)

    monkeypatch.setattr(executor, "execute", slow)
    step = asyncio.create_task(browser.step_run(StepRequest(run_id=run_id)))
    await acting.wait()
    await asyncio.gather(step, tasks.schedule_auto_run(loop, run_id, 1))

    assert seen == [(RunStatus.RUNNING, [])]
    assert _endings(events) == [(run_id, "failed")]


def _route(kind):
    return desktop.desktop_step_run if kind == "desktop" else browser.step_run


def _crash_after_the_step(monkeypatch, loop, before_crash=None):
    """Every step call does its real work, then crashes before the caller can announce anything."""
    real = loop.step_run

    async def crashing(request, **kwargs):
        await real(request, **kwargs)
        if before_crash is not None:
            await before_crash()
        raise OSError("disk full")

    monkeypatch.setattr(loop, "step_run", crashing)


@pytest.mark.parametrize("how", ["auto_run", "browser", "desktop"])
async def test_a_step_that_ends_its_run_and_then_crashes_announces_the_ending(monkeypatch, tmp_path, events, how):
    """KAN-676."""
    kind = "desktop" if how == "desktop" else "browser"
    loop, _, run_id = _run(monkeypatch, tmp_path, kind=kind, max_steps=1)
    await _route(kind)(StepRequest(run_id=run_id))
    _crash_after_the_step(monkeypatch, loop)

    if how == "auto_run":
        await asyncio.wait_for(tasks.schedule_auto_run(loop, run_id, 1), 10)
    else:
        with pytest.raises(HTTPException) as raised:
            await _route(kind)(StepRequest(run_id=run_id))
        assert raised.value.status_code == 500

    assert (await loop.run_store.get_run(run_id)).status is RunStatus.FAILED
    assert _endings(events) == [(run_id, "failed")]
    assert _on_screen() is None


async def test_a_crash_on_a_run_already_announced_says_nothing_more(monkeypatch, tmp_path, events):
    loop, _, run_id = _run(monkeypatch, tmp_path, max_steps=1)
    await browser.step_run(StepRequest(run_id=run_id))
    await browser.step_run(StepRequest(run_id=run_id))  # past the limit: ends and is announced
    _crash_after_the_step(monkeypatch, loop)

    with pytest.raises(HTTPException):
        await browser.step_run(StepRequest(run_id=run_id))

    assert _endings(events) == [(run_id, "failed")]


async def test_a_crash_while_announcing_an_ending_does_not_announce_it_again(monkeypatch, tmp_path, events):
    """KAN-676."""
    _, _, run_id = _run(monkeypatch, tmp_path, max_steps=1)
    await browser.step_run(StepRequest(run_id=run_id))
    real = ws_stream.run_ended

    def crashing(ended):
        real(ended)
        raise OSError("socket gone")

    monkeypatch.setattr(ws_stream, "run_ended", crashing)
    with pytest.raises(HTTPException):
        await browser.step_run(StepRequest(run_id=run_id))

    assert _endings(events) == [(run_id, "failed")]


@pytest.mark.parametrize("kind", ["browser", "desktop"])
async def test_a_stop_during_a_step_that_then_crashes_announces_only_the_cancel(monkeypatch, tmp_path, events, kind):
    loop, _, run_id = _run(monkeypatch, tmp_path, kind=kind)

    async def stop():
        await STOPS[kind](run_id)

    _crash_after_the_step(monkeypatch, loop, before_crash=stop)
    with pytest.raises(HTTPException):
        await _route(kind)(StepRequest(run_id=run_id))

    assert _endings(events) == [(run_id, "cancelled")]
    assert _on_screen() is None


@pytest.mark.parametrize("parallel", [False, True], ids=["shared_loop", "parallel_run"])
async def test_a_run_stopped_while_it_starts_is_not_put_on_screen(monkeypatch, tmp_path, events, parallel):
    """KAN-676."""
    base, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    monkeypatch.setattr(current_runtime(), "browser_loop", base)
    if parallel:
        monkeypatch.setenv("OPERON_PARALLEL_RUNS", "2")

        def new_loop(*, run_store, memory_store, loop_cls):
            loop = loop_cls(
                capture_service=base.capture_service, perception_service=base.perception_service,
                run_store=run_store, policy_service=base.policy_service, executor=executor,
                verifier_service=base.verifier_service, recovery_manager=base.recovery_manager,
            )
            return loop, executor

        monkeypatch.setattr(loops, "_new_browser_loop", new_loop)
    opening, go, order = asyncio.Event(), asyncio.Event(), []
    real_execute = executor.execute

    async def slow(action):  # the start opening its page
        opening.set()
        await go.wait()
        result = await real_execute(action)
        order.append("opened")
        return result

    monkeypatch.setattr(executor, "execute", slow)
    loop_cls = loops.ParallelRunLoop if parallel else type(base)
    real_cleanup = loop_cls._cleanup_completed_run

    async def cleanup(self, run_id):
        order.append("cleanup")
        await real_cleanup(self, run_id)

    monkeypatch.setattr(loop_cls, "_cleanup_completed_run", cleanup)
    start = asyncio.create_task(frontdoor.begin_run(
        RunTaskRequest(intent="Save the form", start_url="https://example.com/"), "browser",
    ))
    await asyncio.wait_for(opening.wait(), 10)
    [record] = base.run_store.held_runs()

    await browser.stop_run(StopRunRequest(run_id=record.run_id))
    go.set()
    response = await asyncio.wait_for(start, 10)

    assert response.status is RunStatus.CANCELLED
    assert [e["type"] for e in events] == ["run_completed"]
    assert _on_screen() is None and tasks.auto_run_task(record.run_id) is None
    assert order[-2:] == ["opened", "cleanup"]
    if parallel:
        assert current_runtime().run_slots._value == 2 and not current_runtime().run_loops


def _saved_desktop_run(monkeypatch, root, intent="Open Notepad") -> str:
    """A run an earlier process left behind, on screen, with no desktop started in this one."""
    monkeypatch.setenv("OPERON_ENVIRONMENT", "fake-billed")
    monkeypatch.setattr(loops, "FileBackedRunStore",
                        lambda environment=None: FileBackedRunStore(root, environment=environment))
    monkeypatch.setattr(frontdoor, "stored_environment", lambda run_id: "desktop")
    run_id = FileBackedRunStore(root, environment="desktop").create_run(intent).run_id
    ws_stream.set_active_run(run_id)
    return run_id


def _on_disk(root, run_id) -> dict:
    """The run's state.json itself: a store's ``get_run`` may answer from memory (KAN-696)."""
    return json.loads((root / run_id / "state.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("kind", ["front_door", "desktop"])
async def test_two_stops_of_a_saved_run_announce_it_once_while_its_save_is_queued(
    monkeypatch, tmp_path, events, kind
):
    """KAN-676."""
    run_id = _saved_desktop_run(monkeypatch, tmp_path)
    monkeypatch.setattr(bg_writer, "_sync", False)
    release, reads = threading.Event(), []
    real_stop = tasks.stop_run

    async def stop_run(loop, wanted):
        real_get = loop.run_store.get_run  # this stop's own store

        async def get_run(of):
            record = await real_get(of)
            reads.append(of)
            if len(reads) == 2:  # both stops have read the run inside stop_run: the writer may go on
                release.set()
            return record

        monkeypatch.setattr(loop.run_store, "get_run", get_run)
        return await real_stop(loop, wanted)

    monkeypatch.setattr(tasks, "stop_run", stop_run)
    busy = asyncio.ensure_future(bg_writer.run(lambda: release.wait(10)))
    await asyncio.sleep(0)  # the writer takes the wait before either stop queues its save
    try:
        await asyncio.wait_for(asyncio.gather(STOPS[kind](run_id), STOPS[kind](run_id)), 10)
        assert release.is_set()
    finally:
        release.set()
        await asyncio.wait_for(busy, 10)
        await asyncio.wait_for(bg_writer.flush(), 10)

    assert _endings(events) == [(run_id, "cancelled")]
    assert (tmp_path / run_id / "run.jsonl").read_text(encoding="utf-8").count('"run_end"') == 1
    assert _on_screen() is None


async def test_a_desktop_stop_of_a_saved_run_returns_once_its_save_is_on_disk(monkeypatch, tmp_path, events):
    """KAN-676."""
    run_id = _saved_desktop_run(monkeypatch, tmp_path)
    monkeypatch.setattr(bg_writer, "_sync", False)
    release = threading.Event()
    busy = asyncio.ensure_future(bg_writer.run(lambda: release.wait(10)))
    await asyncio.sleep(0)  # the writer takes the wait before the stop queues its save
    try:
        asyncio.get_running_loop().call_later(0.2, release.set)
        await asyncio.wait_for(STOPS["desktop"](run_id), 10)
        assert _on_disk(tmp_path, run_id)["status"] == "cancelled"
    finally:
        release.set()
        await asyncio.wait_for(busy, 10)
        await asyncio.wait_for(bg_writer.flush(), 10)


async def test_a_second_stop_waits_for_the_save_the_first_is_still_waiting_on(monkeypatch, tmp_path, events):
    """KAN-676."""
    run_id = _saved_desktop_run(monkeypatch, tmp_path)
    monkeypatch.setattr(bg_writer, "_sync", False)
    announced, release = asyncio.Event(), threading.Event()

    def publish(event):
        events.append(event)
        if event["type"] == "run_completed":
            announced.set()

    monkeypatch.setattr(ws_stream, "publish_event", publish)
    busy = asyncio.ensure_future(bg_writer.run(lambda: release.wait(10)))
    await asyncio.sleep(0)  # the writer takes the wait before the stop queues its save
    first = asyncio.create_task(STOPS["desktop"](run_id))
    try:
        await asyncio.wait_for(announced.wait(), 10)  # the first stop now waits for its save
        asyncio.get_running_loop().call_later(0.2, release.set)
        await asyncio.wait_for(STOPS["desktop"](run_id), 10)
        assert _on_disk(tmp_path, run_id)["status"] == "cancelled"
    finally:
        release.set()
        await asyncio.wait_for(busy, 10)
        await asyncio.wait_for(first, 10)
        await asyncio.wait_for(bg_writer.flush(), 10)

    assert _endings(events) == [(run_id, "cancelled")]


@pytest.mark.parametrize("kind", ["front_door", "desktop"])
async def test_a_second_stop_saves_again_when_the_first_save_was_lost(monkeypatch, tmp_path, events, kind):
    """KAN-676."""
    run_id = _saved_desktop_run(monkeypatch, tmp_path)
    real = background_writer._replace

    def lose(tmp, path):
        if path.name == "state.json":
            tmp.unlink()  # no swap: the old file stays, as when the disk refuses the write
        else:
            real(tmp, path)

    monkeypatch.setattr(background_writer, "_replace", lose)
    await STOPS[kind](run_id)
    monkeypatch.setattr(background_writer, "_replace", real)
    await STOPS[kind](run_id)

    assert _on_disk(tmp_path, run_id)["status"] == "cancelled"
    assert _endings(events) == [(run_id, "cancelled")]
    assert (tmp_path / run_id / "run.jsonl").read_text(encoding="utf-8").count('"run_end"') == 1


async def test_a_saved_run_whose_stop_failed_can_be_stopped_again(monkeypatch, tmp_path, events):
    run_id = _saved_desktop_run(monkeypatch, tmp_path)
    real = loops.stop_saved_run

    async def failing(run_store, record):
        raise OSError("disk full")

    monkeypatch.setattr(loops, "stop_saved_run", failing)
    with pytest.raises(OSError):
        await STOPS["front_door"](run_id)
    monkeypatch.setattr(loops, "stop_saved_run", real)
    await STOPS["front_door"](run_id)

    assert _endings(events) == [(run_id, "cancelled")]


def _lose_state_saves(monkeypatch):
    """No swap of state.json: the old file stays, as when the disk refuses the write. Returns the real one."""
    real = background_writer._replace

    def lose(tmp, path):
        if path.name == "state.json":
            tmp.unlink()
        else:
            real(tmp, path)

    monkeypatch.setattr(background_writer, "_replace", lose)
    return real


@pytest.mark.parametrize("how", ["direct", "front_door", "timer"])
async def test_a_give_up_end_that_crashes_after_its_ending_was_saved_announces_it_once(
    monkeypatch, tmp_path, events, how
):
    """KAN-686."""
    monkeypatch.setenv("OPERON_WAIT_BEFORE_GIVING_UP", "on")
    loop, executor = _make(monkeypatch, tmp_path)
    monkeypatch.setattr(ws_stream, "publish_event", events.append)  # _make silences it
    loop.on_gave_up_ended = loops._announce_ending
    run_id = loop.run_store.create_run("Save the form").run_id
    await _step(loop, run_id, 2)
    record = await loop.run_store.get_run(run_id)
    question = record.question_id()
    ws_stream.set_active_run(run_id, loop)

    async def break_the_run_folder(_run_id):
        shutil.move(tmp_path / run_id, tmp_path / "moved")
        (tmp_path / run_id).write_text("not a folder", encoding="utf-8")

    monkeypatch.setattr(executor, "aclose_run", break_the_run_folder, raising=False)

    if how == "timer":
        await loop._end_unhelped(run_id, question, 0.0)
    else:
        with pytest.raises(OSError):
            await (loop.end_gave_up if how == "direct" else frontdoor.end_gave_up)(run_id)

    assert record.status is RunStatus.FAILED
    assert _endings(events) == [(run_id, "failed")]
    assert _on_screen() is None
    assert current_runtime().run(run_id).finished_at is not None

    with pytest.raises(ValueError):
        await loop.end_gave_up(run_id)
    assert _endings(events) == [(run_id, "failed")]


def _run_without_a_page(monkeypatch, tmp_path):
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path))
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    monkeypatch.setattr(current_runtime(), "browser_loop", loop)

    async def no_page(run_id):
        return None

    monkeypatch.setattr(executor, "current_url_for_run", no_page, raising=False)
    return loop


async def _look(page: str, run_id: str) -> str:
    """Open the run list or the run page, and return the status it shows for the run."""
    if page == "list":
        runs = (await observer.observer_runs(limit=20))["runs"]
        return next(run["status"] for run in runs if run["run_id"] == run_id)
    return (await observer.observer_run(run_id))["run"]["status"]


def _run_ends(root, run_id) -> list[str]:
    rows = (root / run_id / "run.jsonl").read_text(encoding="utf-8").splitlines()
    return [row["outcome"] for row in map(json.loads, rows) if row.get("record_type") == "run_end"]


@pytest.mark.parametrize("page", ["list", "run"])
async def test_a_look_while_an_ended_runs_save_is_queued_does_not_end_it_again(monkeypatch, tmp_path, page):
    """KAN-686."""
    loop = _run_without_a_page(monkeypatch, tmp_path)
    run_id = loop.run_store.create_run("Save the form", start_url="https://example.com/").run_id
    await browser.step_run(StepRequest(run_id=run_id))
    monkeypatch.setattr(bg_writer, "_sync", False)
    release = threading.Event()
    busy = asyncio.ensure_future(bg_writer.run(lambda: release.wait(10)))
    await asyncio.sleep(0)  # the writer takes the wait before the ending queues its save
    try:
        await loop.run_store.set_status(run_id, RunStatus.SUCCEEDED)
        asyncio.get_running_loop().call_later(0.2, release.set)
        shown = await asyncio.wait_for(_look(page, run_id), 10)
    finally:
        release.set()
        await asyncio.wait_for(busy, 10)
        await asyncio.wait_for(bg_writer.flush(), 10)

    assert _run_ends(tmp_path, run_id) == ["finished"]
    assert shown == "succeeded"


@pytest.mark.parametrize("page", ["list", "run"])
async def test_a_look_after_an_ended_runs_save_was_lost_does_not_end_it_again(monkeypatch, tmp_path, page):
    """KAN-686."""
    loop = _run_without_a_page(monkeypatch, tmp_path)
    run_id = loop.run_store.create_run("Save the form", start_url="https://example.com/").run_id
    await browser.step_run(StepRequest(run_id=run_id))
    real = _lose_state_saves(monkeypatch)
    await loop.run_store.set_status(run_id, RunStatus.SUCCEEDED)
    monkeypatch.setattr(background_writer, "_replace", real)

    assert await _look(page, run_id) == "succeeded"
    loop.run_store._runs.clear()  # as after a restart
    assert await _look(page, run_id) == "succeeded"

    assert _run_ends(tmp_path, run_id) == ["finished"]


@pytest.mark.parametrize("page", ["list", "run"])
async def test_a_look_at_a_stopped_saved_run_whose_save_was_lost_does_not_end_it_again(
    monkeypatch, tmp_path, events, page
):
    """KAN-686."""
    _run_without_a_page(monkeypatch, tmp_path)
    run_id = _saved_desktop_run(monkeypatch, tmp_path, intent="Open Chrome and read the news")
    await FileBackedRunStore(tmp_path, environment="desktop").save_state(
        (await FileBackedRunStore(tmp_path, environment="desktop").get_run(run_id)).model_copy(
            update={"status": RunStatus.RUNNING}
        )
    )
    real = _lose_state_saves(monkeypatch)
    await STOPS["desktop"](run_id)
    monkeypatch.setattr(background_writer, "_replace", real)

    assert await _look(page, run_id) == "cancelled"
    current_runtime().stopped_saved_runs.clear()  # as after a restart
    assert await _look(page, run_id) == "cancelled"

    assert len(_run_ends(tmp_path, run_id)) == 1


async def test_a_look_does_not_save_an_ended_run_whose_file_is_right(monkeypatch, tmp_path):
    """KAN-686."""
    loop = _run_without_a_page(monkeypatch, tmp_path)
    run_id = loop.run_store.create_run("Save the form", start_url="https://example.com/").run_id
    await loop.run_store.set_status(run_id, RunStatus.SUCCEEDED)
    real, swapped = background_writer._replace, []

    def spy(tmp, path):
        swapped.append(path.name)
        real(tmp, path)

    monkeypatch.setattr(background_writer, "_replace", spy)
    assert await _look("run", run_id) == "succeeded"

    assert "state.json" not in swapped


@pytest.mark.parametrize("page", ["list", "run"])
async def test_a_look_tries_the_lost_save_again_until_the_disk_takes_it(monkeypatch, tmp_path, page):
    """KAN-686."""
    loop = _run_without_a_page(monkeypatch, tmp_path)
    run_id = loop.run_store.create_run("Save the form", start_url="https://example.com/").run_id
    await browser.step_run(StepRequest(run_id=run_id))
    real = _lose_state_saves(monkeypatch)
    await loop.run_store.set_status(run_id, RunStatus.SUCCEEDED)

    assert await _look(page, run_id) == "running"
    assert _run_ends(tmp_path, run_id) == ["finished"]
    monkeypatch.setattr(background_writer, "_replace", real)

    assert await _look(page, run_id) == "succeeded"
    assert _run_ends(tmp_path, run_id) == ["finished"]


COMEBACKS = {
    "step": lambda run_id: desktop.desktop_step_run(StepRequest(run_id=run_id)),
    "resume": lambda run_id: desktop.desktop_resume_run(ResumeRequest(run_id=run_id)),
    "approve": frontdoor.approve,
    "answer": lambda run_id: frontdoor.answer(run_id, "blue"),
}


async def _stopped_with_a_lost_save(monkeypatch, root, how) -> str:
    """A saved desktop run, running (for a step) or waiting, stopped while the disk lost the save."""
    run_id = _saved_desktop_run(monkeypatch, root)
    store = FileBackedRunStore(root, environment="desktop")
    record = await store.get_run(run_id)
    record.status = RunStatus.RUNNING if how == "step" else RunStatus.WAITING_FOR_USER
    record.model_question = "Which one?" if how == "answer" else None
    await store.save_state(record)
    real = _lose_state_saves(monkeypatch)
    await STOPS["desktop"](run_id)
    monkeypatch.setattr(background_writer, "_replace", real)
    assert _on_disk(root, run_id)["status"] != "cancelled"
    return run_id


def _start_desktop(monkeypatch, root):
    loop, executor = build_loop(monkeypatch, root, [CLICK_SAVE])
    monkeypatch.setattr(current_runtime(), "desktop_loop", loop)
    return loop, executor


async def _come_back(how, run_id) -> None:
    """Try to bring the run back; a refusal is a fine answer."""
    try:
        await COMEBACKS[how](run_id)
    except (HTTPException, frontdoor.FrontDoorError):
        pass


@pytest.mark.parametrize("how", COMEBACKS)
async def test_a_stopped_saved_run_stays_stopped_in_a_desktop_loop_started_later(
    monkeypatch, tmp_path, events, how
):
    """KAN-696."""
    run_id = await _stopped_with_a_lost_save(monkeypatch, tmp_path, how)
    loop, executor = _start_desktop(monkeypatch, tmp_path)

    await _come_back(how, run_id)
    task = tasks.auto_run_task(run_id)
    if task is not None:
        await asyncio.wait_for(task, 10)

    assert task is None
    assert (await loop.run_store.get_run(run_id)).status is RunStatus.CANCELLED
    assert executor.executed == []
    assert _endings(events) == [(run_id, "cancelled")]
    assert _run_ends(tmp_path, run_id) == ["cancelled"]


@pytest.mark.parametrize("how", COMEBACKS)
async def test_a_stopped_saved_run_starts_no_machine_when_asked_to_go_on(monkeypatch, tmp_path, events, how):
    """KAN-696."""
    run_id = await _stopped_with_a_lost_save(monkeypatch, tmp_path, how)
    starts = []

    async def no_machine():
        starts.append(how)
        raise ValueError("no machine in this test")

    monkeypatch.setattr(loops, "ensure_desktop_provider", no_machine)
    try:
        await _come_back(how, run_id)
    except ValueError:
        pass

    assert starts == []
    assert current_runtime().desktop_loop is None


@pytest.mark.parametrize("kind", ["front_door", "desktop"])
async def test_a_second_stop_with_the_desktop_loop_started_only_saves_again(monkeypatch, tmp_path, events, kind):
    """KAN-696."""
    run_id = await _stopped_with_a_lost_save(monkeypatch, tmp_path, "step")
    _start_desktop(monkeypatch, tmp_path)

    await STOPS[kind](run_id)

    assert _endings(events) == [(run_id, "cancelled")]
    assert _run_ends(tmp_path, run_id) == ["cancelled"]
    assert _on_disk(tmp_path, run_id)["status"] == "cancelled"


async def test_a_second_front_door_stop_keeps_who_stopped_the_run(monkeypatch, tmp_path, events):
    """KAN-696."""
    run_id = _saved_desktop_run(monkeypatch, tmp_path)
    real = _lose_state_saves(monkeypatch)
    await frontdoor.stop(run_id, by_person=True)
    monkeypatch.setattr(background_writer, "_replace", real)

    await frontdoor.stop(run_id)

    assert _on_disk(tmp_path, run_id)["stopped_by_person"] is True
