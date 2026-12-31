"""KAN-490: a run that lost the live view to a newer one gets it back, and control messages name their run."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from operon.agent import control
from operon.api import frontdoor, ws_stream
from operon.api.routes import desktop
from operon.api.runtime import loops, tasks
from operon.api.runtime.events import publish_run_completed
from operon.core.runtime import current_runtime
from operon.models.common import RunResponse, RunStatus, StopReason
from operon.store.run_store import FileBackedRunStore
from tests.api.test_frontdoor import _client, _start, _use
from tests.fixtures.frontdoor import CLICK_SAVE, build_loop

RUNNING, WAITING = RunStatus.RUNNING, RunStatus.WAITING_FOR_USER


@pytest.fixture
def scheduled(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    monkeypatch.setattr(tasks, "schedule_auto_run", lambda loop, run_id, max_steps: calls.append(run_id))
    return calls


@pytest.fixture
def published(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    sent: list[dict] = []
    monkeypatch.setattr(ws_stream, "publish_event", sent.append)
    return sent


def _on_screen() -> str | None:
    return current_runtime().stream.active_run_id


def _shown(events: list[dict]) -> list[str]:
    return [e["run_id"] for e in events if e["type"] == "run_on_screen"]


def _loop(tmp_path: Path) -> SimpleNamespace:
    """A loop whose resume only sets the saved run running."""
    store = FileBackedRunStore(tmp_path / "runs", environment="browser")

    async def resume_run(run_id, **_kwargs):
        record = await store.set_status(run_id, RUNNING)
        return RunResponse(run_id=run_id, status=record.status, intent=record.intent, step_count=0)

    return SimpleNamespace(run_store=store, resume_run=AsyncMock(side_effect=resume_run), pause_run=AsyncMock())


async def _run(loop, status: RunStatus = RUNNING, *, on_screen: bool = True) -> str:
    run_id = loop.run_store.create_run("x").run_id
    await loop.run_store.set_status(run_id, status)
    if on_screen:
        ws_stream.set_active_run(run_id, loop=loop)
    return run_id


@pytest.mark.parametrize("how", ["approve", "handback"])
async def test_a_run_that_goes_on_through_the_front_door_gets_the_screen_back(
    monkeypatch, tmp_path, scheduled, how: str
) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    events: list[dict] = []
    monkeypatch.setattr(ws_stream, "publish_event", events.append)
    async with _client() as client:
        first = (await _start(client))["run_id"]
        await client.post(f"/app/api/runs/{first}/{'pause' if how == 'approve' else 'takeover'}")
        second = (await _start(client))["run_id"]
        assert _on_screen() == second  # taking over or pausing the first did not move the screen
        response = await client.post(f"/app/api/runs/{first}/{how}")

    assert response.status_code == 200, response.text
    assert _on_screen() == first and _shown(events) == [first]


async def test_a_run_resumed_on_the_desktop_route_gets_the_screen_back(monkeypatch, tmp_path, published) -> None:
    loop = _loop(tmp_path)
    first = await _run(loop, WAITING)
    await _run(loop)
    monkeypatch.setattr(desktop, "_saved_run", loop.run_store.get_run)
    monkeypatch.setattr(loops, "ensure_desktop_provider_for_run", AsyncMock())
    monkeypatch.setattr(desktop, "get_desktop_agent_loop", lambda: loop)

    async with _client() as client:
        response = await client.post("/desktop/resume", json={"run_id": first})

    assert response.status_code == 200, response.text
    assert _on_screen() == first and _shown(published) == [first]


async def test_a_run_stopped_during_its_resume_is_not_put_on_screen(tmp_path, published, scheduled) -> None:
    loop = _loop(tmp_path)
    first = await _run(loop, WAITING)
    second = await _run(loop)

    async def resume_then_stopped(run_id, **_kwargs):
        await loop.run_store.set_status(run_id, RunStatus.CANCELLED)
        return RunResponse(run_id=run_id, status=RUNNING, intent="x", step_count=0)

    loop.resume_run = resume_then_stopped
    await tasks.resume_and_schedule(loop, first)

    assert _on_screen() == second and _shown(published) == []


async def test_a_run_stopped_during_its_hand_back_is_not_put_on_screen(monkeypatch, tmp_path, scheduled) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    events: list[dict] = []
    monkeypatch.setattr(ws_stream, "publish_event", events.append)
    async with _client() as client:
        first = (await _start(client))["run_id"]
        await client.post(f"/app/api/runs/{first}/takeover")
        second = (await _start(client))["run_id"]
    events.clear()
    waiting, release = asyncio.Event(), asyncio.Event()

    async def restore_work_window(run_id: str) -> None:
        waiting.set()  # the run is RUNNING and the hand back has not returned
        await release.wait()

    executor.restore_work_window = restore_work_window
    handing_back = asyncio.create_task(frontdoor.hand_back(first))
    await asyncio.wait_for(waiting.wait(), 5)
    assert (await loop.run_store.get_run(first)).status is RUNNING
    await asyncio.wait_for(frontdoor.stop(first), 5)
    release.set()
    await asyncio.wait_for(handing_back, 5)

    assert (await loop.run_store.get_run(first)).status is RunStatus.CANCELLED
    assert _on_screen() == second and _shown(events) == []

    await frontdoor.stop(second)

    assert _on_screen() is None and _shown(events) == []


@pytest.mark.parametrize("ended", [RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELLED])
async def test_show_run_ignores_an_ended_run(tmp_path, published, ended: RunStatus) -> None:
    loop = _loop(tmp_path)
    stopped = await _run(loop, ended, on_screen=False)
    going = await _run(loop)

    ws_stream.show_run(stopped, loop)

    assert _on_screen() == going and published == []
    assert stopped not in current_runtime().stream.loops


async def test_the_only_run_left_gets_the_screen_after_run_completed(tmp_path, published) -> None:
    loop = _loop(tmp_path)
    first = await _run(loop)
    second = await _run(loop)

    publish_run_completed(second, RunStatus.SUCCEEDED)

    assert _on_screen() == first
    assert [(e["type"], e["run_id"]) for e in published] == [("run_completed", second), ("run_on_screen", first)]


async def test_a_waiting_run_gets_the_screen_when_nothing_runs(tmp_path, published) -> None:
    loop = _loop(tmp_path)
    first = await _run(loop, WAITING)
    second = await _run(loop)

    publish_run_completed(second, RunStatus.SUCCEEDED)

    assert _on_screen() == first and _shown(published) == [first]


async def test_a_running_run_wins_over_a_waiting_one(tmp_path, published) -> None:
    loop = _loop(tmp_path)
    running = await _run(loop)
    await _run(loop, WAITING)
    ended = await _run(loop)

    publish_run_completed(ended, RunStatus.SUCCEEDED)

    assert _on_screen() == running


async def test_with_two_running_none_is_picked_until_one_is_left(tmp_path, published) -> None:
    loop = _loop(tmp_path)
    first = await _run(loop)
    second = await _run(loop)
    third = await _run(loop)

    publish_run_completed(third, RunStatus.SUCCEEDED)
    assert _on_screen() is None and _shown(published) == []

    publish_run_completed(second, RunStatus.FAILED)  # not on screen
    assert _on_screen() == first and _shown(published) == [first]


async def test_an_ended_run_in_the_list_is_never_picked(tmp_path, published) -> None:
    loop = _loop(tmp_path)
    stopped = await _run(loop)
    second = await _run(loop)
    await loop.run_store.set_status(stopped, RunStatus.CANCELLED)  # a stop does not call run_ended

    publish_run_completed(second, RunStatus.SUCCEEDED)

    assert _on_screen() is None and _shown(published) == []
    assert current_runtime().stream.loops == {}


@pytest.mark.parametrize("kind", ["pause", "resume", "override"])
@pytest.mark.parametrize("named", [None, "", 7, "other", "a-run-nobody-has"])
async def test_a_message_that_does_not_name_the_run_on_screen_changes_nothing(
    tmp_path, published, scheduled, kind: str, named
) -> None:
    loop = _loop(tmp_path)
    other = await _run(loop, WAITING)
    on_screen = await _run(loop, WAITING)
    named = other if named == "other" else named
    control.set_override_hint(on_screen, "earlier note")
    message = {"type": kind, "hint": "go left"}
    if named is not None:
        message["run_id"] = named

    await ws_stream._handle_control(message)

    (ack,) = published
    wanted = "that run is not on screen, so nothing was done" if isinstance(named, str) and named else (
        "say which run you mean: send its run_id")
    expected = {"type": "control_ack", "action": kind, "error": wanted}
    if kind == "override":
        expected["hint"] = "go left"
    assert ack == expected  # nothing of the client's run_id comes back
    loop.resume_run.assert_not_awaited()
    loop.pause_run.assert_not_awaited()
    assert control.peek_override_hint(on_screen) == "earlier note"
    assert control.peek_override_hint(other) is None
    assert _on_screen() == on_screen and scheduled == []


async def test_resume_with_no_loop_says_so(monkeypatch, published) -> None:
    monkeypatch.setattr(current_runtime(), "browser_loop", None)
    ws_stream.set_active_run("run-1")

    await ws_stream._handle_control({"type": "resume", "run_id": "run-1"})

    assert published == [{"type": "control_ack", "action": "resume", "run_id": "run-1", "error": "no active run"}]


async def test_an_override_resumes_the_run_it_names_even_if_the_screen_changes(
    tmp_path, published, scheduled
) -> None:
    loop = _loop(tmp_path)
    newer = await _run(loop, WAITING, on_screen=False)
    named = await _run(loop, WAITING)
    read = loop.run_store.get_run

    async def another_run_takes_the_screen(run_id):
        loop.run_store.get_run = read
        ws_stream.set_active_run(newer, loop=_loop(tmp_path / "other"))
        return await read(run_id)

    loop.run_store.get_run = another_run_takes_the_screen

    await ws_stream._handle_control({"type": "override", "run_id": named, "hint": "go left"})

    loop.resume_run.assert_awaited_once()
    assert loop.resume_run.await_args.args == (named,)
    assert scheduled == [named] and published[-1]["run_id"] == named and "error" not in published[-1]


async def test_input_naming_another_run_is_refused(monkeypatch, published) -> None:
    manager = SimpleNamespace(inject_input=AsyncMock(), showing_live_page=True)
    monkeypatch.setattr(current_runtime().stream, "browser_manager", manager)
    ws_stream.set_active_run("run-b")
    monkeypatch.setattr(ws_stream, "_active_run_in_takeover", AsyncMock(return_value=True))

    await ws_stream._handle_control({"type": "inject_input", "input_type": "click", "run_id": "run-a"})

    manager.inject_input.assert_not_awaited()
    assert published == [{"type": "control_ack", "action": "inject_input",
                          "error": "that run is not on screen, so nothing was done"}]
    await ws_stream._handle_control({"type": "inject_input", "input_type": "click", "run_id": "run-b"})
    manager.inject_input.assert_awaited_once()


async def test_input_is_refused_when_the_screen_changes_while_it_is_checked(monkeypatch, published) -> None:
    manager = SimpleNamespace(inject_input=AsyncMock(), showing_live_page=True)
    monkeypatch.setattr(current_runtime().stream, "browser_manager", manager)
    ws_stream.set_active_run("run-a")

    async def another_run_takes_the_screen() -> bool:
        ws_stream.set_active_run("run-b")
        return True

    monkeypatch.setattr(ws_stream, "_active_run_in_takeover", another_run_takes_the_screen)

    await ws_stream._handle_control({"type": "inject_input", "input_type": "click"})  # names no run

    manager.inject_input.assert_not_awaited()
    assert published == [{"type": "control_ack", "action": "inject_input",
                          "error": "that run is not on screen, so nothing was done"}]


@pytest.mark.parametrize("kind", ["desktop_executor", "browser_executor"])
async def test_a_frame_of_a_run_that_left_the_screen_is_dropped(monkeypatch, kind: str) -> None:
    asked = asyncio.Event()

    async def live_frame_png(run_id: str) -> bytes | None:
        if run_id != "run-a":
            return None
        ws_stream.set_active_run("run-b")  # the screen changes while the old run's frame is being taken
        asked.set()
        return b"old"

    stream = current_runtime().stream
    for name in ("browser_manager", "browser_executor", "desktop_executor"):
        monkeypatch.setattr(stream, name, None)
    monkeypatch.setattr(stream, kind, SimpleNamespace(live_frame_png=live_frame_png))
    ws_stream.set_active_run("run-a")
    q: asyncio.Queue = asyncio.Queue(maxsize=10)

    pusher = asyncio.create_task(ws_stream._frame_pusher(q))
    await asyncio.wait_for(asked.wait(), 5)
    await asyncio.sleep(0)
    pusher.cancel()

    assert q.empty()


@pytest.mark.parametrize(("answered", "on_screen"), [(WAITING, True), (RUNNING, False)])
async def test_a_resumed_interrupted_run_is_shown_only_while_it_waits(
    monkeypatch, tmp_path, published, answered: RunStatus, on_screen: bool
) -> None:
    loop = _loop(tmp_path)
    first = await _run(loop, WAITING)
    second = await _run(loop)
    record = SimpleNamespace(stop_reason=StopReason.INTERRUPTED, status=WAITING)

    async def resume_interrupted(loop_, run_id):
        if answered is RUNNING:  # stopped before this answer got back
            await loop.run_store.set_status(run_id, RunStatus.CANCELLED)
        return RunResponse(run_id=run_id, status=answered, intent="x", step_count=0)

    monkeypatch.setenv("OPERON_CHECKPOINTS", "on")
    monkeypatch.setattr(frontdoor, "_require_run", AsyncMock(return_value=(loop, record)))
    monkeypatch.setattr(frontdoor, "run_status", AsyncMock(return_value={}))
    monkeypatch.setattr(tasks, "resume_interrupted_and_schedule", resume_interrupted)

    await frontdoor.resume_interrupted(first)

    assert _on_screen() == (first if on_screen else second)
    assert _shown(published) == ([first] if on_screen else [])


async def test_stopping_the_run_on_screen_gives_it_back_to_the_one_still_running(
    monkeypatch, tmp_path, scheduled
) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    events: list[dict] = []
    monkeypatch.setattr(ws_stream, "publish_event", events.append)
    async with _client() as client:
        first = (await _start(client))["run_id"]
        second = (await _start(client))["run_id"]
    events.clear()

    await frontdoor.stop(second)

    assert _on_screen() == first
    assert [(e["type"], e["run_id"]) for e in events] == [("run_completed", second), ("run_on_screen", first)]


PAGE = Path(__file__).resolve().parents[2] / "src" / "operon" / "api" / "runroom" / "runroom.js"

DRIVER = r"""
const fs = require("fs");
const vm = require("vm");
const src = fs.readFileSync(process.argv[2], "utf8");
function between(a, b) {
  const i = src.indexOf(a), j = src.indexOf(b, i);
  if (i < 0 || j < 0) throw new Error("missing " + a);
  return src.slice(i, j);
}
const code = between("  var live = { on: true", "  // KAN-582: the step the person picked")
  + between("  function poll(id, token) {", "  function pillFor(")
  + between("  function closeLive() {", "  // The big picture is the last step's");
const sockets = [], answers = [];
let timers = 0;
function WebSocket() { this.closed = false; this.close = () => { this.closed = true; }; sockets.push(this); }
const ctx = {
  JSON, Object, String, WebSocket, encodeURIComponent, window: { location: { protocol: "http:", host: "h" } },
  setTimeout: () => ++timers, clearTimeout() {}, currentRunId: "r1", lastRun: null, runPoll: null, pollTimer: null,
  staleFrame() {}, clearImage() {}, updateLiveView() {}, setPill() {}, setText() {}, showLiveNote() {},
  api: (path) => path.endsWith("stream-token") ? Promise.resolve({ token: "t" })
    : new Promise((resolve) => answers.push(resolve)),
};
// The page's own render opens the live view when the run has one.
ctx.renderRun = (run) => { if (run.live_view && !vm.runInContext("live.ws", ctx)) ctx.openLive(); };
vm.createContext(ctx);
vm.runInContext(code, ctx);
const tick = () => new Promise((done) => setTimeout(done, 0));
const token = {};
ctx.runPoll = token;
const last = () => sockets[sockets.length - 1];
const say = (type, id) => last().onmessage({ data: JSON.stringify({ type, run_id: id }) });
const state = () => [sockets.length, last().closed];
const answer = async (live_view) => { answers.shift()({ live_view, done: false }); await tick(); await tick(); };
(async () => {
  const out = {};
  ctx.openLive(); await tick();
  say("run_on_screen", "r1");
  out.own = state();
  ctx.poll("r1", token);          // asked before another run takes the screen
  say("run_on_screen", "r2");
  out.taken = state();
  await answer(true);             // that answer is older than the take
  out.stale = state();
  ctx.poll("r1", token);
  await answer(false);
  out.elsewhere = state();
  ctx.poll("r1", token);
  await answer(true);             // the run is on screen again
  out.back = state();
  say("run_started", "r3");
  out.started = state();
  console.log(JSON.stringify(out));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_page_reopens_the_live_view_when_its_run_is_back_on_screen(tmp_path: Path) -> None:
    driver = tmp_path / "returns.js"
    driver.write_text(DRIVER, encoding="utf-8")

    proc = subprocess.run(["node", str(driver), str(PAGE)], capture_output=True, text=True, encoding="utf-8",
                          check=False)

    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["own"] == [1, False]
    assert out["taken"] == out["stale"] == out["elsewhere"] == [1, True]
    assert out["back"] == [2, False]
    assert out["started"] == [2, True]
