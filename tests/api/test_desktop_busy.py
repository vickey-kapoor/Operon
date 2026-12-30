"""KAN-645: a second desktop task does not start while another has the desktop. Scripted loops, no real screen."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from operon import cli
from operon.api import frontdoor, scheduler
from operon.api.runtime import loops, tasks
from operon.api.server import app
from operon.core.runtime import current_runtime
from operon.models.common import RunStatus, StepRequest, StopReason
from operon.store.run_store import FileBackedRunStore
from tests.fixtures.frontdoor import CLICK_SAVE, PURCHASE, build_loop

WORDS = "Another task is using this PC's desktop. Wait for it to end, or stop it."
TASK = {"intent": "Write a note", "environment": "desktop"}


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, tmp_path):
    root = tmp_path / "runs"
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(root))  # where a run not loaded yet is looked up
    machine = AsyncMock()  # starting it is what costs money on a billed provider
    browser, _ = build_loop(monkeypatch, root, [CLICK_SAVE])
    monkeypatch.setattr(loops, "get_agent_loop", lambda: browser)
    monkeypatch.setattr(loops, "ensure_desktop_provider", machine)
    monkeypatch.setattr(loops, "replace_dead_desktop", AsyncMock())
    monkeypatch.setattr(tasks, "schedule_auto_run", lambda loop, run_id, max_steps: None)

    def desktop():
        """A desktop loop as a new process builds it: its store holds no run yet."""
        loop, _ = build_loop(monkeypatch, root, [PURCHASE, CLICK_SAVE])
        loop.run_store = FileBackedRunStore(root, environment="desktop")
        current_runtime().desktop_loop = loop
        monkeypatch.setattr(loops, "get_desktop_agent_loop", lambda: loop)
        return loop

    return SimpleNamespace(root=root, machine=machine, loop=desktop(), restart=desktop)


async def _post(path: str, body: dict | None = None) -> httpx.Response:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8080") as client:
        return await client.post(path, json=body)


async def _start(**more) -> str:
    response = await _post("/app/api/runs", {**TASK, **more})
    assert response.status_code == 202, response.text
    return response.json()["run_id"]


def _folders(world) -> set[str]:
    return {folder.name for folder in world.root.iterdir() if folder.is_dir()}


async def _refused(world, path: str = "/app/api/runs", body: dict | None = None, holder: str | None = None) -> None:
    before = _folders(world)
    response = await _post(path, TASK if body is None and path == "/app/api/runs" else body)
    assert response.status_code == 409, response.text
    expected = {"detail": WORDS} if holder is None else {"detail": WORDS, "run_id": holder}
    assert response.json() == expected
    assert _folders(world) == before


async def _status(world, run_id: str) -> RunStatus:
    return (await FileBackedRunStore(world.root).get_run(run_id)).status


async def _pause(world, run_id: str) -> None:
    await world.loop.step_run(StepRequest(run_id=run_id))  # "purchase now" waits for a yes
    assert (await world.loop.run_store.get_run(run_id)).status is RunStatus.WAITING_FOR_USER


@pytest.mark.parametrize("state", ["running", "paused", "taken over"])
async def test_a_second_desktop_task_is_refused_and_nothing_is_made(world, state) -> None:
    first = await _start()
    if state == "paused":
        await _pause(world, first)
    elif state == "taken over":
        assert (await _post(f"/app/api/runs/{first}/takeover")).status_code == 200
    world.machine.reset_mock()

    await _refused(world, holder=first)

    world.machine.assert_not_awaited()


async def test_a_follow_up_waits_for_the_desktop_too(world) -> None:
    earlier = await _start()
    await world.loop.run_store.set_status(earlier, RunStatus.SUCCEEDED)
    holder = await _start()

    await _refused(world, body={**TASK, "follow_up_of": earlier}, holder=holder)


@pytest.mark.parametrize("end", ["ended", "stopped"])
async def test_the_desktop_is_free_once_the_other_task_is_over(world, end) -> None:
    first = await _start()
    if end == "ended":
        await world.loop.run_store.set_status(first, RunStatus.FAILED)
    else:
        assert (await _post(f"/app/api/runs/{first}/stop")).status_code == 200

    assert await _start() != first


async def test_a_start_that_failed_gives_the_desktop_back(world) -> None:
    world.machine.side_effect = RuntimeError("no machine")
    with pytest.raises(RuntimeError):
        await frontdoor.start_task(frontdoor.FrontDoorTask(**TASK), auto_run=False)
    world.machine.side_effect = None

    await _start()


async def test_two_starts_at_the_same_moment_make_one_run(world) -> None:
    async def slow() -> None:
        await asyncio.sleep(0.01)

    world.machine.side_effect = slow
    task = frontdoor.FrontDoorTask(**TASK)

    results = await asyncio.gather(
        frontdoor.start_task(task, auto_run=False), frontdoor.start_task(task, auto_run=False), return_exceptions=True)

    refused = [result for result in results if isinstance(result, frontdoor.DesktopBusy)]
    assert len(refused) == 1 and str(refused[0]) == WORDS and len(_folders(world)) == 1
    assert refused[0].run_id is None  # the other had made no run yet, so there is none to open


async def test_a_browser_task_starts_beside_a_desktop_task(world) -> None:
    await _start()

    await _start(environment="browser")


async def test_the_old_desktop_route_starts_beside_a_waiting_run_and_its_runs_hold_the_desktop(world) -> None:
    first = (await _post("/desktop/run-task", {"intent": "one"})).json()["run_id"]
    await _pause(world, first)

    second = await _post("/desktop/run-task", {"intent": "two"})

    assert second.status_code == 202, second.text
    refused = await _post("/app/api/runs", TASK)
    assert refused.status_code == 409 and refused.json()["run_id"] in {first, second.json()["run_id"]}
    # The holder goes on, though a second one is there too.
    assert (await _post(f"/app/api/runs/{first}/approve")).status_code == 200
    assert (await _post(f"/app/api/runs/{first}/takeover")).status_code == 200
    assert (await _post(f"/app/api/runs/{first}/handback")).status_code == 200


async def _left_behind(world, *, interrupted: bool = False) -> str:
    """A run an earlier process saved while it waited for a yes."""
    run_id = await _start()
    await _pause(world, run_id)
    if interrupted:
        record = await world.loop.run_store.get_run(run_id)
        record.stop_reason, record.interrupted_from = StopReason.INTERRUPTED, RunStatus.RUNNING
        await world.loop.run_store.save_state(record)
    current_runtime().forget_run(run_id)  # a new process knows nothing about it
    world.loop = world.restart()
    return run_id


async def test_a_run_left_by_an_earlier_process_does_not_hold_the_desktop_even_once_read(world) -> None:
    old = await _left_behind(world)
    assert await world.loop.run_store.get_run(old) is not None  # a status read loads it

    await _start()

    assert scheduler._busy("desktop")  # schedules wait as they did before


@pytest.mark.parametrize("action", ["approve", "decline", "takeover", "/desktop/resume"])
async def test_an_old_run_is_not_brought_back_while_another_has_the_desktop(world, action) -> None:
    old = await _left_behind(world)
    holder = await _start()
    before = (await world.loop.run_store.get_run(old)).model_dump()

    if action.startswith("/"):
        await _refused(world, action, {"run_id": old}, holder)
    else:
        body = {"note": "another way"} if action == "decline" else None
        await _refused(world, f"/app/api/runs/{old}/{action}", body, holder)

    assert (await world.loop.run_store.get_run(old)).model_dump() == before
    assert not current_runtime().run(old).created_here


async def test_an_old_takeover_takes_no_click_and_no_hand_back_while_another_has_the_desktop(world) -> None:
    old = await _start()
    assert (await _post(f"/app/api/runs/{old}/takeover")).status_code == 200
    current_runtime().forget_run(old)
    world.loop = world.restart()
    holder = await _start()

    await _refused(world, f"/app/api/runs/{old}/handback", holder=holder)
    await _refused(world, f"/app/api/runs/{old}/input", {"input_type": "type", "text": "x"}, holder)

    assert world.loop.executor.user_inputs == [] and world.loop.executor.executed == []


async def test_an_old_run_is_not_stepped_while_another_has_the_desktop(world) -> None:
    old = await _start()
    current_runtime().forget_run(old)
    world.loop = world.restart()
    holder = await _start()

    await _refused(world, "/desktop/step", {"run_id": old}, holder)

    assert await _status(world, old) not in frontdoor.TERMINAL  # refused, not failed


async def test_an_old_run_taken_over_holds_the_desktop(world) -> None:
    old = await _left_behind(world)

    assert (await _post(f"/app/api/runs/{old}/takeover")).status_code == 200

    await _refused(world, holder=old)


@pytest.mark.parametrize("path", ["/app/api/runs/{}/resume-interrupted", "/desktop/run/{}/resume-interrupted"])
async def test_resuming_an_interrupted_run_asks_the_same_check(world, monkeypatch, path) -> None:
    monkeypatch.setenv("OPERON_CHECKPOINTS", "on")
    old = await _left_behind(world, interrupted=True)
    holder = await _start()

    await _refused(world, path.format(old), holder=holder)
    assert (await world.loop.run_store.get_run(old)).stop_reason is StopReason.INTERRUPTED

    assert (await _post(f"/app/api/runs/{holder}/stop")).status_code == 200
    response = await _post(path.format(old))
    assert response.status_code == 200, response.text
    await _refused(world, holder=old)  # it has the desktop now


@pytest.mark.parametrize("where", ["here", "--request"])
async def test_operon_run_says_why_it_cannot_start(world, where) -> None:
    await _start()
    client = (
        cli.LocalClient() if where == "here"
        else cli.RemoteClient("http://127.0.0.1:8080", None, transport=httpx.ASGITransport(app=app))
    )
    try:
        with pytest.raises(Exception) as refused:
            await client.start(cli._payload(cli.build_parser().parse_args(["run", "Write", "--desktop"])))
    finally:
        await client.close()

    assert WORDS in str(refused.value) and refused.value.status == 409


@pytest.mark.parametrize("where", ["here", "--request"])
async def test_operon_run_names_the_run_that_has_the_desktop(world, capsys, where) -> None:
    holder = await _start()
    client = (
        cli.LocalClient() if where == "here"
        else cli.RemoteClient("http://127.0.0.1:8080", None, transport=httpx.ASGITransport(app=app))
    )
    try:
        with pytest.raises(Exception) as refused:
            await client.start(cli._payload(cli.build_parser().parse_args(["run", "Write", "--desktop"])))
    finally:
        await client.close()

    cli._print_error("operon run", refused.value)

    printed = capsys.readouterr()
    assert printed.out == "" and printed.err.rstrip().endswith(f"{WORDS} Run {holder} has it.")
