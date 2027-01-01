"""KAN-556: scheduled tasks start through the front door, once, with a dollar limit. A fake clock, a scripted
loop and no model call."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pytest

from operon import cli
from operon.api import frontdoor, scheduler, ws_stream
from operon.api.runtime import loops, tasks
from operon.api.server import app
from operon.core import addresses
from operon.core.runtime import current_runtime
from operon.models import task_model
from operon.models.common import RunStatus, RunTaskRequest
from operon.store.schedules import ScheduleStore
from tests.fixtures.frontdoor import CLICK_SAVE, build_loop

UTC = timezone.utc
NOW = datetime(2027, 1, 1, 12, 0, tzinfo=UTC)
DUE = datetime(2027, 1, 4, 8, 0, tzinfo=UTC)


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    monkeypatch.setattr(tasks, "schedule_auto_run", lambda loop, run_id, max_steps: calls.append(run_id))
    return calls


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, tmp_path):
    loop, _ = build_loop(monkeypatch, tmp_path / "runs", [CLICK_SAVE])
    monkeypatch.setattr(loops, "get_agent_loop", lambda: loop)
    monkeypatch.setattr(loops, "desktop_loop_holds_run", lambda run_id: False)
    monkeypatch.setattr(ws_stream, "publish_event", lambda event: None)
    store = ScheduleStore(tmp_path / "schedules.json", tz=UTC)
    clock = [NOW]
    return SimpleNamespace(loop=loop, store=store, clock=clock, runner=scheduler.Scheduler(store, lambda: clock[0]))


def _add(store: ScheduleStore, **more):
    return store.add(**{"intent": "Save the form", "at": "2027-01-04 08:00", "now": NOW, **more})


async def test_a_task_starts_at_the_set_time_once_with_a_dollar_limit(world, started) -> None:
    _add(world.store)
    for moment in (DUE - timedelta(seconds=30), DUE + timedelta(seconds=5), DUE + timedelta(seconds=35)):
        world.clock[0] = moment
        await world.runner.tick()
        assert len(started) == (0 if moment < DUE else 1)

    entry = world.store.list()[0]
    assert (entry.last_status, entry.last_run_id, entry.next_at) == ("started", started[0], None)
    record = await world.loop.run_store.get_run(started[0])
    assert record.intent == "Save the form" and record.max_cost_usd == 1.0


async def test_a_weekly_task_starts_again_next_week_with_its_own_limit(world, started) -> None:
    _add(world.store, repeat="weekly", max_cost_usd=0.25)
    for week in range(2):
        world.clock[0] = DUE + timedelta(days=7 * week)
        await world.runner.tick()
    assert len(started) == 2
    assert (await world.loop.run_store.get_run(started[1])).max_cost_usd == 0.25


async def test_one_start_per_tick_and_none_while_a_run_is_stepped(world, started) -> None:
    _add(world.store)
    _add(world.store, intent="Second")
    world.clock[0] = DUE
    busy = asyncio.get_running_loop().create_future()
    current_runtime().run("other").auto_run_task = busy
    await world.runner.tick()
    assert started == [] and all(entry.next_at for entry in world.store.list())
    busy.set_result(None)
    await world.runner.tick()
    assert len(started) == 1
    await world.runner.tick()
    assert len(started) == 2


async def test_a_task_more_than_an_hour_late_is_missed_not_run(world, started) -> None:
    _add(world.store)
    world.clock[0] = DUE + timedelta(hours=1, seconds=1)
    await world.runner.tick()
    entry = world.store.list()[0]
    assert started == [] and (entry.last_status, entry.next_at) == ("missed", None)


async def test_after_a_week_off_the_occurrence_still_in_time_runs_at_once(world, started) -> None:
    _add(world.store, repeat="weekly")
    world.clock[0] = DUE + timedelta(days=7, minutes=5)
    await world.runner.tick()
    entry = world.store.list()[0]
    assert len(started) == 1 and (entry.last_status, entry.next_at) == ("started", "2027-01-18T08:00")


@pytest.mark.parametrize("environment", ["desktop", "browser"])
@pytest.mark.parametrize("removed", [False, True])
async def test_a_run_that_begins_while_a_start_is_prepared_holds_it_back(
    world, monkeypatch, environment, removed
) -> None:
    begun: list[str] = []
    runtime = current_runtime()

    async def begin(_request, where):
        begun.append(where)
        return SimpleNamespace(run_id="r1")

    def someone_else_starts(_text) -> bool:  # runs during the scheduler's awaits
        if environment == "desktop":
            runtime.desktop_starts = 1
        else:
            runtime.browser_loop = SimpleNamespace(mid_step=True)
        if removed:
            world.store.remove(before.id)
        return False

    before = _add(world.store, environment=environment)
    monkeypatch.setattr(frontdoor, "begin_run", begin)
    monkeypatch.setattr(scheduler, "holds_stored_value", someone_else_starts)
    world.clock[0] = DUE
    await world.runner.tick()
    assert begun == [] and world.store.list() == ([] if removed else [before])

    runtime.desktop_starts, runtime.browser_loop = 0, None
    monkeypatch.setattr(scheduler, "holds_stored_value", lambda _text: False)
    await world.runner.tick()
    assert begun == ([] if removed else [environment])


async def test_no_free_run_slot_keeps_the_task_due(world, monkeypatch, started) -> None:
    async def full(*_args, **_kwargs):
        raise frontdoor.FrontDoorError("all slots are busy", 429)

    before = _add(world.store)
    monkeypatch.setattr(frontdoor, "begin_run", full)
    world.clock[0] = DUE
    await world.runner.tick()
    assert world.store.list() == [before]


async def test_a_failed_start_is_recorded_and_not_repeated(world, monkeypatch) -> None:
    calls: list[int] = []

    async def broken(*_args, **_kwargs):
        calls.append(1)
        raise RuntimeError("no browser here")

    _add(world.store)
    monkeypatch.setattr(frontdoor, "begin_run", broken)
    world.clock[0] = DUE
    await world.runner.tick()
    await world.runner.tick()
    entry = world.store.list()[0]
    assert len(calls) == 1 and (entry.last_status, entry.last_error) == ("failed", "no browser here")


async def test_a_start_with_no_dollar_limit_is_refused(world, monkeypatch, started) -> None:
    _add(world.store)
    monkeypatch.setenv("OPERON_MAX_TASK_USD", "0")
    world.clock[0] = DUE
    await world.runner.tick()
    entry = world.store.list()[0]
    assert started == [] and entry.last_status == "failed" and "dollar limit" in entry.last_error


async def test_a_billed_desktop_is_refused(world, monkeypatch, started) -> None:
    _add(world.store, environment="desktop")
    monkeypatch.setattr(scheduler, "get_provider", lambda: SimpleNamespace(billed=True))
    world.clock[0] = DUE
    await world.runner.tick()
    entry = world.store.list()[0]
    assert started == [] and entry.last_status == "failed" and "billed machine" in entry.last_error


async def test_a_desktop_task_waits_while_a_desktop_run_is_open_then_says_why_it_was_missed(
    world, started
) -> None:
    held = SimpleNamespace(status=RunStatus.WAITING_FOR_USER)  # paused or taken over
    current_runtime().desktop_loop = SimpleNamespace(run_store=SimpleNamespace(held_runs=lambda: [held]))
    _add(world.store, environment="desktop")
    for moment in (DUE, DUE + timedelta(hours=1, seconds=1)):
        world.clock[0] = moment
        await world.runner.tick()
    entry = world.store.list()[0]
    assert started == [] and (entry.last_status, entry.last_error) == ("missed", "another run was still open")


@pytest.mark.parametrize("status", [RunStatus.PENDING, RunStatus.RUNNING, RunStatus.WAITING_FOR_USER])
def test_an_open_desktop_run_holds_back_desktop_tasks_only(status) -> None:
    held = SimpleNamespace(status=status)
    current_runtime().desktop_loop = SimpleNamespace(run_store=SimpleNamespace(held_runs=lambda: [held]))
    assert scheduler._busy("desktop") and not scheduler._busy("browser")
    held.status = RunStatus.SUCCEEDED
    assert not scheduler._busy("desktop")


async def test_a_desktop_start_on_its_way_counts(monkeypatch) -> None:
    seen: list[bool] = []

    async def check(*_args) -> None:
        seen.append(scheduler._busy("desktop"))
        raise frontdoor.FrontDoorError("stop here")

    monkeypatch.setattr(frontdoor, "check_follow_up", check)
    with pytest.raises(frontdoor.FrontDoorError):
        await frontdoor.begin_run(RunTaskRequest(intent="x"), "desktop")
    assert seen == [True] and not scheduler._busy("desktop")


async def test_a_browser_task_waits_for_a_step_by_hand_but_not_for_a_paused_run(world, started) -> None:
    current_runtime().browser_loop = world.loop
    held = world.loop.run_store.create_run(intent="paused", max_steps=5)
    await world.loop.run_store.set_status(held.run_id, RunStatus.WAITING_FOR_USER)
    _add(world.store)
    world.clock[0] = DUE
    async with world.loop._executor_lock:  # what /step and /resume hold while they act
        await asyncio.wait_for(world.runner.tick(), 5)  # a start here would wait for the lock for ever
        assert started == []
    await world.runner.tick()
    assert len(started) == 1


@pytest.mark.parametrize("variable,value", [
    ("OPERON_BROWSER_MODEL", "gemini-9-unpriced"),
    ("OPERON_DONE_CHECK_MODEL", "gemini-9-unpriced"),
])
async def test_an_unpriced_model_is_refused_at_add_and_at_fire(world, monkeypatch, started, variable, value) -> None:
    _add(world.store)
    monkeypatch.setenv("OPERON_DONE_CHECK", "on")
    monkeypatch.setenv(variable, value)
    world.clock[0] = DUE
    await world.runner.tick()
    entry = world.store.list()[0]
    assert started == [] and "no price for the model" in entry.last_error
    async with _client() as client:
        refused = await client.post("/app/api/schedules", json={"intent": "x", "at": "2999-01-04 08:00"})
    assert refused.status_code == 400 and value in refused.text


@pytest.mark.parametrize("model", ["claude-sonnet-5-5", "gpt-6.1-sol"])
def test_a_claude_or_gpt_model_with_no_price_today_is_named_as_unpriced(monkeypatch, model) -> None:
    assert scheduler.unpriced_model("browser", model) is None
    monkeypatch.setattr(task_model, "prices", lambda environment, model: None)
    assert scheduler.unpriced_model("browser", model) == model


async def test_a_damaged_file_starts_nothing_and_says_so_once(world, started, caplog) -> None:
    world.store.path.write_text("nonsense", encoding="utf-8")
    world.clock[0] = DUE
    await world.runner.tick()
    await world.runner.tick()
    assert started == [] and caplog.text.count("cannot be read") == 1


async def test_the_server_runs_the_scheduler_only_outside_test_mode(monkeypatch) -> None:
    ran = asyncio.Event()

    async def run_forever(self) -> None:
        ran.set()

    monkeypatch.setattr(scheduler.Scheduler, "run_forever", run_forever)
    async with app.router.lifespan_context(app):
        await asyncio.sleep(0)
    assert not ran.is_set()
    monkeypatch.setenv("OPERON_TEST_SAFE_MODE", "false")
    async with app.router.lifespan_context(app):
        await asyncio.wait_for(ran.wait(), 5)


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8080")


async def test_the_schedule_routes_need_the_key(monkeypatch) -> None:
    monkeypatch.setenv("API_KEYS", "k3y-for-this-test")
    async with _client() as client:
        assert (await client.get("/app/api/schedules")).status_code == 401
        assert (await client.post("/app/api/schedules", json={})).status_code == 401
        assert (await client.delete("/app/api/schedules/" + "0" * 32)).status_code == 401


async def test_add_list_and_remove_over_http(monkeypatch) -> None:
    async with _client() as client:
        body = {"intent": "Save the form", "at": "2999-01-04 08:00", "repeat": "weekly"}
        added = await client.post("/app/api/schedules", json=body)
        assert added.status_code == 201, added.text
        listed = (await client.get("/app/api/schedules")).json()["schedules"]
        assert [row["next_at"] for row in listed] == ["2999-01-04T08:00"]
        for bad in ({"at": "2001-01-04 08:00", "repeat": "once"}, {"max_cost_usd": 0},
                    {"start_url": "file:///etc/passwd"}, {"intent": "password=abc123def, ?token=abc123def"}):
            refused = await client.post("/app/api/schedules", json={**body, **bad})
            assert refused.status_code == 400, (bad, refused.text)
            assert "abc123def" not in refused.text
        assert (await client.delete("/app/api/schedules/nope")).status_code == 422
        path = f"/app/api/schedules/{added.json()['id']}"
        assert (await client.delete(path)).status_code == 200
        assert (await client.delete(path)).status_code == 404


@pytest.mark.parametrize(("start_url", "environment", "allowed", "status"), [
    ("http://intranet.example/", "browser", None, 400),
    ("http://127.0.0.1:8000/", "browser", None, 400),
    ("http://intranet.example/", "browser", "true", 201),
    ("http://intranet.example/", "desktop", None, 201),
    ("http://nosuch.example/", "browser", None, 201),  # left to the guard proxy when the task runs
])
async def test_a_browser_task_for_a_private_page_is_refused_when_it_is_scheduled(
    monkeypatch, start_url, environment, allowed, status
) -> None:
    async def resolve(host: str, port: int) -> list[str]:
        if host != "intranet.example":
            raise OSError("no such name")
        return ["10.1.2.3"]

    monkeypatch.setattr(addresses, "resolve", resolve)
    monkeypatch.delenv("OPERON_BROWSER_ALLOW_PRIVATE", raising=False)
    if allowed:
        monkeypatch.setenv("OPERON_BROWSER_ALLOW_PRIVATE", allowed)
    body = {"intent": "Save the form", "at": "2999-01-04 08:00", "start_url": start_url, "environment": environment}
    async with _client() as client:
        answer = await client.post("/app/api/schedules", json=body)
        listed = (await client.get("/app/api/schedules")).json()["schedules"]
    assert answer.status_code == status, answer.text
    assert len(listed) == (1 if status == 201 else 0)
    if status == 400:
        assert "start_url blocked" in answer.text and "OPERON_BROWSER_ALLOW_PRIVATE" in answer.text


def _cli_against_the_app(monkeypatch) -> None:
    real = cli.RemoteClient
    monkeypatch.setattr(cli, "_api_answers", lambda base: True)
    monkeypatch.setattr(cli, "RemoteClient", lambda base, key: real(base, key, transport=httpx.ASGITransport(app=app)))


def test_the_cli_adds_lists_and_removes(monkeypatch, capsys) -> None:
    _cli_against_the_app(monkeypatch)
    parse = cli.build_parser().parse_args

    def run(*argv: str) -> str:
        args = parse(["schedule", *argv])
        assert args.func(args) == 0
        return capsys.readouterr().out

    added = run("add", "Read the news", "--at", "2999-01-04 08:00", "--weekly", "--max-usd", "0.5")
    schedule_id = added.split()[1].rstrip(":")
    assert "only runs while Operon is running" in added
    assert "Read the news" in run("list") and schedule_id in run("list")
    assert "Removed" in run("remove", schedule_id)
    assert "No scheduled tasks." in run("list")


def test_the_cli_says_to_start_the_server(monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "_api_answers", lambda base: False)
    args = cli.build_parser().parse_args(["schedule", "list"])
    assert args.func(args) == 1
    assert "operon serve" in capsys.readouterr().err
