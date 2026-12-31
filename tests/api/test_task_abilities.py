"""A task switches abilities on or off for itself (KAN-639): the request, the saved run, the loop's doors, the
follow-up, the schedule, the refusals and the report. A scripted loop and no model call."""

from __future__ import annotations

import ast
import asyncio
import itertools
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from operon import schedule_command
from operon.agent import abilities
from operon.agent import loop as loop_module
from operon.api import frontdoor, scheduler, ws_stream
from operon.api.runtime import loops, tasks
from operon.api.server import create_app
from operon.core.settings import Settings, get_settings, task_settings_scope
from operon.models.common import RunStatus, RunTaskRequest, StepRequest
from operon.models.policy import ActionType, AgentAction
from operon.store.run_store import FileBackedRunStore
from operon.store.schedules import ScheduleStore
from tests.fixtures.frontdoor import CLICK_SAVE, build_loop

_NAMES = [ability.name for ability in abilities.ABILITIES]
_KEY = "test-key"


@pytest.fixture(autouse=True)
def server(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in Settings.env_names().values():
        monkeypatch.delenv(name, raising=False)
    for name, value in {
        "GEMINI_API_KEY": "fake-test-key", "ANTHROPIC_API_KEY": "fake-test-key", "API_KEYS": _KEY,
        "OPERON_STRICT_ERRORS": "true", "OPERON_TEST_SAFE_MODE": "true",
        "OPERON_RUNS_ROOT": str(tmp_path / "runs"),
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(tasks, "schedule_auto_run", lambda loop, run_id, max_steps: None)
    monkeypatch.setattr(ws_stream, "publish_event", lambda event: None)
    monkeypatch.setattr(loops, "desktop_loop_holds_run", lambda run_id: False)
    monkeypatch.setattr(abilities, "list_secrets", lambda: ["mail"])


def _loop(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    loop, _ = build_loop(monkeypatch, tmp_path / "runs", [CLICK_SAVE] * 8)
    monkeypatch.setattr(loops, "get_agent_loop", lambda: loop)
    return loop


def _probe(monkeypatch: pytest.MonkeyPatch, loop) -> dict[str, dict[str, bool]]:
    """What each run's step would see, instead of running the step."""
    seen: dict[str, dict[str, bool]] = {}

    async def step(request, on_begin=None):
        await asyncio.sleep(0)
        seen[request.run_id] = abilities.current(get_settings())
        return None

    monkeypatch.setattr(loop, "_step_in_scope", step)
    return seen


async def _started(loop, **more) -> str:
    return (await loop.start_run(RunTaskRequest(intent="Save the form", mode="batch", **more))).run_id


def _server_has(monkeypatch: pytest.MonkeyPatch, name: str, on: bool) -> None:
    if name in abilities.TOOL_NAMES:
        env, value = "OPERON_TOOLS", "all" if on else "off"
    elif name == "zoom":
        env, value = "OPERON_ZOOM", "dense" if on else "off"
    elif name == "stuck_model":
        env, value = "OPERON_STUCK_MODEL", abilities.STUCK_MODEL if on else ""
    else:
        env, value = Settings.env_names()[name], "on" if on else "off"
    monkeypatch.setenv(env, value)


@pytest.mark.parametrize("value", [True, False])
@pytest.mark.parametrize("name", _NAMES)
async def test_each_switch_changes_the_run(monkeypatch, tmp_path, name: str, value: bool) -> None:
    _server_has(monkeypatch, name, not value)
    loop = _loop(monkeypatch, tmp_path)
    seen = _probe(monkeypatch, loop)
    before = abilities.current(get_settings())[name]
    choice = abilities.resolve({name: value}, get_settings())
    run_id = await _started(loop, abilities=choice)
    await loop.step_run(StepRequest(run_id=run_id))

    # Those a task may only move the safe way (server has "Stay signed in" off, or a guard on).
    kept = (name, value) in {("browser_profile", True), ("intent_check", False), ("fresh_look", False),
                             ("focus_guard", False)}
    assert before is not value
    assert seen[run_id][name] is (before if kept else value)
    saved = (tmp_path / "runs" / run_id / "settings.json").read_text(encoding="utf-8")
    where = abilities._Where("browser", None, "risky", True, get_settings())
    shown = seen[run_id][name] and abilities._no_effect(name, where) is None
    assert (abilities._BY_NAME[name].label in abilities.used(json.loads(saved), environment="browser", model=None, on_host=True)) is shown
    assert abilities.current(get_settings())[name] is before  # the server is as it was


async def test_two_runs_side_by_side_keep_their_own_settings(monkeypatch, tmp_path) -> None:
    one, other = _loop(monkeypatch, tmp_path), _loop(monkeypatch, tmp_path)
    seen_one, seen_other = _probe(monkeypatch, one), _probe(monkeypatch, other)
    first = await _started(one, abilities=abilities.resolve({"fresh_look": True}, get_settings()))
    second = await _started(other, abilities=abilities.resolve({"lessons": True}, get_settings()))
    plain = await _started(one)
    await asyncio.gather(one.step_run(StepRequest(run_id=first)), other.step_run(StepRequest(run_id=second)))
    await one.step_run(StepRequest(run_id=plain))

    assert (seen_one[first]["fresh_look"], seen_one[first]["lessons"]) == (True, False)
    assert (seen_other[second]["fresh_look"], seen_other[second]["lessons"]) == (False, True)
    assert seen_one[plain] == abilities.current(get_settings())
    assert (await one.run_store.get_run(plain)).abilities is None


async def test_choice_survives_restart_with_another_env(monkeypatch, tmp_path) -> None:
    loop = _loop(monkeypatch, tmp_path)
    run_id = await _started(loop, abilities=abilities.resolve({"fresh_look": True, "loop_flag": False}, get_settings()))
    monkeypatch.setenv("OPERON_LOOP_FLAG", "on")
    loop.run_store = FileBackedRunStore(tmp_path / "runs", environment="browser")
    seen = _probe(monkeypatch, loop)
    await loop.step_run(StepRequest(run_id=run_id))
    assert (seen[run_id]["fresh_look"], seen[run_id]["loop_flag"]) == (True, False)


async def test_a_saved_choice_cannot_outlive_the_owners_safety_settings(monkeypatch) -> None:
    choice = abilities.resolve({"run_shell": True, "secrets": True, "browser_profile": True}, get_settings())
    monkeypatch.setenv("OPERON_TRUST_GATE", "off")
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "off")
    monkeypatch.setenv("OPERON_INTENT_CHECK", "on")
    with abilities.choice_scope(choice, "risky"):
        now = abilities.current(get_settings())
    assert (now["run_shell"], now["secrets"], now["browser_profile"], now["intent_check"]) == (False,) * 3 + (True,)


def _refused(choice: dict[str, bool], **where) -> str | None:
    asked = {"environment": "browser", "model": None, "mode": "risky", "on_host": True, **where}
    return abilities.refusal(choice, **asked)


def test_shell_with_never_needs_the_double_check() -> None:
    assert _refused({"run_shell": True}) is None
    assert "Double-check risky steps" in _refused({"run_shell": True}, mode="auto")
    assert _refused({"run_shell": True, "intent_check": True}, mode="auto") is None


def test_a_server_that_has_the_shell_keeps_todays_behaviour(monkeypatch) -> None:
    monkeypatch.setenv("OPERON_TOOLS", "all")
    assert _refused({"run_shell": True, "write_file": False}, mode="auto") is None
    with abilities.choice_scope(abilities.resolve({"write_file": False}, get_settings()), "auto"):
        assert abilities.current(get_settings())["run_shell"]


def test_server_double_check_cannot_be_switched_off(monkeypatch) -> None:
    monkeypatch.setenv("OPERON_INTENT_CHECK", "on")
    assert "Turned on for every task" in _refused({"intent_check": False})
    row = next(r for r in abilities.options(environment="browser", model=None, mode="auto", on_host=True)
               if r["id"] == "intent_check")
    assert (row["on"], row["locked"], row["available"]) == (True, True, False)


@pytest.mark.parametrize(("choice", "where", "words"), [
    ({"launch_rockets": True}, {}, "no ability called"),
    ({"focus_guard": True}, {}, "your Windows desktop"),
    ({"zoom": False}, {}, None),
    ({"structure": True}, {"model": "claude-sonnet-5-5"}, "Needs a Gemini model"),
    ({"intent_check": True}, {}, 'Ask me is set to Never'),
    ({"fresh_look": True}, {"environment": "desktop", "on_host": False}, "another machine"),
    ({"loop_flag": True}, {"environment": "desktop", "on_host": False}, "another machine"),
    ({"read_file": False}, {"environment": "desktop", "on_host": False}, None),
    ({"task_files": True, "list_dir": False}, {}, 'needs "Read files"'),
    ({"browser_profile": False}, {"environment": "desktop"}, "works in a browser"),
])
def test_unknown_or_unavailable_name_is_refused_plainly(choice, where, words) -> None:
    why = _refused(choice, **where)
    assert why is None if words is None else words in why


def test_stay_signed_in_cannot_be_switched_on_where_the_owner_set_it_off(monkeypatch) -> None:
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "off")
    assert "Turned off in Operon's settings" in _refused({"browser_profile": True})


def test_a_row_that_does_nothing_for_the_task_is_greyed_even_when_on() -> None:
    rows = {r["id"]: r for r in abilities.options(
        environment="browser", model="claude-sonnet-5-5", mode="risky", on_host=True)}
    assert (rows["read_file"]["on"], rows["read_file"]["why_not"]) == (True, "Needs a Gemini model.")
    assert (rows["zoom"]["on"], rows["zoom"]["available"]) == (True, False)
    assert _refused({"read_file": False}, model="claude-sonnet-5-5") is None


def test_the_scope_refuses_a_value_of_the_wrong_kind() -> None:
    for wrong in ({"lessons": "off"}, {"tools": False}):
        with pytest.raises(ValueError, match="kind of value"), task_settings_scope(wrong):
            pass


@pytest.mark.parametrize("more", [{"from_phone": True}, {"benchmark": "osworld"}])
async def test_phone_and_benchmark_refuse_a_choice(monkeypatch, tmp_path, more) -> None:
    _loop(monkeypatch, tmp_path)
    request = RunTaskRequest(intent="x", abilities={"loop_flag": True}, **more)
    with pytest.raises(frontdoor.FrontDoorError, match="settings of this computer"):
        await frontdoor.begin_run(request, "browser")
    assert not list((tmp_path / "runs").glob("*/state.json"))


@pytest.mark.parametrize("model,off", [
    ("claude-sonnet-5-5", {"structure_read", "structure", "zoom", "stuck_model", "task_files", "read_file", "list_dir",
                           "write_file", "http_get", "run_shell", "smart_capture"}),
    ("gpt-6.1-sol", {"structure_read", "structure", "zoom", "stuck_model", "task_files", "read_file", "list_dir",
                       "write_file", "http_get", "run_shell", "batch_hint"}),
])
def test_a_claude_or_gpt_task_offers_no_switch_that_cannot_work_there(monkeypatch, model, off) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-test-key")  # never called
    monkeypatch.setenv("OPENAI_API_KEY", "fake-test-key")
    monkeypatch.setenv("OPERON_ZOOM", "always")
    rows = {row["id"]: row for row in abilities.options(
        environment="browser", model=model, mode="risky", on_host=True)}
    for name in off:
        assert rows[name]["available"] is False and rows[name]["why_not"], name
    assert all(rows[name]["available"] for name in ("ask_user", "running_plan", "settle_detect", "change_note"))
    refused = abilities.refusal(
        {name: True for name in off & {"smart_capture", "batch_hint"}},
        environment="browser", model=model, mode="risky", on_host=True)
    assert refused and "Not with a" in refused


@pytest.mark.parametrize("name", ["fresh_look", "focus_guard"])
def test_a_guard_the_server_has_on_is_locked_and_never_left_off(monkeypatch, name) -> None:
    monkeypatch.setattr(sys, "platform", "win32")  # "focus_guard" does something on a Windows desktop
    monkeypatch.setenv(Settings.env_names()[name], "on")
    where = {"environment": "desktop", "model": None, "mode": "risky", "on_host": True}
    row = {row["id"]: row for row in abilities.options(**where)}[name]
    assert (row["locked"], row["available"], row["why_not"]) == (True, False, "Turned on for every task on this computer.")
    assert "Turned on for every task" in abilities.refusal({name: False}, **where)
    with abilities.choice_scope({name: False}, None):  # saved before the server had it on
        assert getattr(get_settings(), name) == ("on" if name == "fresh_look" else True)


async def test_a_follow_up_keeps_the_earlier_choice_and_checks_it_again(monkeypatch, tmp_path) -> None:
    loop = _loop(monkeypatch, tmp_path)
    first = (await frontdoor.begin_run(
        RunTaskRequest(intent="x", mode="batch", abilities={"loop_flag": True, "run_shell": True}), "browser")).run_id
    await loop.run_store.set_status(first, RunStatus.CANCELLED)

    follow = RunTaskRequest(intent="and this", follow_up_of=first, mode="batch")
    second = (await frontdoor.begin_run(follow, "browser")).run_id
    kept = (await loop.run_store.get_run(second)).abilities
    assert kept == {"loop_flag": True, "run_shell": True}

    monkeypatch.setenv("OPERON_TRUST_GATE", "off")  # "Run commands" loses its safety condition: left out
    left = await frontdoor.check_abilities(follow, "browser")
    assert left == {"loop_flag": True}


async def test_a_follow_up_on_another_model_leaves_out_what_it_cannot_have(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-test-key")  # never called
    loop = _loop(monkeypatch, tmp_path)
    first = (await frontdoor.begin_run(RunTaskRequest(
        intent="x", mode="batch", abilities={"loop_flag": True, "structure": True, "run_shell": True}), "browser")).run_id
    await loop.run_store.set_status(first, RunStatus.CANCELLED)

    claude = {"intent": "and this", "follow_up_of": first, "mode": "batch", "model": "claude-sonnet-5-5"}
    left = await frontdoor.check_abilities(RunTaskRequest(**claude), "browser")
    assert left == {"loop_flag": True}
    with pytest.raises(frontdoor.FrontDoorError, match="Needs a Gemini model"):  # sent by the request itself
        await frontdoor.check_abilities(RunTaskRequest(**claude, abilities={"run_shell": True}), "browser")


async def test_a_follow_up_is_not_run_without_the_double_check_it_chose(monkeypatch, tmp_path) -> None:
    loop = _loop(monkeypatch, tmp_path)
    first = (await frontdoor.begin_run(RunTaskRequest(
        intent="x", mode="batch", permission_mode="auto", abilities={"intent_check": True}), "browser")).run_id
    await loop.run_store.set_status(first, RunStatus.CANCELLED)

    monkeypatch.setenv("OPERON_TRUST_GATE", "off")
    follow = RunTaskRequest(intent="and this", follow_up_of=first, mode="batch", permission_mode="auto")
    with pytest.raises(frontdoor.FrontDoorError, match="The earlier task's choice cannot be used"):
        await frontdoor.check_abilities(follow, "browser")
    asking = await frontdoor.check_abilities(follow.model_copy(update={"permission_mode": "ask"}), "browser")
    assert asking is None  # the check does nothing while the person is asked, so nothing is left to choose


async def test_a_schedule_keeps_the_choice_until_it_starts(monkeypatch, tmp_path) -> None:
    loop = _loop(monkeypatch, tmp_path)
    now = datetime(2027, 1, 1, 12, 0, tzinfo=timezone.utc)
    store = ScheduleStore(tmp_path / "schedules.json", tz=timezone.utc)
    choice = {**abilities.resolve({"loop_flag": True}, get_settings()), "a_name_since_removed": True}
    store.add(intent="Save the form", at="2027-01-02 08:00", now=now, abilities=choice)
    await scheduler.Scheduler(store, lambda: datetime(2027, 1, 2, 8, 0, tzinfo=timezone.utc) + timedelta(seconds=5)).tick()

    entry = store.list()[0]
    assert (entry.last_status, entry.last_error) == ("started", None)
    assert (await loop.run_store.get_run(entry.last_run_id)).abilities["loop_flag"] is True


def test_a_schedule_refuses_an_unpriced_extra_model(monkeypatch) -> None:
    monkeypatch.setenv("OPERON_DONE_CHECK_MODEL", "gemini-made-up")
    assert scheduler.refusal("browser", 1.0) is None
    assert "gemini-made-up" in scheduler.refusal("browser", 1.0, None, {"done_check": True})


def test_a_benchmark_server_refuses_a_schedule_with_tools_when_it_is_saved(monkeypatch) -> None:
    monkeypatch.setenv("OPERON_BENCHMARK", "on")
    assert scheduler.refusal("browser", 1.0) is None
    assert "settings of this computer" in scheduler.refusal("browser", 1.0, None, {"loop_flag": True})


def test_the_scheduled_list_counts_a_tasks_own_tools() -> None:
    client, headers = TestClient(create_app(), base_url="http://localhost"), {"X-API-Key": _KEY}
    body = {"intent": "Read the news", "at": "2999-01-04 08:00", "max_cost_usd": 1.0}
    assert client.post("/app/api/schedules", headers=headers, json=body).status_code == 201
    chosen = client.post("/app/api/schedules", headers=headers, json={**body, "abilities": {"loop_flag": True}}).json()

    plain, own = client.get("/app/api/schedules", headers=headers).json()["schedules"]
    assert "tools_on" not in plain
    usual = len(abilities.used({}, environment="browser", model=None, on_host=True))
    assert (own["tools_on"], own["tools_changed"]) == (usual + 1, 1) == (chosen["tools_on"], chosen["tools_changed"])
    assert f"{usual + 1} tools on, 1 changed" in schedule_command._line(own)
    assert "tools" not in schedule_command._line(plain)


async def test_settings_json_and_report_say_what_was_used(monkeypatch, tmp_path) -> None:
    loop = _loop(monkeypatch, tmp_path)
    chosen = await _started(loop, abilities=abilities.resolve({"loop_flag": True}, get_settings()))
    plain = await _started(loop)

    report = await frontdoor.build_report(chosen)
    assert "Notice going in circles" in report["abilities"] and "Run commands" not in report["abilities"]
    assert "Abilities on: " in frontdoor.format_report(report)
    status = await frontdoor.run_status(chosen)
    assert status["abilities"] == report["abilities"]
    assert status["abilities_changed"] == [{"id": "loop_flag", "name": "Notice going in circles", "on": True}]  # the page's line
    unchosen = await frontdoor.build_report(plain)
    assert "abilities" not in unchosen and "Abilities" not in frontdoor.format_report(unchosen)


def test_the_routes_list_check_and_save_the_choice() -> None:
    store = ScheduleStore()  # the test run's own file (tests/conftest.py)
    client, headers = TestClient(create_app(), base_url="http://localhost"), {"X-API-Key": _KEY}

    rows = client.get("/app/api/defaults", headers=headers).json()["abilities"]["browser"]
    assert [row["id"] for row in rows] == _NAMES
    by_name = {row["id"]: row for row in rows}
    assert set(by_name["zoom"]) == {
        "id", "group", "name", "says", "on", "available", "why_not", "note", "costs_extra", "locked"}
    assert by_name["intent_check"]["available"] is False
    asked = client.get("/app/api/defaults?permission_mode=auto", headers=headers).json()["abilities"]["browser"]
    assert next(row for row in asked if row["id"] == "intent_check")["available"] is True

    assert client.get("/app/api/folders", headers=headers).status_code == 404  # as before this change
    assert client.get("/app/api/folders?for_task=true", headers=headers).status_code == 200

    body = {"intent": "x", "abilities": {"launch_rockets": True}}
    refused = client.post("/app/api/runs", headers=headers, json=body)
    assert refused.status_code == 400 and "no ability called" in refused.json()["detail"]
    assert client.post("/app/api/runs", headers=headers, json={"intent": "x", "abilities": {"zoom": "no"}}).status_code == 422

    later = {"intent": "x", "at": "2999-01-02 08:00"}
    assert client.post("/app/api/schedules", headers=headers, json={**later, **body}).status_code == 400
    saved = client.post("/app/api/schedules", headers=headers, json={**later, "abilities": {"loop_flag": True}})
    assert saved.status_code == 201, saved.text
    assert store.list()[0].abilities == store.list()[0].abilities_changed == {"loop_flag": True}


def test_every_door_of_the_loop_enters_the_runs_abilities() -> None:
    """A new public ``AgentLoop`` method that takes a run must have them too."""
    tree = ast.parse(Path(loop_module.__file__).read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AgentLoop")
    doors = {}
    for method in cls.body:
        if not isinstance(method, ast.AsyncFunctionDef):
            continue
        first = [a.arg for a in method.args.args[1:2]]
        if first and first[0] in {"run_id", "request", "record"} and (
            not method.name.startswith("_") or method.name == "_cleanup_completed_run"
        ):
            doors[method.name] = {ast.unparse(d) for d in method.decorator_list} | {ast.unparse(method)}
    scoped = ("_in_task_abilities", "_in_request_abilities", "abilities.run_scope", "self._step_run_serialised")
    missing = [name for name, seen in doors.items() if not any(mark in text for mark in scoped for text in seen)]
    assert {"start_run", "step_run", "resume_run", "pause_run"} <= set(doors) and not missing, missing
    locked = next(n for n in cls.body if getattr(n, "name", "") == "_step_run_locked")
    assert "abilities.run_scope" in ast.unparse(locked)  # what step_run reaches


async def test_a_task_with_no_choice_is_as_before(monkeypatch, tmp_path) -> None:
    loop = _loop(monkeypatch, tmp_path)
    assert await frontdoor.check_abilities(RunTaskRequest(intent="x"), "browser") is None
    run_id = (await frontdoor.begin_run(RunTaskRequest(intent="x", mode="batch"), "browser")).run_id
    assert (await loop.run_store.get_run(run_id)).abilities is None


async def test_a_resumed_run_whose_check_lost_its_price_gets_no_commands(monkeypatch, tmp_path) -> None:
    loop = _loop(monkeypatch, tmp_path)
    choice = abilities.resolve({"run_shell": True, "intent_check": True}, get_settings())
    run_id = await _started(loop, abilities=choice, permission_mode="auto")
    seen = _probe(monkeypatch, loop)
    monkeypatch.setenv("OPERON_INTENT_CHECK_MODEL", "gemini-made-up")
    await loop.step_run(StepRequest(run_id=run_id))
    assert (seen[run_id]["intent_check"], seen[run_id]["run_shell"]) == (False, False)


@pytest.mark.parametrize("mode", ["auto", "risky", "ask"])
@pytest.mark.parametrize("priced", [True, False])
@pytest.mark.parametrize("trust_gate", ["on", "off"])
def test_a_task_never_has_commands_nothing_would_judge(monkeypatch, mode, priced, trust_gate) -> None:
    monkeypatch.setenv("OPERON_TRUST_GATE", trust_gate)
    if not priced:
        monkeypatch.setenv("OPERON_INTENT_CHECK_MODEL", "gemini-made-up")
    for server_shell, server_check, asked_shell, asked_check in itertools.product((True, False), repeat=4):
        monkeypatch.setenv("OPERON_TOOLS", "all" if server_shell else "off")
        monkeypatch.setenv("OPERON_INTENT_CHECK", "on" if server_check else "off")
        choice = {"run_shell": asked_shell, "intent_check": asked_check}
        with abilities.choice_scope(choice, mode):
            run = get_settings()
            shell = abilities.current(run)["run_shell"]
        if shell and not server_shell:  # switched on by the task's own choice
            assert asked_shell and trust_gate == "on", choice
            assert mode != "auto" or run.intent_check, choice  # a mode that asks, or the check is on
            assert server_check or mode != "auto" or priced, choice  # and a check the task switched on has a price


def test_files_of_a_task_need_the_tools_that_are_left(monkeypatch) -> None:
    monkeypatch.setenv("OPERON_TASK_FILES", "on")
    choice = abilities.resolve({"read_file": False}, get_settings())  # fine: the server has "Use my files" on
    monkeypatch.setenv("OPERON_TASK_FILES", "off")
    with abilities.choice_scope(choice, "risky"):
        assert not get_settings().task_files


async def test_a_command_waits_for_the_person_when_the_check_has_no_key(monkeypatch, tmp_path) -> None:
    call = AgentAction(action_type=ActionType.TOOL, tool="run_shell", tool_args={"command": "ls"}, text="x")
    loop, executor = build_loop(monkeypatch, tmp_path / "runs", [call])
    monkeypatch.setattr(loops, "get_agent_loop", lambda: loop)
    (tmp_path / "runs").mkdir(exist_ok=True)
    (tmp_path / "runs" / "f.png").write_bytes(b"png")
    choice = abilities.resolve({"run_shell": True, "intent_check": True}, get_settings())
    run_id = await _started(loop, abilities=choice, permission_mode="auto")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    response = await loop.step_run(StepRequest(run_id=run_id))

    assert response.status is RunStatus.WAITING_FOR_USER
    assert not [done for done in executor.executed if done.tool == "run_shell"]
    saved = next((tmp_path / "runs" / run_id).glob("step_*/intent_check.json")).read_text(encoding="utf-8")
    assert "GEMINI_API_KEY" in saved  # the check could not run, and said why


async def _resumed(monkeypatch, tmp_path, loop, run_id: str) -> dict[str, bool]:
    """What a step of the run sees from a store read afresh, as after a restart."""
    loop.run_store = FileBackedRunStore(tmp_path / "runs", environment="browser")
    seen = _probe(monkeypatch, loop)
    await loop.step_run(StepRequest(run_id=run_id))
    return seen[run_id]


_POWERS = ("run_shell", "write_file", "secrets", "browser_profile")


def _owner(monkeypatch, on: bool) -> None:
    monkeypatch.setenv("OPERON_TOOLS", "all" if on else "off")
    monkeypatch.setenv("OPERON_SECRETS", "on" if on else "off")
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "on" if on else "off")


async def test_the_owners_off_reaches_a_resumed_run(monkeypatch, tmp_path) -> None:
    _owner(monkeypatch, True)
    loop = _loop(monkeypatch, tmp_path)
    first = (await frontdoor.begin_run(RunTaskRequest(
        intent="x", mode="batch", abilities={"loop_flag": True, "run_shell": True}), "browser")).run_id
    _owner(monkeypatch, False)

    seen = await _resumed(monkeypatch, tmp_path, loop, first)

    assert [seen[name] for name in (*_POWERS, "loop_flag")] == [False] * 4 + [True]
    assert (await loop.run_store.get_run(first)).abilities == {"loop_flag": True}  # "1 changed" after a restart


async def test_a_tasks_own_switch_survives_the_owners_off(monkeypatch, tmp_path) -> None:
    loop = _loop(monkeypatch, tmp_path)
    first = (await frontdoor.begin_run(
        RunTaskRequest(intent="x", mode="batch", abilities={"run_shell": True}), "browser")).run_id
    _owner(monkeypatch, True)
    _owner(monkeypatch, False)

    assert (await _resumed(monkeypatch, tmp_path, loop, first))["run_shell"]
    await loop.run_store.set_status(first, RunStatus.CANCELLED)
    follow = (await frontdoor.begin_run(
        RunTaskRequest(intent="and this", follow_up_of=first, mode="batch"), "browser")).run_id
    record = await loop.run_store.get_run(follow)
    assert (record.abilities, record.abilities_changed) == ({"run_shell": True},) * 2


async def test_a_follow_up_has_none_of_what_only_the_server_had_on(monkeypatch, tmp_path) -> None:
    _owner(monkeypatch, True)
    loop = _loop(monkeypatch, tmp_path)
    first = (await frontdoor.begin_run(
        RunTaskRequest(intent="x", mode="batch", abilities={"loop_flag": True}), "browser")).run_id
    await loop.run_store.set_status(first, RunStatus.CANCELLED)
    _owner(monkeypatch, False)

    follow = RunTaskRequest(intent="and this", follow_up_of=first, mode="batch")

    assert await frontdoor.check_abilities(follow, "browser") == {"loop_flag": True}


@pytest.mark.parametrize("own", [False, True])
async def test_a_schedule_starts_with_the_owners_settings_of_that_day(monkeypatch, tmp_path, own: bool) -> None:
    _owner(monkeypatch, not own)
    loop = _loop(monkeypatch, tmp_path)
    client = TestClient(create_app(), base_url="http://localhost")
    asked = {"intent": "Save the form", "at": "2999-01-02 08:00", "abilities": {"loop_flag": True, "run_shell": True}}
    assert client.post("/app/api/schedules", headers={"X-API-Key": _KEY}, json=asked).status_code == 201
    entry = ScheduleStore().list()[0]
    assert ("run_shell" in entry.abilities) is own
    _owner(monkeypatch, False)

    seen = _probe(monkeypatch, loop)
    due = datetime.fromisoformat(entry.next_at).astimezone() + timedelta(seconds=5)
    await scheduler.Scheduler(ScheduleStore(), lambda: due.astimezone(timezone.utc)).tick()
    run_id = ScheduleStore().list()[0].last_run_id
    await loop.step_run(StepRequest(run_id=run_id))

    assert (seen[run_id]["run_shell"], seen[run_id]["loop_flag"]) == (own, True)


async def test_a_record_of_every_value_keeps_only_what_narrows(monkeypatch, tmp_path) -> None:
    _owner(monkeypatch, True)
    monkeypatch.setenv("OPERON_FRESH_LOOK", "on")
    everything = {**abilities.resolve({"write_file": False, "lessons": True}, get_settings()), "intent_check": False}
    loop = _loop(monkeypatch, tmp_path)
    run_id = await _started(loop, abilities=everything)
    path = tmp_path / "runs" / run_id / "state.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    del state["abilities_changed"]  # as a version that saved every value and no more wrote it
    path.write_text(json.dumps(state), encoding="utf-8")
    _owner(monkeypatch, False)
    monkeypatch.setenv("OPERON_INTENT_CHECK", "on")

    seen = await _resumed(monkeypatch, tmp_path, loop, run_id)

    assert [seen[name] for name in (*_POWERS, "lessons")] == [False] * 5
    assert seen["intent_check"] and seen["fresh_look"]
    record = await loop.run_store.get_run(run_id)
    assert abilities.own_choice(record)["write_file"] is False


@pytest.mark.parametrize("environment", ["browser", "desktop"])
@pytest.mark.parametrize("profile,why", [
    ("claude-sonnet-5-6", "Not with a Claude 5.6 model."),
    ("claude-opus-5-6", "Not with a Claude 5.6 model."),
    ("claude-opus-5-5", None),
    ("gpt-6.1-sol", None),
    ("", None),
])
def test_a_server_on_claude_5_6_does_not_offer_watch_moving_screens(monkeypatch, environment, profile, why) -> None:
    # KAN-539: that model is sent no extra pictures, so the switch would cost money for nothing.
    monkeypatch.setenv(f"OPERON_{environment.upper()}_BACKEND", "model")
    monkeypatch.setenv("OPERON_MODEL_PROFILE", profile)
    where = {"environment": environment, "model": None, "mode": "risky", "on_host": True}
    row = {row["id"]: row for row in abilities.options(**where)}["smart_capture"]
    assert (row["available"], row["why_not"] or None) == (why is None, why)
    assert abilities.refusal({"smart_capture": True}, **where) == (
        why and f'"Watch moving screens" cannot be turned on for this task. {why}')
