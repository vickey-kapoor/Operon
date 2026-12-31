"""A run may have its own settings (KAN-639): ``task_settings_scope``, and what a step sends and runs inside it."""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import os
from pathlib import Path

import httpx
import pytest
from PIL import Image

from operon.agent import structure
from operon.agent import tools as tools_module
from operon.agent.tools.runner import ToolRunner
from operon.api.runtime import loops, services
from operon.api.runtime_config import validate_modes
from operon.core.settings import (
    TASK_FIELDS,
    Settings,
    get_settings,
    in_task_settings,
    server_settings_scope,
    task_settings_scope,
)
from operon.environments.base import EnvironmentProvider
from operon.environments.remote import RemoteDesktopExecutor
from operon.executor.tools import ToolExecutor
from operon.models.capture import CaptureFrame
from operon.models.common import RunStatus
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction
from operon.models.state import AgentState

_GOLDEN = Path(__file__).with_name("task_settings_scope_golden.json")
_ENVIRONMENTS = ("browser", "desktop")
_MATRIX = [
    dict(zip(("OPERON_TOOLS", "OPERON_STRUCTURE", "OPERON_ZOOM", "OPERON_ASK_USER"), values, strict=True))
    for values in itertools.product(("off", "on", "all"), ("off", "on"), ("off", "always"), ("off", "on"))
]


def _server(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, env: dict[str, str]) -> None:
    """A server with exactly ``env`` set, and stub prompt files so their wording is not part of the golden hashes."""
    for name in Settings.env_names().values():
        monkeypatch.delenv(name, raising=False)
    for name, value in {"GEMINI_API_KEY": "fake-test-key", "OPERON_STRICT_ERRORS": "true",
                        "OPERON_TEST_SAFE_MODE": "true", **env}.items():
        monkeypatch.setenv(name, value)
    prompts = tmp_path / "prompts"
    (prompts / "tools").mkdir(parents=True, exist_ok=True)
    for name in ("browser_computer_use_prompt.txt", "desktop_computer_use_prompt.txt"):
        (prompts / name).write_text("task: {intent}", encoding="utf-8")
    for name in (*tools_module.TOOL_NAMES, *structure.STRUCTURE_TOOL_NAMES, "read_controls_only"):
        (prompts / "tools" / f"{name}.md").write_text(f"note about {name}", encoding="utf-8")
    monkeypatch.setattr(services, "_PROMPTS_DIR", prompts)
    monkeypatch.setattr(tools_module, "prompts_dir", lambda: prompts)
    monkeypatch.setattr(structure, "prompts_dir", lambda: prompts)


def _backend(environment: str):
    build = services.build_browser_services if environment == "browser" else services.build_desktop_services
    args = (None,) if environment == "browser" else ()
    return build(*args).perception_service


async def _sent(backend, tmp_path: Path, run_id: str = "run-1") -> list[str]:
    """The request bodies of one step, pictures blanked (their bytes depend on the machine's zlib)."""
    bodies: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        for content in body["contents"]:
            for part in content["parts"]:
                if "inline_data" in part:
                    part["inline_data"]["data"] = "picture"
        bodies.append(json.dumps(body))
        call = {"functionCall": {"name": "click_at", "args": {"x": 500, "y": 500}}}
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [call]}, "finishReason": "STOP"}]})

    backend.client._transport = httpx.MockTransport(answer)
    backend.client._client = None
    step = tmp_path / run_id
    step.mkdir(exist_ok=True)
    Image.new("RGB", (64, 48), "grey").save(step / "screen.png")
    frame = CaptureFrame(artifact_path=str(step / "screen.png"), width=64, height=48)
    await backend.perceive(frame, AgentState(run_id=run_id, intent="open the menu", status=RunStatus.RUNNING))
    return bodies


def _key(environment: str, env: dict[str, str]) -> str:
    return " ".join([environment, *env.values()])


async def golden_hashes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, str]:
    hashes = {}
    for index, (environment, env) in enumerate(itertools.product(_ENVIRONMENTS, _MATRIX)):
        _server(monkeypatch, tmp_path, env)
        bodies = await _sent(_backend(environment), tmp_path, f"run-{index}")
        hashes[_key(environment, env)] = hashlib.sha256("\n".join(bodies).encode()).hexdigest()
    return hashes


async def test_with_no_scope_the_requests_are_the_ones_sent_before(monkeypatch, tmp_path) -> None:
    """Recorded at a737195a. After a meant change to a declaration or an instruction: REGOLD=1 and this test."""
    hashes = await golden_hashes(monkeypatch, tmp_path)
    if os.environ.get("REGOLD"):
        _GOLDEN.write_text(json.dumps(hashes, indent=1) + "\n", encoding="utf-8")
    assert hashes == json.loads(_GOLDEN.read_text(encoding="utf-8"))


_PARSED = {"off": False, "on": True}


def _changes(env: dict[str, str]) -> dict[str, object]:
    return {"tools": env["OPERON_TOOLS"], "structure": _PARSED[env["OPERON_STRUCTURE"]],
            "zoom": env["OPERON_ZOOM"], "ask_user": _PARSED[env["OPERON_ASK_USER"]]}


async def test_a_task_sends_what_a_server_set_that_way_sends(monkeypatch, tmp_path) -> None:
    """Every row of the golden file again, from a server set the opposite way with the row as the task's own."""
    golden = json.loads(_GOLDEN.read_text(encoding="utf-8"))
    opposite = {"off": "on", "on": "off", "all": "off", "always": "off"}
    for index, (environment, env) in enumerate(itertools.product(_ENVIRONMENTS, _MATRIX)):
        _server(monkeypatch, tmp_path, {name: opposite[value] for name, value in env.items()})
        backend = _backend(environment)
        with task_settings_scope(_changes(env)):
            bodies = await _sent(backend, tmp_path, f"run-{index}")
        key = _key(environment, env)
        assert hashlib.sha256("\n".join(bodies).encode()).hexdigest() == golden[key], key


def _declared(body: str) -> set[str]:
    return {d["name"] for d in json.loads(body)["tools"][-1].get("functionDeclarations", [])}


async def test_runs_taking_turns_on_one_loop_keep_their_own_settings(monkeypatch, tmp_path) -> None:
    _server(monkeypatch, tmp_path, {})
    backend = _backend("browser")
    with task_settings_scope({"tools": "off", "ask_user": True}):
        first = await _sent(backend, tmp_path, "a")
    second = await _sent(backend, tmp_path, "b")
    with task_settings_scope({"tools": "all"}):
        third = await _sent(backend, tmp_path, "c")
    assert _declared(first[0]) == {"give_up", "ask_user"}
    assert _declared(second[0]) == {*tools_module.DEFAULT_TOOLS, "give_up"}
    assert _declared(third[0]) == {*tools_module.TOOL_NAMES, "give_up"}


async def test_runs_side_by_side_keep_their_own_settings() -> None:
    started = asyncio.Barrier(3)
    runner = ToolRunner(("read_file",))

    async def seen() -> tuple[str | None, tuple[str, ...]]:
        await started.wait()
        return get_settings().tools, runner.tools

    async def task(value: str | None):
        if value is None:
            return await seen()
        with task_settings_scope({"tools": value}):
            return await seen()

    one, two, plain = await asyncio.gather(task("off"), task("all"), task(None))
    assert one == ("off", ())
    assert two == ("all", tools_module.TOOL_NAMES)
    assert plain[1] == ("read_file",)


async def test_threads_and_child_tasks_see_the_scope() -> None:
    async def read() -> str:
        return get_settings().fresh_look

    with task_settings_scope({"fresh_look": "on"}):
        assert await asyncio.to_thread(lambda: get_settings().fresh_look) == "on"
        child = asyncio.create_task(read())
    assert await child == "on"
    assert get_settings().fresh_look == "off"


def test_the_scope_takes_only_the_switches() -> None:
    assert TASK_FIELDS <= set(Settings.model_fields)
    for field in ("trust_gate", "max_task_usd", "gemini_api_key", "browser_model", "permission_mode",
                  "allowed_file_roots", "work_folder", "trust_allow_domains"):
        with pytest.raises(ValueError, match=field), task_settings_scope({field: "x"}):
            pass
    assert not in_task_settings()


@pytest.mark.parametrize("name", ["focus_guard", "intent_check"])
def test_a_task_cannot_switch_off_a_guard_the_server_has_on(monkeypatch, name) -> None:
    monkeypatch.setenv(Settings.env_names()[name], "on")
    with pytest.raises(ValueError, match=f"cannot switch off {name}"), task_settings_scope({name: False}):
        pass
    with task_settings_scope({name: True}):
        assert getattr(get_settings(), name) is True
    monkeypatch.setenv(Settings.env_names()[name], "off")
    with task_settings_scope({name: False}):
        assert getattr(get_settings(), name) is False


def test_a_task_cannot_take_the_fresh_looks_on_away(monkeypatch) -> None:
    monkeypatch.setenv("OPERON_FRESH_LOOK", "on")
    for mode in ("off", "watch"):
        with pytest.raises(ValueError, match="cannot switch off fresh_look"), task_settings_scope({"fresh_look": mode}):
            pass
    monkeypatch.setenv("OPERON_FRESH_LOOK", "watch")
    for mode in ("on", "off", "watch"):
        with task_settings_scope({"fresh_look": mode}):
            assert get_settings().fresh_look == mode


@pytest.mark.parametrize("server,changes,words", [
    ({"OPERON_BROWSER_PROFILE": "off"}, {"browser_profile": True}, "browser_profile"),
    ({"OPERON_TRUST_GATE": "off"}, {"secrets": True}, "trust gate"),
    ({"OPERON_TRUST_GATE": "off"}, {"tools": "all"}, "run_shell"),
    ({"OPERON_DONE_CHECK_MODEL": "gemini-made-up"}, {"done_check": True}, "no price"),
    ({"OPERON_INTENT_CHECK_MODEL": "gemini-made-up"}, {"intent_check": True}, "no price"),
    ({"OPERON_LESSON_MODEL": "gemini-made-up"}, {"lessons": True}, "no price"),
    ({"OPERON_SUBTASK_PLANNER_MODEL": "claude-made-up"}, {"subtask_planner": True}, "no price"),
    ({}, {"stuck_model": "gemini-made-up"}, "with a price"),
    ({}, {"stuck_model": "claude-sonnet-5-5"}, "not a Gemini model"),
    ({}, {"tools": True}, "kind of value"),
    ({}, {"tools": "read_file,delete_disk"}, "no such tool"),
    ({}, {"intent_check": "off"}, "kind of value"),
    ({}, {"structure": 1}, "kind of value"),
    ({}, {"zoom": "banana"}, "zoom cannot be"),
    ({}, {"fresh_look": "banana"}, "fresh_look cannot be"),
    ({}, {"fresh_look": True}, "kind of value"),
])
def test_the_scope_refuses_what_a_task_must_not_have(monkeypatch, server, changes, words) -> None:
    for name, value in server.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=words), task_settings_scope(changes):
        pass
    assert not in_task_settings()


def test_the_scope_allows_what_the_server_already_has(monkeypatch) -> None:
    for name, value in {"OPERON_TRUST_GATE": "off", "OPERON_SECRETS": "on", "OPERON_TOOLS": "all",
                        "OPERON_DONE_CHECK": "on", "OPERON_DONE_CHECK_MODEL": "gemini-made-up"}.items():
        monkeypatch.setenv(name, value)
    with task_settings_scope({"secrets": True, "tools": "all", "done_check": True}):
        assert in_task_settings()
    with task_settings_scope({"secrets": False, "done_check": False, "tools": "off"}):
        assert in_task_settings()


def test_the_scope_nests_and_follows_the_server(monkeypatch) -> None:
    with task_settings_scope({"fresh_look": "on"}):
        monkeypatch.setenv("BROWSER_WIDTH", "1234")  # a changed server setting is still picked up
        with task_settings_scope({"lessons": True}):
            assert (get_settings().fresh_look, get_settings().lessons, get_settings().browser_width) == ("on", True, 1234)
            with server_settings_scope():
                assert get_settings().fresh_look == "off" and not in_task_settings()
        assert not get_settings().lessons and get_settings() is get_settings()


class _Inner:
    """An executor that records what reaches it."""

    structure_backend = None

    def __init__(self) -> None:
        self.ran: list[AgentAction] = []

    async def execute(self, action: AgentAction) -> ExecutedAction:
        self.ran.append(action)
        return ExecutedAction(action=action, success=True, detail="ran")


def _call(tool: str, **args) -> AgentAction:
    return AgentAction(action_type=ActionType.TOOL, tool=tool, tool_args=args)


async def test_a_switched_off_tool_is_refused_on_the_host(tmp_path) -> None:
    (tmp_path / "note.txt").write_text("hello", encoding="utf-8")
    read = _call("read_file", path=str(tmp_path / "note.txt"))
    inner = _Inner()
    executor = ToolExecutor(inner, ("read_file",), structure_tools=True)
    with task_settings_scope({"tools": "off", "structure": False, "structure_read": False}):
        for action in (read, _call("read_controls"), _call("act_on_controls", actions=[{"id": "a1", "op": "click"}])):
            refused = await executor.execute(action)
            assert not refused.success and "not turned on for this run" in refused.detail, action.tool
        batch = await executor.execute(AgentAction(action_type=ActionType.BATCH, actions=[read, read]))
        assert not batch.success
    with task_settings_scope({"structure": False, "structure_read": True}):
        acted = await executor.execute(_call("act_on_controls", actions=[{"id": "a1", "op": "click"}]))
        assert not acted.success and "only be read" in acted.detail
    assert (await executor.execute(read)).success  # outside, as built
    assert inner.ran == []


async def test_with_nothing_on_a_tool_call_reaches_the_executor_as_if_unwrapped() -> None:
    """OPERON_TOOLS=off, no settings of the task's own: the words are the wrapped executor's, as before KAN-639."""
    inner = _Inner()
    executor = ToolExecutor(inner, ())
    read = _call("read_file", path="note.txt")
    for action in (read, _call("read_controls"), AgentAction(action_type=ActionType.BATCH, actions=[read, read])):
        assert (await executor.execute(action)).detail == "ran"
        assert inner.ran[-1] is action
    with task_settings_scope({"tools": "off"}):
        assert "not turned on for this run" in (await executor.execute(read)).detail


async def test_a_task_may_switch_on_what_the_server_has_off(tmp_path) -> None:
    (tmp_path / "note.txt").write_text("hello", encoding="utf-8")
    executor = ToolExecutor(_Inner(), ())
    with task_settings_scope({"tools": "read_file", "structure": True}):
        result = await executor.execute(_call("read_file", path=str(tmp_path / "note.txt")))
        assert result.success and result.tool_outputs[0].output == "hello"
        controls = await executor.execute(_call("read_controls"))
        assert "not available on this screen" in controls.tool_outputs[0].output
    for action in (_call("read_file", path=str(tmp_path / "note.txt")), _call("read_controls")):
        assert (await executor.execute(action)).detail == "ran"  # outside: the wrapped executor's own answer


async def test_a_switched_off_tool_is_never_sent_to_a_guest(tmp_path) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"sent to the guest: {request.url.path}")

    guest = RemoteDesktopExecutor("http://127.0.0.1:9", "token", artifact_dir=tmp_path,
                                  transport=httpx.MockTransport(refuse))
    read = _call("read_file", path="note.txt")
    nested = AgentAction(action_type=ActionType.BATCH, actions=[
        AgentAction(action_type=ActionType.BATCH, actions=[read, read]), read])
    with task_settings_scope({"tools": "off", "structure": False}):
        for action in (read, _call("read_controls"), nested):
            result = await guest.execute(action)
            assert not result.success and "not turned on for this run" in result.detail


class _Stop(Exception):
    pass


def test_a_tasks_settings_never_reach_a_loop_or_a_machine(monkeypatch) -> None:
    seen: dict[str, bool] = {}

    def note(where: str) -> None:
        seen[where] = in_task_settings()

    class Provider(EnvironmentProvider):
        name = "fake"

        def platform(self) -> str:
            return "linux"

        def start(self) -> None:
            note("start")

        def build_executor(self):
            note("executor")
            raise _Stop

    def browser_executor():
        note("browser")
        raise _Stop

    def model_backend(*args, **kwargs):
        note("chosen backend")
        raise _Stop

    monkeypatch.setattr(loops, "get_provider", Provider)
    monkeypatch.setattr(loops, "_build_browser_executor", browser_executor)
    monkeypatch.setattr(loops, "build_desktop_services", lambda **kwargs: note("services"))
    monkeypatch.setattr(services, "build_model_backend", model_backend)
    with task_settings_scope({"tools": "off"}):
        for build in (loops.get_desktop_agent_loop, loops.get_agent_loop,
                      lambda: services.build_chosen_backend("browser", next(
                          m for m, entry in services.catalog().run_room.items() if entry.profile))):
            with pytest.raises(_Stop):
                build()
        assert in_task_settings()
    assert seen == dict.fromkeys(("services", "start", "executor", "browser", "chosen backend"), False)


@pytest.mark.parametrize("name", ["gemini-3.8-FLASH", "gemini-3.8-flash "])
def test_a_stuck_model_is_compared_as_written(monkeypatch, name) -> None:
    for env in Settings.env_names().values():
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    at_startup = validate_modes(get_settings().model_copy(update={"stuck_model": name}))
    assert any("OPERON_STUCK_MODEL" in problem for problem in at_startup)
    with pytest.raises(ValueError, match="with a price"), task_settings_scope({"stuck_model": name}):
        pass
    monkeypatch.setenv("OPERON_STUCK_MODEL", name)  # startup trims the variable, and sends it trimmed
    assert get_settings().stuck_model == name.strip()
    refused = any("OPERON_STUCK_MODEL" in problem for problem in validate_modes())
    assert refused == (name.strip() != name.strip().lower())


async def test_a_run_cancelled_inside_its_scope_leaves_nothing_behind(monkeypatch) -> None:
    monkeypatch.delenv("OPERON_ZOOM", raising=False)
    server = get_settings()
    started = asyncio.Event()
    after: list[tuple[bool, bool]] = []

    async def run() -> None:
        try:
            with task_settings_scope({"zoom": "always"}):
                started.set()
                await asyncio.sleep(60)
        except asyncio.CancelledError:
            after.append((in_task_settings(), get_settings() is server))
            raise

    task = asyncio.create_task(run())
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert after == [(False, True)]
    assert not in_task_settings() and get_settings() is server
