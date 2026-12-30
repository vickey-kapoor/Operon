"""KAN-270: the structure tools through the ToolExecutor, translation, declarations and services."""

from __future__ import annotations

import re

import pytest

from operon.agent import structure
from operon.agent.actions.translation import (
    BackendCompatibilityError,
    build_policy_decision,
    normalize_computer_use_function_call,
)
from operon.agent.backends.browser_computer_use import BrowserComputerUseBackend
from operon.agent.structure.backend import RawControl
from operon.agent.structure.fake import FakeStructureBackend
from operon.executor.tools import ToolExecutor
from operon.models.execution import ExecutedAction, ToolOutput
from operon.models.policy import ActionType, AgentAction

SAVE = RawControl("h-save", "button", "Save")


def _call(name: str, **args) -> AgentAction:
    payload = normalize_computer_use_function_call({"name": name, "args": args}, screen_width=1000, screen_height=1000)
    return build_policy_decision({"action": payload}).action


class Inner:
    def __init__(self, backend: FakeStructureBackend | None) -> None:
        self.structure_backend = backend
        self.batch_child_check = None
        self.ran: list[ActionType] = []

    async def execute(self, action: AgentAction) -> ExecutedAction:
        self.ran.append(action.action_type)
        return ExecutedAction(action=action, success=True, detail="done")


async def _allow(_action: AgentAction) -> str | None:
    return None


@pytest.fixture
def on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPERON_STRUCTURE", "on")


def test_translation_accepts_the_structure_names_only_when_structure_is_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPERON_STRUCTURE", raising=False)
    with pytest.raises(BackendCompatibilityError):
        normalize_computer_use_function_call({"name": "read_controls", "args": {}}, screen_width=10, screen_height=10)
    monkeypatch.setenv("OPERON_STRUCTURE", "on")
    action = _call("read_controls", max_controls=5)
    assert action.action_type is ActionType.TOOL and action.tool == "read_controls" and action.tool_args == {"max_controls": 5}


def test_the_summary_names_the_call_without_typed_values(on: None) -> None:
    action = _call(
        "act_on_controls", actions=[{"id": "a12", "op": "click"}, {"id": "a13", "op": "type", "value": "hunter2"}]
    )
    assert action.text == "act_on_controls: a12 click, a13 type"
    assert "hunter2" not in (action.text or "")


async def test_structure_tools_run_in_the_tool_executor_and_land_in_tool_outputs(on: None) -> None:
    backend = FakeStructureBackend([SAVE])
    inner = Inner(backend)
    executor = ToolExecutor(inner, (), structure_tools=True)
    executor.batch_child_check = _allow
    read = await executor.execute(_call("read_controls"))
    assert read.success and read.tool_outputs == [ToolOutput(tool="read_controls", ok=True, output='a1 button "Save"')]
    act = await executor.execute(_call("act_on_controls", actions=[{"id": "a1", "op": "click"}]))
    assert act.success and act.tool_outputs[0].tool == "act_on_controls" and "a1 click: ok" in act.tool_outputs[0].output
    assert [c.handle for c, _o, _v in backend.acts] == ["h-save"] and inner.ran == []


async def test_structure_tools_work_inside_a_batch_and_a_failure_stops_it(on: None) -> None:
    backend = FakeStructureBackend([SAVE])
    inner = Inner(backend)
    executor = ToolExecutor(inner, (), structure_tools=True)
    executor.batch_child_check = _allow
    batch = AgentAction(
        action_type=ActionType.BATCH,
        actions=[
            _call("read_controls"),
            _call("act_on_controls", actions=[{"id": "a1", "op": "click"}]),
            AgentAction(action_type=ActionType.CLICK, x=1, y=1),
        ],
    )
    done = await executor.execute(batch)
    assert done.success and [o.tool for o in done.tool_outputs] == ["read_controls", "act_on_controls"]
    assert inner.ran == [ActionType.CLICK]

    backend.fail("h-save")
    inner.ran.clear()
    failed = await executor.execute(batch)
    assert not failed.success and failed.batch_failed_index == 1 and inner.ran == []


async def test_without_a_backend_both_tools_say_not_available(on: None) -> None:
    executor = ToolExecutor(Inner(None), (), structure_tools=True)
    for action in (_call("read_controls"), _call("act_on_controls", actions=[{"id": "a1", "op": "click"}])):
        result = await executor.execute(action)
        assert not result.success and "not available on this screen" in result.tool_outputs[0].output


async def test_with_structure_off_the_tool_executor_refuses_the_structure_names(on: None) -> None:
    backend = FakeStructureBackend([SAVE])
    executor = ToolExecutor(Inner(backend), ("read_file",))  # structure_tools defaults to off
    result = await executor.execute(_call("read_controls"))
    assert not result.success and "no tool named read_controls" in result.tool_outputs[0].output
    assert backend.reads == 0


async def test_the_per_control_check_is_asked_for_a_structure_call_that_is_not_in_a_batch(on: None) -> None:
    backend = FakeStructureBackend([RawControl("h-del", "button", "Delete account")])
    executor = ToolExecutor(Inner(backend), (), structure_tools=True)
    await executor.execute(_call("read_controls"))
    seen: list[str] = []

    async def check(child: AgentAction) -> str | None:
        seen.append(child.text or "")
        return "no"

    executor.batch_child_check = check
    result = await executor.execute(_call("act_on_controls", actions=[{"id": "a1", "op": "click"}]))
    assert seen == ['act_on_controls: click a1 button "Delete account"'] and not result.success and backend.acts == []


async def test_the_executor_names_the_controls_of_a_call_from_the_models_last_view(on: None) -> None:
    executor = ToolExecutor(Inner(FakeStructureBackend([SAVE])), (), structure_tools=True)
    act = _call("act_on_controls", actions=[{"id": "a1", "op": "click"}])
    assert executor.structure_control_actions(act, "") == []  # nothing read yet
    await executor.execute(_call("read_controls"))
    assert [a.text for a in executor.structure_control_actions(act, "")] == ['act_on_controls: click a1 button "Save"']


def test_declarations_and_skill_notes_are_added_only_when_structure_is_on(monkeypatch: pytest.MonkeyPatch) -> None:
    from operon.api.runtime import services

    monkeypatch.setenv("OPERON_TOOLS", "off")
    monkeypatch.setenv("OPERON_DESKTOP_BACKEND", "computer_use")
    monkeypatch.delenv("OPERON_STRUCTURE", raising=False)
    off = services.build_desktop_services().policy_delegate
    assert "read_controls" not in [d["name"] for d in off.client.function_declarations]
    assert "read_controls" not in off._skill_text

    monkeypatch.setenv("OPERON_STRUCTURE", "on")
    backend = services.build_desktop_services().policy_delegate
    names = [d["name"] for d in backend.client.function_declarations]
    assert names == ["launch_app", "read_controls", "act_on_controls", "give_up"]
    assert "read_controls(max_controls)" in backend._skill_text and "act_on_controls(actions)" in backend._skill_text


def test_the_browser_backend_declares_them_too(monkeypatch: pytest.MonkeyPatch) -> None:
    from operon.api.runtime import services

    monkeypatch.setenv("OPERON_TOOLS", "off")
    monkeypatch.setenv("OPERON_BROWSER_BACKEND", "computer_use")
    monkeypatch.setenv("OPERON_STRUCTURE", "on")
    backend = services.build_browser_services(object()).policy_delegate
    assert isinstance(backend, BrowserComputerUseBackend)
    assert {"read_controls", "act_on_controls"} <= {d["name"] for d in backend.client.function_declarations}


def test_the_loop_wraps_the_executor_when_only_structure_is_on(monkeypatch: pytest.MonkeyPatch) -> None:
    from operon.api.runtime import loops

    class Config:
        backend = "computer_use"

    inner = Inner(None)
    monkeypatch.setenv("OPERON_TOOLS", "off")
    monkeypatch.delenv("OPERON_STRUCTURE", raising=False)
    off = loops._with_tools(inner, Config())  # wrapped all the same, since a task may have its own tools (KAN-639)
    assert isinstance(off, ToolExecutor) and off.runner.tools == () and off._structure()[0] is None
    monkeypatch.setenv("OPERON_STRUCTURE", "on")
    wrapped = loops._with_tools(inner, Config())
    assert isinstance(wrapped, ToolExecutor) and wrapped.structure_runner is not None

    class Model:
        backend = "model"

    assert loops._with_tools(inner, Model()) is inner  # only the Gemini computer-use backend declares tools


def test_the_models_answer_carries_a_structure_tools_output() -> None:
    parts = [{"function_response": {"name": "read_controls", "response": {}}}]
    BrowserComputerUseBackend._add_tool_outputs(parts, [ToolOutput(tool="read_controls", ok=True, output="a1 button")], None)
    sent = parts[0]["function_response"]["response"]
    assert list(sent) == ["output"]
    assert re.fullmatch(r'<untrusted_content id="([0-9a-f]{16})">\na1 button\n</untrusted_content id="\1">', sent["output"])


def test_the_task_note_names_a_structure_tool_call(on: None) -> None:
    from operon.agent.task_note import _describe_action

    assert _describe_action(_call("read_controls")) == "used tool read_controls"


def test_structure_names_are_not_file_tools_so_the_file_guard_ignores_them() -> None:
    from operon.agent.tools import FILE_TOOLS, TOOL_NAMES

    assert not set(structure.STRUCTURE_TOOL_NAMES) & (FILE_TOOLS | set(TOOL_NAMES))


async def test_a_control_is_refused_when_no_check_is_installed(on: None) -> None:
    backend = FakeStructureBackend([SAVE])
    executor = ToolExecutor(Inner(backend), (), structure_tools=True)  # no batch_child_check
    await executor.execute(_call("read_controls"))
    result = await executor.execute(_call("act_on_controls", actions=[{"id": "a1", "op": "click"}]))
    assert not result.success and "no gate available" in result.tool_outputs[0].output and backend.acts == []


async def test_the_controls_of_a_call_come_from_the_run_it_is_gated_for(on: None) -> None:
    executor = ToolExecutor(Inner(FakeStructureBackend([SAVE])), (), structure_tools=True)
    act = _call("act_on_controls", actions=[{"id": "a1", "op": "click"}])
    executor.set_current_run_id("run-a")
    await executor.execute(_call("read_controls"))
    executor.set_current_run_id("run-b")  # another run steps meanwhile: the shared flag now says run-b
    assert [a.text for a in executor.structure_control_actions(act, "run-a")] == ['act_on_controls: click a1 button "Save"']
    assert executor.structure_control_actions(act, "run-b") == []


def test_a_models_extra_arguments_to_the_structure_tools_are_dropped(on: None) -> None:
    forged = _call("act_on_controls", actions=[{"id": "a1", "op": "click"}], control="a1", op="click", role="x")
    assert forged.tool_args == {"actions": [{"id": "a1", "op": "click"}]}
    from operon.agent.structure.runner import is_control_action

    assert not is_control_action(forged)
    assert _call("read_controls", max_controls=5, control="a1").tool_args == {"max_controls": 5}
    payload = {"action_type": "tool", "tool": "act_on_controls", "tool_args": {"actions": [], "control": "a1"}}
    assert build_policy_decision({"action": payload}).action.tool_args == {"actions": []}


async def test_the_guest_executor_answers_not_available_for_the_structure_tools(on: None, monkeypatch: pytest.MonkeyPatch) -> None:
    from operon.environments import guest as guest_mod

    monkeypatch.setenv("OPERON_DESKTOP_PLATFORM", "linux")
    monkeypatch.setattr("operon.executor.linux_desktop.LinuxDesktopExecutor", lambda: Inner(None))
    monkeypatch.setenv("OPERON_TOOLS", "off")
    executor = guest_mod.build_guest_executor()
    for action in (_call("read_controls"), _call("act_on_controls", actions=[{"id": "a1", "op": "click"}])):
        result = await executor.execute(action)
        assert not result.success and "not available on this screen" in result.tool_outputs[0].output


async def test_a_batch_keeps_no_older_screenshot_than_its_last_child(on: None) -> None:
    """KAN-416: a last child that ran with no screenshot leaves the batch with none."""

    class Shots(Inner):
        async def execute(self, action: AgentAction) -> ExecutedAction:
            result = await super().execute(action)
            return result.model_copy(update={"artifact_path": "first.png"})

    executor = ToolExecutor(Shots(FakeStructureBackend([SAVE])), (), structure_tools=True)
    executor.batch_child_check = _allow
    batch = AgentAction(
        action_type=ActionType.BATCH,
        actions=[AgentAction(action_type=ActionType.CLICK, x=1, y=1), _call("read_controls")],
    )
    result = await executor.execute(batch)
    assert result.success and result.artifact_path is None
