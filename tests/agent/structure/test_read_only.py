"""KAN-562: OPERON_STRUCTURE_READ offers read_controls alone; nothing can act by name."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from operon.agent.actions.translation import (
    BackendCompatibilityError,
    normalize_computer_use_function_call,
)
from operon.agent.channels import structure_problems
from operon.agent.structure.backend import RawControl
from operon.agent.structure.fake import FakeStructureBackend
from operon.api.runtime import loops, services
from operon.executor.tools import ToolExecutor
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction

SAVE = RawControl("h-save", "button", "Save")


class Inner:
    def __init__(self, backend: FakeStructureBackend | None = None) -> None:
        self.structure_backend = backend
        self.batch_child_check = None

    async def execute(self, action: AgentAction) -> ExecutedAction:
        return ExecutedAction(action=action, success=True, detail="done")


class Config:
    backend = "computer_use"


@pytest.fixture(autouse=True)
def read_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPERON_TOOLS", "off")
    monkeypatch.delenv("OPERON_STRUCTURE", raising=False)
    monkeypatch.setenv("OPERON_STRUCTURE_READ", "on")


def _act() -> AgentAction:
    return AgentAction(
        action_type=ActionType.TOOL, tool="act_on_controls", tool_args={"actions": [{"id": "a1", "op": "click"}]}
    )


def _read() -> AgentAction:
    return AgentAction(action_type=ActionType.TOOL, tool="read_controls", tool_args={})


@pytest.mark.parametrize("environment", ["browser", "desktop"])
def test_only_read_controls_is_offered(environment: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPERON_BROWSER_BACKEND", "computer_use")
    monkeypatch.setenv("OPERON_DESKTOP_BACKEND", "computer_use")
    built = services.build_browser_services(object()) if environment == "browser" else services.build_desktop_services()
    backend = built.policy_delegate
    names = {d["name"] for d in backend.client.function_declarations}
    assert "read_controls" in names and "act_on_controls" not in names


def test_replay_sends_what_the_services_send() -> None:
    from evals import replay

    names = [d["name"] for d in replay._gemini_declarations("browser")]
    assert "read_controls" in names and "act_on_controls" not in names
    assert replay._gemini_skill_text() == services._structure_skill_text()


def test_nothing_the_model_reads_names_acting_by_name() -> None:
    text = services._structure_skill_text()
    assert "read_controls" in text
    for words in ("act_on_controls", "act on them by id", "act on them"):
        assert words not in text + str(services._structure_declarations())
    assert "click" in text and "0-1000" in text and "not click coordinates" in text


def test_translation_refuses_act_on_controls() -> None:
    read = normalize_computer_use_function_call({"name": "read_controls", "args": {}}, screen_width=10, screen_height=10)
    assert read["tool"] == "read_controls"
    with pytest.raises(BackendCompatibilityError, match="Unsupported"):
        normalize_computer_use_function_call(
            {"name": "act_on_controls", "args": {"actions": []}}, screen_width=10, screen_height=10
        )


async def test_the_wrapped_executor_reads_but_never_acts() -> None:
    backend = FakeStructureBackend([SAVE])
    executor = loops._with_tools(Inner(backend), Config())
    assert isinstance(executor, ToolExecutor)

    async def allow(_action: AgentAction) -> str | None:
        return None

    executor.batch_child_check = allow
    executor.set_current_run_id("r1")
    assert (await executor.execute(_read())).success
    assert executor.structure_control_actions(_act(), "r1") == []
    result = await executor.execute(_act())
    assert not result.success and "refused" in result.detail
    assert structure_problems(result) == {"refused": 1}
    batch = AgentAction(action_type=ActionType.BATCH, actions=[_act()])
    assert not (await executor.execute(batch)).success
    assert backend.acts == []


@pytest.mark.parametrize("structure", ["off", "on"])
def test_the_guest_and_the_osworld_executors_follow_the_switch(
    structure: str, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from operon.environments.guest import build_guest_executor
    from operon.environments.osworld import OSWorldProvider

    monkeypatch.setenv("OPERON_STRUCTURE", structure)  # "on" still means both tools
    monkeypatch.setenv("OPERON_DESKTOP_ARTIFACTS_ROOT", str(tmp_path))
    monkeypatch.setenv("OPERON_DESKTOP_PLATFORM", "linux")
    wrapped = OSWorldProvider(url="http://vm:5000").build_executor()
    assert wrapped.structure_read_only is (structure == "off")
    assert wrapped.structure_backend is not None
    assert build_guest_executor().structure_read_only is (structure == "off")


def test_the_linux_guest_is_given_the_read_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    from operon.environments import base

    monkeypatch.setattr(base, "guest_tools_setting", lambda: "")
    guest = SimpleNamespace(guest_structure=True)
    assert base.GuestProvider.guest_env(guest) == {"OPERON_STRUCTURE_READ": "on"}


def test_waa_refuses_reading_only_and_names_the_switch() -> None:
    from operon.environments.waa import WAAProvider

    result = WAAProvider(url="http://vm:5000").check()
    assert not result.ok
    assert len(result.problems) == 1 and "OPERON_STRUCTURE_READ=off" in result.problems[0]


def test_the_executor_backends_come_up(monkeypatch: pytest.MonkeyPatch) -> None:
    from operon.executor.browser_native import NativeBrowserExecutor

    executor = object.__new__(NativeBrowserExecutor)
    assert executor.structure_backend is not None


def test_a_benchmark_does_not_inherit_the_read_switch() -> None:
    from evals.bench_runner import SHARED_SETTINGS

    assert SHARED_SETTINGS["OPERON_STRUCTURE_READ"] == "off"


def test_the_read_only_note_is_complete_and_promises_no_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    from operon.core.paths import prompts_dir

    note = (prompts_dir() / "tools" / "read_controls_only.md").read_text(encoding="utf-8").strip()
    both = (prompts_dir() / "tools" / "read_controls.md").read_text(encoding="utf-8")
    marked = next(line for line in both.splitlines() if "<untrusted_content>" in line)
    assert marked in note.splitlines()
    text = services._structure_skill_text()
    assert note in text
    assert "parentheses" in text and "brackets" not in text
    seen = text + str(services._structure_declarations())
    assert "each with an id" not in seen and "Ids are valid" not in seen
    monkeypatch.setenv("OPERON_STRUCTURE", "on")
    assert "each with an id" in str(services._structure_declarations())
    assert note not in services._structure_skill_text()
