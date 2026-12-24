"""KAN-426: the files each step saves about its model calls are masked on the way to disk only.

The model still gets the raw text and the decided action still holds it; the saved copies hold
``[secret]``, or a fixed withheld line when a stored secret cannot be read."""

from __future__ import annotations

import asyncio
import contextlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from PIL import Image

from operon.agent import loop as loop_module
from operon.agent.backends.browser_claude_computer_use import (
    BrowserClaudeComputerUseBackend,
)
from operon.agent.backends.browser_computer_use import BrowserComputerUseBackend
from operon.agent.backends.model_adapter.backend import ModelAdapterBackend
from operon.agent.backends.model_adapter.openai_native import OpenAIComputerUseBackend
from operon.agent.backends.model_adapter.registry import ModelProfile
from operon.agent.done_check import DoneCheckResult
from operon.agent.failure_cause import DETAIL_LIMIT, note_failure
from operon.agent.loop import AgentLoop
from operon.agent.policy.thin import _WORDS_SHOWN, ThinRecovery
from operon.agent.running_plan import cut_keeping_plan
from operon.agent.structure.backend import RawControl, StructureSnapshot
from operon.agent.structure.runner import StructureRunner
from operon.agent.task_note import build_task_note
from operon.core import secret_text, vault
from operon.core.paths import prompts_dir
from operon.executor.tools import ToolExecutor
from operon.models.capture import CaptureFrame
from operon.models.common import RunStatus
from operon.models.execution import ExecutedAction, ToolOutput
from operon.models.policy import ActionType, AgentAction, PolicyDecision
from operon.models.state import AgentState
from operon.store.background_writer import bg_writer


def _value() -> str:
    return "zq7" + "Xk9pw" + "Lm2"  # built from pieces so no scan reads it as a key


@pytest.fixture
def stored(monkeypatch, tmp_path: Path) -> str:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("pw", _value())
    return _value()


def _unreadable(monkeypatch) -> None:
    def fail(self, *args, **kwargs):
        raise vault.SecretError("unreadable")

    monkeypatch.setattr(secret_text.Masker, "needles", fail)


def _state(*, acted: bool = False) -> AgentState:
    history = []
    if acted:
        history = [ExecutedAction(action=AgentAction(action_type=ActionType.CLICK, x=1, y=1), success=True, detail="ok")]
    return AgentState(run_id="run-426", intent="Sign in", status=RunStatus.RUNNING, action_history=history)


def _frame(tmp_path: Path) -> CaptureFrame:
    step = tmp_path / "run" / "step_1"
    step.mkdir(parents=True, exist_ok=True)
    path = step / "before.png"
    Image.new("RGB", (1280, 800), "white").save(path)
    return CaptureFrame(artifact_path=str(path), width=1280, height=800)


# ── the four backends ─────────────────────────────────────────────────────


class _Gemini:
    def __init__(self, value: str) -> None:
        self.sent: list = []
        self.answers: list[dict] = []
        call = {"name": "type_text_at", "args": {"x": 500, "y": 500, "text": value}}
        self.reply = {
            "perception": {"summary": "A form.", "page_hint": "unknown", "visible_elements": [], "confidence": 0.5},
            "function_call": call,
            "function_calls": [call],
            "rationale": f"typing {value}",
            "confidence": 0.7,
            "active_subgoal": "type",
            "model_content": {"parts": [{"function_call": call}]},
        }

    async def generate_turn(self, *, contents):
        self.sent.append(contents)
        self.answers.append(self.reply)
        return self.reply

    async def run_step(self, *, prompt, screenshot_path):
        self.sent.append(prompt)
        self.answers.append(self.reply)
        return self.reply

    @staticmethod
    def build_function_response_content(**kwargs):
        return {"role": "user", "parts": []}


class _Claude:
    def __init__(self, value: str) -> None:
        self.sent: list = []
        self.reply = {
            "content": [
                {"type": "text", "text": f"typing {value}"},
                {"type": "tool_use", "id": "t1", "name": "type", "toolset_name": "computer", "input": {"text": value}},
            ],
            "stop_reason": "tool_use",
        }

    async def generate_turn(self, *, system, messages):
        self.sent.append(list(messages))
        return self.reply

    def latest_usage(self):
        return None


class _Chat:
    def __init__(self, value: str) -> None:
        self.sent: list = []
        call = {"id": "c1", "type": "function", "function": {"name": "type", "arguments": json.dumps({"text": value})}}
        self.reply = {
            "choices": [{"message": {"role": "assistant", "content": f"typing {value}", "tool_calls": [call]},
                         "finish_reason": "tool_calls"}]
        }

    async def chat(self, messages, *, tools):
        self.sent.append(messages)
        return self.reply

    def latest_usage(self):
        return None


class _Responses:
    def __init__(self, value: str) -> None:
        self.sent: list = []
        self.reply = {
            "id": "resp_1",
            "status": "completed",
            "output": [{"type": "computer_call", "call_id": "c1", "pending_safety_checks": [],
                        "actions": [{"type": "type", "text": value}]}],
        }

    async def create(self, **kwargs):
        self.sent.append(kwargs)
        return self.reply

    def latest_usage(self):
        return None


def _adapter_profile(name: str, adapter: str, **extra) -> ModelProfile:
    return ModelProfile(name=name, adapter=adapter, model="m", **extra)


BACKENDS = {
    "gemini": (_Gemini, lambda client: BrowserComputerUseBackend(
        client=client, prompt_path=prompts_dir() / "browser_computer_use_prompt.txt")),
    "claude": (_Claude, lambda client: BrowserClaudeComputerUseBackend(
        client=client, prompt_path=prompts_dir() / "browser_claude_computer_use_prompt.txt")),
    "adapter": (_Chat, lambda client: ModelAdapterBackend(
        profile=_adapter_profile("p", "openai_compat", parser="neutral_tools", coords="relative_1000"), client=client,
        environment="browser", task_prompt_path=prompts_dir() / "model_adapter_task_prompt.txt")),
    "openai": (_Responses, lambda client: OpenAIComputerUseBackend(
        profile=_adapter_profile("o", "openai_native"), client=client, environment="browser",
        task_prompt_path=prompts_dir() / "model_adapter_task_prompt.txt")),
}


async def _step(name: str, value: str, tmp_path: Path):
    client_type, make = BACKENDS[name]
    client = client_type(value)
    backend = make(client)
    backend.add_advisory_hints([f"Use {value} to sign in."], source="correction", run_id="run-426")
    state = _state()
    perception = await backend.perceive(_frame(tmp_path), state)
    decision = await backend.choose_action(state, perception)
    await bg_writer.flush()
    files = {p.name: p.read_text(encoding="utf-8") for p in (tmp_path / "run" / "step_1").iterdir() if p.suffix != ".png"}
    return client, decision, files


@pytest.mark.parametrize("name", sorted(BACKENDS))
async def test_a_backend_saves_no_stored_secret_and_sends_it_unchanged(stored, name: str, tmp_path: Path) -> None:
    client, decision, files = await _step(name, stored, tmp_path)

    assert stored in str(client.sent)
    assert decision.action.text == stored
    assert len(files) >= 3
    assert not [file for file, text in files.items() if stored in text]
    assert any("[secret]" in text for text in files.values())


@pytest.mark.parametrize("name", sorted(BACKENDS))
async def test_a_backend_withholds_every_file_when_secrets_cannot_be_read(
    monkeypatch, stored, name: str, tmp_path: Path
) -> None:
    _unreadable(monkeypatch)
    client, decision, files = await _step(name, stored, tmp_path)

    assert stored in str(client.sent) and decision.action.text == stored
    assert len(files) >= 3
    for file, text in files.items():
        assert stored not in text and "withheld" in text, file
        if file.endswith(".json"):
            json.loads(text)


# ── cuts ──────────────────────────────────────────────────────────────────


def _across(value: str, limit: int) -> str:
    return "y" * (limit - 5) + value + " tail"


@pytest.mark.parametrize("name", ["adapter", "openai"])
async def test_a_secret_across_the_2000_cut_leaves_no_fragment(stored, name: str, tmp_path: Path) -> None:
    client_type, make = BACKENDS[name]
    client = client_type("hello")
    words = _across(stored, 2000)
    if name == "adapter":
        client.reply["choices"][0]["message"]["content"] = words
    else:
        client.reply["output"].append({"type": "message", "content": [{"type": "output_text", "text": words}]})
    backend = make(client)
    state = _state()

    perception = await backend.perceive(_frame(tmp_path), state)

    assert stored[:5] not in perception.summary and len(perception.summary) <= 2000


async def test_a_secret_across_the_500_cut_of_a_safety_check_leaves_no_fragment(stored, tmp_path: Path) -> None:
    client = _Responses("hello")
    prefix = "OpenAI safety check: "
    client.reply["output"][0]["pending_safety_checks"] = [{"message": _across(stored, 500 - len(prefix))}]
    backend = BACKENDS["openai"][1](client)
    state = _state()

    perception = await backend.perceive(_frame(tmp_path), state)
    decision = await backend.choose_action(state, perception)

    reason, yes_runs, named = decision.action.text.partition(" A yes runs: ")
    assert reason.startswith(prefix) and len(reason) <= 500
    assert yes_runs and named.startswith("type ")
    assert stored[:5] not in decision.action.text


@pytest.mark.parametrize("name", ["adapter", "openai"])
async def test_a_secret_across_the_500_cut_of_a_subgoal_leaves_no_fragment(stored, name: str, tmp_path: Path) -> None:
    before = len("type text=") if name == "adapter" else len("type {'text': '")
    value = "y" * (500 - before - 5) + stored
    client = BACKENDS[name][0](value)
    backend = BACKENDS[name][1](client)
    state = _state()

    perception = await backend.perceive(_frame(tmp_path), state)
    decision = await backend.choose_action(state, perception)

    assert decision.active_subgoal.startswith("type")
    assert stored[:5] not in decision.active_subgoal and decision.action.text == value


def test_a_secret_across_the_task_note_cut_leaves_no_fragment(stored) -> None:
    step = ExecutedAction(action=AgentAction(action_type=ActionType.CLICK, x=1, y=1), success=True, detail="ok")

    note = build_task_note("y" * 150 + stored, 1, [step], [])

    assert stored[:5] not in note


def test_the_task_note_never_shows_the_model_a_withheld_line(monkeypatch, stored) -> None:
    _unreadable(monkeypatch)
    step = ExecutedAction(action=AgentAction(action_type=ActionType.CLICK, x=1, y=1), success=True, detail="ok")

    note = build_task_note("Sign in", 1, [step], [], plan_steps=["open the page " * 20])

    assert "open the page" in note and "withheld" not in note


# ── the loop's own files ──────────────────────────────────────────────────


def _loop(tmp_path: Path) -> AgentLoop:
    loop = AgentLoop.__new__(AgentLoop)
    loop.perception_service = MagicMock()
    loop.run_store = SimpleNamespace(root_dir=tmp_path)
    loop._recovered = MagicMock()
    loop._recovered_errors = {}
    loop._runs = {}
    loop._artifacts = MagicMock()
    loop._artifacts.before_path.return_value = str(tmp_path / "step_1" / "before.png")
    return loop


def _done_check_files(tmp_path: Path, value: str) -> dict[str, str]:
    result = DoneCheckResult(
        "rejected", reason=f"the field shows {value}", error=f"saw {value}", prompt=f"said {value}", raw=f"no {value}"
    )
    _loop(tmp_path)._save_done_check(MagicMock(step_index=1), result, 1, f"I typed {value}", None)
    step = tmp_path / "step_1"
    return {p.name: p.read_text(encoding="utf-8") for p in step.iterdir()}


@pytest.mark.parametrize("readable", [True, False])
def test_the_done_check_files_are_masked(monkeypatch, stored, readable: bool, tmp_path: Path) -> None:
    if not readable:
        _unreadable(monkeypatch)

    files = _done_check_files(tmp_path, stored)

    assert {"done_check.json", "done_check_prompt.txt", "done_check_raw.txt"} <= set(files)
    assert not [name for name, text in files.items() if stored in text]
    record = json.loads(files["done_check.json"])
    marker = "[secret]" if readable else "withheld"
    assert all(marker in record[field] for field in ("reason", "error", "closing_message"))
    assert record["verdict"] == "rejected"


def _plan_loop(monkeypatch, tmp_path: Path, steps: list[str]) -> AgentLoop:
    class Planner:
        async def generate_policy(self, prompt):
            return json.dumps({"steps": steps})

        def latest_usage(self):
            return None

    loop = _loop(tmp_path)
    loop.planner_client = Planner()
    monkeypatch.setenv("OPERON_PLANNER", "on")
    asyncio.run(loop._write_plan(SimpleNamespace(run_id="r1", intent="t")))
    return loop


def test_plan_json_is_masked_and_the_model_still_gets_the_raw_steps(monkeypatch, stored, tmp_path: Path) -> None:
    loop = _plan_loop(monkeypatch, tmp_path, ["Open it", f"Type {stored}"])

    saved = (tmp_path / "r1" / "plan.json").read_text(encoding="utf-8")
    assert stored not in saved and json.loads(saved)["steps"] == ["Open it", "Type [secret]"]
    assert loop._saved_plan_steps("r1") == ["Open it", f"Type {stored}"]
    hint = loop.perception_service.add_advisory_hints.call_args.args[0][0]
    assert stored in hint
    loop._runs.clear()  # a restart: only the file is left
    assert loop._saved_plan_steps("r1") == ["Open it", "Type [secret]"]


def test_an_unreadable_secret_leaves_plan_json_without_steps(monkeypatch, stored, tmp_path: Path) -> None:
    _unreadable(monkeypatch)
    loop = _plan_loop(monkeypatch, tmp_path, ["Open it", f"Type {stored}"])

    saved = json.loads((tmp_path / "r1" / "plan.json").read_text(encoding="utf-8"))
    assert saved["steps"] == [] and "withheld" in saved["withheld"]
    assert loop._saved_plan_steps("r1") == ["Open it", f"Type {stored}"]
    loop._runs.clear()
    assert loop._saved_plan_steps("r1") == []


def test_plan_json_keeps_a_placeholder_when_a_stored_value_is_the_word_secret(monkeypatch, stored, tmp_path: Path) -> None:
    word = "sec" + "ret"
    vault.set_secret("word", word)
    step = "Type {{secret:BANK}}"
    loop = _plan_loop(monkeypatch, tmp_path, [step, "Say " + word])
    loop._runs.clear()  # a restart: the model gets what the file holds
    assert loop._saved_plan_steps("r1") == [step, "Say [secret]"]


def test_an_unreadable_secret_withholds_a_plan_step_that_is_only_a_placeholder(monkeypatch, stored, tmp_path: Path) -> None:
    _unreadable(monkeypatch)
    loop = _plan_loop(monkeypatch, tmp_path, ["{{secret:BANK}}", "{{secret:PIN}}"])
    saved = json.loads((tmp_path / "r1" / "plan.json").read_text(encoding="utf-8"))
    assert saved["steps"] == [] and "withheld" in saved["withheld"]
    loop._runs.clear()
    assert loop._saved_plan_steps("r1") == []


@pytest.mark.parametrize("readable", [True, False])
def test_task_note_txt_is_masked_and_the_hint_is_not(monkeypatch, stored, readable: bool, tmp_path: Path) -> None:
    if not readable:
        _unreadable(monkeypatch)
    monkeypatch.setenv("OPERON_TASK_NOTE", "on")
    loop = _loop(tmp_path)
    state = _state(acted=True)
    state.intent = f"Sign in with {stored}"

    loop._add_task_note(SimpleNamespace(record=state, run_id="run-426", step_index=2))

    assert stored in loop.perception_service.add_advisory_hints.call_args.args[0][0]
    (note,) = tmp_path.glob("run-426/step_2/task_note.txt")
    saved = note.read_text(encoding="utf-8")
    assert stored not in saved and ("[secret]" if readable else "withheld") in saved


@pytest.mark.parametrize("readable", [True, False])
def test_done_proof_json_is_masked(monkeypatch, stored, readable: bool, tmp_path: Path) -> None:
    from tests.agent.test_done_proof_loop import _proof_files, _run, _scenario

    if not readable:
        _unreadable(monkeypatch)

    _run(monkeypatch, tmp_path, _scenario([f"I could not save {stored} to the file."]))

    records = _proof_files(tmp_path)
    assert records and stored not in json.dumps(records)
    assert records[0]["findings"]
    marker = "[secret]" if readable else "withheld"
    assert marker in records[0]["closing_message"] and marker in records[0]["findings"][0]["detail"]
    assert marker in records[0]["note"]


@pytest.mark.parametrize("readable", [True, False])
def test_expect_check_json_is_masked(monkeypatch, stored, readable: bool, tmp_path: Path) -> None:
    from tests.agent.test_loop import _expect_ctx_with_files

    if not readable:
        _unreadable(monkeypatch)
    monkeypatch.setenv("OPERON_EXPECT_CHECK", "on")
    loop = _loop(tmp_path)

    loop._check_expected_change(_expect_ctx_with_files(tmp_path, f"Expect: content - {stored} shows", 0.0))

    saved = (tmp_path / "step_1" / "expect_check.json").read_text(encoding="utf-8")
    assert stored not in saved
    record = json.loads(saved)
    marker = "[secret]" if readable else "withheld"
    assert marker in record["text"] and marker in record["note"]


# ── replay recordings are built from these files ──────────────────────────


def test_a_run_whose_answer_was_masked_is_not_recorded(monkeypatch, tmp_path: Path) -> None:
    from evals import replay as rp
    from tests.evals.test_replay import real_run

    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("pw", "hello")  # the text the scripted model types

    with pytest.raises(rp.RecordingError, match="masked or was withheld"):
        real_run(tmp_path / "runs")


def test_a_run_whose_answer_was_withheld_is_not_recorded(tmp_path: Path) -> None:
    from evals import replay as rp
    from tests.evals.test_replay import TURNS

    with rp.loop_environment({"OPERON_DESKTOP_PLATFORM": "windows"}):
        run = asyncio.run(rp.run_turns(TURNS, mode="desktop", intent="Type hello in Notepad and save",
                                       width=1280, height=800, root=tmp_path, max_steps=10))
    saved = list(Path(run.run_dir).glob("step_*/computer_use_answers.json"))
    saved += list(Path(run.run_dir).glob("step_*/computer_use_raw.json"))
    assert saved
    for path in saved:
        path.write_text(json.dumps({"withheld": "(withheld: the secrets could not be read to mask this text)"}),
                        encoding="utf-8")

    with pytest.raises(rp.RecordingError, match="masked or was withheld"):
        rp.record_run(run.run_dir, task="t", mode="desktop")


# ── text cut into a result, a message or a trace ──────────────────────────


def test_a_secret_across_the_failure_detail_cut_leaves_no_fragment(stored) -> None:
    state = _state()

    note_failure(state, detail=_across(stored, DETAIL_LIMIT))

    assert stored[:5] not in state.failure_detail and len(state.failure_detail) <= DETAIL_LIMIT


async def test_a_secret_across_the_words_only_cut_leaves_no_fragment(stored) -> None:
    decision = SimpleNamespace(words_only=_across(stored, _WORDS_SHOWN))
    state = _state()
    state.words_only_streak = 99
    verification = SimpleNamespace(stop_condition_met=False)

    recovery = await ThinRecovery.recover(MagicMock(), state, decision, MagicMock(), verification)

    assert recovery.terminal and stored[:5] not in recovery.message


@pytest.mark.parametrize("flag", ["false", "true"])
def test_a_secret_across_the_reply_cut_leaves_no_fragment(monkeypatch, stored, flag: str) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", flag)

    cut = cut_keeping_plan(_across(stored, 500) + "\n\nPLAN:\n[>] open the page", 500)

    assert stored[:5] not in cut and ("open the page" in cut) == (flag == "true")


def test_an_unreadable_secret_never_replaces_the_reply_the_gates_read(monkeypatch, stored) -> None:
    _unreadable(monkeypatch)

    assert cut_keeping_plan("delete the account " * 40, 500).startswith("delete the account")


class _Controls:
    def __init__(self, control: RawControl | None = None, error: str = "") -> None:
        self.control, self.error = control, error

    async def read(self) -> StructureSnapshot:
        if self.error:
            raise RuntimeError(self.error)
        return StructureSnapshot(window="w", controls=(self.control,))


@pytest.mark.parametrize("field", ["name", "value"])
async def test_a_secret_across_a_control_text_cut_leaves_no_fragment(stored, field: str) -> None:
    text = _across(stored, 79)
    control = RawControl(handle="h", role="button", **{"name": "n", field: text})

    result = await StructureRunner(lambda: _Controls(control)).run("read_controls", {}, "r")

    assert result.ok and stored[:5] not in result.output


async def test_a_secret_with_repeated_spaces_across_a_control_cut_leaves_no_fragment(stored) -> None:
    spaced = "vq8Rt  mn4Pz"
    vault.set_secret("spaced", spaced)
    control = RawControl(handle="h", role="button", name="y" * 72 + spaced + " tail")

    result = await StructureRunner(lambda: _Controls(control)).run("read_controls", {}, "r")

    assert result.ok and spaced[:5] not in result.output


async def test_a_secret_across_the_structure_error_cut_leaves_no_fragment(stored) -> None:
    prefix = "read_controls failed: RuntimeError: "
    backend = _Controls(error=_across(stored, 300 - len(prefix)))

    result = await StructureRunner(lambda: backend).run("read_controls", {}, "r")

    assert result.output.startswith(prefix) and stored[:5] not in result.output


@pytest.mark.parametrize("ok", [True, False])
async def test_a_secret_across_the_tool_detail_cut_leaves_no_fragment(stored, ok: bool) -> None:
    # A successful call's detail is its summary; a failed one also carries the output.
    action = AgentAction(
        action_type=ActionType.TOOL,
        tool="run_shell",
        tool_args={"command": _across(stored, 500 - len("run_shell: ")) if ok else "ls"},
    )
    output = "" if ok else _across(stored, 500 - len("run_shell: ls: "))
    runner = SimpleNamespace(run=AsyncMock(return_value=ToolOutput(tool="run_shell", ok=ok, output=output)))

    executed = await ToolExecutor(MagicMock(), (), runner=runner)._run_tool(action)

    assert executed.detail.startswith("run_shell: ") and len(executed.detail) <= 500
    assert stored[:5] not in executed.detail


async def test_a_secret_across_the_rationale_trace_cut_leaves_no_fragment(monkeypatch, stored, tmp_path: Path) -> None:
    traced: list[str] = []
    monkeypatch.setattr(loop_module, "_trace", lambda stage, detail="": traced.append(f"{stage} {detail}"))
    loop = _loop(tmp_path)
    decision = PolicyDecision(
        action=AgentAction(action_type=ActionType.WAIT, wait_ms=1),
        rationale=_across(stored, 80),
        confidence=1.0,
        active_subgoal="wait",
    )
    loop.policy_service = SimpleNamespace(choose_action=AsyncMock(return_value=decision))
    loop._apply_monitor_origin = lambda action, perception: action
    loop._resolve_model_debug_artifacts = lambda *args: None
    ctx = SimpleNamespace(
        state=_state(), perception=MagicMock(), run_id="run-426", step_index=1, record_stage=lambda *args: 0.0
    )

    with contextlib.suppress(AttributeError):  # the stage goes on past the trace into things this loop has not got
        await loop._decide_stage(ctx)

    line = next(line for line in traced if "rationale=" in line)
    assert stored[:5] not in line
