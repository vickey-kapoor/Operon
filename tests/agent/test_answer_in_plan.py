"""KAN-627: a finished plan that holds the answer ends the task, even though the reply is only the PLAN block."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image

from operon.agent import running_plan
from operon.agent.backends.browser_claude_computer_use import (
    BrowserClaudeComputerUseBackend,
)
from operon.agent.backends.browser_computer_use import BrowserComputerUseBackend
from operon.agent.backends.desktop_claude_computer_use import (
    DesktopClaudeComputerUseBackend,
)
from operon.agent.backends.desktop_computer_use import DesktopComputerUseBackend
from operon.agent.backends.model_adapter.backend import GAVE_UP_PREFIX
from operon.agent.backends.model_adapter.openai_native import OpenAIComputerUseBackend
from operon.agent.backends.model_adapter.registry import ModelProfile
from operon.agent.loop import AgentLoop
from operon.agent.policy.thin import OwnDoneVerifier, ThinPolicy, ThinRecovery
from operon.agent.running_plan import is_plan_only, parse_plan_block, strip_plan_block
from operon.core import secret_text, vault
from operon.core.paths import prompts_dir
from operon.core.running_plan_switch import planner_owns_plan_scope
from operon.models.capture import CaptureFrame
from operon.models.common import RunStatus, RunTaskRequest, StepRequest
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction
from operon.models.state import AgentState
from operon.store.run_store import FileBackedRunStore
from tests.fixtures.run_log import step_rows

from .backends.word_only_clients import (
    claude_reply,
    gemini_text_reply,
    responses_reply,
)

SENTENCE = "The Eiffel Tower is 330 metres (1,083 ft) tall."
STEPS = (
    "PLAN:\n[x] Navigate directly to Wikipedia\n[x] Type \"Eiffel Tower\" in Wikipedia search bar and search\n"
    "[x] Find the height of the Eiffel Tower\n"
)
# The replies of the real run.
STUCK = f"{STEPS}[>] Report the heightANSWER: {SENTENCE}"
STUCK_DONE = f"{STEPS}[x] Report the heightANSWER: {SENTENCE}"

KINDS = ["gemini", "claude", "gpt"]
# Per kind: a reply that did not finish cleanly.
CUT_OFF = {"gemini": ["MAX_TOKENS", "SAFETY"], "claude": ["max_tokens"], "gpt": ["incomplete"]}


def _text(kind: str, text: str, finish: str | None = None) -> dict:
    if kind == "gemini":
        return gemini_text_reply(text, finish=finish or "STOP")
    if kind == "claude":
        return claude_reply({"type": "text", "text": text}, stop_reason=finish or "end_turn")
    message = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}
    return responses_reply(message, status=finish or "completed")


def _click(kind: str) -> dict:
    if kind == "gemini":
        return {
            "function_call": {"name": "click_at", "args": {"x": 500, "y": 100}},
            "rationale": "",
            "confidence": 0.8,
            "raw_candidate": {"finish_reason": "STOP"},
        }
    if kind == "claude":
        block = {"type": "tool_use", "id": "t1", "name": "left_click", "toolset_name": "computer",
                 "input": {"coordinate": [100, 100]}}
        return claude_reply(block, stop_reason="tool_use")
    call = {"type": "computer_call", "call_id": "c1", "actions": [{"type": "click", "x": 10, "y": 10, "button": "left"}],
            "pending_safety_checks": []}
    return responses_reply(call)


class _Client:
    """Clicks until the click has run, then only ever says ``final``."""

    def __init__(self, kind: str, final: dict) -> None:
        self.kind, self.final = kind, final
        self.acted = False
        self.final_calls = 0

    def _reply(self) -> dict:
        if not self.acted:
            return _click(self.kind)
        self.final_calls += 1
        return self.final

    async def generate_turn(self, **_kwargs) -> dict:
        return self._reply()

    async def create(self, **_kwargs) -> dict:
        return self._reply()

    async def run_step(self, **_kwargs) -> dict:
        return self._reply()

    def latest_usage(self) -> None:
        return None

    def build_function_response_content(self, **_kwargs) -> dict:
        return {"role": "user", "parts": []}


def _backend(kind: str, environment: str, client):
    prompts = prompts_dir()
    if kind == "gemini":
        cls = BrowserComputerUseBackend if environment == "browser" else DesktopComputerUseBackend
        return cls(client=client, prompt_path=prompts / "browser_computer_use_prompt.txt")
    if kind == "claude":
        cls = BrowserClaudeComputerUseBackend if environment == "browser" else DesktopClaudeComputerUseBackend
        return cls(client=client, prompt_path=prompts / "browser_claude_computer_use_prompt.txt")
    return OpenAIComputerUseBackend(
        profile=ModelProfile(name="openai-computer-use", adapter="openai_native", model="gpt-6.1-sol"),
        client=client,
        environment=environment,
        task_prompt_path=prompts / "model_adapter_task_prompt.txt",
    )


def _loop(tmp_path: Path, kind: str, environment: str, final: str) -> tuple[AgentLoop, FileBackedRunStore, _Client]:
    client = _Client(kind, _text(kind, final))
    backend = _backend(kind, environment, client)
    run_store = FileBackedRunStore(root_dir=tmp_path / "runs")

    async def capture(record) -> CaptureFrame:
        path = tmp_path / "frames" / f"{record.run_id}-{record.step_count + 1}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (1280, 800), "white").save(path)
        return CaptureFrame(artifact_path=str(path), width=1280, height=800)

    async def execute(action: AgentAction) -> ExecutedAction:
        client.acted = True
        return ExecutedAction(action=action, success=True, detail="ok")

    executor = Mock()
    executor.execute = AsyncMock(side_effect=execute)
    loop = AgentLoop(
        capture_service=SimpleNamespace(capture=capture),
        perception_service=backend,
        run_store=run_store,
        policy_service=ThinPolicy(backend),
        executor=executor,
        verifier_service=OwnDoneVerifier(gave_up_prefix=GAVE_UP_PREFIX),
        recovery_manager=ThinRecovery(),
    )
    return loop, run_store, client


async def _run(loop: AgentLoop, *, review_plan: bool = False, max_steps: int = 8):
    run = await loop.start_run(RunTaskRequest(intent="How tall is the Eiffel Tower?", max_steps=max_steps,
                                              review_plan=review_plan))
    for _ in range(max_steps):
        response = await loop.step_run(StepRequest(run_id=run.run_id))
        if response.status is RunStatus.WAITING_FOR_USER:
            await loop.resume_run(run.run_id, approve_gated_action=True)
        elif response.status is not RunStatus.RUNNING:
            break
    return run.run_id, response.status


@pytest.fixture(autouse=True)
def _plan_on(monkeypatch) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", "on")


@pytest.mark.parametrize("environment", ["browser", "desktop"])
@pytest.mark.parametrize("kind", KINDS)
async def test_a_finished_plan_with_its_answer_ends_the_run(tmp_path: Path, kind: str, environment: str) -> None:
    loop, run_store, client = _loop(tmp_path, kind, environment, STUCK)
    run_id, status = await _run(loop)

    assert status is RunStatus.SUCCEEDED
    assert client.final_calls == 1
    row = step_rows(run_store.root_dir / run_id / "run.jsonl")[-1]
    assert row["plan_answer"] == SENTENCE
    record = await run_store.get_run(run_id)
    assert record.running_plan.steps[-1].text == "Report the height"
    assert record.running_plan.answer == SENTENCE


@pytest.mark.parametrize("kind", KINDS)
async def test_the_plan_turned_on_by_review_plan_ends_the_run_too(tmp_path: Path, monkeypatch, kind: str) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", "off")
    loop, run_store, client = _loop(tmp_path, kind, "browser", STUCK_DONE)
    run_id, status = await _run(loop, review_plan=True)

    assert status is RunStatus.SUCCEEDED and client.final_calls == 1
    assert (await run_store.get_run(run_id)).running_plan.answer == SENTENCE


def _report_of(loop: AgentLoop, monkeypatch):
    from operon.api import frontdoor

    monkeypatch.setattr(frontdoor, "_loop_of", lambda run_id: loop)
    monkeypatch.setattr(frontdoor, "_environment_of", lambda run_id: "browser")
    monkeypatch.setattr(frontdoor, "_usage_cost", lambda run_id: None)
    return frontdoor


async def test_the_final_message_is_exactly_the_answer(tmp_path: Path, monkeypatch) -> None:
    loop, _, _ = _loop(tmp_path, "gemini", "browser", STUCK)
    run_id, _ = await _run(loop)
    frontdoor = _report_of(loop, monkeypatch)

    report = await frontdoor.build_report(run_id)

    assert report["final_message"] == SENTENCE
    assert "PLAN:" not in frontdoor.format_report(report)


async def test_the_done_proof_reads_the_plan_answer(tmp_path: Path, monkeypatch) -> None:
    from operon.agent import loop as loop_module

    monkeypatch.setenv("OPERON_DONE_PROOF", "on")
    checked = Mock(wraps=loop_module.check_proof)
    monkeypatch.setattr(loop_module, "check_proof", checked)
    loop, _, _ = _loop(tmp_path, "gemini", "browser", STUCK_DONE)
    _, status = await _run(loop)

    assert status is RunStatus.SUCCEEDED
    assert checked.call_args_list[0].args[0] == SENTENCE


async def test_a_stored_secret_in_the_answer_is_masked_in_the_report(tmp_path: Path, monkeypatch) -> None:
    secret = "Sup3r-hidden-value-91"
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("OPERON_SECRETS", "on")
    monkeypatch.setattr(secret_text, "_MASKER", secret_text.Masker())
    vault.set_secret("pw", secret)
    loop, _, _ = _loop(tmp_path, "claude", "browser", f"PLAN:\n[x] Read itANSWER: it is {secret}")
    run_id, status = await _run(loop)
    frontdoor = _report_of(loop, monkeypatch)

    report = await frontdoor.build_report(run_id)

    assert status is RunStatus.SUCCEEDED
    assert report["final_message"].startswith("it is ")
    assert secret not in str(report) and secret not in frontdoor.format_report(report)


# --- the backends' decision, one condition at a time -------------------------------------------


def _state(acted: bool) -> AgentState:
    action = AgentAction(action_type=ActionType.CLICK, x=1, y=1) if acted else AgentAction(action_type=ActionType.WAIT, wait_ms=500)
    return AgentState(
        run_id="run-1", intent="How tall is it?", status=RunStatus.RUNNING,
        action_history=[ExecutedAction(action=action, success=True, detail="ok")],
    )


async def _decide(tmp_path: Path, kind: str, text: str, *, finish: str | None = None, acted: bool = True):
    client = _Client(kind, _text(kind, text, finish))
    client.acted = True
    backend = _backend(kind, "browser", client)
    path = tmp_path / "step" / "frame.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (1280, 800), "white").save(path)
    state = _state(acted)
    perception = await backend.perceive(CaptureFrame(artifact_path=str(path), width=1280, height=800), state)
    return (await backend.choose_action(state, perception)).action.action_type


_NINE = "PLAN:\n" + "".join(f"[x] step {i}\n" for i in range(8))
_NOT_DONE = {
    "empty answer": "PLAN:\n[x] a\n[x] bANSWER:",
    "empty answer line": "PLAN:\n[x] a\nANSWER:   ",
    "no answer": "PLAN:\n[x] a\n[x] b",
    "a step left": f"PLAN:\n[x] a\n[ ] b\nANSWER: {SENTENCE}",
    "an empty step left": f"PLAN:\n[x] a\n[ ] \nANSWER: {SENTENCE}",
    "ninth step left": f"{_NINE}[ ] one more\nANSWER: {SENTENCE}",
    "open box mid-line": "PLAN:\n[x] a [ ] b\nANSWER: 3",
    "open box joined": "PLAN:\n[x] a[ ] b\nANSWER: 3",
    "empty box mid-line": "PLAN:\n[x] a [] b\nANSWER: 3",
    "step after the answer": f"PLAN:\n[x] aANSWER: {SENTENCE}\n[ ] b",
    "last block has no answer": f"PLAN:\n[x] a\nANSWER: {SENTENCE}\n\nPLAN:\n[x] a\n[>] b",
    "gave up": f"PLAN:\n[x] a\nANSWER: {GAVE_UP_PREFIX}the page is gone",
    "one-line type step": "PLAN: [x] a [>] Type ANSWER: 42 in the box",
    "one-line read step": "PLAN: [x] a [>] Read the answer: field",
    "one-line after a sentence": "PLAN: [x] a [>] Read the label. Answer: field",
    "multi-line type step": "PLAN:\n[x] Type ANSWER: 42 in the box",
}


@pytest.mark.parametrize("kind", KINDS)
async def test_a_plan_only_reply_with_the_answer_stuck_on_is_done(tmp_path: Path, kind: str) -> None:
    assert await _decide(tmp_path, kind, STUCK) is ActionType.STOP


@pytest.mark.parametrize("name", _NOT_DONE)
@pytest.mark.parametrize("kind", KINDS)
async def test_each_missing_condition_keeps_the_plan_reply_a_wait(tmp_path: Path, kind: str, name: str) -> None:
    assert await _decide(tmp_path, kind, _NOT_DONE[name]) is ActionType.WAIT


@pytest.mark.parametrize(("kind", "finish"), [(k, f) for k, ends in CUT_OFF.items() for f in ends])
async def test_a_cut_off_plan_reply_is_not_done(tmp_path: Path, kind: str, finish: str) -> None:
    assert await _decide(tmp_path, kind, STUCK, finish=finish) is ActionType.WAIT


@pytest.mark.parametrize("kind", KINDS)
async def test_a_finished_plan_before_any_action_is_not_done(tmp_path: Path, kind: str) -> None:
    assert await _decide(tmp_path, kind, STUCK, acted=False) is ActionType.WAIT


@pytest.mark.parametrize("kind", KINDS)
async def test_with_the_flag_off_the_reply_is_done_as_before(tmp_path: Path, monkeypatch, kind: str) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", "off")
    assert not running_plan.plan_ends_task(STUCK)
    assert await _decide(tmp_path, kind, _NOT_DONE["a step left"]) is ActionType.STOP


def test_nothing_changes_when_the_planner_owns_the_plan() -> None:
    with planner_owns_plan_scope(True):
        assert not running_plan.plan_ends_task(STUCK) and not is_plan_only(STUCK)


def test_a_box_in_the_answer_itself_does_not_keep_the_task_open() -> None:
    assert running_plan.plan_ends_task("PLAN:\n[x] a\n[x] b\nANSWER: tick the [ ] box")


# --- reading a stuck answer --------------------------------------------------------------------


@pytest.mark.parametrize(("line", "step", "answer"), [
    ("[>] Report the heightANSWER: 330 m", "Report the height", "330 m"),
    ("[x] Count to 3ANSWER: three", "Count to 3", "three"),
    ("[x] Done.ANSWER: yes", "Done.", "yes"),
    ("[x] Done (all)ANSWER: yes", "Done (all)", "yes"),
    ("[x] Really?ANSWER: yes", "Really?", "yes"),
    ("[x] Yes!ANSWER: yes", "Yes!", "yes"),
    ("[x] Report itANSWER : yes", "Report itANSWER : yes", None),
    ("[x] Type ANSWER: 42 in the box", "Type ANSWER: 42 in the box", None),
    ('[x] Type "ANSWER: 42"', 'Type "ANSWER: 42"', None),
    ("[x] Read MYANSWER: x", "Read MYANSWER: x", None),
    ("[x] Read (ANSWER: x)", "Read (ANSWER: x)", None),
    ("[x] Read *ANSWER: x", "Read *ANSWER: x", None),
    ("[x] Read a_ANSWER: x", "Read a_ANSWER: x", None),
    ("[x] Read a-ANSWER: x", "Read a-ANSWER: x", None),
    ("[x] Read a:ANSWER: x", "Read a:ANSWER: x", None),
    ("[x] Read theanswer: field", "Read theanswer: field", None),
    ("[x] Read theAnswer: field", "Read theAnswer: field", None),
    ("[x] Read the answer: field", "Read the answer: field", None),
])
def test_only_an_answer_stuck_to_a_step_is_split_off(line: str, step: str, answer: str | None) -> None:
    for text in (f"PLAN:\n{line}", f"PLAN: {line}"):
        if "PLAN: [x] Type ANSWER" in text or "PLAN: [x] Read the answer" in text:
            assert not running_plan.plan_ends_task(text)  # one line: parsed as before, never read as the end
            continue
        plan = parse_plan_block(text)
        assert plan is not None
        assert ([s.text for s in plan.steps], plan.answer) == ([step], answer), text
        assert running_plan.plan_ends_task(text) is (answer is not None)
        assert strip_plan_block(text) == ""
