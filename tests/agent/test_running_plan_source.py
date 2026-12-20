"""KAN-388: the model's PLAN block is cut out once, at the source: in the loop for everything it reads or saves,
and in the backend checks that run before the loop sees the decision."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from operon.agent.actions import zoom as zoom_module
from operon.agent.backends.browser_computer_use import (
    BrowserComputerUseBackend,
    _give_up_reason,
)
from operon.api import frontdoor
from operon.api.runtime import events as runtime_events
from operon.models.common import RunStatus, StepRequest
from operon.models.policy import ActionType, AgentAction
from tests.agent.backends import test_browser_claude_computer_use as claude_tests
from tests.agent.backends.model_adapter import test_backend as adapter_tests
from tests.agent.backends.model_adapter import test_openai_native as openai_tests
from tests.agent.backends.model_adapter.conftest import (
    ScriptedChat,
    chat_reply,
    state,
    tool_call,
)
from tests.fixtures.frontdoor import build_loop


@pytest.fixture
def frame(tmp_path: Path):
    from PIL import Image

    from operon.models.capture import CaptureFrame

    def make(name: str = "frame.png", size: tuple[int, int] = (1280, 800)) -> CaptureFrame:
        step = tmp_path / name.removesuffix(".png")
        step.mkdir(parents=True, exist_ok=True)
        path = step / "frame.png"
        Image.new("RGB", size, "white").save(path)
        return CaptureFrame(artifact_path=str(path), width=size[0], height=size[1])

    return make


PLAN = "PLAN:\n[x] fill the form\n[>] finish\n[ ] place order\nANSWER: not yet"
STOP = AgentAction(action_type=ActionType.STOP)


def _with_rationale(loop, text: str) -> None:
    choose = loop.policy_service.choose_action

    async def choose_action(*args, **kwargs):
        decision = await choose(*args, **kwargs)
        return decision.model_copy(update={"rationale": text})

    loop.policy_service.choose_action = choose_action


@pytest.mark.parametrize("flag", ["on", "off"])
async def test_the_loop_strips_the_plan_once_so_nothing_downstream_reads_it(
    monkeypatch, tmp_path: Path, flag: str
) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", flag)
    loop, _ = build_loop(monkeypatch, tmp_path, [STOP])
    _with_rationale(loop, f"The answer is 42.\n{PLAN}")
    run_id = loop.run_store.create_run("Find the answer").run_id
    await loop.step_run(StepRequest(run_id=run_id))

    steps = frontdoor._steps(loop, run_id)
    record = await loop.run_store.get_run(run_id)
    surfaces = [steps[0]["why"], frontdoor._final_message(steps, record)]
    if flag == "on":
        assert all(s == "The answer is 42." for s in surfaces), surfaces
        assert [s.text for s in record.running_plan.steps] == ["fill the form", "finish", "place order"]
    else:
        assert all("PLAN:" in s for s in surfaces), surfaces
        assert record.running_plan is None


@pytest.mark.parametrize("flag", ["on", "off"])
def test_the_ws_step_event_rationale_has_no_plan_block(monkeypatch, tmp_path: Path, flag: str) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", flag)
    step = tmp_path / "run-1" / "step_1"
    step.mkdir(parents=True)
    saved = {"action": {"action_type": "click", "x": 1, "y": 2}, "confidence": 0.9, "rationale": f"Click Save.\n{PLAN}"}
    (step / "policy_decision.json").write_text(json.dumps(saved), encoding="utf-8")
    loop = SimpleNamespace(run_store=SimpleNamespace(root_dir=tmp_path), executor=SimpleNamespace())
    response = SimpleNamespace(run_id="run-1", status=RunStatus.RUNNING, step_count=1)
    event = runtime_events._build_step_event(loop, response)
    assert event["rationale"] == ("Click Save." if flag == "on" else f"Click Save.\n{PLAN}")


@pytest.mark.parametrize("flag", ["on", "off"])
async def test_a_claude_reply_that_is_only_a_plan_is_not_done(monkeypatch, tmp_path: Path, flag: str) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", flag)
    reply = claude_tests._reply({"type": "text", "text": "PLAN:\n[x] a\n[>] b"}, stop_reason="end_turn")
    backend = claude_tests._backend(claude_tests.ScriptedClient([reply]))
    st = claude_tests._state((ActionType.CLICK, True))
    perception = await backend.perceive(claude_tests._frame(tmp_path), st)
    decision = await backend.choose_action(st, perception)
    assert (decision.action.action_type is ActionType.STOP) is (flag == "off")
    if flag == "on":
        assert decision.words_only == ""


async def test_a_claude_reply_with_words_and_a_plan_is_still_done_without_the_block_in_words(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", "on")
    reply = claude_tests._reply({"type": "text", "text": "All finished.\nPLAN:\n[x] a"}, stop_reason="end_turn")
    backend = claude_tests._backend(claude_tests.ScriptedClient([reply]))
    st = claude_tests._state((ActionType.CLICK, True))
    decision = await backend.choose_action(st, await backend.perceive(claude_tests._frame(tmp_path), st))
    assert decision.action.action_type is ActionType.STOP


@pytest.mark.parametrize("flag", ["on", "off"])
async def test_a_gpt_reply_that_is_only_a_plan_is_not_done(monkeypatch, frame, flag: str) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", flag)
    client = openai_tests.ScriptedResponses([openai_tests._response("r1", openai_tests._message("PLAN:\n[x] a\n[>] b"))])
    backend = openai_tests._backend(client)
    decision = await openai_tests._step(backend, frame, state((ActionType.CLICK, True)), "s1")
    assert (decision.action.action_type is ActionType.STOP) is (flag == "off")


@pytest.mark.parametrize("flag", ["on", "off"])
def test_the_give_up_fallback_reason_has_no_plan_block(monkeypatch, flag: str) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", flag)
    reason = _give_up_reason({"args": {}}, f"I cannot sign in.\n{PLAN}")
    assert reason == ("I cannot sign in." if flag == "on" else f"I cannot sign in.\n{PLAN}")


@pytest.mark.parametrize("flag", ["on", "off"])
async def test_the_zoom_target_has_no_plan_block(monkeypatch, tmp_path: Path, flag: str) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", flag)
    seen: dict = {}

    async def refine_click(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(function_calls=kwargs["function_calls"], requested=False, usage=None, detail="", zoomed=False)

    monkeypatch.setattr(zoom_module, "refine_click", refine_click)
    backend = object.__new__(BrowserComputerUseBackend)
    backend.client = SimpleNamespace()
    backend.zoom = None
    payload = {"function_calls": [{"name": "click_at", "args": {"x": 1, "y": 1}}], "rationale": f"Click Save.\n{PLAN}"}
    shot = SimpleNamespace(artifact_path=str(tmp_path / "f.png"), width=10, height=10)
    await backend._zoom_first_click(payload, shot, SimpleNamespace(intent="x"))
    assert seen["rationale"] == ("Click Save." if flag == "on" else f"Click Save.\n{PLAN}")


LONG_PLAN = "PLAN:\n" + "\n".join(f"[ ] {'step ' * 40}{i}" for i in range(12)) + "\nANSWER: later"


async def test_a_long_plan_before_the_done_words_keeps_the_done_words(monkeypatch, frame) -> None:
    reply = chat_reply(content=f"{LONG_PLAN}\nThe refund was issued.", tool_calls=[tool_call("done")])
    for flag in ("on", "off"):
        monkeypatch.setenv("OPERON_RUNNING_PLAN", flag)
        decision = await adapter_tests._step(adapter_tests._backend(ScriptedChat([reply])), frame, state((ActionType.CLICK, True)), "s1")
        assert decision.action.action_type is ActionType.STOP
        if flag == "on":
            assert decision.rationale == "The refund was issued."
            assert decision.running_plan is not None and len(decision.running_plan.steps) == 8
        else:
            assert "The refund was issued." not in decision.rationale  # cut at 2000 characters, as before
            assert decision.running_plan is None


async def test_the_adapter_give_up_reason_and_gpt_done_words_have_no_plan(monkeypatch, frame) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", "on")
    fail = chat_reply(content=PLAN, tool_calls=[tool_call("fail")])
    decision = await adapter_tests._step(adapter_tests._backend(ScriptedChat([fail])), frame, state(), "s1")
    assert "PLAN" not in decision.rationale and "place order" not in decision.rationale
    assert decision.running_plan is not None

    client = openai_tests.ScriptedResponses([openai_tests._response("r1", openai_tests._message(f"{LONG_PLAN}\nAll done."))])
    # a GPT text-only reply after acting is done: the words survive the cut, the plan rides on the decision
    decision = await openai_tests._step(openai_tests._backend(client), frame, state((ActionType.CLICK, True)), "s1")
    assert decision.action.action_type is ActionType.STOP
    assert decision.rationale == "All done." and decision.running_plan is not None


