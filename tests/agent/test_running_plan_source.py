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
from tests.fixtures.frontdoor import CLICK_SAVE, build_loop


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
        assert surfaces == ["The answer is 42.", "The answer is 42. not yet"], surfaces  # plan ANSWER joins the last word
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
    # a run saved with the flag on and read after it is turned off must not show the plan either (Fable on #540)
    assert event["rationale"] == "Click Save."


def test_a_ws_step_event_for_text_with_no_plan_is_the_same_flag_off(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", "off")
    step = tmp_path / "run-1" / "step_1"
    step.mkdir(parents=True)
    saved = {"action": {"action_type": "click", "x": 1, "y": 2}, "confidence": 0.9, "rationale": "  Click Save.\n\nnote plan: go "}
    (step / "policy_decision.json").write_text(json.dumps(saved), encoding="utf-8")
    loop = SimpleNamespace(run_store=SimpleNamespace(root_dir=tmp_path), executor=SimpleNamespace())
    response = SimpleNamespace(run_id="run-1", status=RunStatus.RUNNING, step_count=1)
    assert runtime_events._build_step_event(loop, response)["rationale"] == saved["rationale"]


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




ANSWER_PLAN = "PLAN:\n[x] open the order\n[>] report\nANSWER: R-1042"


@pytest.mark.parametrize("flag", ["on", "off"])
async def test_a_claude_perception_summary_has_no_plan_block(monkeypatch, tmp_path: Path, flag: str) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", flag)
    reply = claude_tests._reply(
        {"type": "text", "text": f"Clicking Save.\n{PLAN}"}, claude_tests._call("left_click", "t1", coordinate=[10, 10])
    )
    backend = claude_tests._backend(claude_tests.ScriptedClient([reply]))
    perception = await backend.perceive(claude_tests._frame(tmp_path), claude_tests._state())
    assert perception.summary == ("Clicking Save." if flag == "on" else f"Clicking Save.\n{PLAN}")


@pytest.mark.parametrize("flag", ["on", "off"])
async def test_a_gpt_perception_summary_is_stripped_before_the_cut(monkeypatch, frame, flag: str) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", flag)
    long_plan = "PLAN:\n" + "\n".join(f"[ ] {'step ' * 40}{i}" for i in range(12))
    reply = openai_tests._response("r1", openai_tests._message(f"{long_plan}\nAll set."))
    backend = openai_tests._backend(openai_tests.ScriptedResponses([reply]))
    perception = await backend.perceive(frame("s1"), state((ActionType.CLICK, True)))
    assert (perception.summary == "All set.") is (flag == "on")


@pytest.mark.parametrize("flag", ["on", "off"])
def test_a_gemini_perception_summary_has_no_plan_block(monkeypatch, flag: str) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", flag)
    built = BrowserComputerUseBackend._build_perception(payload={"summary": f"A form.\n{PLAN}"}, screenshot_path="f.png")
    assert built.summary == ("A form." if flag == "on" else f"A form.\n{PLAN}")


@pytest.mark.parametrize("flag", ["on", "off"])
def test_the_observer_summary_helper_hides_a_saved_plan_block(monkeypatch, flag: str) -> None:
    from operon.api.legacy_rationale import said_summary

    monkeypatch.setenv("OPERON_RUNNING_PLAN", flag)
    assert said_summary(f"A form.\n{PLAN}") == "A form."
    assert said_summary("A  form.\n\nplan: go ") == "A  form.\n\nplan: go "


@pytest.mark.parametrize("flag", ["on", "off"])
def test_the_action_intent_event_rationale_has_no_plan_block(monkeypatch, tmp_path: Path, flag: str) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", flag)
    published: list[dict] = []
    monkeypatch.setattr(runtime_events._ws_stream, "publish_event", published.append)
    step = tmp_path / "run-1" / "step_1"
    step.mkdir(parents=True)
    saved = {"action": {"action_type": "click", "x": 1, "y": 2}, "confidence": 0.9, "rationale": f"Click Save.\n{PLAN}"}
    (step / "policy_decision.json").write_text(json.dumps(saved), encoding="utf-8")
    loop = SimpleNamespace(run_store=SimpleNamespace(root_dir=tmp_path), executor=SimpleNamespace())
    runtime_events._build_step_event(loop, SimpleNamespace(run_id="run-1", status=RunStatus.RUNNING, step_count=1))
    [intent] = [e for e in published if e["type"] == "action_intent"]
    assert intent["rationale"] == "Click Save."  # saved with the flag on, read with it off: still no plan


@pytest.mark.parametrize(("visible", "expected"), [("", "R-1042"), ("The refund is R-1042.", "The refund is R-1042.")])
async def test_the_plan_answer_reaches_the_final_message_once(monkeypatch, tmp_path: Path, visible: str, expected: str) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", "on")
    loop, _ = build_loop(monkeypatch, tmp_path, [STOP])
    _with_rationale(loop, f"{visible}\n{ANSWER_PLAN}".strip())
    run_id = loop.run_store.create_run("Find the refund").run_id
    await loop.step_run(StepRequest(run_id=run_id))
    record = await loop.run_store.get_run(run_id)
    assert frontdoor._final_message(frontdoor._steps(loop, run_id), record) == expected


def test_the_plan_answer_reaches_the_done_check(monkeypatch, tmp_path: Path) -> None:
    import evals.harness as harness
    from tests.agent.test_done_proof_loop import _run, _scenario
    from tests.agent.test_running_plan_strip import _Checker

    checker = _Checker()
    original = harness._build_loop

    def build(scn, world, root):
        loop, executor, client = original(scn, world, root)
        loop.done_check_client = checker
        return loop, executor, client

    monkeypatch.setattr(harness, "_build_loop", build)
    scenario = _scenario([f"I clicked Submit (step 1). The task is complete.\n{ANSWER_PLAN}"], proof=False)
    scenario.env.update({"OPERON_RUNNING_PLAN": "on", "OPERON_DONE_CHECK": "on"})
    _run(monkeypatch, tmp_path, scenario)
    assert checker.prompts and checker.prompts[0].count("R-1042") == 1
    assert "[>] report" not in checker.prompts[0]


async def test_an_earlier_plan_answer_is_not_the_final_answer_when_the_last_reply_has_no_plan(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", "on")
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE, STOP])
    replies = iter(["Looking.\nPLAN:\n[>] look\nANSWER: 41", "All done."])
    choose = loop.policy_service.choose_action

    async def choose_action(*args, **kwargs):
        decision = await choose(*args, **kwargs)
        return decision.model_copy(update={"rationale": next(replies)})

    loop.policy_service.choose_action = choose_action
    run_id = loop.run_store.create_run("Find the number").run_id
    await loop.step_run(StepRequest(run_id=run_id))
    await loop.step_run(StepRequest(run_id=run_id))
    record = await loop.run_store.get_run(run_id)
    assert record.running_plan is not None and record.running_plan.answer == "41"  # the plan is carried on
    assert frontdoor._final_message(frontdoor._steps(loop, run_id), record) == "All done."


@pytest.mark.parametrize("flag", ["on", "off"])
def test_a_long_plan_cannot_push_gemini_words_past_the_cut(monkeypatch, flag: str) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", flag)
    long_plan = "PLAN:\n" + "\n".join(f"[ ] {'step ' * 40}{i}" for i in range(12))
    payload = {"raw_candidate": {"text_parts": [f"{long_plan}\n\nThe refund was issued."]}}
    words = BrowserComputerUseBackend._words_of(payload)
    assert ("The refund was issued." in words) is (flag == "on")
    assert len(words) <= 2000


@pytest.mark.parametrize(("plan_answer", "expected"), [(None, "Done."), ("R-1042", "Done. R-1042"), ("Done.", "Done.")])
def test_the_offline_done_check_joins_the_saved_plan_answer(plan_answer, expected: str) -> None:
    from operon.agent.done_proof import _stop_outcome

    row = {"policy_decision": {"action": {"action_type": "stop"}, "rationale": "Done."}}
    if plan_answer:
        row["plan_answer"] = plan_answer
    assert _stop_outcome(row) == ("done", expected)


async def test_a_saved_plan_answer_is_still_shown_when_the_flag_is_off_later(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", "on")
    loop, _ = build_loop(monkeypatch, tmp_path, [STOP])
    _with_rationale(loop, f"Finished.\n{ANSWER_PLAN}")
    run_id = loop.run_store.create_run("Find the refund").run_id
    await loop.step_run(StepRequest(run_id=run_id))
    monkeypatch.setenv("OPERON_RUNNING_PLAN", "off")
    record = await loop.run_store.get_run(run_id)
    assert frontdoor._final_message(frontdoor._steps(loop, run_id), record) == "Finished. R-1042"


@pytest.mark.parametrize(
    ("text", "why", "plan_answer", "shown"),
    [
        ("", "Finished.", "R-1042", "Finished. R-1042"),
        ("", "", "R-1042", "R-1042"),
        ("R-1042", "", "R-1042", "R-1042"),
        ("", "Finished.", None, "Finished."),
    ],
)
def test_the_run_room_shows_the_plan_answer_once_like_the_report(
    monkeypatch, tmp_path: Path, text: str, why: str, plan_answer: str | None, shown: str
) -> None:
    """KAN-388 through KAN-390's step feed: a stop step's `answer` is built on the server with the report's rule."""
    from operon.api import step_feed

    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    action = AgentAction(action_type=ActionType.STOP, text=text or None)
    entry = SimpleNamespace(
        executed_action=SimpleNamespace(action=action, detail="ok"), plan_answer=plan_answer
    )
    ctx = step_feed.feed_context("run1", tmp_path, "browser")
    assert step_feed._stop_answer(ctx, entry, why) == shown


@pytest.mark.parametrize("flag", ["on", "off"])
async def test_an_opencua_malformed_reply_keeps_its_words_and_the_plan_answer(monkeypatch, tmp_path: Path, flag: str) -> None:
    from tests.agent.backends.test_words_only_marking import _adapter, _decide, _state

    monkeypatch.setenv("OPERON_RUNNING_PLAN", flag)
    steps = "\n".join(f"[ ] {'step ' * 20}{i}" for i in range(8))
    text = f"PLAN:\n{steps}\nANSWER: R-1042\n\nI am not sure which account to use."
    decision = await _decide(_adapter("opencua", chat_reply(content=text)), tmp_path, _state())
    if flag == "on":
        assert decision.words_only == "I am not sure which account to use."
        assert decision.running_plan is not None and decision.running_plan.answer == "R-1042"
    else:  # as before: the first 500 characters of the raw text, plan block included
        assert decision.words_only is not None and decision.words_only == text[:500]
        assert decision.running_plan is None


_SPACE_JOINED = "Click Save. PLAN: [>] Save [ ] place order ANSWER: R-1"
_NEWLINES_KEPT = "Click Save. PLAN:\n[>] Save\n[ ] place order\nANSWER: R-1"


@pytest.mark.parametrize("text", [_SPACE_JOINED, _NEWLINES_KEPT])
def test_a_plan_header_after_words_is_parsed_and_stripped(text: str) -> None:
    from operon.agent.running_plan import parse_plan_block, strip_plan_block

    plan = parse_plan_block(text)
    assert plan is not None and [s.text for s in plan.steps] == ["Save", "place order"] and plan.answer == "R-1"
    assert strip_plan_block(text) == "Click Save."


@pytest.mark.parametrize("text", ["My plan: go to the shop", "Here is my plan:\nwe go home"])
def test_prose_with_plan_in_it_is_not_a_plan(text: str) -> None:
    from operon.agent.running_plan import parse_plan_block, strip_plan_block

    assert parse_plan_block(text) is None
    assert strip_plan_block(text) == text


@pytest.mark.parametrize("flag", ["on", "off"])
async def test_a_joined_plan_never_reaches_the_rationale_the_loop_keeps(monkeypatch, tmp_path: Path, flag: str) -> None:
    from operon.core.text_parts import join_text_parts

    monkeypatch.setenv("OPERON_RUNNING_PLAN", flag)
    joined = join_text_parts(["Click Save.", "PLAN:\n[>] Save\n[ ] place order"])
    assert joined == ("Click Save.\nPLAN:\n[>] Save\n[ ] place order" if flag == "on" else "Click Save. PLAN:\n[>] Save\n[ ] place order")
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _with_rationale(loop, joined)
    run_id = loop.run_store.create_run("Save the form").run_id
    await loop.step_run(StepRequest(run_id=run_id))
    why = frontdoor._steps(loop, run_id)[0]["why"]
    assert ("place order" not in why and why == "Click Save.") is (flag == "on")


def test_a_single_gemini_part_with_a_header_after_words_is_stripped() -> None:
    from operon.agent.running_plan import parse_plan_block, strip_plan_block

    text = "I will click buy. PLAN:\n[x] open site\n[>] click buy\n[ ] confirm order"
    plan = parse_plan_block(text)
    assert plan is not None and [s.text for s in plan.steps] == ["open site", "click buy", "confirm order"]
    assert strip_plan_block(text) == "I will click buy."
    joined = "I will click buy. PLAN:\n[>] click buy\n[ ] confirm order Tool call: click_at."
    assert strip_plan_block(joined) == "I will click buy.\nTool call: click_at."


def test_words_after_a_one_line_plan_stay_outside_it() -> None:
    from operon.agent.running_plan import parse_plan_block, strip_plan_block

    text = "PLAN: [x] open [>] read price Tool call: click_at."
    plan = parse_plan_block(text)
    assert plan is not None and [s.text for s in plan.steps] == ["open", "read price"]
    assert strip_plan_block(text) == "Tool call: click_at."
    text = "PLAN: [x] open [>] read price. The price is 5."
    assert strip_plan_block(text) == "The price is 5."
    assert [s.text for s in parse_plan_block(text).steps] == ["open", "read price."]


@pytest.mark.parametrize("flag", ["on", "off"])
def test_flag_off_keeps_a_stored_none_as_none(monkeypatch, tmp_path: Path, flag: str) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", flag)
    published: list[dict] = []
    monkeypatch.setattr(runtime_events._ws_stream, "publish_event", published.append)
    step = tmp_path / "run-1" / "step_1"
    step.mkdir(parents=True)
    saved = {"action": {"action_type": "click", "x": 1, "y": 2}, "confidence": 0.9, "rationale": None}
    (step / "policy_decision.json").write_text(json.dumps(saved), encoding="utf-8")
    loop = SimpleNamespace(run_store=SimpleNamespace(root_dir=tmp_path), executor=SimpleNamespace())
    event = runtime_events._build_step_event(loop, SimpleNamespace(run_id="run-1", status=RunStatus.RUNNING, step_count=1))
    [intent] = [e for e in published if e["type"] == "action_intent"]
    assert event["rationale"] is None and intent["rationale"] is None


def test_flag_off_leaves_a_none_gemini_summary_to_the_schema_as_before(monkeypatch) -> None:
    from pydantic import ValidationError

    monkeypatch.setenv("OPERON_RUNNING_PLAN", "off")
    with pytest.raises(ValidationError):  # a None summary was never turned into ""
        BrowserComputerUseBackend._build_perception(payload={"summary": None}, screenshot_path="f.png")


@pytest.mark.parametrize("flag", ["on", "off"])
async def test_an_opencua_action_after_a_plan_step_keeps_its_words(monkeypatch, tmp_path: Path, flag: str) -> None:
    from tests.agent.backends.test_words_only_marking import _adapter, _decide, _state

    monkeypatch.setenv("OPERON_RUNNING_PLAN", flag)
    text = (
        "## Thought\nPLAN:\n[x] open\n[ ] Check receipt\n"
        '## Action\nClick "Place order".\n'
        "## Code\n```python\npyautogui.click(x=0.5, y=0.5)\n```"
    )
    decision = await _decide(_adapter("opencua", chat_reply(content=text)), tmp_path, _state())
    if flag == "on":
        assert decision.rationale == 'Click "Place order".'
    else:
        assert 'Click "Place order".' in decision.rationale and "Check receipt Click" in decision.rationale


@pytest.mark.parametrize("flag", ["on", "off"])
def test_gemini_text_part_boundaries_survive_before_the_plan_is_stripped(monkeypatch, flag):
    """A plan in one Gemini text part and the action words in the next must not be joined by a space, or the
    words land on the last checkbox line and are stripped with the plan (the trust gate then loses them)."""
    from operon.agent.running_plan import strip_plan_block
    from operon.clients.gemini_computer_use import GeminiComputerUseHttpClient

    monkeypatch.setenv("OPERON_RUNNING_PLAN", flag)
    payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "PLAN:\n[x] Open checkout\n[ ] Check receipt"},
                        {"text": "Click Place order."},
                        {"function_call": {"name": "click_at", "args": {"x": 5, "y": 5}}},
                    ]
                }
            }
        ]
    }
    rationale = GeminiComputerUseHttpClient._normalize_response(payload)["rationale"]
    if flag == "on":
        assert rationale == "PLAN:\n[x] Open checkout\n[ ] Check receipt\nClick Place order."
        assert strip_plan_block(rationale) == "Click Place order."
    else:
        assert rationale == "PLAN:\n[x] Open checkout\n[ ] Check receipt Click Place order."


@pytest.mark.parametrize("flag", ["on", "off"])
def test_a_gemini_done_in_its_own_part_after_a_plan_part_is_a_completion(monkeypatch, flag):
    from operon.agent.backends.browser_computer_use import (
        BrowserComputerUseBackend as Backend,
    )
    from operon.models.policy import ActionType, AgentAction

    monkeypatch.setenv("OPERON_RUNNING_PLAN", flag)
    parts = ["PLAN:\n[x] open form\n[x] submit", "The task is complete"]
    payload = {
        "action": {"action_type": "wait"},
        "raw_candidate": {"finish_reason": "STOP", "text_parts": parts},
        "rationale": " ".join(parts),
    }
    done = SimpleNamespace(success=True, action=AgentAction(action_type=ActionType.CLICK, x=1, y=1))
    assert Backend._is_completion_text(payload, SimpleNamespace(action_history=[done])) is True
    if flag == "on":
        assert Backend._words_of(payload) == "The task is complete"
    else:
        assert Backend._all_words_of(payload) == "PLAN:\n[x] open form\n[x] submit The task is complete"


@pytest.mark.parametrize("flag", ["on", "off"])
def test_list_content_keeps_its_part_boundaries_before_the_plan_is_stripped(monkeypatch, flag):
    from operon.agent.backends.model_adapter.formats.base import _text_of
    from operon.agent.running_plan import parse_plan_block, strip_plan_block

    monkeypatch.setenv("OPERON_RUNNING_PLAN", flag)
    message = {"content": [{"type": "text", "text": "Saved."}, {"type": "text", "text": "PLAN:\n[x] a\n[>] b"}]}
    text = _text_of(message)
    if flag == "on":
        assert text == "Saved.\nPLAN:\n[x] a\n[>] b"
        assert parse_plan_block(text) is not None
        assert strip_plan_block(text).strip() == "Saved."
    else:
        assert text == "Saved.PLAN:\n[x] a\n[>] b"  # the plain join, as before
