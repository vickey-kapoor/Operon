"""KAN-652: a broken character (a lone surrogate) in a model's reply fails no step and loses no record."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.harness import Scenario, Screen, cu_call, cu_text
from operon.agent import done_check, intent_check, lessons
from operon.agent.ask_user import question_action
from operon.agent.loop import _whole_words
from operon.core.text_parts import whole_characters
from operon.models.common import RunStatus, StepRequest
from operon.models.policy import ActionType, AgentAction, PolicyDecision
from tests.agent import test_done_check as done_tests
from tests.agent import test_intent_check as intent_tests
from tests.agent import test_kan572_lessons as lesson_tests
from tests.agent import test_subtask_planner as planner_tests
from tests.agent.backends.model_adapter.conftest import (
    ScriptedChat,
    chat_reply,
    frame,  # noqa: F401  (pytest fixture)
    state,
    tool_call,
)
from tests.agent.backends.model_adapter.test_backend import _backend, _step
from tests.fixtures.frontdoor import build_loop

BROKEN = "\ud800"  # what json.loads makes of the escape "\ud800"
SHOWN = "\ufffd"
DEEP = "[" * 200_000
STOP = AgentAction(action_type=ActionType.STOP)


def _say(loop, text: str) -> None:
    choose = loop.policy_service.choose_action

    async def choose_action(*args, **kwargs):
        return (await choose(*args, **kwargs)).model_copy(update={"rationale": text})

    loop.policy_service.choose_action = choose_action


def _saved_state(root: Path, run_id: str) -> dict:
    return json.loads((root / run_id / "state.json").read_text(encoding="utf-8"))


# ── the running plan and the planner's kept report ────────────────────────


async def test_a_running_plan_with_a_broken_character_is_saved(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", "on")
    loop, _ = build_loop(monkeypatch, tmp_path, [STOP])
    _say(loop, f"All done.\nPLAN:\n[x] open{BROKEN} it\nANSWER: 42{BROKEN}")
    run_id = loop.run_store.create_run("Find the answer").run_id

    await loop.step_run(StepRequest(run_id=run_id))

    plan = _saved_state(tmp_path, run_id)["running_plan"]
    assert (plan["steps"][0]["text"], plan["answer"]) == (f"open{SHOWN} it", f"42{SHOWN}")


async def test_a_report_to_the_planner_with_a_broken_character_is_saved(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPERON_SUBTASK_PLANNER", "on")
    monkeypatch.setenv("OPERON_RUNNING_PLAN", "off")
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path))
    loop, _, _ = planner_tests.build(monkeypatch, tmp_path, [STOP], planner_tests.Planner())
    _say(loop, f"I saved it {BROKEN}.")
    run_id = await planner_tests.start(loop)

    record = await planner_tests.step(loop, run_id)

    assert record.status is RunStatus.RUNNING
    assert _saved_state(tmp_path, run_id)["subtask_planner"]["reports"][0]["report"] == f"I saved it {SHOWN}."


# ── the done check ────────────────────────────────────────────────────────


@pytest.mark.parametrize("where", ["in_the_json", "literal"])
def test_a_rejected_done_with_a_broken_character_still_sends_the_run_on(monkeypatch, tmp_path: Path, where) -> None:
    monkeypatch.setenv("OPERON_STRICT_ERRORS", "off")
    body = {"done": False, "reason": f"The form {BROKEN} was never sent."}
    checker = done_tests.FakeChecker(json.dumps(body, ensure_ascii=where == "in_the_json"), done_tests.ACCEPT,
                                     usage=done_tests._usage())

    result, state, hints = done_tests._run(monkeypatch, tmp_path, done_tests._scenario(), checker)

    assert result.status == "succeeded" and state["done_checks"] == {"checked": 2, "rejected": 1, "accepted": 1}
    assert [text for text, source in hints if source == "done_check" and f"The form {SHOWN} was never sent" in text]
    assert state["recovered_errors"] == {}
    first = done_tests._check_files(tmp_path)[0].parent
    assert "\\ud800" in (first / "done_check_raw.txt").read_text(encoding="utf-8")
    assert (first / "done_check_usage.json").exists()


# ── the intent check ──────────────────────────────────────────────────────


@pytest.mark.parametrize("where", ["in_the_json", "literal"])
async def test_an_intent_pause_with_a_broken_character_is_still_a_pause(monkeypatch, tmp_path: Path, where) -> None:
    monkeypatch.setenv("OPERON_STRICT_ERRORS", "off")
    body = {"fits": False, "reason": f"never asked {BROKEN} to buy"}
    checker = intent_tests.FakeChecker(json.dumps(body, ensure_ascii=where == "in_the_json"),
                                       usage=intent_tests._usage())
    loop, execute, state = intent_tests._setup(monkeypatch, tmp_path, [intent_tests.PURCHASE], checker)

    response = await loop.step_run(StepRequest(run_id="run-1"))

    assert response.status is RunStatus.WAITING_FOR_USER and intent_tests._executed_types(execute) == []
    assert f"never asked {SHOWN} to buy" in (state.pause_reason or "")
    (state.pause_reason or "").encode("utf-8")
    (raw,) = Path(loop.run_store.root_dir).glob("run-1/step_*/intent_check_raw.txt")
    assert "\\ud800" in raw.read_text(encoding="utf-8")
    assert (raw.parent / "intent_check_usage.json").exists()


# ── the lesson ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("where", ["in_the_json", "literal"])
async def test_a_lesson_with_a_broken_character_is_kept(monkeypatch, tmp_path: Path, where) -> None:
    monkeypatch.setenv("OPERON_LESSONS", "on")
    monkeypatch.setenv("OPERON_STRICT_ERRORS", "off")
    body = {"lesson": f"Scroll {BROKEN} down first."}
    writer = lesson_tests.FakeWriter(json.dumps(body, ensure_ascii=where == "in_the_json"), usage=lesson_tests._usage())

    await lesson_tests.Run(monkeypatch, tmp_path, writer=writer).step()

    assert lesson_tests._only(tmp_path).text == f"Scroll {SHOWN} down first."
    (raw,) = (tmp_path / "run-1").glob("step_*/lesson_raw.txt")
    assert "\\ud800" in raw.read_text(encoding="utf-8")
    assert (raw.parent / "lesson_usage.json").exists()


# ── an answer nested too deep ─────────────────────────────────────────────


@pytest.mark.parametrize("parse", [done_check.parse_verdict, intent_check.parse_verdict, lessons.parse_lesson],
                         ids=["done", "intent", "lesson"])
def test_an_answer_nested_too_deep_is_unusable(parse) -> None:
    assert parse(DEEP) is None


async def test_a_call_whose_answer_is_nested_too_deep_keeps_its_cost() -> None:
    usage = done_tests._usage()
    done = await done_check.check_done(done_tests.FakeChecker(DEEP, usage=usage), "t", "d", "s.png")
    fits = await intent_check.check_intent(intent_tests.FakeChecker(DEEP, usage=usage), "t", "a", "s.png")
    lesson = await lessons.write_lesson(lesson_tests.FakeWriter(DEEP, usage=usage), "p")
    assert [item.error for item in (done, fits, lesson)] == ["unusable answer"] * 3
    assert [item.usage for item in (done, fits, lesson)] == [usage] * 3


# ── the screen model's own words, default settings ────────────────────────


def test_gemini_closing_words_with_a_broken_character_still_end_the_run(monkeypatch, tmp_path: Path) -> None:
    x, y = done_tests.SUBMIT.center
    scenario = Scenario(
        name="broken_words", description="The closing words hold a lone surrogate.", intent="Submit the form",
        backend="computer_use", screens=[Screen("form", "A form", (done_tests.SUBMIT,), goal=True)], transitions=[],
        model={"form": [cu_call("click_at", x=x, y=y), cu_text(f"I sent {BROKEN} the form. The task is complete.")]},
        max_steps=4,
    )
    result, state, _ = done_tests._run(monkeypatch, tmp_path, scenario, None)
    assert result.status == "succeeded" and state["failure_detail"] is None



# ── the helper, and what it must leave alone ──────────────────────────────


def test_whole_characters() -> None:
    ordinary = "plain \U0001f600 text"
    assert whole_characters(ordinary) is ordinary
    assert whole_characters("\ud83d\ude00") == "\U0001f600"
    assert whole_characters(f"a{BROKEN}b") == f"a{SHOWN}b"


def test_only_the_words_of_a_decision_are_changed() -> None:
    typed = AgentAction(action_type=ActionType.TYPE, x=1, y=1, text="a").model_copy(update={"text": f"a{BROKEN}"})
    ordinary = PolicyDecision(action=typed, rationale="ok", confidence=1.0, active_subgoal="go")
    assert _whole_words(ordinary) is ordinary

    said = ordinary.model_copy(update={"rationale": BROKEN, "call_intents": (BROKEN,), "words_only": BROKEN})
    whole = _whole_words(said)

    assert (whole.rationale, whole.call_intents, whole.words_only) == (SHOWN, (SHOWN,), SHOWN)
    assert whole.action is typed and whole.action.text == f"a{BROKEN}"


# ── a question to the person ──────────────────────────────────────────────


def test_a_question_with_a_broken_character_can_be_asked() -> None:
    payload = question_action({"question": f"Which {BROKEN}?", "choices": [f"This {BROKEN}", "That"]})
    action = AgentAction.model_validate({**payload, "action_type": ActionType.WAIT_FOR_USER})
    assert (action.text, action.choices) == (f"Which {SHOWN}?", [f"This {SHOWN}", "That"])


# ── an exception from a checker or the lesson writer ──────────────────────


async def test_an_error_text_with_a_broken_character_can_be_saved() -> None:
    boom = RuntimeError(f"bad reply {BROKEN}")
    done = await done_check.check_done(done_tests.FakeChecker(boom), "t", "d", "s.png")
    fits = await intent_check.check_intent(intent_tests.FakeChecker(boom), "t", "a", "s.png")
    lesson = await lessons.write_lesson(lesson_tests.FakeWriter(boom), "p")
    for item in (done, fits, lesson):
        assert f"bad reply {SHOWN}" in (item.error or "")


# ── an open-weight model ──────────────────────────────────────────────────


async def test_an_adapter_reply_with_a_broken_character_ends_well_and_can_be_replayed(frame) -> None:  # noqa: F811
    client = ScriptedChat([
        chat_reply(f"Looking {BROKEN}.", [tool_call("click", "c1", x=10, y=10)]),
        chat_reply(f"Sent {BROKEN}.", [tool_call("done", "c2", answer=f"42 {BROKEN}")]),
    ])
    backend = _backend(client)

    first = await _step(backend, frame, state(), "s1")
    second = await _step(backend, frame, state((ActionType.CLICK, True)), "s2")

    assert first.rationale == f"Looking {SHOWN}."
    json.dumps(client.requests[1]["messages"], ensure_ascii=False).encode("utf-8")
    assert (second.rationale, second.action.text) == (f"Sent {SHOWN}.", f"42 {SHOWN}")
