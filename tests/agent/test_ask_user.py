"""KAN-575: with ``OPERON_ASK_USER`` on the model can ask the person a question; the answer is never an approval."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from operon.agent import control
from operon.agent.ask_user import (
    GEMINI_DECLARATION,
    ask_user_instruction,
    clean_choices,
    question_action,
)
from operon.agent.backends.browser_computer_use import BrowserComputerUseBackend
from operon.api.frontdoor import _waiting
from operon.core import vault
from operon.core.paths import prompts_dir
from operon.models.common import RunStatus, RunTaskRequest, StepRequest
from operon.models.policy import ActionType, AgentAction
from operon.models.state import AgentState
from operon.store.background_writer import bg_writer
from operon.store.checkpoints import _flag
from tests.agent.backends.test_gemini_give_up import (
    ScriptedClient,
    _browser,
    _click,
    _desktop,
    _give_up,
    _loop,
    _reply,
)

QUESTION = "Please solve the CAPTCHA, then tell me."


class Recorder(ScriptedClient):
    """Keeps every request, and the error of each function response."""

    def __init__(self, replies, **kwargs) -> None:
        super().__init__(replies, **kwargs)
        self.requests: list[str] = []

    async def generate_turn(self, *, contents: list[dict]) -> dict:
        self.requests.append(json.dumps(contents[-1], default=str))
        return await super().generate_turn(contents=contents)

    @staticmethod
    def build_function_response_content(*, function_name, screenshot_path, current_url, error=None) -> dict:
        response = {"error": error} if error else {}
        return {
            "role": "user",
            "parts": [{"function_response": {"name": function_name, "response": response}}, {"text": "screen"}],
        }


def _ask(question: str | None = QUESTION) -> dict:
    return {"name": "ask_user", "args": {} if question is None else {"question": question}}


def _recording(replies: list[dict]) -> tuple[BrowserComputerUseBackend, Recorder]:
    client = Recorder(replies)
    backend = BrowserComputerUseBackend(client=client, prompt_path=prompts_dir() / "browser_computer_use_prompt.txt")
    return backend, client


@pytest.fixture
def on(monkeypatch: pytest.MonkeyPatch) -> None:
    from operon.agent import hitl

    monkeypatch.setenv("OPERON_ASK_USER", "on")
    monkeypatch.setattr(hitl, "notify_desktop", lambda *a, **k: None)
    monkeypatch.setattr(hitl, "post_hitl_webhook", AsyncMock())
    monkeypatch.setattr(hitl, "start_escalation_timer", AsyncMock())


async def _start(loop) -> str:
    return (await loop.start_run(RunTaskRequest(intent="Buy the blue shirt", max_steps=10))).run_id


async def _step(loop, run_id: str):
    await loop.step_run(StepRequest(run_id=run_id))
    return await loop.run_store.get_run(run_id)


def _ran(executor) -> list:
    return [call.args[0] for call in executor.execute.await_args_list]


@pytest.mark.parametrize("make", [_browser, _desktop], ids=["browser", "desktop"])
async def test_the_run_waits_on_the_question_with_no_action_and_no_extra_model_call(tmp_path, on, make) -> None:
    backend, client = make([_reply(_ask())])
    loop, _, executor = _loop(tmp_path, backend)
    loop.gemini_client = AsyncMock()

    record = await _step(loop, await _start(loop))

    assert record.status is RunStatus.WAITING_FOR_USER
    assert record.pause_reason == QUESTION and record.model_question == QUESTION
    assert record.hitl_message == QUESTION
    assert _ran(executor) == [] and client.turns == 1 and record.pending_approval is None
    assert loop.gemini_client.mock_calls == []
    assert "ask_user" in [d["name"] for d in client.function_declarations]


async def test_the_answer_reaches_the_next_request_and_approves_nothing(tmp_path, on) -> None:
    backend, client = _recording([_reply(_ask()), _reply(_click())])
    loop, _, _ = _loop(tmp_path, backend)
    run_id = await _start(loop)
    await _step(loop, run_id)

    await loop.resume_run(run_id, answer="I solved it.")
    record = await _step(loop, run_id)

    assert "I solved it." in client.requests[1]
    assert "answered your question" in client.requests[1] and QUESTION in client.requests[1]
    assert record.approval_count == 0 and record.model_question is None


async def test_continuing_without_an_answer_tells_the_model(tmp_path, on) -> None:
    backend, client = _recording([_reply(_ask()), _reply(_click())])
    loop, _, _ = _loop(tmp_path, backend)
    run_id = await _start(loop)
    await _step(loop, run_id)

    await loop.resume_run(run_id)
    record = await _step(loop, run_id)

    assert "without answering" in client.requests[1] and record.approval_count == 0


async def test_a_turn_with_other_calls_runs_none_of_them(tmp_path, on) -> None:
    risky = {"name": "click_at", "args": {"x": 1, "y": 1, "safety_decision": {"decision": "require_confirmation"}}}
    backend, client = _recording([_reply(risky, _ask(), _click(), _give_up()), _reply(_click())])
    loop, _, executor = _loop(tmp_path, backend)
    run_id = await _start(loop)

    record = await _step(loop, run_id)
    assert record.status is RunStatus.WAITING_FOR_USER and record.pause_reason == QUESTION
    assert _ran(executor) == [] and not backend.has_held_actions(run_id)

    await loop.resume_run(run_id)
    await _step(loop, run_id)

    assert "no other call in it ran" in client.requests[1]
    assert len(_ran(executor)) == 1  # only the second turn's click
    assert "safety_acknowledgement" not in client.requests[1]


async def test_an_empty_question_gets_a_stock_line(tmp_path, on) -> None:
    backend, _ = _browser([_reply(_ask(None))])
    loop, _, _ = _loop(tmp_path, backend)

    record = await _step(loop, await _start(loop))

    assert record.status is RunStatus.WAITING_FOR_USER and record.pause_reason.startswith("The model asked for your help")


def test_with_the_setting_off_nothing_changes(monkeypatch) -> None:
    monkeypatch.delenv("OPERON_ASK_USER", raising=False)
    backend, client = _browser([])
    off = (backend.prompt_texts(), [d["name"] for d in client.function_declarations])
    assert off[1] == ["give_up"] and "ask_user" not in json.dumps(off[0])


async def test_taking_over_drops_the_question(tmp_path, on) -> None:
    backend, client = _recording([_reply(_ask()), _reply(_click())])
    loop, _, _ = _loop(tmp_path, backend)
    run_id = await _start(loop)
    await _step(loop, run_id)

    await loop.take_over(run_id)
    assert (await loop.run_store.get_run(run_id)).model_question is None
    with pytest.raises(Exception, match="control"):
        await loop.resume_run(run_id, answer="x")
    await loop.hand_back(run_id)
    await _step(loop, run_id)

    assert "without answering" not in client.requests[1]


async def test_an_answer_needs_a_question(tmp_path, on) -> None:
    backend, _ = _browser([_reply(_ask())])
    loop, _, _ = _loop(tmp_path, backend)
    run_id = await _start(loop)
    record = await _step(loop, run_id)
    record.model_question = None

    with pytest.raises(ValueError, match="question"):
        await loop.resume_run(run_id, answer="x")


async def test_after_a_restart_the_question_and_answer_still_reach_the_model(tmp_path: Path, on) -> None:
    backend, _ = _browser([_reply(_ask())])
    loop, run_store, _ = _loop(tmp_path, backend)
    run_id = await _start(loop)
    record = await _step(loop, run_id)
    _flag(record)  # what a restart does to a run that was waiting
    await run_store.save_state(record)

    backend, client = _recording([_reply(_click())])
    loop, run_store, _ = _loop(tmp_path, backend)
    await loop.resume_interrupted(run_id)
    record = await loop.run_store.get_run(run_id)
    assert record.status is RunStatus.WAITING_FOR_USER and record.model_question == QUESTION
    assert QUESTION in record.pause_reason

    await loop.resume_run(run_id, answer="Done now.")
    await _step(loop, run_id)

    assert "Done now." in client.requests[0] and QUESTION in client.requests[0]


async def test_continuing_with_a_message_waiting_does_not_say_there_was_no_answer(tmp_path, on) -> None:
    backend, client = _recording([_reply(_ask()), _reply(_click())])
    loop, _, _ = _loop(tmp_path, backend)
    run_id = await _start(loop)
    await _step(loop, run_id)

    control.queue_note(run_id, "use the work one")
    await loop.resume_run(run_id)
    await _step(loop, run_id)

    assert "use the work one" in client.requests[1] and "without answering" not in client.requests[1]


def test_the_model_is_told_never_to_ask_for_a_password(on) -> None:
    for text in (ask_user_instruction(), GEMINI_DECLARATION["description"]):
        assert "Never ask for a password or one-time code" in text and "take over" in text


# KAN-633: ready-made answers.

CHOICES = ["The work one", "The home one"]


def _offer(choices: object, question: str | None = QUESTION) -> dict:
    call = _ask(question)
    call["args"]["choices"] = choices
    return call


@pytest.mark.parametrize(
    ("value", "kept"),
    [
        (None, []),
        ("a, b", []),
        ([], []),
        (["only"], []),
        (["a", "b"], ["a", "b"]),
        ([" a ", "b\n", "", "  ", "a"], ["a", "b"]),
        (["a", "b", "c", "d"], ["a", "b", "c", "d"]),
        (["a", "b", "c", "d", "e"], []),
        (["a", " a", "a "], []),
        (["x" * 40, "b"], ["x" * 40, "b"]),
        (["x" * 41, "b", "c"], []),
        (["a", "b", 3], []),
        (["a", "b\nc"], []),
        (["a", "b\u2028c"], []),
        (["a", "b\tc"], []),
        (["a", "b\u202ec"], []),
        (["a", "b\u200bc"], []),
        (["a", "b\x1bc"], []),
    ],
)
def test_the_choices_are_two_to_four_short_lines_or_none(value: object, kept: list[str]) -> None:
    assert clean_choices(value) == kept


def test_the_payload_names_choices_only_when_there_are_some() -> None:
    assert question_action({"question": "Which?", "choices": CHOICES})["choices"] == CHOICES
    assert "choices" not in question_action({"question": "Which?", "choices": ["one"]})
    assert "choices" not in question_action({"question": "Which?"})
    assert "choices" not in question_action({"choices": CHOICES})  # no question was asked: nothing to answer


def test_the_declaration_offers_choices_without_asking_for_them() -> None:
    parameters = GEMINI_DECLARATION["parameters"]
    assert parameters["required"] == ["question"]
    assert set(parameters["properties"]["choices"]) == {"type", "items", "description"}
    assert "approval" in parameters["properties"]["choices"]["description"]


def test_an_action_without_choices_dumps_as_before() -> None:
    plain = AgentAction(action_type=ActionType.WAIT_FOR_USER, text="q", tool="ask_user")
    assert "choices" not in plain.model_dump() and "choices" not in plain.model_dump_json()
    offered = plain.model_copy(update={"choices": CHOICES})
    assert offered.model_dump()["choices"] == CHOICES and offered != plain
    assert AgentAction.model_validate_json(offered.model_dump_json()) == offered
    with pytest.raises(ValueError, match="choices"):
        AgentAction(action_type=ActionType.WAIT_FOR_USER, text="q", choices=CHOICES)
    with pytest.raises(ValueError, match="choices"):
        AgentAction(action_type=ActionType.CLICK, x=1, y=1, choices=CHOICES)


async def test_the_picked_answer_is_what_the_model_reads_and_approves_nothing(tmp_path, on) -> None:
    backend, client = _recording([_reply(_offer(CHOICES)), _reply(_click())])
    loop, _, _ = _loop(tmp_path, backend)
    run_id = await _start(loop)
    record = await _step(loop, run_id)
    assert record.model_choices == CHOICES and record.pause_reason == QUESTION

    await loop.resume_run(run_id, answer=CHOICES[1])
    record = await _step(loop, run_id)

    assert CHOICES[1] in client.requests[1] and CHOICES[0] not in client.requests[1]
    assert record.approval_count == 0 and record.model_choices == []


@pytest.mark.parametrize("end", ["takeover", "skip"])
async def test_the_choices_go_with_the_question(tmp_path, on, end: str) -> None:
    backend, _ = _browser([_reply(_offer(CHOICES))])
    loop, _, _ = _loop(tmp_path, backend)
    run_id = await _start(loop)
    await _step(loop, run_id)

    if end == "takeover":
        await loop.take_over(run_id)
    else:
        await loop.resume_run(run_id)

    record = await loop.run_store.get_run(run_id)
    assert record.model_question is None and record.model_choices == []


def test_other_choices_make_another_question_and_none_keeps_the_id() -> None:
    state = AgentState(run_id="r", intent="i", status=RunStatus.RUNNING, pause_reason="Which?", model_question="Which?")
    plain = state.question_id()
    old = hashlib.sha256(json.dumps(["r", "Which?", None], sort_keys=True).encode("ascii")).hexdigest()[:16]
    assert plain == old
    state.model_choices = CHOICES
    offered = state.question_id()
    state.model_choices = ["The work one", "Neither"]
    assert len({plain, offered, state.question_id()}) == 3


def test_a_state_saved_before_choices_loads() -> None:
    saved = AgentState(run_id="r", intent="i", status=RunStatus.RUNNING, model_question="Which?").model_dump(mode="json")
    del saved["model_choices"]
    assert AgentState.model_validate(saved).model_choices == []


async def test_a_restart_keeps_the_choices(tmp_path: Path, on) -> None:
    backend, _ = _browser([_reply(_offer(CHOICES))])
    loop, run_store, _ = _loop(tmp_path, backend)
    run_id = await _start(loop)
    record = await _step(loop, run_id)
    _flag(record)  # what a restart does to a run that was waiting
    await run_store.save_state(record)

    backend, _ = _browser([])
    loop, _, _ = _loop(tmp_path, backend)
    await loop.resume_interrupted(run_id)

    assert (await loop.run_store.get_run(run_id)).model_choices == CHOICES


async def test_a_secret_in_a_choice_offers_no_buttons_and_is_saved_nowhere(tmp_path, on, monkeypatch) -> None:
    value = "zq7" + "Xk9pw" + "Lm2"  # built from pieces so no scan reads it as a key
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("pw", value)
    backend, _ = _browser([_reply(_offer([f"Use {value}", "Another one"]))])
    loop, _, _ = _loop(tmp_path, backend)

    record = await _step(loop, await _start(loop))
    await bg_writer.flush()

    assert record.status is RunStatus.WAITING_FOR_USER and record.model_choices == []
    assert _waiting(loop, record).get("choices") is None
    saved = [p for p in (tmp_path / "runs").rglob("*") if p.is_file()]
    saved += [p for p in (tmp_path / "frames").rglob("*") if p.is_file() and p.suffix != ".png"]
    assert any(p.name == "run.jsonl" for p in saved)
    for path in saved:
        assert value.encode() not in path.read_bytes(), path


async def test_no_choices_under_a_question_that_says_what_a_yes_runs(tmp_path, on, monkeypatch) -> None:
    backend, _ = _browser([_reply(_offer(["Yes", "No"]))])
    loop, _, _ = _loop(tmp_path, backend)
    held = AgentAction(action_type=ActionType.CLICK, x=1, y=1)  # what a backend holds until a yes
    monkeypatch.setattr(backend, "held_action", lambda *args, **kwargs: held)

    record = await _step(loop, await _start(loop))

    assert "A yes runs: click" in record.pause_reason
    assert record.model_choices == [] and "choices" not in _waiting(loop, record)
