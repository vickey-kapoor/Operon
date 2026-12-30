"""KAN-509: a cut-off reply is never "done" and none of its tool calls run; the model gets another turn, and the
third cut-off reply in a row pauses the run. Scripted clients, no network."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from operon.agent.backends.browser_claude_computer_use import (
    BrowserClaudeComputerUseBackend,
)
from operon.agent.backends.browser_computer_use import (
    GIVE_UP,
    BrowserComputerUseBackend,
)
from operon.agent.backends.model_adapter.backend import ModelAdapterBackend
from operon.agent.backends.model_adapter.openai_native import OpenAIComputerUseBackend
from operon.agent.backends.model_adapter.registry import ModelProfile
from operon.agent.backends.model_adapter.transports import (
    ModelCutOffError,
    OpenAIResponsesClient,
)
from operon.agent.cut_off import CUT_OFF_NOTE
from operon.clients.gemini_computer_use import GeminiComputerUseHttpClient
from operon.core.paths import prompts_dir
from operon.models.common import RunStatus
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction
from operon.models.state import AgentState

from ..test_words_only_stop import _loop_with_backend, _rows, _start
from .model_adapter.conftest import ScriptedChat, chat_reply, tool_call
from .test_words_only_marking import _decide, _frame, _state
from .word_only_clients import claude_reply, gemini_text_reply, responses_reply

NOTE = "cut off before it finished"


class Claude:
    def __init__(self, *replies: dict) -> None:
        self.replies, self.requests = list(replies), []

    async def generate_turn(self, *, system: str, messages: list[dict]) -> dict:
        self.requests.append(copy.deepcopy(messages))
        return self.replies[min(len(self.requests), len(self.replies)) - 1]

    def latest_usage(self) -> None:
        return None


class Gemini:
    build_function_response_content = staticmethod(GeminiComputerUseHttpClient.build_function_response_content)

    def __init__(self, *replies: dict) -> None:
        self.replies, self.requests = list(replies), []

    async def generate_turn(self, *, contents: list[dict]) -> dict:
        self.requests.append(copy.deepcopy(contents))
        return self.replies[min(len(self.requests), len(self.replies)) - 1]

    async def run_step(self, *, prompt: str, screenshot_path: str) -> dict:
        return await self.generate_turn(contents=[{"role": "user", "parts": [{"text": prompt}]}])


class Gpt:
    def __init__(self, *replies: Any) -> None:
        self.replies, self.requests = list(replies), []

    async def create(self, **kwargs: Any) -> dict:
        self.requests.append(copy.deepcopy(kwargs))
        reply = self.replies[min(len(self.requests), len(self.replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        return {**reply, "id": f"resp_{len(self.requests)}"}

    def latest_usage(self) -> None:
        return None


def _claude(client) -> BrowserClaudeComputerUseBackend:
    return BrowserClaudeComputerUseBackend(
        client=client, prompt_path=prompts_dir() / "browser_claude_computer_use_prompt.txt"
    )


def _gemini(client) -> BrowserComputerUseBackend:
    return BrowserComputerUseBackend(client=client, prompt_path=prompts_dir() / "browser_computer_use_prompt.txt")


def _gpt(client) -> OpenAIComputerUseBackend:
    return OpenAIComputerUseBackend(
        profile=ModelProfile(name="openai-computer-use", adapter="openai_native", model="gpt-6.1-sol"),
        client=client,
        environment="browser",
        task_prompt_path=prompts_dir() / "model_adapter_task_prompt.txt",
    )


def _open(client) -> ModelAdapterBackend:
    return ModelAdapterBackend(
        profile=ModelProfile(name="p", adapter="openai_compat", parser="neutral_tools", model="m", coords="relative_1000"),
        client=client,
        environment="browser",
        task_prompt_path=prompts_dir() / "model_adapter_task_prompt.txt",
    )


def _ran(state: AgentState, action) -> None:
    state.action_history.append(ExecutedAction(action=action, success=True, detail="ok"))


# --- replies --------------------------------------------------------------------------------

_SAID = {"type": "text", "text": "I have saved the file and"}


def _use(name: str, call_id: str, toolset: bool = True, **args: Any) -> dict:
    block = {"type": "tool_use", "id": call_id, "name": name, "input": args}
    return {**block, "toolset_name": "computer"} if toolset else block


def _claude_cut(*blocks: dict, stop: str = "max_tokens") -> dict:
    return claude_reply(*blocks, stop_reason=stop)


def _gemini_cut(*calls: tuple[str, dict], finish: str = "MAX_TOKENS") -> dict:
    made = [{"name": name, "args": args} for name, args in calls]
    return {
        "perception": {"summary": "Tool call.", "page_hint": "unknown", "visible_elements": [], "confidence": 0.5},
        "function_call": made[0],
        "function_calls": made,
        "rationale": "do it",
        "confidence": 0.7,
        "active_subgoal": made[0]["name"],
        "model_content": {"parts": [{"function_call": call} for call in made]},
        "raw_candidate": {"finish_reason": finish, "had_function_call": True},
    }


_CLICK_AT = ("click_at", {"x": 500, "y": 500})


def _computer(call_id: str = "c1", checks: list | None = None) -> dict:
    return {"type": "computer_call", "call_id": call_id, "pending_safety_checks": checks or [],
            "actions": [{"type": "click", "x": 10, "y": 10, "button": "left"}]}


def _function(name: str, call_id: str, arguments: str) -> dict:
    return {"type": "function_call", "name": name, "call_id": call_id, "arguments": arguments}


def _gpt_message(text: str) -> dict:
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}


def _gpt_cut(*items: dict) -> dict:
    return responses_reply(*items, status="incomplete")


def _open_cut(*calls: dict, content: str | None = None) -> dict:
    reply = chat_reply(content=content, tool_calls=list(calls) or None)
    reply["choices"][0]["finish_reason"] = "length"
    return reply


# --- A: only a reply that ended normally can mean done --------------------------------------


@pytest.mark.parametrize("stop", ["max_tokens", "model_context_window_exceeded", "pause_turn"])
async def test_claude_words_that_did_not_end_are_not_done(tmp_path: Path, stop: str) -> None:
    backend = _claude(Claude(_claude_cut(_SAID, stop=stop)))
    decision = await _decide(backend, tmp_path, _state(ActionType.CLICK))
    assert decision.action.action_type is ActionType.WAIT
    assert decision.words_only is None


@pytest.mark.parametrize("status", ["incomplete", "failed"])
async def test_gpt_words_that_did_not_end_are_not_done(tmp_path: Path, status: str) -> None:
    backend = _gpt(Gpt(responses_reply(_gpt_message("I have saved the file and"), status=status)))
    decision = await _decide(backend, tmp_path, _state(ActionType.CLICK))
    assert decision.action.action_type is ActionType.WAIT
    assert decision.words_only is None


# --- B: nothing in a cut-off reply runs ------------------------------------------------------


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(_claude_cut(_use("left_click", "t1", coordinate=[10, 10])), id="click"),
        pytest.param(_claude_cut(_use("left_click", "t1", coordinate=[10, 10]),
                                 stop="model_context_window_exceeded"), id="context-window"),
        pytest.param(_claude_cut(_use("ask_user", "t1", toolset=False, question="Which?"),
                                 _use("left_click", "t2", coordinate=[1, 1])), id="ask-user"),
        pytest.param(_claude_cut(_use("zoom", "t1", region=[0, 0, 100, 100])), id="zoom"),
    ],
)
async def test_claude_runs_no_call_of_a_cut_off_reply(tmp_path: Path, monkeypatch, reply: dict) -> None:
    monkeypatch.setenv("OPERON_ASK_USER", "on")
    client = Claude(reply, claude_reply({"type": "text", "text": "ok"}))
    client.zoom = True
    backend = _claude(client)
    state = _state()
    decision = await _decide(backend, tmp_path, state)
    assert decision.action.action_type is ActionType.WAIT and decision.action.tool is None
    assert decision.cut_off and decision.words_only is None
    assert len(client.requests) == 1  # no zoom turn

    _ran(state, decision.action)
    await backend.perceive(_frame(tmp_path, "b"), state)
    sent = client.requests[-1]
    assert sent[-2] == {"role": "assistant", "content": reply["content"]}
    results = [block for block in sent[-1]["content"] if block["type"] == "tool_result"]
    assert [r["tool_use_id"] for r in results] == [b["id"] for b in reply["content"] if b["type"] == "tool_use"]
    assert all(r["is_error"] and NOTE in r["content"] for r in results)
    assert sent[-1]["content"][-1]["type"] == "image"


async def test_claude_hears_about_cut_off_words(tmp_path: Path) -> None:
    client = Claude(_claude_cut(_SAID), claude_reply({"type": "text", "text": "ok"}))
    backend = _claude(client)
    state = _state()
    await _decide(backend, tmp_path, state)
    await backend.perceive(_frame(tmp_path, "b"), state)
    assert NOTE in client.requests[-1][-1]["content"][0]["text"]


@pytest.mark.parametrize(
    "calls",
    [
        pytest.param([_CLICK_AT, ("type_text_at", {"x": 1, "y": 1, "text": "a"})], id="actions"),
        pytest.param([(GIVE_UP, {"reason": "blocked"})], id="give-up"),
        pytest.param([("ask_user", {"question": "Which?"}), _CLICK_AT], id="ask-user"),
        pytest.param([("click_at", {"x": 5, "y": 5, "safety_decision": {"decision": "require_confirmation"}})],
                     id="safety"),
    ],
)
async def test_gemini_runs_no_call_of_a_cut_off_reply(tmp_path: Path, monkeypatch, calls: list) -> None:
    monkeypatch.setenv("OPERON_ASK_USER", "on")
    client = Gemini(_gemini_cut(*calls), gemini_text_reply("ok"))
    backend = _gemini(client)
    state = _state()
    decision = await _decide(backend, tmp_path, state)
    assert decision.action.action_type is ActionType.WAIT and decision.action.tool is None
    assert decision.cut_off and decision.words_only is None
    assert not backend.has_held_actions(state.run_id)

    _ran(state, decision.action)
    await backend.perceive(_frame(tmp_path, "b"), state)
    answer = client.requests[1][-1]
    responses = [part["function_response"] for part in answer["parts"] if "function_response" in part]
    assert [r["name"] for r in responses] == [name for name, _ in calls]
    assert all(NOTE in r["response"]["error"] for r in responses)
    assert all("safety_acknowledgement" not in r["response"] for r in responses)


async def test_gemini_does_not_zoom_a_cut_off_click(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_ZOOM", "always")
    client = Gemini(_gemini_cut(_CLICK_AT))
    decision = await _decide(_gemini(client), tmp_path, _state())
    assert decision.cut_off and len(client.requests) == 1


async def test_gemini_stronger_retry_that_is_cut_off_runs_nothing(tmp_path: Path) -> None:
    client = Gemini(gemini_text_reply(), _gemini_cut(_CLICK_AT), gemini_text_reply("ok"))
    backend = _gemini(client)
    state = _state()
    decision = await _decide(backend, tmp_path, state)
    assert decision.action.action_type is ActionType.WAIT and decision.cut_off
    _ran(state, decision.action)
    await backend.perceive(_frame(tmp_path, "b"), state)
    assert NOTE in client.requests[-1][-1]["parts"][0]["function_response"]["response"]["error"]


async def test_a_gate_pause_keeps_why_a_gemini_reply_did_not_run(tmp_path: Path) -> None:
    client = Gemini(_gemini_cut(_CLICK_AT), gemini_text_reply("ok"))
    backend = _gemini(client)
    state = _state()
    decision = await _decide(backend, tmp_path, state)
    backend.note_not_executed(state.run_id, "the person was asked to check the plan")
    _ran(state, decision.action)
    await backend.perceive(_frame(tmp_path, "b"), state)
    assert NOTE in client.requests[-1][-1]["parts"][0]["function_response"]["response"]["error"]


async def test_gemini_hears_about_cut_off_words(tmp_path: Path) -> None:
    client = Gemini(gemini_text_reply("I have saved", finish="MAX_TOKENS"), gemini_text_reply("ok"))
    backend = _gemini(client)
    state = _state(ActionType.CLICK)
    decision = await _decide(backend, tmp_path, state)
    assert decision.action.action_type is ActionType.WAIT and decision.cut_off
    await backend.perceive(_frame(tmp_path, "b"), state)
    assert any(NOTE in part.get("text", "") for part in client.requests[-1][-1]["parts"])


@pytest.mark.parametrize(
    "items",
    [
        pytest.param([_computer(), _function("navigate", "f1", '{"url": "https://exa')], id="actions"),
        pytest.param([_computer(checks=[{"id": "s1", "message": "sure?"}])], id="safety"),
        pytest.param([_function("ask_user", "f1", '{"question": "Which?"}'), _computer()], id="ask-user"),
    ],
)
async def test_gpt_runs_no_call_of_a_cut_off_reply(tmp_path: Path, monkeypatch, items: list) -> None:
    monkeypatch.setenv("OPERON_ASK_USER", "on")
    monkeypatch.setenv("OPERON_SHORT_CONTEXT", "on")
    client = Gpt(_gpt_cut(*items), responses_reply(_gpt_message("ok")))
    backend = _gpt(client)
    state = _state()
    decision = await _decide(backend, tmp_path, state)
    assert decision.action.action_type is ActionType.WAIT and decision.action.tool is None
    assert decision.cut_off and decision.words_only is None
    assert not backend.has_held_actions(state.run_id)
    assert backend.invalid_reply_counts(state.run_id) == (0, 1)
    assert backend._runs[state.run_id].history[-1].actions == []

    _ran(state, decision.action)
    await backend.perceive(_frame(tmp_path, "b"), state)
    sent = client.requests[-1]["input_items"]
    answered = [item for item in sent if item.get("type", "").endswith("_output")]
    assert [item["call_id"] for item in answered] == [item["call_id"] for item in items]
    assert not any("acknowledged_safety_checks" in item for item in answered)
    assert NOTE in json.dumps(sent)


@pytest.mark.parametrize("status", ["failed", "cancelled"])
async def test_gpt_runs_no_call_of_a_failed_or_cancelled_reply(tmp_path: Path, status: str) -> None:
    client = Gpt(responses_reply(_computer(), status=status), responses_reply(_gpt_message("ok")))
    backend = _gpt(client)
    state = _state()
    decision = await _decide(backend, tmp_path, state)
    assert decision.action.action_type is ActionType.WAIT and decision.cut_off
    _ran(state, decision.action)
    await backend.perceive(_frame(tmp_path, "b"), state)
    assert NOTE in json.dumps(client.requests[-1]["input_items"])


async def test_gpt_hears_about_cut_off_words(tmp_path: Path) -> None:
    client = Gpt(_gpt_cut(_gpt_message("I have saved")), responses_reply(_gpt_message("ok")))
    backend = _gpt(client)
    state = _state()
    decision = await _decide(backend, tmp_path, state)
    assert decision.cut_off
    await backend.perceive(_frame(tmp_path, "b"), state)
    assert NOTE in json.dumps(client.requests[-1]["input_items"])


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(_open_cut(tool_call("click", x=500, y=100)), id="click"),
        pytest.param(_open_cut(tool_call("done", answer="42")), id="done"),
        pytest.param(_open_cut(tool_call("fail", reason="blocked")), id="fail"),
        pytest.param(_open_cut(tool_call("ask_user", question="Which?")), id="ask-user"),
        pytest.param(_open_cut({"id": "call_1", "type": "function",
                                "function": {"name": "click", "arguments": '{"x": 5'}}), id="half-arguments"),
        pytest.param(_open_cut(content="I have saved the"), id="words"),
    ],
)
async def test_open_model_runs_nothing_of_a_cut_off_reply(tmp_path: Path, monkeypatch, reply: dict) -> None:
    monkeypatch.setenv("OPERON_ASK_USER", "on")
    client = ScriptedChat([reply, chat_reply(content="ok")])
    backend = _open(client)
    state = _state()
    decision = await _decide(backend, tmp_path, state)
    assert decision.action.action_type is ActionType.WAIT and decision.action.tool is None
    assert decision.cut_off and decision.words_only is None
    assert backend.invalid_reply_counts(state.run_id) == (0, 1)

    _ran(state, decision.action)
    await backend.perceive(_frame(tmp_path, "b"), state)
    sent = client.requests[-1]["messages"]
    assert NOTE in json.dumps(sent)
    # Half-written calls are not replayed: no call is left open and no server has to parse them.
    assert not any(message.get("tool_calls") or message["role"] == "tool" for message in sent)


def test_the_note_is_true_for_every_cause() -> None:
    # A GPT "incomplete" reply is often not a length cut-off (a content filter, say).
    assert "length" not in CUT_OFF_NOTE


@pytest.mark.parametrize(
    "content",
    [
        pytest.param([], id="empty"),
        pytest.param([{"type": "thinking", "thinking": "Let me", "signature": ""}], id="thinking-only"),
        pytest.param([{"type": "text", "text": ""}], id="empty-text"),
        pytest.param([{"type": "text", "text": " \n "}], id="blank-text"),
    ],
)
async def test_claude_stores_a_placeholder_for_a_cut_off_reply_with_nothing_to_send_back(
    tmp_path: Path, content: list
) -> None:
    client = Claude(_claude_cut(*content), claude_reply({"type": "text", "text": "ok"}))
    backend = _claude(client)
    state = _state()
    await _decide(backend, tmp_path, state)
    await backend.perceive(_frame(tmp_path, "b"), state)
    stored = client.requests[-1][-2]
    assert stored["role"] == "assistant"
    assert [block["type"] for block in stored["content"]] == ["text"] and stored["content"][0]["text"].strip()


# --- C: another turn, then a pause ------------------------------------------------------------

_LOOP_REPLIES = {
    "claude": (lambda *r: (_claude(c := Claude(*r)), c),
               _claude_cut(_use("left_click", "t1", coordinate=[10, 10]))),
    "gemini": (lambda *r: (_gemini(c := Gemini(*r)), c), _gemini_cut(_CLICK_AT)),
    "gpt": (lambda *r: (_gpt(c := Gpt(*r)), c), _gpt_cut(_computer())),
    "open": (lambda *r: (_open(c := ScriptedChat(list(r))), c), _open_cut(tool_call("click", x=500, y=100))),
}
_FINE = {
    "claude": claude_reply(_use("left_click", "t9", coordinate=[10, 10]), stop_reason="tool_use"),
    "gemini": _gemini_cut(_CLICK_AT, finish="STOP"),
    "gpt": responses_reply(_computer("c9")),
    "open": chat_reply(tool_calls=[tool_call("click", x=500, y=100)]),
}


@pytest.mark.parametrize("correction", [None, "Press Save instead."])
@pytest.mark.parametrize("name", sorted(_LOOP_REPLIES))
async def test_the_third_cut_off_reply_in_a_row_pauses_the_run(tmp_path: Path, name: str, correction) -> None:
    make, cut = _LOOP_REPLIES[name]
    backend, client = make(cut, cut, cut, _FINE[name])
    loop, run_store = _loop_with_backend(tmp_path, backend)
    run = await _start(loop)

    statuses = [(await loop.step_run(_step(run.run_id))).status for _ in range(3)]

    assert statuses == [RunStatus.RUNNING, RunStatus.RUNNING, RunStatus.WAITING_FOR_USER]
    state = await run_store.get_run(run.run_id)
    assert state is not None and state.failure_cause is None and state.cut_off_streak == 0
    assert "cut off again and again" in (state.pause_reason or "")
    assert all(call.args[0].action_type is ActionType.WAIT for call in loop.executor.execute.await_args_list)
    assert len(_rows(run_store, run.run_id)) == 3

    if correction:
        backend.add_advisory_hints([correction], source="user_override", run_id=run.run_id)
    await loop.resume_run(run.run_id, approve_gated_action=correction is None)
    response = await loop.step_run(_step(run.run_id))

    assert response.status is RunStatus.RUNNING
    assert loop.executor.execute.await_args_list[-1].args[0].action_type is ActionType.CLICK
    sent = client.requests[-1]
    assert NOTE in json.dumps(sent, default=str)
    if correction:
        assert correction in json.dumps(sent, default=str)


async def test_a_full_reply_starts_the_count_again(tmp_path: Path) -> None:
    make, cut = _LOOP_REPLIES["open"]
    backend, _ = make(cut, cut, _FINE["open"], cut, cut)
    loop, run_store = _loop_with_backend(tmp_path, backend)
    run = await _start(loop)
    for _ in range(5):
        response = await loop.step_run(_step(run.run_id))
    state = await run_store.get_run(run.run_id)
    assert response.status is RunStatus.RUNNING and state is not None and state.cut_off_streak == 2


def _step(run_id: str):
    from operon.models.common import StepRequest

    return StepRequest(run_id=run_id)


# --- GPT: the transport's own retries ran out ------------------------------------------------


async def test_gpt_pauses_when_every_try_was_cut_off(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret-key")
    monkeypatch.delenv("OPENAI_API_BASE_URL", raising=False)
    cut = {"id": "r1", "status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"},
           "usage": {"input_tokens": 1000, "output_tokens": 25000, "total_tokens": 26000},
           "output": [_computer()]}
    good = responses_reply(_computer("c1"))
    seen: list[dict] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=good if len(seen) == 1 else cut)

    profile = ModelProfile(name="openai-computer-use", adapter="openai_native", model="gpt-6.1-sol")
    client = OpenAIResponsesClient(profile, transport=httpx.MockTransport(handler), retry_backoff_seconds=0.0)
    backend = _gpt(client)
    state = _state()
    first = await _decide(backend, tmp_path, state)
    _ran(state, first.action)
    perception = await backend.perceive(_frame(tmp_path, "b"), state)
    decision = await backend.choose_action(state, perception)

    assert decision.action.action_type is ActionType.WAIT_FOR_USER and decision.cut_off
    assert "cut off again and again" in (decision.action.text or "")
    assert len(seen) == 4  # the first answer, then the transport's three tries and no more
    debug = backend.latest_debug_artifacts()
    assert debug is not None and debug.usage is not None and debug.usage.output_tokens == 75000
    # The conversation is as it was: the same open call is answered next time.
    _ran(state, AgentAction(action_type=ActionType.WAIT_FOR_USER, text="paused"))
    await backend.perceive(_frame(tmp_path, "c"), state)
    assert seen[-1]["previous_response_id"] == seen[1]["previous_response_id"]
    assert seen[-1]["input"][0]["call_id"] == "c1"
    # The model hears that the dropped reply was cut off; the earlier call it answers did run.
    assert seen[-1]["input"][0]["type"] == "computer_call_output"
    told = json.dumps(seen[-1]["input"])
    assert NOTE in told and "stands" in told
    assert NOTE not in json.dumps(seen[1]["input"])


@pytest.mark.parametrize("first_turn", [True, False])
async def test_gpt_tells_the_model_once_after_every_try_was_cut_off(tmp_path: Path, first_turn: bool) -> None:
    words = responses_reply(_gpt_message("Looking."))
    replies = [ModelCutOffError("cut"), words, words]
    client = Gpt(*(replies if first_turn else [words, *replies]))
    backend = _gpt(client)
    state = _state()
    for name in ["a", "b", "c", "d"][: len(client.replies)]:
        perception = await backend.perceive(_frame(tmp_path, name), state)
        await backend.choose_action(state, perception)
    sent = [json.dumps(request["input_items"]) for request in client.requests]
    cut = 0 if first_turn else 1
    assert [NOTE in text for text in sent] == [index == cut + 1 for index in range(len(sent))]
