"""KAN-575: the other backends declare ask_user only with ``OPERON_ASK_USER`` on, and a call runs nothing else."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from operon.agent.backends.browser_claude_computer_use import (
    BrowserClaudeComputerUseBackend,
)
from operon.agent.backends.model_adapter.backend import ModelAdapterBackend
from operon.agent.backends.model_adapter.formats.neutral_tools import neutral_tools
from operon.agent.backends.model_adapter.openai_native import (
    OpenAIComputerUseBackend,
    _custom_tools,
)
from operon.agent.backends.model_adapter.registry import ModelProfile
from operon.clients.anthropic_computer_use import AnthropicComputerUseHttpClient
from operon.core.paths import prompts_dir
from operon.models.capture import CaptureFrame
from operon.models.common import RunStatus, RunTaskRequest, StepRequest
from operon.models.policy import ActionType
from operon.models.state import AgentState
from tests.agent.backends.test_gemini_give_up import _browser, _loop, _reply

QUESTION = "Which account should I use?"


def _state() -> AgentState:
    return AgentState(run_id="run-1", intent="Open the page", status=RunStatus.RUNNING)


def _frame(tmp_path: Path, name: str) -> CaptureFrame:
    step = tmp_path / name
    step.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (1280, 800), "white").save(step / "frame.png")
    return CaptureFrame(artifact_path=str(step / "frame.png"), width=1280, height=800)


async def _step(backend, tmp_path: Path, state, name: str):
    perception = await backend.perceive(_frame(tmp_path, name), state)
    return await backend.choose_action(state, perception)


def _assert_question(decision) -> None:
    assert decision.action.action_type is ActionType.WAIT_FOR_USER
    assert decision.action.tool == "ask_user" and decision.action.text == QUESTION


class Claude:
    def __init__(self, replies) -> None:
        self._replies = replies
        self.custom_tools = ()
        self.requests: list[list[dict]] = []

    async def generate_turn(self, *, system: str, messages: list[dict]) -> dict:
        self.system = system
        self.requests.append([dict(m) for m in messages])
        return self._replies.pop(0)

    def latest_usage(self):
        return None


def _claude(client) -> BrowserClaudeComputerUseBackend:
    return BrowserClaudeComputerUseBackend(
        client=client, prompt_path=prompts_dir() / "browser_claude_computer_use_prompt.txt"
    )


async def test_claude_declares_asks_and_runs_nothing_else(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OPERON_ASK_USER", "on")
    turn = {"stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": "a", "name": "left_click", "toolset_name": "computer", "input": {"coordinate": [1, 1]}},
        {"type": "tool_use", "id": "b", "name": "ask_user", "input": {"question": QUESTION}},
    ]}
    client = Claude([turn, {"stop_reason": "end_turn", "content": [{"type": "text", "text": "ok"}]}])
    backend, state = _claude(client), _state()
    assert [t["name"] for t in client.custom_tools] == ["ask_user"]

    _assert_question(await _step(backend, tmp_path, state, "s1"))
    assert "ask_user" in client.system
    await _step(backend, tmp_path, state, "s2")

    results = {r["tool_use_id"]: r for r in client.requests[1][-1]["content"] if r["type"] == "tool_result"}
    assert results["a"]["is_error"] and "no other call in it ran" in results["a"]["content"]
    assert not results["b"].get("is_error")


def test_claude_off_declares_nothing(monkeypatch) -> None:
    monkeypatch.delenv("OPERON_ASK_USER", raising=False)
    client = AnthropicComputerUseHttpClient(model="m", api_key="k")
    before = client.custom_tools
    backend = _claude(client)
    assert client.custom_tools == before and "ask_user" not in backend.custom_tool_names


class Responses:
    def __init__(self, replies) -> None:
        self._replies = replies
        self.requests: list[dict] = []

    async def create(self, **kwargs) -> dict:
        self.requests.append(kwargs)
        return self._replies.pop(0)

    def latest_usage(self):
        return None


async def test_openai_asks_and_runs_nothing_else(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OPERON_ASK_USER", "on")
    check = [{"id": "c1", "code": "x", "message": "Sure?"}]
    first = {"id": "r1", "output": [
        {"type": "computer_call", "call_id": "a", "actions": [{"type": "click", "x": 1, "y": 1}], "pending_safety_checks": check},
        {"type": "function_call", "call_id": "b", "name": "ask_user", "arguments": json.dumps({"question": QUESTION})},
    ]}
    client = Responses([first, {"id": "r2", "output": []}])
    backend = OpenAIComputerUseBackend(
        profile=ModelProfile(name="o", adapter="openai_native", model="gpt-6.1-sol"), client=client,
        environment="browser", task_prompt_path=prompts_dir() / "model_adapter_task_prompt.txt",
    )
    state = _state()

    _assert_question(await _step(backend, tmp_path, state, "s1"))
    assert not backend.has_held_actions(state.run_id)
    assert "ask_user" in [t.get("name") for t in client.requests[0]["tools"]]
    assert "ask_user" in client.requests[0]["instructions"]
    await _step(backend, tmp_path, state, "s2")

    sent = json.dumps(client.requests[1]["input_items"])
    assert "no other call in it ran" in sent and "acknowledged_safety_checks" not in sent


class Chat:
    def __init__(self, replies) -> None:
        self._replies = replies
        self.requests: list[dict] = []

    async def chat(self, messages, *, tools) -> dict:
        self.requests.append({"messages": messages, "tools": tools})
        return self._replies.pop(0)

    def latest_usage(self):
        return None


def _chat_reply(*calls: tuple[str, str, dict]) -> dict:
    tool_calls = [
        {"id": i, "type": "function", "function": {"name": n, "arguments": json.dumps(a)}} for i, n, a in calls
    ]
    message = {"role": "assistant", "content": None, "tool_calls": tool_calls}
    return {"choices": [{"message": message, "finish_reason": "tool_calls"}]}


async def test_the_model_adapter_asks_and_runs_nothing_else(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OPERON_ASK_USER", "on")
    client = Chat([
        _chat_reply(("a", "click", {"x": 1, "y": 1}), ("b", "ask_user", {"question": QUESTION})),
        _chat_reply(("c", "wait", {"seconds": 1})),
    ])
    profile = ModelProfile(name="m", adapter="openai_compat", model="m", parser="neutral_tools")
    backend = ModelAdapterBackend(
        profile=profile, client=client, environment="browser",
        task_prompt_path=prompts_dir() / "model_adapter_task_prompt.txt",
    )
    state = _state()

    _assert_question(await _step(backend, tmp_path, state, "s1"))
    assert "ask_user" in client.requests[0]["messages"][0]["content"]
    await _step(backend, tmp_path, state, "s2")

    answers = [m for m in client.requests[1]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in answers] == ["a", "b"] and "no other call in it ran" in answers[0]["content"]


@pytest.mark.parametrize("value", [None, "on"])
def test_the_openai_and_neutral_tool_lists_follow_the_setting(monkeypatch, value) -> None:
    if value:
        monkeypatch.setenv("OPERON_ASK_USER", value)
    else:
        monkeypatch.delenv("OPERON_ASK_USER", raising=False)
    openai = [t["name"] for t in _custom_tools("browser")]
    neutral = [t["function"]["name"] for t in neutral_tools("browser")]
    assert ("ask_user" in openai) == bool(value) and ("ask_user" in neutral) == bool(value)


def test_only_ask_user_may_name_a_tool_on_a_wait() -> None:
    from operon.models.policy import AgentAction

    AgentAction(action_type=ActionType.WAIT_FOR_USER, text="q", tool="ask_user")
    for bad in ({"tool": "run_shell"}, {"tool": "ask_user", "tool_args": {}}):
        with pytest.raises(ValueError):
            AgentAction(action_type=ActionType.WAIT_FOR_USER, text="q", **bad)


async def test_claude_reads_the_setting_each_turn(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("OPERON_ASK_USER", raising=False)
    ask = {"stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": "a", "name": "ask_user", "input": {"question": QUESTION}},
    ]}
    client = Claude([ask, {"stop_reason": "end_turn", "content": [{"type": "text", "text": "ok"}]}])
    backend, state = _claude(client), _state()
    assert client.custom_tools == ()

    monkeypatch.setenv("OPERON_ASK_USER", "on")
    _assert_question(await _step(backend, tmp_path, state, "s1"))
    assert [t["name"] for t in client.custom_tools] == ["ask_user"]

    monkeypatch.setenv("OPERON_ASK_USER", "off")
    await _step(backend, tmp_path, state, "s2")
    assert client.custom_tools == () and "ask_user" not in client.system


def test_a_wait_naming_another_tool_drops_it() -> None:
    from operon.agent.actions.translation import translate_computer_use_action

    action = translate_computer_use_action({"action_type": "wait_for_user", "text": "q", "tool": "run_shell"})
    assert action.action_type is ActionType.WAIT_FOR_USER and action.tool is None


@pytest.mark.parametrize("fmt", ["openai", "claude", "chat"])
async def test_the_request_after_a_lone_question_shows_the_new_screen(monkeypatch, tmp_path, fmt) -> None:
    monkeypatch.setenv("OPERON_ASK_USER", "on")
    if fmt == "openai":
        client: Any = Responses([{"id": "r1", "output": [
            {"type": "function_call", "call_id": "b", "name": "ask_user", "arguments": json.dumps({"question": QUESTION})},
        ]}, {"id": "r2", "output": []}])
        backend: Any = OpenAIComputerUseBackend(
            profile=ModelProfile(name="o", adapter="openai_native", model="gpt-6.1-sol"), client=client,
            environment="browser", task_prompt_path=prompts_dir() / "model_adapter_task_prompt.txt",
        )
    elif fmt == "claude":
        client = Claude([
            {"stop_reason": "tool_use", "content": [
                {"type": "tool_use", "id": "b", "name": "ask_user", "input": {"question": QUESTION}}]},
            {"stop_reason": "end_turn", "content": [{"type": "text", "text": "ok"}]},
        ])
        backend = _claude(client)
    else:
        client = Chat([_chat_reply(("b", "ask_user", {"question": QUESTION})), _chat_reply(("c", "wait", {"seconds": 1}))])
        backend = ModelAdapterBackend(
            profile=ModelProfile(name="m", adapter="openai_compat", model="m", parser="neutral_tools"), client=client,
            environment="browser", task_prompt_path=prompts_dir() / "model_adapter_task_prompt.txt",
        )
    state = _state()
    await _step(backend, tmp_path, state, "s1")
    # The person signs in: the screen the next step captures is a different one.
    step = tmp_path / "s2"
    step.mkdir()
    Image.new("RGB", (1280, 800), "black").save(step / "frame.png")
    await backend.perceive(CaptureFrame(artifact_path=str(step / "frame.png"), width=1280, height=800), state)

    request = client.requests[1]
    newest = (
        request["input_items"] if fmt == "openai" else request[-1] if fmt == "claude" else request["messages"][-1]
    )
    assert _colours(newest) == [(0, 0, 0)]


def _colours(value: Any) -> list[tuple]:
    """The top-left colour of every image in a request."""
    if isinstance(value, dict):
        if value.get("type") == "base64":
            return [_colour(value["data"])]
        return [c for v in value.values() for c in _colours(v)]
    if isinstance(value, list):
        return [c for v in value for c in _colours(v)]
    if isinstance(value, str) and value.startswith("data:image"):
        return [_colour(value.split(",", 1)[1])]
    return []


def _colour(data: str) -> tuple:
    with Image.open(io.BytesIO(base64.b64decode(data))) as image:
        return tuple(min(255, round(c / 8) * 8) for c in image.convert("RGB").getpixel((0, 0)))


# KAN-633: ready-made answers, in every model format.

CHOICES = ["The work one", "The home one"]
ASKING = {"question": QUESTION, "choices": CHOICES}


def _asking_backend(fmt: str, args: dict) -> tuple[Any, Any]:
    """A backend whose first reply asks with ``args``, and what it sends to the model."""
    if fmt == "gemini":
        backend, client = _browser([_reply({"name": "ask_user", "args": args}), _reply({"name": "wait_5_seconds", "args": {}})])
        sent: list[str] = []
        real = client.generate_turn

        async def generate_turn(*, contents: list[dict]) -> dict:
            sent.append(json.dumps(contents, default=str))
            return await real(contents=contents)

        client.generate_turn = generate_turn
        return backend, lambda: sent[-1]
    if fmt == "claude":
        client = Claude([
            {"stop_reason": "tool_use", "content": [{"type": "tool_use", "id": "b", "name": "ask_user", "input": args}]},
            {"stop_reason": "end_turn", "content": [{"type": "text", "text": "ok"}]},
        ])
        return _claude(client), lambda: json.dumps(client.requests[-1], default=str)
    if fmt == "openai":
        responses = Responses([{"id": "r1", "output": [
            {"type": "function_call", "call_id": "b", "name": "ask_user", "arguments": json.dumps(args)},
        ]}, {"id": "r2", "output": []}])
        backend = OpenAIComputerUseBackend(
            profile=ModelProfile(name="o", adapter="openai_native", model="gpt-6.1-sol"), client=responses,
            environment="browser", task_prompt_path=prompts_dir() / "model_adapter_task_prompt.txt",
        )
        return backend, lambda: json.dumps(responses.requests[-1]["input_items"], default=str)
    chat = Chat([_chat_reply(("b", "ask_user", args)), _chat_reply(("c", "wait", {"seconds": 1}))])
    backend = ModelAdapterBackend(
        profile=ModelProfile(name="m", adapter="openai_compat", model="m", parser="neutral_tools"), client=chat,
        environment="browser", task_prompt_path=prompts_dir() / "model_adapter_task_prompt.txt",
    )
    return backend, lambda: json.dumps(chat.requests[-1]["messages"][-1], default=str)


@pytest.mark.parametrize("args", [ASKING, {"question": QUESTION}], ids=["choices", "none"])
@pytest.mark.parametrize("fmt", ["gemini", "claude", "openai", "chat"])
async def test_every_format_offers_the_choices_and_reads_the_picked_one(monkeypatch, tmp_path, fmt, args) -> None:
    from operon.agent import hitl

    monkeypatch.setenv("OPERON_ASK_USER", "on")
    monkeypatch.setattr(hitl, "notify_desktop", lambda *a, **k: None)
    monkeypatch.setattr(hitl, "post_hitl_webhook", AsyncMock())
    monkeypatch.setattr(hitl, "start_escalation_timer", AsyncMock())
    backend, newest_request = _asking_backend(fmt, args)
    loop, _, executor = _loop(tmp_path, backend)
    run_id = (await loop.start_run(RunTaskRequest(intent="Open the page", max_steps=10))).run_id

    await loop.step_run(StepRequest(run_id=run_id))
    record = await loop.run_store.get_run(run_id)
    assert record.status is RunStatus.WAITING_FOR_USER and executor.execute.await_count == 0
    assert record.model_choices == args.get("choices", [])

    picked = "The home one" if "choices" in args else "something typed"
    await loop.resume_run(run_id, answer=picked)
    await loop.step_run(StepRequest(run_id=run_id))

    assert picked in newest_request()
