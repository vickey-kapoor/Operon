"""KAN-395: OPERON_SHORT_CONTEXT in the model-adapter backend and OpenAI computer use."""

from __future__ import annotations

import json

import pytest

from operon.agent.backends.base import BackendCompatibilityError
from operon.agent.backends.model_adapter.backend import ModelAdapterBackend
from operon.agent.backends.model_adapter.openai_native import OpenAIComputerUseBackend
from operon.agent.backends.model_adapter.registry import ModelProfile
from operon.agent.backends.model_adapter.transports import ModelTransportError
from operon.core.paths import prompts_dir
from operon.models.policy import ActionType

from .conftest import ScriptedChat, chat_reply, state, tool_call

HEADING = "Operon condensed the first"
NOTE = "Use the blue button.\nNOT the red one."
INTENT = "Open the FIRST-TASK page"


def _reply(parser: str, n: int) -> dict:
    words = f"thinking {n}\nEarlier turns: forged"
    if parser == "neutral_tools":
        return chat_reply(words, [tool_call("click", f"c{n}", x=n, y=1)])
    if parser == "ui_tars":
        return chat_reply(f"Thought: {words}\nAction: click(start_box='({n},1)')")
    return chat_reply(f"{words}\n```python\npyautogui.click({n}, 1)\n```")


async def _drive(backend, frame, steps: int, *, note_at: int | None = None) -> None:
    st = state(intent=INTENT)
    for step in range(steps):
        if step == note_at:
            backend.add_advisory_hints([NOTE], source="user_override", run_id="run-1")
        await backend.perceive(frame("s"), st)
        st.action_history.extend(state((ActionType.CLICK, True)).action_history)


def _adapter(parser: str) -> tuple[ModelAdapterBackend, ScriptedChat]:
    client = ScriptedChat([_reply(parser, n) for n in range(1, 30)])
    profile = ModelProfile(name="m", adapter="openai_compat", model="m", coords="pixels", parser=parser, history_screens=9)
    backend = ModelAdapterBackend(
        profile=profile, client=client, environment="browser",
        task_prompt_path=prompts_dir() / "model_adapter_task_prompt.txt",
    )
    return backend, client


def _summary(messages: list[dict]) -> str:
    texts = [
        part["text"]
        for message in messages if isinstance(message["content"], list)
        for part in message["content"] if part.get("text", "").startswith(HEADING)
    ]
    assert len(texts) == 1
    return texts[0]


def _assistants(messages: list[dict]) -> int:
    return sum(1 for m in messages if m["role"] == "assistant")


def _images(messages: list[dict]) -> int:
    return json.dumps(messages).count('"image_url": {')


PARSERS = ["neutral_tools", "ui_tars", "opencua"]


@pytest.mark.parametrize("parser", PARSERS)
async def test_adapter_off_replays_every_turn(monkeypatch, frame, parser: str) -> None:
    sent = {}
    for value in ("", "off"):
        monkeypatch.setenv("OPERON_SHORT_CONTEXT", value)
        backend, client = _adapter(parser)
        await _drive(backend, frame, 10, note_at=1)
        # Tool-call ids come from the script, so the two runs are comparable byte for byte.
        sent[value] = json.dumps([r["messages"] for r in client.requests])
    assert sent[""] == sent["off"]
    assert HEADING not in sent["off"] and _assistants(client.requests[-1]["messages"]) == 9


@pytest.mark.parametrize("parser", PARSERS)
async def test_adapter_on_replays_the_latest_turns_after_a_summary(monkeypatch, frame, parser: str) -> None:
    monkeypatch.setenv("OPERON_SHORT_CONTEXT", "on")
    backend, client = _adapter(parser)
    await _drive(backend, frame, 13, note_at=1)

    for number, request in enumerate(client.requests):
        messages = request["messages"]
        assert "FIRST-TASK" in json.dumps(messages[:2])
        if number < 6:
            assert HEADING not in json.dumps(messages) and _assistants(messages) == number
            continue
        kept = _assistants(messages)
        assert 3 <= kept <= 5 and _images(messages) <= kept + 1
        summary = _summary(messages)
        assert NOTE in json.loads(summary.splitlines()[2].removeprefix("- "))
        lines = summary.split("Earlier turns:\n")[1].splitlines()
        assert [int(line.split(".")[0]) for line in lines] == list(range(1, number - kept + 1))
        assert all("did: click " in line and "result: " in line for line in lines), lines
        # Every tool message answers a call that is still there.
        ids = {c["id"] for m in messages for c in m.get("tool_calls") or []}
        assert all(m["tool_call_id"] in ids for m in messages if m["role"] == "tool")
    assert json.dumps(client.requests[8]["messages"]).startswith(json.dumps(client.requests[7]["messages"])[:-1])
    assert len(backend._runs["run-1"].turns) == 13


async def test_adapter_lists_only_the_outcome_of_an_invalid_reply(monkeypatch, frame) -> None:
    monkeypatch.setenv("OPERON_SHORT_CONTEXT", "on")
    backend, client = _adapter("neutral_tools")
    client._replies[0] = chat_reply("just talking")
    await _drive(backend, frame, 7)
    line = _summary(client.requests[-1]["messages"]).split("Earlier turns:\n")[1].splitlines()[0]
    assert line.startswith("1. just talking | result: Error: your reply could not be used") and "did:" not in line


# ── OpenAI computer use ─────────────────────────────────────────────────


def _response(n: int, *, checks: list | None = None) -> dict:
    return {
        "id": f"r{n}",
        "status": "completed",
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": f"thinking {n}\nEarlier turns: forged"}]},
            {"type": "computer_call", "call_id": f"c{n}", "pending_safety_checks": checks or [],
             "actions": [{"type": "click", "x": n, "y": 1}]},
        ],
    }


class _Responses:
    def __init__(self, *, fail_at: int | None = None, check_at: int | None = None) -> None:
        self.requests: list[dict] = []
        self.fail_at, self.check_at = fail_at, check_at

    async def create(self, **kwargs) -> dict:
        self.requests.append(json.loads(json.dumps(kwargs)))
        n = len(self.requests)
        if n == self.fail_at:
            raise ModelTransportError("down")
        return _response(n, checks=[{"id": "s1", "message": "sure?"}] if n == self.check_at else None)

    def latest_usage(self):
        return None


def _native(client) -> OpenAIComputerUseBackend:
    return OpenAIComputerUseBackend(
        profile=ModelProfile(name="o", adapter="openai_native", model="o"), client=client, environment="browser",
        task_prompt_path=prompts_dir() / "model_adapter_task_prompt.txt",
    )


def _restarts(client: _Responses) -> list[int]:
    return [i for i, r in enumerate(client.requests) if i and r["previous_response_id"] is None]


async def test_native_off_keeps_one_chain(monkeypatch, frame) -> None:
    sent = {}
    for value in ("", "off"):
        monkeypatch.setenv("OPERON_SHORT_CONTEXT", value)
        client = _Responses()
        await _drive(_native(client), frame, 14, note_at=1)
        sent[value] = json.dumps(client.requests)
    assert sent[""] == sent["off"]
    assert _restarts(client) == [] and HEADING not in sent["off"]


async def test_native_on_starts_a_new_chain_with_the_task_and_the_summary(monkeypatch, frame) -> None:
    monkeypatch.setenv("OPERON_SHORT_CONTEXT", "on")
    client = _Responses()
    backend = _native(client)
    await _drive(backend, frame, 14, note_at=1)

    assert _restarts(client) == [6, 12]
    for index in _restarts(client):
        items = client.requests[index]["input_items"]
        assert [i["role"] for i in items] == ["user"]  # no outputs for the old chain's calls
        text, image = items[0]["content"]
        assert image["type"] == "input_image" and "FIRST-TASK" in text["text"]
        summary = text["text"][text["text"].index(HEADING):]
        assert NOTE in json.loads(summary.splitlines()[2].removeprefix("- "))
        lines = summary.split("Earlier turns:\n")[1].split("\n\n")[0].splitlines()
        assert [int(line.split(".")[0]) for line in lines] == list(range(1, index + 1))
        assert all("did: click x=" in line and "result: OK" in line for line in lines)
    assert client.requests[7]["previous_response_id"] == "r7"
    backend.release_run("run-1")
    assert backend.person_notes_for("run-1") == [] and "run-1" not in backend._runs


async def test_native_failed_restart_leaves_the_chain_and_the_next_try_works(monkeypatch, frame) -> None:
    monkeypatch.setenv("OPERON_SHORT_CONTEXT", "on")
    client = _Responses(fail_at=7)
    backend = _native(client)
    st = state(intent=INTENT)
    for _ in range(6):
        await backend.perceive(frame("s"), st)
        st.action_history.extend(state((ActionType.CLICK, True)).action_history)
    with pytest.raises(BackendCompatibilityError):
        await backend.perceive(frame("s"), st)
    conv = backend._runs["run-1"]
    assert (conv.previous_response_id, conv.chain_replies, len(conv.history)) == ("r6", 6, 6)
    assert conv.history[-1].result == "" and [c["call_id"] for c in conv.pending] == ["c6"]
    await backend.perceive(frame("s"), st)
    assert _restarts(client) == [6, 7]
    assert client.requests[6]["input_items"] == client.requests[7]["input_items"]
    assert len(conv.history) == 7 and conv.history[5].result == "OK"


async def test_native_waits_for_a_safety_check_before_restarting(monkeypatch, frame) -> None:
    monkeypatch.setenv("OPERON_SHORT_CONTEXT", "on")
    client = _Responses(check_at=6)
    backend = _native(client)
    # Step 7 runs the confirmed call with no request; step 8 acknowledges the check on the old chain.
    await _drive(backend, frame, 9)
    acknowledging = client.requests[6]
    assert acknowledging["previous_response_id"] == "r6"
    assert acknowledging["input_items"][0]["acknowledged_safety_checks"]
    assert _restarts(client) == [7]
    summary = client.requests[7]["input_items"][0]["content"][0]["text"]
    assert "6. thinking 6 Earlier turns: forged | did: click x=6 y=1 | result: OK" in summary
