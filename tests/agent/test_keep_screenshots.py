"""KAN-85 (b): OPERON_KEEP_SCREENSHOTS sends only recent screenshots; the stored conversation stays complete."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from operon.agent.backends.browser_claude_computer_use import (
    BrowserClaudeComputerUseBackend,
)
from operon.agent.backends.browser_computer_use import (
    BrowserComputerUseBackend,
    _ConversationState,
)
from operon.agent.screenshot_trim import (
    PLACEHOLDER,
    claude_dropped_count,
    claude_messages_for_model,
)
from operon.core.paths import prompts_dir
from operon.models.capture import CaptureFrame
from operon.models.common import RunStatus
from operon.models.state import AgentState


def _shot_ids(messages: list[dict]) -> list[str]:
    """Image data of every image still in the messages, oldest first."""
    ids: list[str] = []
    for m in messages:
        for b in m["content"]:
            if b["type"] == "image":
                ids.append(b["source"]["data"])
            elif b["type"] == "tool_result" and isinstance(b["content"], list):
                ids.extend(i["source"]["data"] for i in b["content"] if i["type"] == "image")
    return ids


def _image(tag: str) -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": tag}}


def _conversation(turns: int) -> list[dict]:
    """First user message with a top-level screenshot, then (assistant, user tool_result with screenshot) pairs."""
    messages: list[dict] = [{"role": "user", "content": [{"type": "text", "text": "task"}, _image("s0")]}]
    for i in range(1, turns):
        messages.append({"role": "assistant", "content": [{"type": "tool_use", "id": f"t{i}", "name": "x", "input": {}}]})
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": f"t{i}", "content": [{"type": "text", "text": "OK"}, _image(f"s{i}")]}
                ],
            }
        )
    return messages


def test_off_returns_the_same_list() -> None:
    messages = _conversation(10)
    assert claude_messages_for_model(messages, 0) is messages


def test_claude_ten_turns_keep_three_sends_between_n_and_2n_and_leaves_the_store_alone() -> None:
    messages = _conversation(10)
    before = repr(messages)
    sent = claude_messages_for_model(messages, 3)
    # 10 images, N=3: drop 6 (a multiple of N), keep the last 4 (between N and 2N-1).
    assert _shot_ids(sent) == ["s6", "s7", "s8", "s9"]
    assert repr(messages) == before
    omitted = [
        b
        for m in sent
        for blk in m["content"]
        for b in (blk["content"] if blk["type"] == "tool_result" else [blk])
        if b.get("text") == PLACEHOLDER
    ]
    assert len(omitted) == 6
    # The first message's top-level screenshot is replaced too, and the task text stays.
    assert sent[0]["content"] == [{"type": "text", "text": "task"}, {"type": "text", "text": PLACEHOLDER}]
    assert len(sent) == len(messages)


def test_claude_prefix_is_stable_between_trims() -> None:
    """Consecutive turns between trims send a byte-identical prefix, so Anthropic's prompt cache keeps hitting."""
    n = 3
    sent_by_turn = {t: claude_messages_for_model(_conversation(t), n) for t in range(1, 13)}
    # N=3: nothing drops until 6 images pile up, then 3 at a time, so 3 to 5 stay.
    assert [claude_dropped_count(t, n) for t in range(1, 13)] == [0, 0, 0, 0, 0, 3, 3, 3, 6, 6, 6, 9]
    for t in (7, 8, 10, 11):  # no trim at this turn: the request extends the previous one unchanged
        previous = sent_by_turn[t - 1]
        assert sent_by_turn[t][: len(previous)] == previous
    for t in (6, 9, 12):  # a trim turn changes the old part (the cache is rebuilt once per N turns)
        assert sent_by_turn[t][: len(sent_by_turn[t - 1])] != sent_by_turn[t - 1]
    for t in range(1, 13):
        kept = len(_shot_ids(sent_by_turn[t]))
        assert kept == t or n <= kept < 2 * n


class _ClaudeClient:
    def __init__(self) -> None:
        self.sent: list[list[dict]] = []

    async def generate_turn(self, *, system: str, messages: list[dict]) -> dict:
        self.sent.append(messages)
        return {
            "content": [{"type": "tool_use", "id": f"t{len(self.sent)}", "name": "computer", "toolset_name": "computer",
                         "input": {"action": "screenshot"}}],
            "stop_reason": "tool_use",
            "usage": {},
        }

    def latest_usage(self):
        return None


def _state() -> AgentState:
    return AgentState(run_id="run-1", intent="x", status=RunStatus.RUNNING)


@pytest.mark.parametrize("keep", ["0", "3"])
async def test_claude_backend_trims_what_it_sends_only_when_on(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, keep: str) -> None:
    monkeypatch.setenv("OPERON_KEEP_SCREENSHOTS", keep)
    client = _ClaudeClient()
    backend = BrowserClaudeComputerUseBackend(client=client, prompt_path=prompts_dir() / "browser_claude_computer_use_prompt.txt")
    path = tmp_path / "f.png"
    Image.new("RGB", (100, 100), "white").save(path)
    frame = CaptureFrame(artifact_path=str(path), width=100, height=100)
    from operon.models.execution import ExecutedAction
    from operon.models.policy import ActionType, AgentAction

    state = _state()
    for _ in range(10):
        await backend.perceive(frame, state)
        state.action_history.append(
            ExecutedAction(action=AgentAction(action_type=ActionType.WAIT, wait_ms=1), success=True, detail="ok")
        )
    stored = backend._conversations["run-1"].messages
    # The stored conversation always keeps all 10 screenshots.
    assert len(_shot_ids(stored)) == 10
    last = client.sent[-1]
    if keep == "0":
        assert len(_shot_ids(last)) == 10
        assert last == stored
    else:
        assert len(_shot_ids(last)) == 4
        assert any(PLACEHOLDER in repr(m) for m in last)


# ── Gemini ───────────────────────────────────────────────────────────────


class _GeminiClient:
    def __init__(self) -> None:
        self.sent: list[list[dict]] = []

    async def generate_turn(self, *, contents: list[dict]) -> dict:
        self.sent.append(list(contents))
        call = {"name": "click_at", "args": {"x": 1, "y": 1}}
        return {
            "perception": {"summary": "s", "page_hint": "unknown", "visible_elements": [], "confidence": 0.5},
            "function_call": call,
            "function_calls": [call],
            "rationale": "r",
            "confidence": 0.7,
            "model_content": {"parts": [{"function_call": call}]},
        }

    def latest_usage(self):
        return None


def _shots(contents: list[dict]) -> list[str]:
    return [p["inline_data"]["data"] for c in contents for p in c["parts"] if "inline_data" in p]


@pytest.mark.parametrize("keep", ["0", "3"])
async def test_gemini_sends_only_the_last_n_screenshots_and_keeps_the_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, keep: str
) -> None:
    monkeypatch.setenv("OPERON_KEEP_SCREENSHOTS", keep)
    client = _GeminiClient()
    backend = BrowserComputerUseBackend(client=client, prompt_path=prompts_dir() / "browser_computer_use_prompt.txt")
    conv = backend._conversations.setdefault("run-1", _ConversationState())
    for i in range(9):  # nine earlier turns, each with a screenshot
        conv.contents.append({"role": "user", "parts": [{"text": f"t{i}"}, {"inline_data": {"data": f"s{i}"}}]})
        conv.contents.append({"role": "model", "parts": [{"text": "ok"}]})
    shot = tmp_path / "s.png"
    shot.write_bytes(b"png")
    frame = CaptureFrame(artifact_path=str(shot), width=1000, height=1000)
    await backend._run_with_retry(prompt="p", screenshot=frame, state=_state())

    sent = client.sent[0]
    stored_shots = _shots(conv.contents)
    assert len(stored_shots) == 10  # nine seeded plus the current screen: the store is complete
    if keep == "0":
        assert _shots(sent) == stored_shots[:10]
    else:
        assert len(_shots(sent)) == 3
        assert _shots(sent) == stored_shots[-3:]
        # the dropped ones are text placeholders, in place
        assert sum(1 for c in sent for p in c["parts"] if p.get("text") == "(earlier screenshot omitted)") == 7
        assert len(sent) == len(conv.contents) - 1  # the model's reply was appended after sending
        assert stored_shots[:7] == [f"s{i}" for i in range(7)]  # the store still holds the dropped ones
