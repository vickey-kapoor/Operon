"""KAN-571: every backend sends the extra pictures with that screenshot's request and never stores them."""

from __future__ import annotations

import base64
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
from operon.agent.backends.model_adapter.backend import ModelAdapterBackend
from operon.agent.backends.model_adapter.openai_native import OpenAIComputerUseBackend
from operon.agent.backends.model_adapter.registry import ModelProfile
from operon.agent.perception.smart_capture import LABEL, ExtraImage
from operon.clients.gemini_computer_use import GeminiPromptBlockedError
from operon.core.paths import prompts_dir
from operon.models.capture import CaptureFrame
from operon.models.common import RunStatus
from operon.models.state import AgentState

EXTRA = [ExtraImage(b"first-frame", "image/jpeg", "smart_frame_1.jpg"), ExtraImage(b"close", "image/png", "smart_closeup.png")]
FRAME_B64 = base64.b64encode(b"first-frame").decode()
CLOSE_B64 = base64.b64encode(b"close").decode()
_CALL = {"name": "click_at", "args": {"x": 1, "y": 1}}


def _state() -> AgentState:
    return AgentState(run_id="run-1", intent="x", status=RunStatus.RUNNING)


def _frame(tmp_path: Path, name: str = "s1") -> CaptureFrame:
    path = tmp_path / name / "before.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (640, 400), "white").save(path)
    return CaptureFrame(artifact_path=str(path), width=640, height=400)


class _Gemini:
    def __init__(self, replies: list[dict] | None = None) -> None:
        self.sent: list[list[dict]] = []

    async def generate_turn(self, *, contents: list[dict]) -> dict:
        self.sent.append(contents)
        return {
            "perception": {"summary": "s", "page_hint": "unknown", "visible_elements": [], "confidence": 0.5},
            "function_call": _CALL,
            "function_calls": [_CALL],
            "rationale": "r",
            "confidence": 0.7,
            "model_content": {"parts": [{"function_call": _CALL}]},
        }

    async def run_step(self, *, prompt: str, screenshot_path: str) -> dict:
        return await self.generate_turn(contents=[{"role": "user", "parts": [{"text": prompt}]}])

    def build_function_response_content(self, *, function_name, screenshot_path, current_url, error=None) -> dict:
        return {
            "role": "user",
            "parts": [{"function_response": {"name": function_name, "response": {}}}, {"inline_data": {"data": "shot"}}],
        }

    def latest_usage(self):
        return None


class _TextFirstGemini(_Gemini):
    """Words only on the first ask, so the backend asks again with a stronger prompt."""

    async def generate_turn(self, *, contents: list[dict]) -> dict:
        reply = await super().generate_turn(contents=contents)
        if len(self.sent) == 1:
            return {"perception": reply["perception"], "action": {"action_type": "wait", "wait_ms": 1},
                    "rationale": "words", "confidence": 0.4, "model_content": {"parts": [{"text": "words"}]}}
        return reply


def _gemini(client) -> BrowserComputerUseBackend:
    return BrowserComputerUseBackend(client=client, prompt_path=prompts_dir() / "browser_computer_use_prompt.txt")


def _data(parts: list[dict]) -> list[str]:
    return [p["inline_data"]["data"] for p in parts if "inline_data" in p]


async def test_gemini_sends_them_after_the_screenshot_and_does_not_store_them(tmp_path: Path) -> None:
    client = _Gemini()
    backend = _gemini(client)
    frame = _frame(tmp_path)
    backend.add_step_images(EXTRA, "run-1", frame.artifact_path)
    await backend.perceive(frame, _state())

    parts = client.sent[0][-1]["parts"]
    assert parts[-3] == {"text": LABEL}
    assert _data(parts)[1:] == [FRAME_B64, CLOSE_B64]
    stored = backend._conversations["run-1"].contents
    assert LABEL not in repr(stored) and FRAME_B64 not in repr(stored)

    second = _frame(tmp_path, "s2")  # pictures made for the first screenshot never go with another one
    await backend.perceive(second, _state())
    assert LABEL not in repr(client.sent[-1])


async def test_gemini_without_pictures_sends_the_stored_list(tmp_path: Path) -> None:
    client = _Gemini()
    backend = _gemini(client)
    frame = _frame(tmp_path)
    backend.add_step_images([], "run-1", frame.artifact_path)
    await backend.perceive(frame, _state())
    assert client.sent[0] is backend._conversations["run-1"].contents


async def test_gemini_stronger_retry_sends_them_too(tmp_path: Path) -> None:
    client = _TextFirstGemini()
    backend = _gemini(client)
    frame = _frame(tmp_path)
    backend.add_step_images(EXTRA, "run-1", frame.artifact_path)
    await backend.perceive(frame, _state())
    assert len(client.sent) == 2
    assert _data(client.sent[1][-1]["parts"])[1:] == [FRAME_B64, CLOSE_B64]
    assert FRAME_B64 not in repr(backend._conversations["run-1"].contents)


class _BlockedOnceGemini(_Gemini):
    async def generate_turn(self, *, contents: list[dict]) -> dict:
        reply = await super().generate_turn(contents=contents)
        if len(self.sent) == 1:
            raise GeminiPromptBlockedError("blocked", block_reason="SAFETY")
        return reply


async def test_gemini_blocked_retry_sends_them_too(tmp_path: Path) -> None:
    client = _BlockedOnceGemini()
    backend = _gemini(client)
    conversation = backend._conversations.setdefault("run-1", _ConversationState())
    for i in range(5):  # earlier screenshots, so the retry has something to drop
        conversation.contents.append({"role": "user", "parts": [{"text": "t"}, {"inline_data": {"data": f"s{i}"}}]})
        conversation.contents.append({"role": "model", "parts": [{"text": "ok"}]})
    frame = _frame(tmp_path)
    backend.add_step_images(EXTRA, "run-1", frame.artifact_path)
    await backend.perceive(frame, _state())

    assert len(client.sent) == 2
    retried = client.sent[1][-1]["parts"]
    assert {"text": LABEL} in retried
    assert _data(retried)[1:] == [FRAME_B64, CLOSE_B64]
    assert FRAME_B64 not in repr(backend._conversations["run-1"].contents)


async def test_release_run_drops_the_pictures(tmp_path: Path) -> None:
    backend = _gemini(_Gemini())
    backend.add_step_images(EXTRA, "run-1", "p.png")
    assert backend.step_images_for("run-1", "p.png") == EXTRA
    backend.release_run("run-1")
    assert backend.step_images_for("run-1", "p.png") == []


class _Claude:
    def __init__(self) -> None:
        self.sent: list[list[dict]] = []

    async def generate_turn(self, *, system: str, messages: list[dict]) -> dict:
        self.sent.append(list(messages))
        return {
            "content": [{"type": "tool_use", "id": f"t{len(self.sent)}", "name": "computer", "toolset_name": "computer",
                         "input": {"action": "screenshot"}}],
            "stop_reason": "tool_use",
            "usage": {},
        }

    def latest_usage(self):
        return None


async def test_claude_sends_them_and_does_not_store_them(tmp_path: Path) -> None:
    client = _Claude()
    backend = BrowserClaudeComputerUseBackend(
        client=client, prompt_path=prompts_dir() / "browser_claude_computer_use_prompt.txt"
    )
    for name in ("s1", "s2"):
        frame = _frame(tmp_path, name)
        backend.add_step_images(EXTRA, "run-1", frame.artifact_path)
        await backend.perceive(frame, _state())
        content = client.sent[-1][-1]["content"]
        assert content[-3] == {"type": "text", "text": LABEL}
        assert [b["source"]["data"] for b in content[-2:]] == [FRAME_B64, CLOSE_B64]
        assert [b["source"]["media_type"] for b in content[-2:]] == ["image/jpeg", "image/png"]
        assert LABEL not in repr(backend._conversations["run-1"].messages)
    assert repr(client.sent[-1]).count(LABEL) == 1  # the first step's pictures are not sent again

    await backend.perceive(_frame(tmp_path, "s3"), _state())
    assert LABEL not in repr(client.sent[-1])


class _ZoomingClaude(_Claude):
    zoom = True

    async def generate_turn(self, *, system: str, messages: list[dict]) -> dict:
        reply = await super().generate_turn(system=system, messages=messages)
        if len(self.sent) == 1:
            reply["content"][0].update(name="zoom", input={"region": [0, 0, 100, 100]})
        return reply


async def test_claude_keeps_them_on_the_screenshots_message_while_it_zooms(tmp_path: Path) -> None:
    client = _ZoomingClaude()
    backend = BrowserClaudeComputerUseBackend(
        client=client, prompt_path=prompts_dir() / "browser_claude_computer_use_prompt.txt"
    )
    frame = _frame(tmp_path)
    backend.add_step_images(EXTRA, "run-1", frame.artifact_path)
    await backend.perceive(frame, _state())

    assert len(client.sent) == 2
    first, _, zoomed = client.sent[1]
    assert first["content"][-3] == {"type": "text", "text": LABEL}
    assert LABEL not in repr(zoomed)


class _Chat:
    def __init__(self) -> None:
        self.requests: list[list[dict]] = []

    async def chat(self, messages: list[dict], *, tools) -> dict:
        self.requests.append(messages)
        return {"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]}

    def latest_usage(self):
        return None


async def test_model_adapter_sends_them_and_does_not_replay_them(tmp_path: Path) -> None:
    client = _Chat()
    backend = ModelAdapterBackend(
        profile=ModelProfile(name="q", adapter="openai_compat", model="m", coords="relative_1000", history_screens=2),
        client=client,
        environment="browser",
        task_prompt_path=prompts_dir() / "model_adapter_task_prompt.txt",
    )
    frame = _frame(tmp_path)
    backend.add_step_images(EXTRA, "run-1", frame.artifact_path)
    await backend.perceive(frame, _state())
    content = client.requests[0][-1]["content"]
    assert content[0]["type"] == "image_url"
    assert content[-3] == {"type": "text", "text": LABEL}
    assert [part["image_url"]["url"] for part in content[-2:]] == [
        f"data:image/jpeg;base64,{FRAME_B64}", f"data:image/png;base64,{CLOSE_B64}",
    ]
    await backend.perceive(_frame(tmp_path, "s2"), _state())
    assert LABEL not in repr(client.requests[1])


class _Responses:
    def __init__(self) -> None:
        self.requests: list[dict] = []

    async def create(self, **kwargs) -> dict:
        self.requests.append(kwargs)
        call = {"type": "computer_call", "call_id": f"c{len(self.requests)}", "actions": [{"type": "screenshot"}],
                "pending_safety_checks": []}
        return {"id": f"r{len(self.requests)}", "output": [call], "usage": {}}

    def latest_usage(self):
        return None


async def test_openai_native_sends_them_on_the_first_and_on_later_turns(tmp_path: Path) -> None:
    client = _Responses()
    backend = OpenAIComputerUseBackend(
        profile=ModelProfile(name="o", adapter="openai_native", model="m", coords="pixels"),
        client=client,
        environment="browser",
        task_prompt_path=prompts_dir() / "model_adapter_task_prompt.txt",
    )
    for name in ("s1", "s2"):
        frame = _frame(tmp_path, name)
        backend.add_step_images(EXTRA, "run-1", frame.artifact_path)
        await backend.perceive(frame, _state())
        last = client.requests[-1]["input_items"][-1]
        assert last["role"] == "user"
        assert last["content"][-3] == {"type": "input_text", "text": LABEL}
        assert [part["image_url"] for part in last["content"][-2:]] == [
            f"data:image/jpeg;base64,{FRAME_B64}", f"data:image/png;base64,{CLOSE_B64}",
        ]
    assert client.requests[1]["input_items"][0]["type"] == "computer_call_output"
    await backend.perceive(_frame(tmp_path, "s3"), _state())
    assert LABEL not in repr(client.requests[2])


@pytest.mark.parametrize("value,expected", [(None, False), ("true", True)])
def test_the_flag_defaults_off(monkeypatch: pytest.MonkeyPatch, value: str | None, expected: bool) -> None:
    from operon.core.settings import Settings

    assert Settings.from_env({"OPERON_SMART_CAPTURE": value} if value else {}).smart_capture is expected
