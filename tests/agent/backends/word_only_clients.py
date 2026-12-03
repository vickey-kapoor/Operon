"""Small scripted clients shared by the word-only backend and loop tests."""

from __future__ import annotations

from typing import Any


class GeminiClient:
    def __init__(self, reply: dict[str, Any]) -> None:
        self.reply = reply

    async def generate_turn(self, *, contents: list[dict[str, Any]]) -> dict[str, Any]:
        return self.reply

    async def run_step(self, *, prompt: str, screenshot_path: str) -> dict[str, Any]:
        return self.reply

    def build_function_response_content(
        self,
        *,
        function_name: str,
        screenshot_path: str,
        current_url: str | None,
        error: str | None = None,
    ) -> dict[str, Any]:
        return {"role": "user", "parts": []}


class ClaudeClient:
    def __init__(self, reply: dict[str, Any]) -> None:
        self.reply = reply

    async def generate_turn(self, *, system: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
        return self.reply

    def latest_usage(self) -> None:
        return None


class ResponsesClient:
    def __init__(self, reply: dict[str, Any]) -> None:
        self.reply = reply

    async def create(self, **kwargs: Any) -> dict[str, Any]:
        return self.reply

    def latest_usage(self) -> None:
        return None


def gemini_text_reply(*texts: str, finish: str | None = "STOP") -> dict[str, Any]:
    summary = " ".join(texts).strip() or "Computer Use step evaluated."
    raw_candidate: dict[str, Any] = {"text_parts": list(texts), "had_function_call": False}
    if finish is not None:
        raw_candidate["finish_reason"] = finish
    return {
        "perception": {"summary": summary, "page_hint": "unknown", "visible_elements": [], "confidence": 0.5},
        "action": {"action_type": "wait", "wait_ms": 1000},
        "rationale": summary,
        "confidence": 0.4,
        "active_subgoal": "gather more browser context",
        "model_content": {"parts": [{"text": text} for text in texts]},
        "raw_candidate": raw_candidate,
    }


def claude_reply(*blocks: dict[str, Any], stop_reason: str = "end_turn") -> dict[str, Any]:
    return {
        "content": list(blocks),
        "stop_reason": stop_reason,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }


def claude_text_reply(text: str) -> dict[str, Any]:
    return claude_reply({"type": "text", "text": text})


def responses_reply(*items: dict[str, Any], status: str | None = "completed") -> dict[str, Any]:
    reply: dict[str, Any] = {
        "id": "resp_1",
        "output": list(items),
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }
    if status is not None:
        reply["status"] = status
    return reply


def responses_text_reply(text: str) -> dict[str, Any]:
    return responses_reply(
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}
    )
