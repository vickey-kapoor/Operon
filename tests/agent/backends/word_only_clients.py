"""Small scripted clients shared by the word-only backend and loop tests."""

from __future__ import annotations


class GeminiClient:
    def __init__(self, reply: dict) -> None:
        self.reply = reply

    async def generate_turn(self, *, contents: list[dict]) -> dict:
        return self.reply

    async def run_step(self, *, prompt: str, screenshot_path: str) -> dict:
        return self.reply

    def build_function_response_content(self, *, function_name, screenshot_path, current_url, error=None) -> dict:
        return {"role": "user", "parts": []}


class ClaudeClient:
    def __init__(self, reply: dict) -> None:
        self.reply = reply

    async def generate_turn(self, *, system: str, messages: list[dict]) -> dict:
        return self.reply

    def latest_usage(self):
        return None


class ResponsesClient:
    def __init__(self, reply: dict) -> None:
        self.reply = reply

    async def create(self, **kwargs) -> dict:
        return self.reply

    def latest_usage(self):
        return None


def gemini_text_reply(text: str) -> dict:
    return {
        "perception": {"summary": text, "page_hint": "unknown", "visible_elements": [], "confidence": 0.5},
        "action": {"action_type": "wait", "wait_ms": 1000},
        "rationale": text,
        "confidence": 0.4,
        "active_subgoal": "gather more browser context",
        "model_content": {"parts": [{"text": text}]},
        "raw_candidate": {"text_parts": [text], "had_function_call": False, "finish_reason": "STOP"},
    }


def claude_text_reply(text: str) -> dict:
    return {
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }


def responses_text_reply(text: str) -> dict:
    return {
        "id": "resp_1",
        "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        "status": "completed",
    }
