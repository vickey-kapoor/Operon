"""What OpenAI's Chat Completions refuses for GPT-6 Luna, for the stand-ins the Online-Mind2Web grader tests use (KAN-508).

A stand-in that accepts every setting let the first paid run fail on ``max_tokens`` (Actions run 51585437490, whose
error text is copied here). Rules read on 2026-12-24 from https://developers.openai.com/api/docs/guides/latest-model:
with a reasoning effort other than ``none`` (Luna's default is ``medium``) ``temperature``, ``top_p``, ``logprobs`` and
``top_logprobs`` must not be sent. Thinking counts against ``max_completion_tokens``, so a small limit gives an empty
answer with status 200; ``THINKING_TOKENS`` is this stand-in's own number, not OpenAI's.

Only the standard library: a test also copies this file next to a fake grader.
"""

from __future__ import annotations

from typing import Any

THINKING_TOKENS = 4000


def refusal(body: dict[str, Any]) -> dict[str, Any] | None:
    """The ``error`` object of the 400 that GPT-6 gives this request, or None when it accepts it."""
    if not str(body.get("model", "")).startswith("gpt-6"):
        return None
    message = param = ""
    if body.get("max_tokens") is not None:
        param = "max_tokens"
        message = ("Unsupported parameter: 'max_tokens' is not supported with this model. "
                   "Use 'max_completion_tokens' instead.")
    elif body.get("reasoning_effort", "medium") != "none":
        for param in ("temperature", "top_p", "logprobs", "top_logprobs"):
            if body.get(param) is not None:
                message = f"Unsupported parameter: '{param}' is not supported with this model."
                break
    if not message:
        return None
    return {"message": message, "type": "invalid_request_error", "param": param, "code": "unsupported_parameter"}


def answer(body: dict[str, Any], text: str) -> tuple[str, str]:
    """``(content, finish_reason)``: empty and ``length`` when the thinking uses up the whole limit."""
    limit = body.get("max_completion_tokens")
    if str(body.get("model", "")).startswith("gpt-6") and limit is not None and limit <= THINKING_TOKENS:
        return "", "length"
    return text, "stop"
