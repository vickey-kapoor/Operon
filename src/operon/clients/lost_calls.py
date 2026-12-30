"""KAN-626: the one rule for what a model call that returned no usage can have cost, for every client that counts them.

A call that may have reached the provider and came back without its usage is "lost". Spending limits reserve the most
it can have cost (``ModelUsage.lost_call_max_usd``): a full-length answer, and its input at the dearer input rate.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import h11
import httpx

from operon.models.usage import ModelProvider, ModelUsage

# A timeout answered by a status: the request may have been served and billed. Other error statuses were refused.
TIMEOUT_STATUSES = frozenset({408, 504})
# A failure that shows the request never reached the provider. Any other may have been served and billed.
NEVER_SENT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout, httpx.ProxyError, httpx.UnsupportedProtocol)
# For a lost call with no input count known: characters a token, and tokens allowed for each screenshot (well over
# what one costs). The request's text and screenshots only: history the server holds is not in it.
_CHARS_PER_TOKEN, _TOKENS_PER_IMAGE = 4, 5_000
_IMAGE_KEYS = ("image_url", "inline_data", "inlineData")


def never_sent(exc: Exception) -> bool:
    """Whether a transport error says for certain that the request never left this machine."""
    if isinstance(exc, NEVER_SENT):
        return True
    # A header h11 refuses (a key with a newline) is refused before a byte is written. h2 raises the same httpx class
    # after sending too, so only h11's own error counts.
    cause = exc.__cause__ if isinstance(exc, httpx.LocalProtocolError) else None
    while cause is not None:
        if isinstance(cause, h11.LocalProtocolError):
            return True
        cause = cause.__cause__ or cause.__context__
    return False


def estimated_input(payload: dict[str, Any]) -> int:
    """A safe guess of a request's input tokens, from its own text and screenshots."""
    images = 0

    def text_only(value: Any) -> Any:
        nonlocal images
        if isinstance(value, dict):
            if value.get("type") == "image":  # Anthropic's image block
                images += 1
                return {}
            images += any(k in value for k in _IMAGE_KEYS)  # OpenAI's and Gemini's
            return {k: text_only(v) for k, v in value.items() if k not in _IMAGE_KEYS}
        return [text_only(v) for v in value] if isinstance(value, list) else value

    text = json.dumps(text_only(payload), default=str)
    return len(text) // _CHARS_PER_TOKEN + images * _TOKENS_PER_IMAGE


def worst_case_usd(
    lost: int,
    *,
    input_tokens: int,
    max_output_tokens: int,
    input_per_mtok: float,
    cache_write_per_mtok: float | None,
    output_per_mtok: float,
) -> float:
    """The most ``lost`` calls can have cost, each one a full-length answer to this input."""
    rate = max(input_per_mtok, cache_write_per_mtok or 0.0)
    return round(lost * (max_output_tokens * output_per_mtok + input_tokens * rate) / 1_000_000, 8)


def spent_record(
    billed: ModelUsage | None,
    *,
    unrecorded: int,
    lost: int,
    provider: ModelProvider,
    model: str,
    request_kind: str,
    payload: dict[str, Any],
    max_output_tokens: int,
    prices: Callable[[int], tuple[float, float] | None],
) -> ModelUsage | None:
    """One record of a request's reported usage and its lost calls; None when nothing was served or lost.

    ``billed`` is the served reply's record, ``unrecorded`` the lost attempts it does not hold, ``lost`` all the lost
    ones. ``prices`` gives (input, output) per million tokens for an input size, or None for an unpriced model.
    """
    if billed is None and not lost:
        return None
    if billed is None:
        total = ModelUsage(provider=provider, model=model, request_kind=request_kind, request_count=unrecorded)
    else:
        total = billed.model_copy(update={"request_count": billed.request_count + unrecorded})
    most = None
    if lost:
        # A reply to this same request says its input exactly; without one it is the estimate of what it sends.
        input_tokens = billed.input_tokens if billed is not None else None
        if input_tokens is None:
            input_tokens = estimated_input(payload)
        if (rates := prices(input_tokens)) is not None:
            most = worst_case_usd(lost, input_tokens=input_tokens, max_output_tokens=max_output_tokens,
                                  input_per_mtok=rates[0], cache_write_per_mtok=None, output_per_mtok=rates[1])
    return total.model_copy(update={"lost_calls": lost, "lost_call_max_usd": most})
