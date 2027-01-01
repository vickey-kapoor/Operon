"""Anthropic client for planner-only text generation."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable, Iterable
from typing import Any

import httpx

from operon.clients.errors import ModelClientError, anthropic_error_code, shown_text
from operon.clients.lost_calls import (
    TIMEOUT_STATUSES,
    estimated_input,
    never_sent,
    worst_case_usd,
)
from operon.clients.retry import RetrySchedule, pause
from operon.core.model_calls import ModelCallAttempt, Outcome, status_outcome
from operon.core.settings import get_settings
from operon.models.catalog import catalog
from operon.models.usage import (
    _ANTHROPIC_CACHE_WRITE_MULTIPLIER,
    ModelUsage,
    estimate_usage_cost,
    price_date,
)

logger = logging.getLogger(__name__)


class AnthropicClientError(ModelClientError):
    """Raised when Anthropic requests or responses are invalid."""


# Models where thinking can't be turned off: omit ``thinking`` and keep effort low.
_THINKING_ALWAYS_ON = ("claude-opus-5-5", "claude-fable-", "claude-mythos-")
# Claude 5.6: thinking is always on too, and a request that changes anything before a replayed thinking block is
# refused with a 400 (KAN-539).
_CLAUDE_5_6 = re.compile(r"claude-(?:opus|sonnet)-5-6(?!\d)")  # a dated id matches, "5-60" does not


def history_is_append_only(model: str) -> bool:
    """Whether ``model`` refuses a request whose earlier turns, system prompt or tools differ from the one before."""
    return bool(_CLAUDE_5_6.search((model or "").lower()))


def thinking_off_fields(model: str) -> dict[str, Any]:
    """Request fields that turn thinking off (or as low as it goes) for ``model``.

    Claude Sonnet 5.5 rejects ``{"type": "disabled"}`` with a 400 and takes
    ``{"type": "between_tools"}`` instead; Opus 5.5, Fable, Mythos and both 5.6 models
    reject any way of turning it off, so they get low effort. Older models keep ``disabled``."""
    name = (model or "").lower()
    if "claude-sonnet-5-5" in name:
        return {"thinking": {"type": "between_tools"}}
    if history_is_append_only(name) or any(prefix in name for prefix in _THINKING_ALWAYS_ON):
        return {"output_config": {"effort": "low"}}
    return {"thinking": {"type": "disabled"}}


class AnthropicHttpClient:
    """Async HTTP client for Anthropic Messages API."""

    fallbacks = False  # whether a request asks Anthropic to pass a declined one on to a second model

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "claude-sonnet-5",
        api_base_url: str | None = None,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        retry_backoff_seconds: float = 1.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.api_base_url = api_base_url or get_settings().anthropic_api_base_url
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, max_retries)
        self.retry_backoff_seconds = max(0.0, retry_backoff_seconds)
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._last_usage: ModelUsage | None = None
        self._attempts: list[dict[str, Any]] = []

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout_seconds, connect=10.0),
                limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
                http2=True,
                transport=self._transport,
            )
        return self._client

    async def generate_policy(self, prompt: str) -> str:
        return await self._post_message(
            payload={
                "model": self.model,
                "max_tokens": 4096,
                # No temperature (Opus 4.7+ and Sonnet 5+ reject one); thinking off
                # where the model allows it (see thinking_off_fields).
                **thinking_off_fields(self.model),
                "messages": [{"role": "user", "content": prompt}],
            },
            request_kind="text",
        )

    async def generate_judgement(
        self,
        prompt: str,
        *,
        image_data: str,
        media_type: str,
        effort: str | None = "low",
        max_tokens: int = 4096,
        earlier_images: list[tuple[str, str]] | None = None,
    ) -> str:
        """One text answer about one screenshot, for models that only take adaptive
        thinking (Opus 4.7+, Sonnet 5+): no ``thinking`` setting, effort instead.

        ``earlier_images`` (``(data, media_type)`` pairs, oldest first) go before the
        main image, for a question that needs what happened earlier too."""
        earlier = [
            {"type": "image", "source": {"type": "base64", "media_type": kind, "data": data}}
            for data, kind in earlier_images or []
        ]
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        *earlier,
                        {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": image_data}},
                    ],
                }
            ],
        }
        if effort:
            payload["output_config"] = {"effort": effort}
        return await self._post_message(payload=payload, request_kind="image")

    def latest_usage(self) -> ModelUsage | None:
        """Everything the last request is known to have spent, also when it failed."""
        return self._last_usage

    def latest_attempts(self) -> list[dict[str, Any]]:
        """The attempts of the last request that gave no answer, and an answer that came with no usage."""
        return [dict(a) for a in self._attempts]

    async def _post_message(self, payload: dict[str, Any], *, request_kind: str) -> str:
        return _extract_text(await self._post_json(payload, request_kind=request_kind))

    async def _post_json(
        self,
        payload: dict[str, Any],
        *,
        request_kind: str,
        extra_headers: dict[str, str] | None = None,
        before_retry: Callable[[], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        """``before_retry`` is awaited after every attempt that will be asked again, with ``latest_usage`` and
        ``latest_attempts`` holding what is known so far, so a killed process keeps it."""
        # A failed request must not leave the previous call's usage to be counted again.
        self._last_usage = None
        self._attempts = []
        api_key = self.api_key or get_settings().anthropic_api_key
        if not api_key:
            raise AnthropicClientError("ANTHROPIC_API_KEY is not configured.")

        payload_bytes = json.dumps(payload).encode("utf-8")
        # Read here so the ``finally`` below cannot raise over a real error. Anthropic refuses a request without it.
        max_output_tokens = payload.get("max_tokens", 0)
        client = await self._get_client()
        schedule = RetrySchedule(max_retries=self.max_retries, backoff_seconds=self.retry_backoff_seconds)
        last_error: AnthropicClientError | None = None
        billed: ModelUsage | None = None  # the record of the reply, once one is served

        attempt = 0
        try:
            while True:
                attempt += 1
                call = ModelCallAttempt("anthropic", self.model, attempt)
                noted = False

                def note(reason: str, outcome: str, log: Outcome, status: int | None, delay: float | None = None) -> None:
                    # Fixed words only: never the request, the key or anything the provider wrote.
                    nonlocal noted
                    noted = True
                    self._attempts.append({"at": call.at, "attempt": attempt, "waited_s": call.seconds(),
                                           "reason": reason, "outcome": outcome})
                    call.record(log, status=status, wait_s=delay)

                try:
                    response = await client.post(
                        self.api_base_url,
                        content=payload_bytes,
                        headers={
                            "Content-Type": "application/json",
                            "x-api-key": api_key,
                            "anthropic-version": "2023-06-01",
                            **(extra_headers or {}),
                        },
                    )
                    if response.status_code != 200:
                        detail = response.text
                        retryable = response.status_code in {408, 429} or 500 <= response.status_code < 600
                        last_error = AnthropicClientError(
                            f"Anthropic HTTP error {response.status_code}: {shown_text(detail)}",
                            status=response.status_code,
                            error_code=anthropic_error_code(detail),
                        )
                        delay = (
                            schedule.next_delay(
                                status=response.status_code, retry_after=response.headers.get("retry-after")
                            )
                            if retryable
                            else None
                        )
                        note(f"HTTP {response.status_code}",
                             "lost" if response.status_code in TIMEOUT_STATUSES else "refused",
                             status_outcome(response.status_code), response.status_code, delay)
                        if delay is None:
                            raise last_error
                        logger.warning("Retrying Anthropic request after http %s in %.1fs.", response.status_code, delay)
                    else:
                        try:
                            response_payload = response.json()
                        except ValueError as exc:
                            note("unreadable reply", "lost", "unusable", 200)
                            raise AnthropicClientError(
                                f"Anthropic reply is not JSON: {shown_text(response.text)}", status=200
                            ) from exc
                        if not isinstance(response_payload, dict):
                            note("no output", "lost", "unusable", 200)
                            raise AnthropicClientError("Anthropic response missing content list.", status=200)
                        call.record(_reply_outcome(response_payload, request_kind), status=200)
                        billed = _extract_usage(payload=response_payload, model=self.model, request_kind=request_kind)
                        if billed is None or billed.input_tokens is None or billed.output_tokens is None:
                            # The answer is used; what it cost is unknown, so it counts as lost.
                            note("no usage", "no usage", "ok", 200)
                            billed = billed or ModelUsage(
                                provider="anthropic", model=self.model, request_kind=request_kind,
                                answered_by=_answered_by(response_payload, self.model))
                        return response_payload
                except httpx.TimeoutException as exc:
                    last_error = AnthropicClientError(
                        f"Anthropic request timed out after {self.timeout_seconds} seconds.",
                        timed_out=True,
                    )
                    delay = schedule.next_delay()
                    note(type(exc).__name__, "refused" if never_sent(exc) else "lost", "timeout", None, delay)
                    if delay is None:
                        raise last_error from exc
                    logger.warning("Retrying Anthropic request after timeout in %.1fs.", delay)
                except httpx.TransportError as exc:
                    last_error = AnthropicClientError(
                        f"Anthropic connection failed: {shown_text(str(exc))}", not_connected=True
                    )
                    delay = schedule.next_delay()
                    note(type(exc).__name__, "refused" if never_sent(exc) else "lost", "connection",
                         None, delay)
                    if delay is None:
                        raise last_error from exc
                    logger.warning("Retrying Anthropic request after connection error in %.1fs.", delay)
                except BaseException as exc:  # a cancel, or an error nothing above names
                    if not noted:  # the request may have been sent
                        note(type(exc).__name__, "lost",
                             "cancelled" if isinstance(exc, asyncio.CancelledError) else "connection", None)
                    raise

                if before_retry is not None:
                    self._last_usage = self._spent(billed, payload, request_kind, max_output_tokens)
                    try:
                        await before_retry()
                    except Exception:  # keeping the record must never break the model call
                        logger.warning("what the Anthropic call has spent so far could not be saved", exc_info=True)
                await pause(delay)
        finally:
            self._last_usage = self._spent(billed, payload, request_kind, max_output_tokens)

    def _spent(
        self, billed: ModelUsage | None, payload: dict[str, Any], request_kind: str, max_output_tokens: int
    ) -> ModelUsage | None:
        """One record of the reported usage and the lost calls; None when nothing was served."""
        # A "lost" attempt has no record in ``billed``; a "no usage" one has, so its request is counted already.
        unrecorded = sum(a["outcome"] == "lost" for a in self._attempts)
        lost = unrecorded + sum(a["outcome"] == "no usage" for a in self._attempts)
        if billed is None and not lost:
            return None
        if billed is None:
            total = ModelUsage(provider="anthropic", model=self.model, request_kind=request_kind,
                               request_count=unrecorded)
        else:
            total = billed.model_copy(update={"request_count": billed.request_count + unrecorded})
        most = None
        if lost:
            # A reply to this same request says its input exactly; without one it is the estimate of what it sends.
            if billed is None or billed.input_tokens is None:
                input_tokens = estimated_input(payload)
            else:
                input_tokens = (billed.input_tokens + (billed.cache_read_input_tokens or 0)
                                + (billed.cache_creation_input_tokens or 0))
            # With the pass-on, the model asked may decline (billed) and a second one run the request again.
            tries = [_priced_model(self.model), *(_fallback_models(self.model) if self.fallbacks else ())]
            most = 0.0
            for model in tries:
                prices = catalog().price("anthropic", model, price_date(), input_tokens)
                assert prices is not None  # both helpers name priced models only
                most += worst_case_usd(lost, input_tokens=input_tokens, max_output_tokens=max_output_tokens,
                                       input_per_mtok=prices[0],
                                       cache_write_per_mtok=prices[0] * _ANTHROPIC_CACHE_WRITE_MULTIPLIER,
                                       output_per_mtok=prices[1])
        return total.model_copy(update={"lost_calls": lost, "lost_call_max_usd": most})


def _reply_outcome(response_payload: Any, request_kind: str) -> Outcome:
    """Whether a reply can be used: a computer use turn needs a content list, any other request a text."""
    if not isinstance(response_payload, dict):
        return "unusable"
    if response_payload.get("stop_reason") == "refusal":
        return "refused"
    if response_payload.get("stop_reason") == "schema_enforcement_failed":
        return "unusable"  # KAN-539: a tool call missed its strict schema, so the whole reply is discarded
    if request_kind == "computer_use":
        return "ok" if isinstance(response_payload.get("content"), list) else "unusable"
    try:
        _extract_text(response_payload)
    except (AnthropicClientError, AttributeError, TypeError):
        return "unusable"
    return "ok"


def _extract_text(response_payload: dict[str, Any]) -> str:
    content = response_payload.get("content")
    if not isinstance(content, list):
        raise AnthropicClientError("Anthropic response missing content list.", status=200)

    text_parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            text = block.get("text")
            if isinstance(text, str):
                text_parts.append(text)

    combined = "".join(text_parts).strip()
    if not combined:
        raise AnthropicClientError("Anthropic response did not contain text content.", status=200)
    return combined


def _undated(model: str) -> str:
    """The model id, lower-cased and without a snapshot date."""
    return re.sub(r"-\d{8}$", "", model.strip().lower())


def _answered_by(payload: dict[str, Any], model: str) -> dict[str, int] | None:
    """``ModelUsage.answered_by`` for one reply to a request for ``model``: None when that model answered."""
    answered = payload.get("model")
    if not isinstance(answered, str) or not answered or _undated(answered) == _undated(model):
        return None
    return {_undated(answered): 1}


def _priced_model(model: str) -> str:
    """The catalog id whose price ``model`` bills at. An id with no price, after dropping a snapshot date, counts at
    the dearest priced Claude model, so a spending limit never counts it as free."""
    name = model.strip().lower()
    cat = catalog()
    for candidate in (name, _undated(name)):
        if cat.price("anthropic", candidate, price_date()) is not None:
            return candidate
    logger.warning("no price for Claude model %r: it is counted at the dearest priced Claude model", model)
    return _dearest(cat.anthropic_prices)


def _dearest(models: Iterable[str]) -> str:
    return max(models, key=lambda m: sum(catalog().anthropic_prices[m][:2]))


def _fallback_models(model: str) -> tuple[str, ...]:
    """The second model a pass-on request for ``model`` may also run and bill: the dearest it permits, or none."""
    name = _undated(model)
    permitted = catalog().anthropic_fallbacks.get(name)
    if permitted is not None and not permitted:
        return ()
    if permitted is None:
        return (_dearest(catalog().anthropic_prices),)
    return (_dearest([_priced_model(m) for m in permitted]),)  # priced as its answer would be


def _extract_usage(*, payload: dict[str, Any], model: str, request_kind: str) -> ModelUsage | None:
    """What one reply to a request for ``model`` cost. After a server-side fallback the top-level usage covers only
    the model that answered, so every entry of ``usage.iterations`` is priced, each at its own model's price."""
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return None
    answered = payload.get("model")
    answered = answered if isinstance(answered, str) and answered else model
    iterations = usage.get("iterations")
    entries = [
        entry for entry in (iterations if isinstance(iterations, list) else [])
        if isinstance(entry, dict)
        and (_as_int(entry.get("input_tokens")) is not None or _as_int(entry.get("output_tokens")) is not None)
    ]
    counts: dict[str, int | None] = dict.fromkeys(
        ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    )
    costs: dict[str, float | None] = dict.fromkeys(("input_cost_usd", "output_cost_usd", "estimated_cost_usd"))
    for entry in entries or [usage]:
        own = {name: _as_int(entry.get(name)) for name in counts}
        for name, value in own.items():
            if value is not None:
                counts[name] = (counts[name] or 0) + value
        # An earlier "message" entry is the model asked declining; the last one made the reply.
        asked = model if entries and entry.get("type") == "message" and entry is not entries[-1] else answered
        by = entry.get("model") if entries else answered
        priced = estimate_usage_cost(
            provider="anthropic",
            model=_priced_model(by if isinstance(by, str) and by else asked),
            input_tokens=own["input_tokens"],
            output_tokens=own["output_tokens"],
            cache_creation_input_tokens=own["cache_creation_input_tokens"],
            cache_read_input_tokens=own["cache_read_input_tokens"],
        )
        for name, cost in zip(costs, priced, strict=True):
            if cost is not None:
                costs[name] = round((costs[name] or 0.0) + cost, 8)
    total_tokens = None
    if counts["input_tokens"] is not None or counts["output_tokens"] is not None:
        total_tokens = (counts["input_tokens"] or 0) + (counts["output_tokens"] or 0)
    record = ModelUsage(provider="anthropic", model=model, request_kind=request_kind, total_tokens=total_tokens)
    return record.model_copy(update={**counts, **costs, "answered_by": _answered_by(payload, model)})


def _as_int(value: Any) -> int | None:
    return value if isinstance(value, int) and value >= 0 else None
