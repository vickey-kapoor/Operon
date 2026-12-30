"""Client for OpenAI's Responses API with the ``computer`` tool."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from operon.agent.backends.model_adapter.registry import ModelProfile
from operon.agent.backends.model_adapter.transports.openai_compat import (
    ModelTransportError,
)
from operon.clients.errors import openai_error_code
from operon.clients.retry import RetrySchedule, pause
from operon.core.model_calls import ModelCallAttempt, Outcome, status_outcome
from operon.core.secret_text import mask_then_cut
from operon.core.settings import get_settings
from operon.models.usage import ModelUsage, merge_usage

_RETRY_STATUSES = frozenset({408, 409, 429, 500, 502, 503, 504})
_DEFAULT_URL = "https://api.openai.com/v1/responses"
# KAN-543: the most one answer may use, reasoning and visible text together. The longest of 3,498 saved answers was
# 13,746 tokens. Without it a runaway answer outlasted the timeout, was asked again and was billed with no record.
MAX_OUTPUT_TOKENS = 25_000
# A timeout answered by a status: the request may have been served and billed. Other error statuses were refused.
_TIMEOUT_STATUSES = frozenset({408, 504})
# For a lost call with no input count known: characters a token, and tokens allowed for each screenshot (well over
# what one costs). The request's text and screenshots only: history the server holds is not in it.
_CHARS_PER_TOKEN, _TOKENS_PER_IMAGE = 4, 5_000
_MAX_CHAIN_IDS = 256  # answers kept for the next turn's estimate; abandoned chains must not pile up
# A failure that shows the request never reached OpenAI. Any other may have been served and billed.
_NEVER_SENT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout, httpx.ProxyError, httpx.UnsupportedProtocol)

logger = logging.getLogger(__name__)


def _complete(usage: ModelUsage | None) -> bool:
    """Whether a reply's usage holds both counts; without them what it cost is unknown (the call counts as lost)."""
    return usage is not None and usage.input_tokens is not None and usage.output_tokens is not None


def _estimated_input(payload: dict[str, Any]) -> int:
    """A safe guess of a request's input tokens, from its own text and screenshots."""
    images = 0

    def text_only(value: Any) -> Any:
        nonlocal images
        if isinstance(value, dict):
            images += "image_url" in value
            return {k: text_only(v) for k, v in value.items() if k != "image_url"}
        return [text_only(v) for v in value] if isinstance(value, list) else value

    text = json.dumps(text_only(payload), default=str)
    return len(text) // _CHARS_PER_TOKEN + images * _TOKENS_PER_IMAGE


class OpenAIResponsesClient:
    def __init__(
        self,
        profile: ModelProfile,
        *,
        timeout_seconds: float = 180.0,
        max_retries: int = 2,
        retry_backoff_seconds: float = 2.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.profile = profile
        self.url = (get_settings().openai_api_base_url or _DEFAULT_URL).rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, max_retries)
        self.retry_backoff_seconds = max(0.0, retry_backoff_seconds)
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._last_usage: ModelUsage | None = None
        self._attempts: list[dict[str, Any]] = []
        # What each answer's chain holds, by its response id (one client serves every run of its backend):
        # (input tokens, output tokens with reasoning; None when the reply did not say).
        self._chain: dict[str, tuple[int, int | None]] = {}
        self._sent_input_estimate = 0

    def latest_usage(self) -> ModelUsage | None:
        """Everything the last ``create`` is known to have spent, also when it failed."""
        return self._last_usage

    def latest_attempts(self) -> list[dict[str, Any]]:
        """The attempts of the last ``create`` that gave no answer, and an answer that came with no usage."""
        return [dict(a) for a in self._attempts]

    async def create(
        self,
        *,
        input_items: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        previous_response_id: str | None,
        instructions: str | None = None,
        before_retry: Callable[[], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        """``before_retry`` is awaited after every attempt that will be asked again, with ``latest_usage`` and
        ``latest_attempts`` holding what is known so far, so a killed process keeps it."""
        self._last_usage = None
        self._attempts = []
        api_key = (get_settings().openai_api_key or "").strip()
        if not api_key:
            raise ModelTransportError("OPENAI_API_KEY is not set")
        payload: dict[str, Any] = {"model": self.profile.model, "tools": tools, "input": input_items,
                                   "max_output_tokens": MAX_OUTPUT_TOKENS}
        if previous_response_id:
            payload["previous_response_id"] = previous_response_id
        if instructions:
            payload["instructions"] = instructions
        if self.profile.effort:
            payload["reasoning"] = {"effort": self.profile.effort}
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout_seconds, connect=10.0), transport=self._transport
            )
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        # A chained request also sends what the server holds: the last input and the whole last answer.
        history = 0
        if previous_response_id:
            held, answered = self._chain.get(previous_response_id, (0, None))
            history = held + (MAX_OUTPUT_TOKENS if answered is None else answered)
        self._sent_input_estimate = history + _estimated_input(payload)
        billed: list[ModelUsage] = []  # the usage of every reply that reported one

        async def save() -> None:
            if before_retry is None:
                return
            self._last_usage = self._spent(billed)
            try:
                await before_retry()
            except Exception:  # keeping the record must never break the model call
                logger.warning("what the OpenAI call has spent so far could not be saved", exc_info=True)

        try:
            body = await self._send(payload, headers, billed, save)
            if previous_response_id:
                self._chain.pop(previous_response_id, None)
            return body
        finally:
            self._last_usage = self._spent(billed)

    async def _send(self, payload: dict[str, Any], headers: dict[str, str], billed: list[ModelUsage],
                    save: Callable[[], Awaitable[None]]) -> dict[str, Any]:
        assert self._client is not None
        schedule = RetrySchedule(max_retries=self.max_retries, backoff_seconds=self.retry_backoff_seconds)
        attempt = 0
        while True:
            attempt += 1
            call = ModelCallAttempt("openai", self.profile.model, attempt)

            def note(reason: str, outcome: str, log: Outcome, status: int | None, delay: float | None = None) -> None:
                # Fixed words only: never the request, the key or anything the provider wrote.
                self._attempts.append({"at": call.at, "attempt": attempt, "waited_s": call.seconds(),
                                       "reason": reason, "outcome": outcome})
                call.record(log, status=status, wait_s=delay)

            try:
                response = await self._client.post(self.url, json=payload, headers=headers)
            except asyncio.CancelledError:
                note("CancelledError", "lost", "cancelled", None)
                raise
            except httpx.HTTPError as exc:
                delay = schedule.next_delay()
                kind: Outcome = "timeout" if isinstance(exc, httpx.TimeoutException) else "connection"
                note(type(exc).__name__, "refused" if isinstance(exc, _NEVER_SENT) else "lost", kind, None, delay)
                if delay is not None:
                    words = "timeout" if kind == "timeout" else "connection error"
                    logger.warning("Retrying OpenAI request after %s in %.1fs.", words, delay)
                    await save()
                    await pause(delay)
                    continue
                raise ModelTransportError(
                    f"OpenAI request failed: {exc}",
                    timed_out=kind == "timeout",
                    not_connected=kind == "connection" and isinstance(exc, httpx.TransportError),
                ) from exc
            except Exception as exc:
                call.failed(exc)
                raise
            if response.status_code >= 400:
                delay = None
                if response.status_code in _RETRY_STATUSES:
                    delay = schedule.next_delay(
                        status=response.status_code, retry_after=response.headers.get("retry-after")
                    )
                note(f"HTTP {response.status_code}",
                     "lost" if response.status_code in _TIMEOUT_STATUSES else "refused",
                     status_outcome(response.status_code), response.status_code, delay)
                if delay is not None:
                    logger.warning("Retrying OpenAI request after http %s in %.1fs.", response.status_code, delay)
                    await save()
                    await pause(delay)
                    continue
                raise ModelTransportError(
                    f"OpenAI HTTP {response.status_code}: {mask_then_cut(response.text, 300)}",
                    status=response.status_code,
                    error_code=openai_error_code(response.text),
                )
            try:
                body = response.json()
            except ValueError as exc:
                note("unreadable reply", "lost", "unusable", response.status_code)
                raise ModelTransportError(
                    f"OpenAI reply is not JSON: {mask_then_cut(response.text, 300)}", status=response.status_code
                ) from exc
            reported = body.get("usage") if isinstance(body, dict) else None
            usage = self._usage(reported) if isinstance(reported, dict) and reported else None
            details = body.get("incomplete_details") if isinstance(body, dict) else None
            if (isinstance(details, dict) and details.get("reason") == "max_output_tokens"
                    and body.get("status") == "incomplete"):
                # A cut-off answer is never acted on, whatever it holds: ask again, as after a timeout.
                if usage is not None:
                    billed.append(usage)
                delay = schedule.next_delay()
                note("max_output_tokens", "cut_off" if _complete(usage) else "lost" if usage is None else "no usage",
                     "unusable", response.status_code, delay)
                logger.warning("OpenAI's answer reached the limit of %d output tokens", MAX_OUTPUT_TOKENS)
                if delay is not None:
                    logger.warning("Retrying OpenAI request after a cut-off answer in %.1fs.", delay)
                    await save()
                    await pause(delay)
                    continue
                raise ModelTransportError(
                    f"OpenAI's answer reached the limit of {MAX_OUTPUT_TOKENS} output tokens",
                    status=response.status_code,
                )
            if not isinstance(body, dict) or not isinstance(body.get("output"), list) or not body.get("id"):
                if usage is not None:
                    billed.append(usage)
                note("no output", "unusable" if _complete(usage) else "lost" if usage is None else "no usage",
                     "unusable", response.status_code)
                raise ModelTransportError(
                    f"OpenAI reply has no output: {mask_then_cut(str(body), 300)}", status=response.status_code
                )
            if not _complete(usage):
                # The answer is used; what it cost is unknown, so it counts as lost.
                note("no usage", "no usage", "ok", response.status_code)
            call.record("ok", status=response.status_code)  # nothing, when noted just above
            billed.append(usage if usage is not None else self._usage({}))  # whatever counts it did report
            sent = usage.input_tokens if usage is not None and usage.input_tokens is not None else None
            output = None
            if usage is not None and usage.output_tokens is not None:
                output = usage.output_tokens + (usage.thoughts_tokens or 0)  # the chain holds the reasoning too
            self._chain[body["id"]] = (self._sent_input_estimate if sent is None else sent, output)
            while len(self._chain) > _MAX_CHAIN_IDS:
                del self._chain[next(iter(self._chain))]
            return body

    def _spent(self, billed: list[ModelUsage]) -> ModelUsage | None:
        """One record of the reported usage and the lost calls; None when nothing was served. Changes nothing, so it
        can be asked again as the call goes on."""
        total: ModelUsage | None = None
        for usage in billed:
            total = merge_usage(total, usage)
        # A "lost" attempt has no record in ``billed``; a "no usage" one has, so its request is counted already.
        unrecorded = sum(a["outcome"] == "lost" for a in self._attempts)
        lost = unrecorded + sum(a["outcome"] == "no usage" for a in self._attempts)
        own = next((u.input_tokens for u in reversed(billed) if u.input_tokens is not None), None)
        if total is None and not lost:
            return None
        if total is None:
            total = ModelUsage(provider="openai", model=self.profile.model, request_kind="image",
                               request_count=unrecorded)
        else:
            total = total.model_copy(update={"request_count": total.request_count + unrecorded})
        pricing, most = self.profile.pricing, None
        if lost and pricing.input_per_mtok is not None and pricing.output_per_mtok is not None:
            # The most a lost call can have cost: a full-length answer, and its input at the dearer input rate. A reply
            # to this same request says its input exactly; without one it is the estimate of what the request sends.
            input_tokens = own if own is not None else self._sent_input_estimate
            rates = pricing.for_request(input_tokens)
            assert rates.input_per_mtok is not None and rates.output_per_mtok is not None
            rate = max(rates.input_per_mtok, rates.cache_write_per_mtok or 0.0)
            each = MAX_OUTPUT_TOKENS * rates.output_per_mtok + input_tokens * rate
            most = round(lost * each / 1_000_000, 8)
        return total.model_copy(update={"lost_calls": lost, "lost_call_max_usd": most})

    def _usage(self, usage: dict[str, Any]) -> ModelUsage:
        def count(value: Any) -> int | None:
            return value if isinstance(value, int) and value >= 0 else None

        input_tokens, output_tokens = count(usage.get("input_tokens")), count(usage.get("output_tokens"))
        def record(value: Any) -> dict[str, Any]:  # odd details are unknown, never an error
            return value if isinstance(value, dict) else {}

        details = record(usage.get("input_tokens_details"))
        cached = count(details.get("cached_tokens"))
        # Stored in the prompt cache for reuse: part of input_tokens, apart from the cached ones. Never more than the
        # input the cached ones leave.
        written = count(details.get("cache_write_tokens"))
        if written is not None and input_tokens is not None:
            written = min(written, max(0, input_tokens - (cached or 0)))
        reasoning = count(record(usage.get("output_tokens_details")).get("reasoning_tokens"))
        pricing = self.profile.pricing.for_request(input_tokens)
        input_cost = output_cost = total = None
        if pricing.input_per_mtok is not None and input_tokens is not None:
            cached_rate = pricing.cached_input_per_mtok
            hits = min(cached or 0, input_tokens) if cached_rate is not None else 0
            write_rate = pricing.cache_write_per_mtok
            writes = (written or 0) if write_rate is not None else 0
            # OpenAI's input_tokens includes the cached and the stored ones, which bill at their own rates.
            input_cost = round(
                ((input_tokens - hits - writes) * pricing.input_per_mtok + hits * (cached_rate or 0.0)
                 + writes * (write_rate or 0.0)) / 1_000_000, 8
            )
        if pricing.output_per_mtok is not None and output_tokens is not None:
            # Reasoning tokens are part of output_tokens and bill as output.
            output_cost = round(output_tokens * pricing.output_per_mtok / 1_000_000, 8)
        if input_cost is not None or output_cost is not None:
            total = round((input_cost or 0.0) + (output_cost or 0.0), 8)
        # Operon counts thoughts_tokens on top of output_tokens; OpenAI counts reasoning
        # inside output_tokens, so the visible part is reported as output.
        visible_output = output_tokens
        if output_tokens is not None and reasoning is not None:
            visible_output = max(0, output_tokens - reasoning)
        return ModelUsage(
            provider="openai",
            model=self.profile.model,
            request_kind="image",
            input_tokens=input_tokens,
            output_tokens=visible_output,
            total_tokens=count(usage.get("total_tokens")),
            cache_creation_input_tokens=written,
            cache_read_input_tokens=cached,
            thoughts_tokens=reasoning,
            input_cost_usd=input_cost,
            output_cost_usd=output_cost,
            estimated_cost_usd=total,
        )
