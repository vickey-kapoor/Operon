"""Client for any OpenAI-compatible ``/v1/chat/completions`` endpoint (vLLM, SGLang,
hosted providers)."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from operon.agent.backends.model_adapter.registry import ModelProfile
from operon.clients.errors import ModelClientError, openai_error_code, shown_text
from operon.clients.lost_calls import TIMEOUT_STATUSES, never_sent, spent_record
from operon.clients.retry import RetrySchedule, pause
from operon.core.model_calls import ModelCallAttempt, Outcome, status_outcome
from operon.models.usage import ModelUsage

logger = logging.getLogger(__name__)

_RETRY_STATUSES = frozenset({408, 409, 429, 500, 502, 503, 504})


class ModelTransportError(ModelClientError):
    """The request failed, or the reply has no usable message."""


class ModelCutOffError(ModelTransportError):
    """Every try of a request ended cut off at the length limit."""


class OpenAICompatClient:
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
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, max_retries)
        self.retry_backoff_seconds = max(0.0, retry_backoff_seconds)
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._last_usage: ModelUsage | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout_seconds, connect=10.0), transport=self._transport
            )
        return self._client

    def latest_usage(self) -> ModelUsage | None:
        return self._last_usage

    async def chat(self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None) -> dict[str, Any]:
        """One chat completion; returns the full response JSON."""
        self._last_usage = None
        payload: dict[str, Any] = {
            "model": self.profile.model,
            "messages": messages,
            "max_tokens": self.profile.max_tokens,
        }
        if self.profile.temperature is not None:
            payload["temperature"] = self.profile.temperature
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        headers = {"Content-Type": "application/json"}
        if api_key := self.profile.api_key():
            headers["Authorization"] = f"Bearer {api_key}"
        url = f"{self.profile.resolved_base_url()}/chat/completions"
        client = await self._get_client()
        lost: list[None] = []  # one entry an attempt that may be billed and got no reply
        billed: ModelUsage | None = None
        no_usage = False
        try:
            response, call = await self._post(client, url, payload, headers, lost)
            try:
                body = response.json()
            except ValueError as exc:
                lost.append(None)
                raise self._unusable(call, response, f"reply has no message: {shown_text(response.text)}") from exc
            usage = body.get("usage") if isinstance(body, dict) else None
            billed = self._usage(usage if isinstance(usage, dict) else {})
            no_usage = billed.input_tokens is None or billed.output_tokens is None
            try:
                message = body["choices"][0]["message"]
            except (KeyError, IndexError, TypeError) as exc:
                raise self._unusable(call, response, f"reply has no message: {shown_text(response.text)}") from exc
            if not isinstance(message, dict):
                raise self._unusable(call, response, "reply message is not an object")
            call.record("ok", status=response.status_code)
            return body
        finally:
            self._last_usage = spent_record(
                billed,
                unrecorded=len(lost),
                lost=len(lost) + no_usage,
                provider="openai_compat",
                model=self.profile.model,
                request_kind="image",
                payload=payload,
                max_output_tokens=self.profile.max_tokens,
                prices=self._prices,
            )

    def _unusable(self, call: ModelCallAttempt, response: httpx.Response, problem: str) -> ModelTransportError:
        call.record("unusable", status=response.status_code)
        return ModelTransportError(f"{self.profile.name}: {problem}", status=response.status_code)

    def _prices(self, input_tokens: int) -> tuple[float, float] | None:
        pricing = self.profile.pricing
        if pricing.input_per_mtok is None or pricing.output_per_mtok is None:
            return None
        return pricing.input_per_mtok, pricing.output_per_mtok

    async def _post(
        self,
        client: httpx.AsyncClient,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        lost: list[None],
    ) -> tuple[httpx.Response, ModelCallAttempt]:
        """The first reply that is not an error status, retried as needed, with its attempt's log entry."""
        schedule = RetrySchedule(max_retries=self.max_retries, backoff_seconds=self.retry_backoff_seconds)
        attempt = 0
        while True:
            attempt += 1
            call = ModelCallAttempt("openai_compat", self.profile.model, attempt)
            try:
                response = await client.post(url, json=payload, headers=headers)
            except httpx.HTTPError as exc:
                if not never_sent(exc):
                    lost.append(None)
                delay = schedule.next_delay()
                kind: Outcome = "timeout" if isinstance(exc, httpx.TimeoutException) else "connection"
                call.record(kind, wait_s=delay)
                if delay is not None:
                    words = "timeout" if kind == "timeout" else "connection error"
                    logger.warning("Retrying OpenAI-compatible request after %s in %.1fs.", words, delay)
                    await pause(delay)
                    continue
                raise ModelTransportError(
                    f"{self.profile.name}: request failed: {shown_text(str(exc))}",
                    timed_out=kind == "timeout",
                    not_connected=kind == "connection" and isinstance(exc, httpx.TransportError),
                ) from exc
            except BaseException as exc:  # a cancel, or an error that is not httpx's
                if not (isinstance(exc, Exception) and never_sent(exc)):
                    lost.append(None)
                call.failed(exc)
                raise
            if response.status_code < 400:
                return response, call
            if response.status_code in TIMEOUT_STATUSES:
                lost.append(None)
            delay = None
            if response.status_code in _RETRY_STATUSES:
                delay = schedule.next_delay(
                    status=response.status_code, retry_after=response.headers.get("retry-after")
                )
            call.record(status_outcome(response.status_code), status=response.status_code, wait_s=delay)
            if delay is None:
                raise ModelTransportError(
                    f"{self.profile.name}: HTTP {response.status_code}: {shown_text(response.text)}",
                    status=response.status_code,
                    error_code=openai_error_code(response.text),
                )
            logger.warning("Retrying OpenAI-compatible request after http %s in %.1fs.", response.status_code, delay)
            await pause(delay)

    def _usage(self, usage: dict[str, Any]) -> ModelUsage:
        input_tokens = _int(usage.get("prompt_tokens"))
        output_tokens = _int(usage.get("completion_tokens"))
        details = usage.get("prompt_tokens_details") or {}
        cached = _int(details.get("cached_tokens")) if isinstance(details, dict) else None
        pricing = self.profile.pricing
        input_cost = output_cost = total = None
        if pricing.input_per_mtok is not None and input_tokens is not None:
            input_cost = round(input_tokens * pricing.input_per_mtok / 1_000_000, 8)
        if pricing.output_per_mtok is not None and output_tokens is not None:
            output_cost = round(output_tokens * pricing.output_per_mtok / 1_000_000, 8)
        if input_cost is not None or output_cost is not None:
            total = round((input_cost or 0.0) + (output_cost or 0.0), 8)
        return ModelUsage(
            provider="openai_compat",
            model=self.profile.model,
            request_kind="image",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=_int(usage.get("total_tokens")),
            cache_read_input_tokens=cached,
            input_cost_usd=input_cost,
            output_cost_usd=output_cost,
            # Self-hosted models cost GPU time, not tokens; the eval report adds that.
            estimated_cost_usd=total,
        )


def _int(value: Any) -> int | None:
    return value if isinstance(value, int) and value >= 0 else None
