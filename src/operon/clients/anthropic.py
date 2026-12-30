"""Anthropic client for planner-only text generation."""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx

from operon.clients.errors import ModelClientError, anthropic_error_code
from operon.clients.retry import RetrySchedule, pause
from operon.core.model_calls import ModelCallAttempt, Outcome, status_outcome
from operon.core.settings import get_settings
from operon.models.usage import ModelUsage, estimate_usage_cost

logger = logging.getLogger(__name__)


class AnthropicClientError(ModelClientError):
    """Raised when Anthropic requests or responses are invalid."""


# Models where thinking can't be turned off: omit ``thinking`` and keep effort low.
_THINKING_ALWAYS_ON = ("claude-opus-5-5", "claude-fable-", "claude-mythos-")


def thinking_off_fields(model: str) -> dict[str, Any]:
    """Request fields that turn thinking off (or as low as it goes) for ``model``.

    Claude Sonnet 5.5 rejects ``{"type": "disabled"}`` with a 400 and takes
    ``{"type": "between_tools"}`` instead; Opus 5.5, Fable and Mythos reject any way of
    turning it off, so they get low effort. Older models keep ``disabled``."""
    name = (model or "").lower()
    if "claude-sonnet-5-5" in name:
        return {"thinking": {"type": "between_tools"}}
    if any(prefix in name for prefix in _THINKING_ALWAYS_ON):
        return {"output_config": {"effort": "low"}}
    return {"thinking": {"type": "disabled"}}


class AnthropicHttpClient:
    """Async HTTP client for Anthropic Messages API."""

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
        return self._last_usage

    async def _post_message(self, payload: dict[str, Any], *, request_kind: str) -> str:
        return _extract_text(await self._post_json(payload, request_kind=request_kind))

    async def _post_json(
        self,
        payload: dict[str, Any],
        *,
        request_kind: str,
        extra_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        api_key = self.api_key or get_settings().anthropic_api_key
        if not api_key:
            raise AnthropicClientError("ANTHROPIC_API_KEY is not configured.")

        # A failed request must not leave the previous call's usage to be counted again.
        self._last_usage = None
        payload_bytes = json.dumps(payload).encode("utf-8")
        client = await self._get_client()
        schedule = RetrySchedule(max_retries=self.max_retries, backoff_seconds=self.retry_backoff_seconds)
        last_error: AnthropicClientError | None = None

        attempt = 0
        while True:
            attempt += 1
            call = ModelCallAttempt("anthropic", self.model, attempt)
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
                        f"Anthropic HTTP error {response.status_code}: {detail}",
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
                    call.record(status_outcome(response.status_code), status=response.status_code, wait_s=delay)
                    if delay is None:
                        raise last_error
                    logger.warning("Retrying Anthropic request after http %s in %.1fs.", response.status_code, delay)
                else:
                    try:
                        response_payload = response.json()
                    except ValueError:
                        call.record("unusable", status=200)
                        raise
                    call.record(_reply_outcome(response_payload, request_kind), status=200)
                    self._last_usage = _extract_usage(payload=response_payload, model=self.model, request_kind=request_kind)
                    return response_payload
            except httpx.TimeoutException as exc:
                last_error = AnthropicClientError(
                    f"Anthropic request timed out after {self.timeout_seconds} seconds.",
                    timed_out=True,
                )
                delay = schedule.next_delay()
                call.record("timeout", wait_s=delay)
                if delay is None:
                    raise last_error from exc
                logger.warning("Retrying Anthropic request after timeout in %.1fs.", delay)
            except httpx.TransportError as exc:
                last_error = AnthropicClientError(f"Anthropic connection failed: {exc}", not_connected=True)
                delay = schedule.next_delay()
                call.record("connection", wait_s=delay)
                if delay is None:
                    raise last_error from exc
                logger.warning("Retrying Anthropic request after connection error in %.1fs.", delay)
            except BaseException as exc:  # a cancel, or an error nothing above names
                call.failed(exc)
                raise

            await pause(delay)


def _reply_outcome(response_payload: Any, request_kind: str) -> Outcome:
    """Whether a reply can be used: a computer use turn needs a content list, any other request a text."""
    if not isinstance(response_payload, dict):
        return "unusable"
    if response_payload.get("stop_reason") == "refusal":
        return "refused"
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


def _extract_usage(*, payload: dict[str, Any], model: str, request_kind: str) -> ModelUsage | None:
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return None
    input_tokens = _as_int(usage.get("input_tokens"))
    output_tokens = _as_int(usage.get("output_tokens"))
    cache_creation_input_tokens = _as_int(usage.get("cache_creation_input_tokens"))
    cache_read_input_tokens = _as_int(usage.get("cache_read_input_tokens"))
    total_tokens = None
    if input_tokens is not None or output_tokens is not None:
        total_tokens = (input_tokens or 0) + (output_tokens or 0)
    input_cost, output_cost, total_cost = estimate_usage_cost(
        provider="anthropic",
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_creation_input_tokens=cache_creation_input_tokens,
        cache_read_input_tokens=cache_read_input_tokens,
    )
    return ModelUsage(
        provider="anthropic",
        model=model,
        request_kind=request_kind,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        cache_creation_input_tokens=cache_creation_input_tokens,
        cache_read_input_tokens=cache_read_input_tokens,
        input_cost_usd=input_cost,
        output_cost_usd=output_cost,
        estimated_cost_usd=total_cost,
    )


def _as_int(value: Any) -> int | None:
    return value if isinstance(value, int) and value >= 0 else None
