from __future__ import annotations

import asyncio
import base64
import json
import logging
import mimetypes
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import httpx

from operon.clients.errors import ModelClientError, google_error_code, shown_text
from operon.clients.lost_calls import TIMEOUT_STATUSES, never_sent, spent_record
from operon.clients.retry import RetrySchedule, google_retry_delay, pause
from operon.core.model_calls import ModelCallAttempt, Outcome, status_outcome
from operon.core.settings import gemini_safety_settings, get_settings
from operon.core.text_parts import join_text_parts
from operon.models.catalog import catalog
from operon.models.usage import ModelUsage, estimate_usage_cost, price_date

logger = logging.getLogger(__name__)

# The request sets no maxOutputTokens, so a lost call can have billed the model's whole output limit (thoughts included).
# 65,536 is Gemini 3.6 Flash's: https://ai.google.dev/gemini-api/docs/models/gemini-3.6-flash
_MAX_OUTPUT_TOKENS = 65_536

# KAN-574: the model the calls of this context go to, in place of the client's own. Context-local, so runs that
# share one client are not affected.
_model_override: ContextVar[str | None] = ContextVar("gemini_computer_use_model_override", default=None)


@contextmanager
def use_model(model: str | None) -> Iterator[None]:
    """Send this context's calls to ``model``; None changes nothing."""
    if model is None:
        yield
        return
    token = _model_override.set(model)
    try:
        yield
    finally:
        _model_override.reset(token)


def current_model_override() -> str | None:
    return _model_override.get()


# KAN-639: the custom tools the calls of this context declare, in place of the client's own.
_declarations_override: ContextVar[list[dict[str, Any]] | None] = ContextVar(
    "gemini_computer_use_declarations_override", default=None
)


@contextmanager
def use_declarations(declarations: list[dict[str, Any]] | None) -> Iterator[None]:
    """Declare ``declarations`` in this context's calls; None changes nothing."""
    token = _declarations_override.set(declarations)
    try:
        yield
    finally:
        _declarations_override.reset(token)


class GeminiComputerUseError(ModelClientError):
    """Raised when the Computer Use client cannot complete a request."""


class GeminiPromptBlockedError(GeminiComputerUseError):
    """Gemini refused the request itself: no candidates and a promptFeedback blockReason."""

    def __init__(self, message: str, *, block_reason: str) -> None:
        super().__init__(message)
        self.block_reason = block_reason


class GeminiComputerUseClient(ABC):
    # Custom tools sent next to the computer_use tool (the backend adds give_up to it).
    function_declarations: list[dict[str, Any]]

    @abstractmethod
    async def run_step(self, *, prompt: str, screenshot_path: str) -> dict[str, Any]:
        """Run one turn from a prompt and a screenshot file."""

    @abstractmethod
    async def generate_turn(self, *, contents: list[dict[str, Any]]) -> dict[str, Any]:
        """Generate one Computer Use turn from fully formed content history."""

    @staticmethod
    @abstractmethod
    def build_function_response_content(
        *,
        function_name: str,
        screenshot_path: str,
        current_url: str | None,
        error: str | None = None,
    ) -> dict[str, Any]:
        """Build a function_response content block for the next user turn."""

    def latest_usage(self) -> ModelUsage | None:
        """Return provider-reported usage for the most recent turn, when available."""
        return None


class GeminiComputerUseHttpClient(GeminiComputerUseClient):
    """HTTP client for Gemini Computer Use via generateContent."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        api_base_url: str | None = None,
        timeout_seconds: float = 60.0,
        max_retries: int = 3,
        retry_backoff_seconds: float = 1.0,
        environment: str = "ENVIRONMENT_BROWSER",
        excluded_predefined_functions: list[str] | None = None,
        thinking_level: str | None = None,
        function_declarations: list[dict[str, Any]] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.model = model
        self.answers: list[dict[str, Any]] = []
        # Gemini 3 thinking level ("minimal", "low", "high"); None keeps the model default.
        self.thinking_level = thinking_level
        self.api_key = api_key
        self.api_base_url = api_base_url or get_settings().gemini_api_base_url
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, max_retries)
        self.retry_backoff_seconds = max(0.0, retry_backoff_seconds)
        self.environment = environment
        self.excluded_predefined_functions = excluded_predefined_functions or []
        # Custom tools sent next to the computer_use tool, e.g. launch_app on the desktop.
        self.function_declarations = list(function_declarations or [])
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._last_usage: ModelUsage | None = None

    @property
    def model(self) -> str:
        """The model of the next call: the client's own, unless ``use_model`` names another here."""
        return _model_override.get() or self._model

    @model.setter
    def model(self, value: str) -> None:
        self._model = value

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout_seconds, connect=10.0),
                limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
                http2=True,
                transport=self._transport,
            )
        return self._client

    async def run_step(self, *, prompt: str, screenshot_path: str) -> dict[str, Any]:
        image_path = Path(screenshot_path)
        contents = [self._build_user_content(prompt=prompt, image_path=image_path)]
        return await self.generate_turn(contents=contents)

    async def generate_turn(self, *, contents: list[dict[str, Any]]) -> dict[str, Any]:
        # A failed request must not leave the previous call's usage to be counted again.
        self._last_usage = None
        payload = self._build_payload(contents=contents)
        lost: list[None] = []  # one entry an attempt that may be billed and got no reply
        billed: ModelUsage | None = None
        no_usage = False
        try:
            response_payload = await self._post_payload(payload, lost)
            billed = _extract_usage(payload=response_payload, model=self.model)
            # Gemini leaves out a count of zero, so a total stands in for a missing output count.
            no_usage = billed is None or billed.input_tokens is None or (
                billed.output_tokens is None and billed.total_tokens is None
            )
            if billed is None:
                billed = ModelUsage(provider="gemini", model=self.model, request_kind="computer_use")
        finally:
            self._last_usage = spent_record(
                billed,
                unrecorded=len(lost),
                lost=len(lost) + no_usage,
                provider="gemini",
                model=self.model,
                request_kind="computer_use",
                payload=payload,
                max_output_tokens=_MAX_OUTPUT_TOKENS,
                prices=self._prices,
            )
        answer = self._normalize_response(response_payload)
        # Every answer of the current step, retries and zoom included: the backend saves
        # them with the step so the run can be replayed (KAN-167, evals/replay.py).
        self.answers.append(answer)
        return answer

    def latest_usage(self) -> ModelUsage | None:
        return self._last_usage

    def _prices(self, input_tokens: int) -> tuple[float, float] | None:
        prices = catalog().price("gemini", self.model.strip().lower(), price_date(), input_tokens)
        return None if prices is None else (prices[0], prices[1])

    def _build_payload(self, *, contents: list[dict[str, Any]]) -> dict[str, Any]:
        tool: dict[str, Any] = {
            "computerUse": {
                "environment": self.environment,
            }
        }
        if self.excluded_predefined_functions:
            tool["computerUse"]["excludedPredefinedFunctions"] = self.excluded_predefined_functions
        tools: list[dict[str, Any]] = [tool]
        override = _declarations_override.get()
        declarations = self.function_declarations if override is None else override
        if declarations:
            tools.append({"functionDeclarations": declarations})
        generation_config: dict[str, Any] = {"temperature": 0}
        # A Gemini 2 setting is a token budget, not a level: never pass it on to a model named by ``use_model``.
        if self.thinking_level and not any(m.startswith("gemini-2") for m in (self.model, self._model)):
            generation_config["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
        payload: dict[str, Any] = {
            "contents": contents,
            "tools": tools,
            "generationConfig": generation_config,
        }
        safety = gemini_safety_settings(get_settings().gemini_safety)
        if safety:
            payload["safetySettings"] = safety
        return payload

    @staticmethod
    def _build_user_content(*, prompt: str, image_path: Path) -> dict[str, Any]:
        image_bytes = image_path.read_bytes()
        mime_type, _ = mimetypes.guess_type(str(image_path))
        if mime_type is None:
            mime_type = "image/png"
        return {
            "role": "user",
            "parts": [
                {"text": prompt},
                {
                    "inline_data": {
                        "mime_type": mime_type,
                        "data": base64.b64encode(image_bytes).decode("utf-8"),
                    }
                },
            ],
        }

    @staticmethod
    def build_function_response_content(
        *,
        function_name: str,
        screenshot_path: str,
        current_url: str | None,
        error: str | None = None,
    ) -> dict[str, Any]:
        image_path = Path(screenshot_path)
        image_bytes = image_path.read_bytes()
        mime_type, _ = mimetypes.guess_type(str(image_path))
        if mime_type is None:
            mime_type = "image/png"
        response_payload: dict[str, Any] = {}
        if current_url:
            response_payload["url"] = current_url
        if error:
            response_payload["error"] = error
        return {
            "role": "user",
            "parts": [
                {
                    "function_response": {
                        "name": function_name,
                        "response": response_payload,
                    }
                },
                {
                    "inline_data": {
                        "mime_type": mime_type,
                        "data": base64.b64encode(image_bytes).decode("utf-8"),
                    }
                },
            ],
        }

    async def _post_payload(self, payload: dict[str, Any], lost: list[None] | None = None) -> dict[str, Any]:
        """``lost`` gets an entry for every attempt that may have been billed and returned no reply."""
        lost = [] if lost is None else lost
        api_key = self.api_key or get_settings().gemini_api_key
        if not api_key:
            raise GeminiComputerUseError("GEMINI_API_KEY is not configured.")

        # Header rather than ?key= so the key never lands in a logged URL.
        url = f"{self.api_base_url}/{self.model}:generateContent"
        client = await self._get_client()
        schedule = RetrySchedule(max_retries=self.max_retries, backoff_seconds=self.retry_backoff_seconds)
        payload_bytes = json.dumps(payload).encode("utf-8")
        last_error: GeminiComputerUseError | None = None

        attempt = 0
        while True:
            attempt += 1
            call = ModelCallAttempt("gemini", self.model, attempt)
            answered = False  # a reply came back, whatever it says
            try:
                # Hard timeout: a slow-drip response never trips httpx's per-read timeout.
                response = await asyncio.wait_for(
                    client.post(
                        url,
                        content=payload_bytes,
                        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                    ),
                    timeout=self.timeout_seconds + 30.0,
                )
                answered = True
                if response.status_code in TIMEOUT_STATUSES:
                    lost.append(None)
                if response.status_code != 200:
                    detail = response.text
                    retryable = response.status_code == 408 or response.status_code == 429 or 500 <= response.status_code < 600
                    last_error = GeminiComputerUseError(
                        f"Gemini Computer Use HTTP error {response.status_code}: {shown_text(detail)}",
                        status=response.status_code,
                        error_code=google_error_code(detail),
                    )
                    delay = (
                        schedule.next_delay(
                            status=response.status_code,
                            retry_after=response.headers.get("retry-after"),
                            server_delay=google_retry_delay(detail),
                        )
                        if retryable
                        else None
                    )
                    call.record(status_outcome(response.status_code), status=response.status_code, wait_s=delay)
                    if delay is None:
                        raise last_error
                    logger.warning(
                        "Retrying Gemini Computer Use request after http %s in %.1fs.",
                        response.status_code,
                        delay,
                    )
                else:
                    try:
                        body = response.json()
                    except ValueError as exc:
                        call.record("unusable", status=200)
                        lost.append(None)
                        raise GeminiComputerUseError(
                            f"Gemini Computer Use returned a response that is not JSON: {exc}",
                            status=200,
                        ) from exc
                    call.record(self._reply_outcome(body), status=200)
                    return body
            except (httpx.TimeoutException, asyncio.TimeoutError) as exc:
                last_error = GeminiComputerUseError(
                    f"Gemini Computer Use request timed out after {self.timeout_seconds} seconds.",
                    timed_out=True,
                )
                delay = schedule.next_delay()
                call.record("timeout", wait_s=delay)
                if not never_sent(exc):
                    lost.append(None)
                if delay is None:
                    raise last_error from exc
                logger.warning("Retrying Gemini Computer Use request after timeout in %.1fs.", delay)
            except httpx.TransportError as exc:
                # Connect failures and dropped keep-alive connections (an HTTP/2
                # reset surfaces as RemoteProtocolError or ReadError) are retryable.
                last_error = GeminiComputerUseError(
                    f"Gemini Computer Use connection failed: {shown_text(repr(exc))}", not_connected=True
                )
                delay = schedule.next_delay()
                call.record("connection", wait_s=delay)
                if not never_sent(exc):
                    lost.append(None)
                if delay is None:
                    raise last_error from exc
                logger.warning("Retrying Gemini Computer Use request after connection error in %.1fs.", delay)
            except BaseException as exc:  # a cancel, or an error nothing above names
                call.failed(exc)
                if not answered and not (isinstance(exc, Exception) and never_sent(exc)):
                    lost.append(None)
                raise
            await pause(delay)

    def _reply_outcome(self, body: dict[str, Any]) -> Outcome:
        """Whether a reply can be read; ``generate_turn`` reads it again and raises what is wrong with it."""
        try:
            self._normalize_response(body)
        except GeminiPromptBlockedError:
            return "refused"
        except Exception:
            return "unusable"
        return "ok"

    @staticmethod
    def _normalize_response(payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise GeminiComputerUseError("Gemini Computer Use reply is not an object.", status=200)
        candidates = payload.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            feedback = payload.get("promptFeedback") or payload.get("prompt_feedback")
            detail = f" Prompt feedback: {json.dumps(feedback)}" if feedback else ""
            if isinstance(feedback, dict):
                block_reason = feedback.get("blockReason") or feedback.get("block_reason")
                if block_reason:
                    raise GeminiPromptBlockedError(
                        f"Gemini Computer Use response did not include any candidates.{detail}",
                        block_reason=str(block_reason),
                    )
            raise GeminiComputerUseError(
                f"Gemini Computer Use response did not include any candidates.{detail}", status=200
            )
        first_candidate = candidates[0]
        content = first_candidate.get("content")
        if not isinstance(content, dict):
            raise GeminiComputerUseError("Gemini Computer Use candidate content was missing.", status=200)
        parts = content.get("parts")
        if not isinstance(parts, list) or not parts:
            raise GeminiComputerUseError("Gemini Computer Use candidate parts were missing.", status=200)

        texts = [
            part.get("text", "").strip()
            for part in parts
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        function_calls: list[dict[str, Any]] = []
        for part in parts:
            if not isinstance(part, dict):
                continue
            call = part.get("function_call") or part.get("functionCall")
            if isinstance(call, dict):
                function_calls.append(call)
        summary = join_text_parts([text for text in texts if text]).strip()
        if not function_calls:
            return {
                "perception": {
                    "summary": summary,
                    "page_hint": "unknown",
                    "visible_elements": [],
                    "confidence": 0.5,
                },
                "action": {"action_type": "wait", "wait_ms": 1000},
                "rationale": summary,
                "confidence": 0.4,
                "active_subgoal": "gather more browser context",
                "model_content": content,
                "raw_candidate": {
                    "finish_reason": first_candidate.get("finishReason"),
                    "text_parts": texts,
                    "had_function_call": False,
                },
            }
        function_call = function_calls[0]
        return {
            "perception": {
                "summary": f"{summary} Tool call: {function_call.get('name', 'unknown')}.".strip(),
                "page_hint": "unknown",
                "visible_elements": [],
                "confidence": 0.5,
            },
            "function_call": function_call,
            "function_calls": function_calls,
            "rationale": summary,
            "confidence": 0.7,
            "active_subgoal": function_call.get("name", "browser step"),
            "model_content": content,
            "raw_candidate": {
                "finish_reason": first_candidate.get("finishReason"),
                "text_parts": texts,
                "had_function_call": True,
                "function_name": function_call.get("name"),
                "function_names": [call.get("name") for call in function_calls],
            },
        }


def _extract_usage(*, payload: dict[str, Any], model: str) -> ModelUsage | None:
    usage = payload.get("usageMetadata") if isinstance(payload, dict) else None
    if not isinstance(usage, dict):
        return None
    input_tokens = _as_int(usage.get("promptTokenCount"))
    output_tokens = _as_int(usage.get("candidatesTokenCount"))
    total_tokens = _as_int(usage.get("totalTokenCount"))
    cache_creation_input_tokens = _as_int(usage.get("cacheCreationInputTokens"))
    cache_read_input_tokens = _as_int(usage.get("cachedContentTokenCount"))
    thoughts_tokens = _as_int(usage.get("thoughtsTokenCount"))
    input_cost, output_cost, total_cost = estimate_usage_cost(
        provider="gemini",
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_input_tokens=cache_read_input_tokens,
        thoughts_tokens=thoughts_tokens,
    )
    return ModelUsage(
        provider="gemini",
        model=model,
        request_kind="computer_use",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        cache_creation_input_tokens=cache_creation_input_tokens,
        cache_read_input_tokens=cache_read_input_tokens,
        thoughts_tokens=thoughts_tokens,
        input_cost_usd=input_cost,
        output_cost_usd=output_cost,
        estimated_cost_usd=total_cost,
    )


def _as_int(value: Any) -> int | None:
    return value if isinstance(value, int) and value >= 0 else None
