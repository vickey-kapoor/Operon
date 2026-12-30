"""Gemini client interface and thin HTTP implementation."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from operon.clients.errors import ModelClientError, google_error_code, shown_text
from operon.clients.lost_calls import TIMEOUT_STATUSES, never_sent, spent_record
from operon.clients.retry import RetrySchedule, google_retry_delay, pause
from operon.core.model_calls import ModelCallAttempt, status_outcome
from operon.core.settings import gemini_safety_settings, get_settings

try:
    import google.auth
    import google.auth.transport.requests as google_auth_transport
    _GOOGLE_AUTH_AVAILABLE = True
except ImportError:
    _GOOGLE_AUTH_AVAILABLE = False

from operon.models.catalog import catalog
from operon.models.usage import ModelUsage, estimate_usage_cost, price_date

logger = logging.getLogger(__name__)

# The requests set no maxOutputTokens, so a lost call can have billed the model's whole output limit (thoughts included).
_MAX_OUTPUT_TOKENS = 65_536


class GeminiClientError(ModelClientError):
    """Raised when Gemini requests or responses are invalid."""


class GeminiClient(ABC):
    """Typed interface for the only external model dependency."""

    @abstractmethod
    async def generate_perception(self, prompt: str, screenshot_path: str) -> str:
        """Generate JSON-only perception output for the provided screenshot."""

    @abstractmethod
    async def generate_policy(self, prompt: str) -> str:
        """Generate JSON-only policy output for the provided state and perception prompt."""

    def latest_usage(self) -> ModelUsage | None:
        """Return provider-reported usage for the most recent call, when available."""
        return None

    def latest_perception_scale_ratio(self) -> float:
        """Return the scale ratio applied to the most recent perception screenshot. 1.0 = no resize."""
        return 1.0


_VERTEX_SYSTEM_INSTRUCTION = (
    "You are the visual cortex of Operon. "
    "Identify the element at (x,y) and describe the visual delta."
)


class GeminiHttpClient(GeminiClient):
    """Async HTTP client for Gemini with connection pooling via httpx.

    Set use_vertex=True to route calls through Vertex AI using Application
    Default Credentials instead of an API key. Requires `gcloud auth
    application-default login` to be run first.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        api_base_url: str | None = None,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        retry_backoff_seconds: float = 1.0,
        use_vertex: bool | None = None,
        vertex_project: str | None = None,
        vertex_location: str | None = None,
        thinking: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.api_key = api_key
        # A thinking level ("low", "high") for Gemini 3 models, or a token budget
        # ("0" turns it off) for Gemini 2.5. None leaves the model's default.
        self.thinking = thinking
        settings = get_settings()
        self.model = model or settings.gemini_model
        self.use_vertex = use_vertex if use_vertex is not None else settings.use_vertex
        self.vertex_project = vertex_project or settings.vertex_project
        self.vertex_location = vertex_location or settings.vertex_location
        if self.use_vertex:
            if not self.vertex_project:
                raise ValueError(
                    "OPERON_USE_VERTEX is enabled but VERTEX_PROJECT is not set. "
                    "Set VERTEX_PROJECT to your GCP project ID, or pass vertex_project=...",
                )
            self.api_base_url = (
                f"https://{self.vertex_location}-aiplatform.googleapis.com/v1"
                f"/projects/{self.vertex_project}/locations/{self.vertex_location}"
                f"/publishers/google/models"
            )
            logger.info("OPERON-INFRA: Targeting Vertex AI Project %s (location=%s)", self.vertex_project, self.vertex_location)
        else:
            self.api_base_url = api_base_url or settings.gemini_api_base_url
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, max_retries)
        self.retry_backoff_seconds = max(0.0, retry_backoff_seconds)
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._last_usage: ModelUsage | None = None
        self._last_perception_scale_ratio: float = 1.0
        self._vertex_credentials: Any = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Lazy-init a persistent async client with connection pooling."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout_seconds, connect=10.0),
                limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
                http2=True,
                transport=self._transport,
            )
        return self._client

    async def generate_perception(self, prompt: str, screenshot_path: str) -> str:
        """Send the screenshot and prompt to Gemini and return raw JSON text."""
        image_bytes, scale_ratio = await asyncio.to_thread(_optimize_screenshot, Path(screenshot_path))
        self._last_perception_scale_ratio = scale_ratio
        payload = self._build_perception_payload(prompt=prompt, image_bytes=image_bytes, mime_type="image/jpeg")
        if self.use_vertex:
            payload["systemInstruction"] = {"parts": [{"text": _VERTEX_SYSTEM_INSTRUCTION}]}
        return await self._post_json_payload(payload, request_kind="image")

    def latest_perception_scale_ratio(self) -> float:
        return self._last_perception_scale_ratio

    async def generate_policy(self, prompt: str) -> str:
        """Send the policy prompt to Gemini and return raw JSON text."""
        payload = self._build_text_payload(prompt=prompt)
        return await self._post_json_payload(self._with_thinking(payload), request_kind="text")

    def _with_thinking(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.thinking:
            return payload
        if self.thinking.lstrip("-").isdigit():
            config: dict[str, Any] = {"thinkingBudget": int(self.thinking)}
        elif self.model.startswith("gemini-2"):
            return payload  # Gemini 2.x has no thinking levels; leave its default
        else:
            config = {"thinkingLevel": self.thinking}
        payload.setdefault("generationConfig", {})["thinkingConfig"] = config
        return payload

    def latest_usage(self) -> ModelUsage | None:
        return self._last_usage

    def _vertex_auth_header(self) -> str:
        """Fetch a fresh ADC bearer token for Vertex AI requests."""
        if not _GOOGLE_AUTH_AVAILABLE:
            raise GeminiClientError(
                "google-auth is required for Vertex AI. Run: pip install google-auth"
            )
        if self._vertex_credentials is None:
            self._vertex_credentials, _ = google.auth.default(
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
        req = google_auth_transport.Request()
        self._vertex_credentials.refresh(req)
        return self._vertex_credentials.token

    def _prices(self, input_tokens: int) -> tuple[float, float] | None:
        prices = catalog().price("gemini", self.model.strip().lower(), price_date(), input_tokens)
        return None if prices is None else (prices[0], prices[1])

    async def _post_json_payload(self, payload: dict[str, Any], *, request_kind: str) -> str:
        # A failed request must not leave the previous call's usage to be counted again.
        self._last_usage = None
        safety = gemini_safety_settings(get_settings().gemini_safety)
        if safety:
            payload["safetySettings"] = safety
        if self.use_vertex:
            token = await asyncio.to_thread(self._vertex_auth_header)
            url = f"{self.api_base_url}/{self.model}:generateContent"
            auth_headers = {"Authorization": f"Bearer {token}"}
        else:
            settings = get_settings()
            api_key = self.api_key or settings.gemini_api_key or settings.google_api_key
            if not api_key:
                raise GeminiClientError("Neither GEMINI_API_KEY nor GOOGLE_API_KEY is configured.")
            url = f"{self.api_base_url}/{self.model}:generateContent"
            auth_headers = {"x-goog-api-key": api_key}

        lost: list[None] = []  # one entry an attempt that may be billed and got no reply
        billed: ModelUsage | None = None
        no_usage = False
        try:
            response_body, call = await self._send(payload, url, auth_headers, lost)
            try:
                response_payload = json.loads(response_body)
            except json.JSONDecodeError as exc:
                call.record("unusable", status=200)
                lost.append(None)
                raise GeminiClientError("Gemini response was not valid JSON.", status=200) from exc
            try:
                billed = _extract_usage(payload=response_payload, model=self.model, request_kind=request_kind)
                # Gemini leaves out a count of zero, so a total stands in for a missing output count.
                no_usage = billed is None or billed.input_tokens is None or (
                    billed.output_tokens is None and billed.total_tokens is None
                )
                if billed is None:
                    billed = ModelUsage(provider="gemini", model=self.model, request_kind=request_kind)
                else:
                    logger.info(
                        "gemini_usage kind=%s model=%s in=%s out=%s total=%s cost_usd=%s vertex=%s",
                        request_kind,
                        self.model,
                        billed.input_tokens,
                        billed.output_tokens,
                        billed.total_tokens,
                        f"{billed.estimated_cost_usd:.6f}" if billed.estimated_cost_usd else "n/a",
                        self.use_vertex,
                    )
                text = self.extract_text(response_payload)
            except Exception:
                feedback = response_payload.get("promptFeedback") if isinstance(response_payload, dict) else None
                blocked = isinstance(feedback, dict) and feedback.get("blockReason")
                call.record("refused" if blocked else "unusable", status=200)
                raise
            call.record("ok", status=200)
            return text
        finally:
            self._last_usage = spent_record(
                billed,
                unrecorded=len(lost),
                lost=len(lost) + no_usage,
                provider="gemini",
                model=self.model,
                request_kind=request_kind,
                payload=payload,
                max_output_tokens=_MAX_OUTPUT_TOKENS,
                prices=self._prices,
            )

    async def _send(
        self, payload: dict[str, Any], url: str, auth_headers: dict[str, str], lost: list[None]
    ) -> tuple[str, ModelCallAttempt]:
        """The body of the 200 reply, with its attempt for the caller to record. ``lost`` gets an entry for every
        attempt that may have been billed and returned no reply."""
        client = await self._get_client()
        schedule = RetrySchedule(max_retries=self.max_retries, backoff_seconds=self.retry_backoff_seconds)
        last_error: GeminiClientError | None = None
        # Pre-serialize once â€” avoids re-encoding base64 payload on retries
        payload_bytes = json.dumps(payload).encode("utf-8")

        # Hard asyncio timeout guards against slow-drip streaming responses
        # that never trigger httpx's per-chunk read timeout.
        hard_timeout = self.timeout_seconds + 30.0

        attempt = 0
        while True:
            attempt += 1
            call = ModelCallAttempt("gemini", self.model, attempt)
            answered = False  # a reply came back, whatever it says
            try:
                response = await asyncio.wait_for(
                    client.post(
                        url,
                        content=payload_bytes,
                        headers={"Content-Type": "application/json", **auth_headers},
                    ),
                    timeout=hard_timeout,
                )
                answered = True
                if response.status_code in TIMEOUT_STATUSES:
                    lost.append(None)
                if response.status_code != 200:
                    detail = response.text
                    retryable = self._is_retryable_http_error(response.status_code)
                    last_error = GeminiClientError(
                        f"Gemini HTTP error {response.status_code}: {shown_text(detail)}",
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
                    self._log_retry(delay, f"http {response.status_code}")
                else:
                    return response.text, call
            except (httpx.TimeoutException, asyncio.TimeoutError) as exc:
                last_error = GeminiClientError(f"Gemini request timed out after {hard_timeout} seconds.", timed_out=True)
                delay = schedule.next_delay()
                call.record("timeout", wait_s=delay)
                if not never_sent(exc):
                    lost.append(None)
                if delay is None:
                    raise last_error from exc
                self._log_retry(delay, f"timeout after {hard_timeout} seconds")
            except httpx.TransportError as exc:
                # Connect failures and dropped keep-alive connections (an HTTP/2
                # reset surfaces as RemoteProtocolError or ReadError) are retryable.
                last_error = GeminiClientError(f"Gemini connection failed: {shown_text(repr(exc))}", not_connected=True)
                delay = schedule.next_delay()
                call.record("connection", wait_s=delay)
                if not never_sent(exc):
                    lost.append(None)
                if delay is None:
                    raise last_error from exc
                self._log_retry(delay, f"connection error: {exc}")
            except GeminiClientError:
                raise
            except BaseException as exc:  # a cancel, or an error nothing above names
                call.failed(exc)
                if not answered and not (isinstance(exc, Exception) and never_sent(exc)):
                    lost.append(None)
                raise

            await pause(delay)

    @staticmethod
    def _is_retryable_http_error(status_code: int) -> bool:
        return status_code == 408 or status_code == 429 or 500 <= status_code < 600

    def _log_retry(self, delay: float, reason: str) -> None:
        logger.warning("Retrying Gemini request after %s in %.1fs.", reason, delay)

    @staticmethod
    def _build_perception_payload(prompt: str, image_bytes: bytes, mime_type: str = "image/jpeg") -> dict[str, Any]:
        """Build the minimal Gemini payload for screenshot perception."""
        return {
            "contents": [
                {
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
            ],
            "generationConfig": {
                "temperature": 0,
                "responseMimeType": "application/json",
            },
        }

    @staticmethod
    def _build_text_payload(prompt: str) -> dict[str, Any]:
        """Build the minimal Gemini payload for JSON-only text generation."""
        return {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": prompt},
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0,
                "responseMimeType": "application/json",
            },
        }

    @staticmethod
    def extract_text(payload: dict[str, Any]) -> str:
        """Extract the first text part from a Gemini generateContent response."""
        candidates = payload.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise GeminiClientError("Gemini response did not include any candidates.", status=200)

        first_candidate = candidates[0]
        content = first_candidate.get("content")
        if not isinstance(content, dict):
            raise GeminiClientError("Gemini response candidate content was missing.", status=200)

        parts = content.get("parts")
        if not isinstance(parts, list) or not parts:
            raise GeminiClientError("Gemini response candidate parts were missing.", status=200)

        for part in parts:
            if isinstance(part, dict) and isinstance(part.get("text"), str) and part["text"].strip():
                return part["text"]

        raise GeminiClientError("Gemini response did not include a text part.", status=200)


_MAX_SCREENSHOT_WIDTH = 1280
_JPEG_QUALITY = 92


def sent_image_size(width: int, height: int) -> tuple[int, int]:
    """Size of the image Gemini actually receives for a screenshot of this size."""
    if width <= _MAX_SCREENSHOT_WIDTH:
        return width, height
    scale_ratio = _MAX_SCREENSHOT_WIDTH / width
    return int(width * scale_ratio), int(height * scale_ratio)


def _optimize_screenshot(path: Path) -> tuple[bytes, float]:
    """Resize to max 1280px wide and convert to JPEG. Returns (bytes, scale_ratio).

    scale_ratio < 1.0 when the image was downscaled. Callers must invert this ratio
    to restore Gemini's returned coordinates back to native pixel space before use.
    """
    try:
        img: Image.Image = Image.open(path)
        scale_ratio = 1.0
        if img.width > _MAX_SCREENSHOT_WIDTH:
            scale_ratio = _MAX_SCREENSHOT_WIDTH / img.width
            img = img.resize(sent_image_size(img.width, img.height), Image.Resampling.LANCZOS)
        if img.mode in ("RGBA", "P"):
            img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=_JPEG_QUALITY, optimize=True)
        return buf.getvalue(), scale_ratio
    except Exception:
        return path.read_bytes(), 1.0


class PlaceholderGeminiClient(GeminiClient):
    """Placeholder Gemini client kept for non-perception tests and boundaries."""

    async def generate_perception(self, prompt: str, screenshot_path: str) -> str:
        """Placeholder model interface; external API calls are intentionally disabled."""
        raise NotImplementedError("Gemini perception integration is not configured for this client.")

    async def generate_policy(self, prompt: str) -> str:
        """Placeholder model interface; external API calls are intentionally disabled."""
        raise NotImplementedError("Gemini policy integration is not configured for this client.")


def _extract_usage(*, payload: dict[str, Any], model: str, request_kind: str) -> ModelUsage | None:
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
        request_kind=request_kind,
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
