"""Focused tests for the Gemini Computer Use HTTP client."""

from __future__ import annotations

import base64
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

from operon.clients.gemini_computer_use import (
    GeminiComputerUseError,
    GeminiComputerUseHttpClient,
)


def test_build_payload_includes_computer_use_tool() -> None:
    client = GeminiComputerUseHttpClient(api_key="test-key", model="gemini-3-flash-preview")
    contents = [
        {
            "role": "user",
            "parts": [
                {"text": "Search for pricing"},
                {
                    "inline_data": {
                        "mime_type": "image/png",
                        "data": base64.b64encode(b"img").decode("utf-8"),
                    }
                },
            ],
        }
    ]

    payload = client._build_payload(contents=contents)

    assert payload["tools"][0]["computerUse"]["environment"] == "ENVIRONMENT_BROWSER"
    assert payload["contents"][0]["parts"][0]["text"] == "Search for pricing"
    assert payload["contents"][0]["parts"][1]["inline_data"]["mime_type"] == "image/png"


def test_normalize_response_extracts_function_call() -> None:
    payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "Click the pricing link."},
                        {"function_call": {"name": "click_at", "args": {"x": 500, "y": 250}}},
                    ]
                }
            }
        ]
    }

    normalized = GeminiComputerUseHttpClient._normalize_response(payload)

    assert normalized["function_call"]["name"] == "click_at"
    assert normalized["function_calls"][0]["name"] == "click_at"
    assert normalized["rationale"] == "Click the pricing link."
    assert normalized["raw_candidate"]["had_function_call"] is True
    assert normalized["raw_candidate"]["function_name"] == "click_at"


def test_normalize_response_extracts_camel_case_function_call() -> None:
    payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "Click the pricing link."},
                        {"functionCall": {"name": "click_at", "args": {"x": 500, "y": 250}}},
                    ]
                }
            }
        ]
    }

    normalized = GeminiComputerUseHttpClient._normalize_response(payload)

    assert normalized["function_call"]["name"] == "click_at"
    assert normalized["raw_candidate"]["had_function_call"] is True


def test_normalize_response_preserves_multiple_function_calls() -> None:
    payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "Open the page and wait briefly."},
                        {"function_call": {"name": "navigate", "args": {"url": "https://example.com"}}},
                        {"function_call": {"name": "wait_5_seconds", "args": {}}},
                    ]
                }
            }
        ]
    }

    normalized = GeminiComputerUseHttpClient._normalize_response(payload)

    assert [call["name"] for call in normalized["function_calls"]] == ["navigate", "wait_5_seconds"]
    assert normalized["raw_candidate"]["function_names"] == ["navigate", "wait_5_seconds"]


def test_normalize_response_without_function_call_defaults_to_wait() -> None:
    payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "The page is visible but I am not confident about the next action."},
                    ]
                }
            }
        ]
    }

    normalized = GeminiComputerUseHttpClient._normalize_response(payload)

    assert normalized["action"]["action_type"] == "wait"
    assert normalized["action"]["wait_ms"] == 1000
    assert normalized["active_subgoal"] == "gather more browser context"
    assert normalized["raw_candidate"]["had_function_call"] is False


@pytest.mark.asyncio
async def test_post_payload_retries_timeout() -> None:
    client = GeminiComputerUseHttpClient(
        api_key="test-key",
        model="gemini-3-flash-preview",
        timeout_seconds=1.0,
        max_retries=2,
        retry_backoff_seconds=0.0,
    )
    payload = {"contents": []}
    attempts = {"count": 0}

    ok_response = httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "done"}]}}]})

    async def fake_post(url, *, content=None, headers=None, **kwargs):
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise httpx.TimeoutException("timed out")
        return ok_response

    mock_client = AsyncMock()
    mock_client.post = fake_post
    mock_client.is_closed = False
    client._client = mock_client

    response = await client._post_payload(payload)

    assert response["candidates"][0]["content"]["parts"][0]["text"] == "done"
    assert attempts["count"] == 3


def test_normalize_response_rejects_missing_candidates() -> None:
    with pytest.raises(GeminiComputerUseError, match="candidates"):
        GeminiComputerUseHttpClient._normalize_response({})


def test_normalize_response_raises_blocked_error_with_the_block_reason() -> None:
    from operon.clients.gemini_computer_use import GeminiPromptBlockedError

    with pytest.raises(GeminiPromptBlockedError) as info:
        GeminiComputerUseHttpClient._normalize_response({"promptFeedback": {"blockReason": "SAFETY"}})
    assert info.value.block_reason == "SAFETY"
    assert isinstance(info.value, GeminiComputerUseError)


def test_normalize_response_without_a_block_reason_is_the_generic_error() -> None:
    from operon.clients.gemini_computer_use import GeminiPromptBlockedError

    with pytest.raises(GeminiComputerUseError) as info:
        GeminiComputerUseHttpClient._normalize_response({"promptFeedback": {"safetyRatings": []}})
    assert not isinstance(info.value, GeminiPromptBlockedError)


def test_build_function_response_content_includes_url_and_screenshot(tmp_path: Path) -> None:
    screenshot = tmp_path / "screen.png"
    screenshot.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        b"\x00\x00\x00\rIHDR"
        b"\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00"
        b"\x90wS\xde"
        b"\x00\x00\x00\x0cIDAT\x08\xd7c\xf8\xff\xff?\x00\x05\xfe\x02\xfeA\xa5\x1d\xb8"
        b"\x00\x00\x00\x00IEND\xaeB`\x82"
    )

    content = GeminiComputerUseHttpClient.build_function_response_content(
        function_name="click_at",
        screenshot_path=str(screenshot),
        current_url="https://example.com",
    )

    assert content["role"] == "user"
    assert content["parts"][0]["function_response"]["name"] == "click_at"
    assert content["parts"][0]["function_response"]["response"]["url"] == "https://example.com"
    assert content["parts"][1]["inline_data"]["mime_type"] == "image/png"


async def test_post_payload_sends_the_key_as_a_header_not_in_the_url() -> None:
    client = GeminiComputerUseHttpClient(api_key="secret-key", model="gemini-3-flash-preview")
    seen: dict = {}

    async def fake_post(url, *, content=None, headers=None, **kwargs):
        seen["url"], seen["headers"] = url, headers
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "done"}]}}]})

    mock_client = AsyncMock()
    mock_client.post = fake_post
    mock_client.is_closed = False
    client._client = mock_client

    await client._post_payload({"contents": []})

    assert "secret-key" not in seen["url"]
    assert seen["headers"]["x-goog-api-key"] == "secret-key"


def test_build_payload_sets_the_thinking_level_only_when_configured() -> None:
    default = GeminiComputerUseHttpClient(api_key="k", model="gemini-3.5-flash")._build_payload(contents=[])
    low = GeminiComputerUseHttpClient(api_key="k", model="gemini-3.5-flash", thinking_level="low")._build_payload(contents=[])

    assert "thinkingConfig" not in default["generationConfig"]
    assert low["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}
    legacy = GeminiComputerUseHttpClient(
        api_key="k", model="gemini-2.5-computer-use-preview-10-2025", thinking_level="low"
    )._build_payload(contents=[])
    assert "thinkingConfig" not in legacy["generationConfig"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [httpx.RemoteProtocolError("connection reset"), httpx.ReadError("read failed")],
)
async def test_post_payload_retries_a_dropped_connection(error: Exception) -> None:
    client = GeminiComputerUseHttpClient(
        api_key="test-key", model="m", timeout_seconds=1.0, max_retries=1, retry_backoff_seconds=0.0
    )
    attempts = {"count": 0}

    async def fake_post(url, *, content=None, headers=None, **kwargs):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise error
        return httpx.Response(200, json={"candidates": []})

    mock_client = AsyncMock()
    mock_client.post = fake_post
    mock_client.is_closed = False
    client._client = mock_client

    assert await client._post_payload({"contents": []}) == {"candidates": []}
    assert attempts["count"] == 2


@pytest.mark.asyncio
async def test_post_payload_reports_a_dropped_connection_as_a_client_error() -> None:
    client = GeminiComputerUseHttpClient(
        api_key="test-key", model="m", timeout_seconds=1.0, max_retries=0, retry_backoff_seconds=0.0
    )

    async def fake_post(url, *, content=None, headers=None, **kwargs):
        raise httpx.RemoteProtocolError("connection reset")

    mock_client = AsyncMock()
    mock_client.post = fake_post
    mock_client.is_closed = False
    client._client = mock_client

    with pytest.raises(GeminiComputerUseError):
        await client._post_payload({"contents": []})


# --- retry schedule (KAN-173): Retry-After, Google retryDelay, longer 429 backoff ---

_OK = {"candidates": [{"content": {"parts": [{"text": "done"}]}}]}


def _mock_client(monkeypatch, responses, **kwargs):
    from operon.clients import retry

    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(retry.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(retry.random, "random", lambda: 0.0)
    requests: list[httpx.Request] = []
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return queue.pop(0) if len(queue) > 1 else queue[0]

    client = GeminiComputerUseHttpClient(
        api_key="test-key", model="m", transport=httpx.MockTransport(handler), **kwargs
    )
    return client, requests, sleeps


@pytest.mark.asyncio
async def test_429_with_retry_after_header_waits_that_long(monkeypatch) -> None:
    client, requests, sleeps = _mock_client(
        monkeypatch, [httpx.Response(429, headers={"Retry-After": "7"}, text="slow"), httpx.Response(200, json=_OK)]
    )
    await client._post_payload({"contents": []})
    assert len(requests) == 2 and sleeps == [7.0]


@pytest.mark.asyncio
async def test_429_with_google_retry_delay_body_waits_that_long(monkeypatch) -> None:
    body = {"error": {"code": 429, "details": [{"retryDelay": "3s"}]}}
    client, _, sleeps = _mock_client(monkeypatch, [httpx.Response(429, json=body), httpx.Response(200, json=_OK)])
    await client._post_payload({"contents": []})
    assert sleeps == [3.0]


@pytest.mark.asyncio
async def test_5xx_backs_off_exponentially(monkeypatch) -> None:
    client, requests, sleeps = _mock_client(
        monkeypatch,
        [httpx.Response(503, text="x"), httpx.Response(503, text="x"), httpx.Response(200, json=_OK)],
        retry_backoff_seconds=1.0,
    )
    await client._post_payload({"contents": []})
    assert len(requests) == 3 and sleeps == [1.0, 2.0]


@pytest.mark.asyncio
async def test_429_forever_stops_after_the_rate_limit_retries(monkeypatch) -> None:
    from operon.clients.retry import RATE_LIMIT_RETRIES

    client, requests, _ = _mock_client(monkeypatch, [httpx.Response(429, text="quota")], retry_backoff_seconds=0.5)
    with pytest.raises(GeminiComputerUseError, match="429"):
        await client._post_payload({"contents": []})
    assert len(requests) == RATE_LIMIT_RETRIES + 1


@pytest.mark.asyncio
async def test_400_is_not_retried(monkeypatch) -> None:
    client, requests, sleeps = _mock_client(monkeypatch, [httpx.Response(400, text="bad")])
    with pytest.raises(GeminiComputerUseError, match="400"):
        await client._post_payload({"contents": []})
    assert len(requests) == 1 and sleeps == []


def test_a_reply_with_no_text_has_an_empty_rationale_not_a_stand_in() -> None:
    # KAN-359: no summary from Gemini means no rationale, never a made-up phrase.
    call = {"function_call": {"name": "click_at", "args": {"x": 1, "y": 2}}}
    only_call = {"candidates": [{"content": {"parts": [call]}}]}
    only_empty_text = {"candidates": [{"content": {"parts": [{"text": ""}]}}]}

    for payload in (only_call, only_empty_text):
        normalized = GeminiComputerUseHttpClient._normalize_response(payload)
        assert normalized["rationale"] == ""
        assert "Computer Use step evaluated" not in str(normalized)
