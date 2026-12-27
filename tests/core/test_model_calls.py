"""KAN-544: every attempt of a model request is one line in the run's ``model_calls.jsonl``. Offline: a fake HTTP
transport."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from pathlib import Path

import httpx
import pytest

from operon.agent.backends.model_adapter.registry import ModelProfile
from operon.agent.backends.model_adapter.transports import (
    OpenAICompatClient,
    OpenAIResponsesClient,
)
from operon.clients.anthropic import AnthropicHttpClient
from operon.clients.anthropic_computer_use import AnthropicComputerUseHttpClient
from operon.clients.gemini import GeminiHttpClient
from operon.clients.gemini_computer_use import GeminiComputerUseHttpClient
from operon.core.run_logging import run_log_scope, set_log_step

FIELDS = ["at", "step", "provider", "model", "attempt", "seconds", "outcome", "status", "wait_s"]
CANDIDATES = {"candidates": [{"content": {"parts": [{"text": "{}"}]}}]}


def _profile(adapter: str, model: str) -> ModelProfile:
    return ModelProfile(name="p", adapter=adapter, model=model, base_url="http://gpu:8000/v1")


def _transport(replies: list) -> httpx.MockTransport:
    """Answers with ``replies`` in turn (the last one repeats): a JSON body, a response, an error or "hang"."""
    seen: list[int] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(1)
        reply = replies[min(len(seen), len(replies)) - 1]
        if reply == "hang":
            await asyncio.sleep(60)
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, httpx.Response) else httpx.Response(200, json=reply)

    return httpx.MockTransport(handler)


# name -> (provider, model, good reply, unusable reply, make client, make the call)
CLIENTS = {
    "gemini": (
        "gemini", "gemini-test", CANDIDATES, {"candidates": []},
        lambda t: GeminiHttpClient(api_key="k", model="gemini-test", transport=t, retry_backoff_seconds=0,
                                   use_vertex=False),
        lambda c: c.generate_policy("private prompt words"),
    ),
    "gemini_computer_use": (
        "gemini", "gemini-test", CANDIDATES, {"candidates": []},
        lambda t: GeminiComputerUseHttpClient(api_key="k", model="gemini-test", transport=t, retry_backoff_seconds=0),
        lambda c: c.generate_turn(contents=[]),
    ),
    "anthropic": (
        "anthropic", "claude-test", {"content": [{"type": "text", "text": "{}"}]}, {"content": []},
        lambda t: AnthropicHttpClient(api_key="k", model="claude-test", transport=t, retry_backoff_seconds=0),
        lambda c: c.generate_policy("private prompt words"),
    ),
    "anthropic_computer_use": (
        "anthropic", "claude-test", {"content": [{"type": "tool_use"}]}, {"content": None},
        lambda t: AnthropicComputerUseHttpClient(api_key="k", model="claude-test", transport=t,
                                                 retry_backoff_seconds=0),
        lambda c: c.generate_turn(system="s", messages=[]),
    ),
    "openai": (
        "openai", "gpt-test", {"id": "r", "output": [], "usage": {"input_tokens": 1, "output_tokens": 1}}, {"id": "r"},
        lambda t: OpenAIResponsesClient(_profile("openai_native", "gpt-test"), transport=t, retry_backoff_seconds=0),
        lambda c: c.create(input_items=[], tools=[], previous_response_id=None),
    ),
    "openai_compat": (
        "openai_compat", "qwen-test", {"choices": [{"message": {"content": "x"}}]}, {"choices": []},
        lambda t: OpenAICompatClient(_profile("openai_compat", "qwen-test"), transport=t, retry_backoff_seconds=0),
        lambda c: c.chat([], tools=None),
    ),
}


@pytest.fixture(autouse=True)
def _keys(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret-key")
    monkeypatch.delenv("OPENAI_API_BASE_URL", raising=False)


def _lines(run_dir: Path) -> list[dict]:
    path = run_dir / "model_calls.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


async def _call(name: str, run_dir: Path, *replies) -> Exception | None:
    """One request of client ``name`` as step 3 of a run; the error it raised, if any."""
    *_, make, call = CLIENTS[name]
    client = make(_transport(list(replies)))
    with run_log_scope("run-1", run_dir):
        set_log_step(3)
        try:
            await call(client)
        except Exception as exc:  # the error itself is each client's own test
            return exc
    return None


def _outcomes(run_dir: Path) -> list[tuple]:
    return [(line["attempt"], line["outcome"], line["status"]) for line in _lines(run_dir)]


@pytest.mark.parametrize("name", CLIENTS)
async def test_a_good_reply_writes_one_exact_line(name, tmp_path: Path) -> None:
    provider, model, good = CLIENTS[name][:3]
    assert await _call(name, tmp_path, good) is None
    (line,) = _lines(tmp_path)
    assert list(line) == FIELDS
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", line["at"])
    assert (line["step"], line["provider"], line["model"]) == (3, provider, model)
    assert (line["attempt"], line["outcome"], line["status"], line["wait_s"]) == (1, "ok", 200, 0.0)
    assert isinstance(line["seconds"], float) and line["seconds"] == round(line["seconds"], 1)


@pytest.mark.parametrize("name", CLIENTS)
async def test_every_attempt_of_a_retried_request_is_a_line(name, tmp_path: Path) -> None:
    good = CLIENTS[name][2]
    error = await _call(
        name, tmp_path,
        httpx.Response(429, headers={"retry-after": "0.1"}, text="private provider words"),
        httpx.Response(503, text="private provider words"),
        good,
    )
    assert error is None
    assert _outcomes(tmp_path) == [(1, "rate_limit", 429), (2, "server_error", 503), (3, "ok", 200)]
    assert [line["wait_s"] for line in _lines(tmp_path)] == [0.1, 0.0, 0.0]
    assert "private" not in (tmp_path / "model_calls.jsonl").read_text(encoding="utf-8")


@pytest.mark.parametrize("name", CLIENTS)
async def test_timeouts_and_dropped_connections_are_told_apart(name, tmp_path: Path) -> None:
    good = CLIENTS[name][2]
    assert await _call(name, tmp_path, httpx.ReadTimeout("x"), httpx.ReadError("x"), good) is None
    assert _outcomes(tmp_path) == [(1, "timeout", None), (2, "connection", None), (3, "ok", 200)]


@pytest.mark.parametrize("name", CLIENTS)
async def test_a_refused_request_is_one_line(name, tmp_path: Path) -> None:
    assert await _call(name, tmp_path, httpx.Response(400, text="private provider words")) is not None
    assert _outcomes(tmp_path) == [(1, "refused", 400)]


@pytest.mark.parametrize("name", CLIENTS)
async def test_the_last_failed_attempt_waits_nothing(name, tmp_path: Path) -> None:
    assert await _call(name, tmp_path, httpx.ReadTimeout("x")) is not None
    lines = _lines(tmp_path)
    assert {line["outcome"] for line in lines} == {"timeout"} and len(lines) > 1
    assert lines[-1]["wait_s"] == 0.0


@pytest.mark.parametrize("name", CLIENTS)
async def test_an_unusable_reply_is_recorded(name, tmp_path: Path) -> None:
    unusable = CLIENTS[name][3]
    assert await _call(name, tmp_path, unusable) is not None
    assert _outcomes(tmp_path) == [(1, "unusable", 200)]


@pytest.mark.parametrize("name", CLIENTS)
async def test_a_reply_that_is_not_json_is_unusable(name, tmp_path: Path) -> None:
    assert await _call(name, tmp_path, httpx.Response(200, text="<html>")) is not None
    assert _outcomes(tmp_path) == [(1, "unusable", 200)]


@pytest.mark.parametrize("name", CLIENTS)
async def test_a_reply_that_is_not_an_object_is_unusable(name, tmp_path: Path) -> None:
    assert await _call(name, tmp_path, httpx.Response(200, json=[])) is not None
    assert _outcomes(tmp_path) == [(1, "unusable", 200)]


@pytest.mark.parametrize("name, reply", [
    ("gemini", {"promptFeedback": {"blockReason": "SAFETY"}}),
    ("gemini_computer_use", {"promptFeedback": {"blockReason": "SAFETY"}}),
    ("anthropic", {"content": [], "stop_reason": "refusal"}),
    ("anthropic_computer_use", {"content": [], "stop_reason": "refusal"}),
])
async def test_a_reply_that_refuses_is_recorded_as_refused(name, reply, tmp_path: Path) -> None:
    await _call(name, tmp_path, reply)
    assert _outcomes(tmp_path) == [(1, "refused", 200)]


@pytest.mark.parametrize("name", CLIENTS)
async def test_a_cancelled_attempt_is_recorded(name, tmp_path: Path) -> None:
    task = asyncio.create_task(_call(name, tmp_path, "hang"))
    await asyncio.sleep(0.2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert _outcomes(tmp_path) == [(1, "cancelled", None)]


@pytest.mark.parametrize("name", ["openai", "openai_compat"])
async def test_the_openai_transports_warn_before_a_retry_in_fixed_words(name, tmp_path: Path, caplog) -> None:
    good = CLIENTS[name][2]
    with caplog.at_level(logging.WARNING, logger="operon"):
        await _call(name, tmp_path, httpx.ReadTimeout("private provider words"),
                    httpx.Response(503, text="private provider words"), good)
    messages = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Retrying")]
    assert len(messages) == 2 and "timeout" in messages[0] and "http 503" in messages[1]
    assert "private" not in " ".join(messages)


async def test_nothing_is_written_outside_a_run_or_after_its_folder_is_gone(tmp_path: Path) -> None:
    *_, good, _bad, make, call = CLIENTS["gemini"]
    await call(make(_transport([good])))
    with run_log_scope("run-1"):  # a run with no folder
        await call(make(_transport([good])))
    gone = tmp_path / "gone"
    assert await _call("gemini", gone, good) is None
    assert not gone.exists() and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", CLIENTS)
async def test_a_write_failure_never_breaks_the_call(name, tmp_path: Path) -> None:
    (tmp_path / "model_calls.jsonl").mkdir()  # cannot be opened for appending
    assert await _call(name, tmp_path, CLIENTS[name][2]) is None
