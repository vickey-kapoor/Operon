"""KAN-626 part A: every billed Claude call reaches the dollar limit, errors carry no key, and a model can be
asked without a fallback. Everything runs on scripted replies (httpx.MockTransport)."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from PIL import Image

from operon.agent.backends.base import BackendCompatibilityError, ModelBlockedError
from operon.agent.backends.browser_claude_computer_use import (
    BrowserClaudeComputerUseBackend,
)
from operon.agent.backends.model_adapter.registry import ModelProfile, load_registry
from operon.agent.backends.model_adapter.transports.openai_compat import (
    ModelTransportError,
    OpenAICompatClient,
)
from operon.agent.backends.model_adapter.transports.openai_responses import (
    OpenAIResponsesClient,
)
from operon.agent.done_check import check_done
from operon.clients.anthropic import AnthropicClientError, AnthropicHttpClient
from operon.clients.anthropic_computer_use import AnthropicComputerUseHttpClient
from operon.clients.gemini import GeminiHttpClient
from operon.clients.gemini_computer_use import GeminiComputerUseHttpClient
from operon.core.paths import prompts_dir
from operon.core.run_logging import trace_logger
from operon.models.capture import CaptureFrame
from operon.models.common import RunStatus, RunTaskRequest, StepRequest
from operon.models.state import AgentState
from operon.models.usage import ModelUsage, run_spend_usd
from operon.store.background_writer import bg_writer
from tests.agent.backends.model_adapter.conftest import chat_reply, tool_call
from tests.agent.test_words_only_stop import _model_loop

# Sonnet 5.5: $2 in, $2.50 cache write, $10 out, per million.
MODEL = "claude-sonnet-5-5"
MAX_TOKENS = 16000
FAKE_KEY = "-".join(["sk", "ant", "api03", "Zq7" * 12])


def _reply(*blocks: dict, **extra) -> dict:
    return {
        "content": list(blocks) or [{"type": "text", "text": "Looking."}],
        "stop_reason": "end_turn",
        "model": MODEL,
        "usage": {"input_tokens": 1000, "output_tokens": 100},
        **extra,
    }


# What _reply() costs: 1000 * $2 + 100 * $10, per million.
REPLY_COST = 0.003


class Script:
    """Replays replies (a dict, a Response or an exception each) and keeps the requests."""

    def __init__(self, *replies: object) -> None:
        self.replies = list(replies)
        self.requests: list[httpx.Request] = []
        self.transport = httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply if isinstance(reply, httpx.Response) else httpx.Response(200, json=reply)


def _client(script: Script, **kwargs) -> AnthropicComputerUseHttpClient:
    kwargs.setdefault("retry_backoff_seconds", 0.0)
    return AnthropicComputerUseHttpClient(api_key="fake", model=MODEL, transport=script.transport, **kwargs)


def _backend(client: AnthropicComputerUseHttpClient) -> BrowserClaudeComputerUseBackend:
    return BrowserClaudeComputerUseBackend(
        client=client, prompt_path=prompts_dir() / "browser_claude_computer_use_prompt.txt"
    )


def _frame(tmp_path: Path) -> CaptureFrame:
    step = tmp_path / "step_1"
    step.mkdir(exist_ok=True)
    path = step / "before.png"
    Image.new("RGB", (640, 360), "white").save(path)
    return CaptureFrame(artifact_path=str(path), width=640, height=360)


def _state() -> AgentState:
    return AgentState(run_id="run-1", intent="Open the Products page", status=RunStatus.RUNNING)


async def _saved(tmp_path: Path) -> ModelUsage:
    await bg_writer.flush()
    return ModelUsage.model_validate_json((tmp_path / "step_1" / "computer_use_usage.json").read_text("utf-8"))


def _most(lost: int, input_tokens: int) -> float:
    return lost * (MAX_TOKENS * 10 + input_tokens * 2.5) / 1_000_000


async def test_two_timeouts_then_a_reply_reach_the_dollar_limit(tmp_path: Path) -> None:
    script = Script(httpx.ReadTimeout("slow"), httpx.ReadTimeout("slow"), _reply())
    backend = _backend(_client(script))

    await backend.perceive(_frame(tmp_path), _state())

    usage = await _saved(tmp_path)
    assert (usage.lost_calls, usage.request_count) == (2, 3)
    assert usage.estimated_cost_usd == pytest.approx(REPLY_COST)
    # A reply to the same request says its input: 1000 tokens.
    assert usage.lost_call_max_usd == pytest.approx(_most(2, 1000))
    assert run_spend_usd(tmp_path) == pytest.approx(REPLY_COST + _most(2, 1000))
    retries = json.loads((tmp_path / "step_1" / "computer_use_retries.json").read_text("utf-8"))["retries"]
    assert [r["outcome"] for r in retries] == ["lost", "lost"]
    assert len(backend.latest_debug_artifacts().model_retries) == 2


@pytest.mark.parametrize(
    "failure", [httpx.ReadError("dropped"), httpx.RemoteProtocolError("reset"), httpx.Response(408), httpx.Response(504)]
)
async def test_a_dropped_connection_or_a_timeout_status_after_sending_is_reserved(tmp_path: Path, failure) -> None:
    backend = _backend(_client(Script(failure), max_retries=0))

    with pytest.raises(BackendCompatibilityError):
        await backend.perceive(_frame(tmp_path), _state())

    usage = await _saved(tmp_path)
    assert usage.lost_calls == 1 and usage.estimated_cost_usd is None
    # No reply said its input: the estimate holds at least the full answer and the screenshot.
    assert usage.lost_call_max_usd > _most(1, 5000)


@pytest.mark.parametrize("failure", [httpx.ConnectError("refused"), httpx.ConnectTimeout("no route"), httpx.Response(429)])
async def test_a_request_that_was_never_served_costs_nothing(tmp_path: Path, failure) -> None:
    client = _client(Script(failure), max_retries=0)

    with pytest.raises(BackendCompatibilityError):
        await _backend(client).perceive(_frame(tmp_path), _state())

    await bg_writer.flush()
    assert client.latest_usage() is None
    assert not (tmp_path / "step_1" / "computer_use_usage.json").exists()


async def test_a_reply_without_a_content_list_keeps_its_cost(tmp_path: Path) -> None:
    reply = _reply()
    del reply["content"]

    with pytest.raises(BackendCompatibilityError, match="missing content list"):
        await _backend(_client(Script(reply))).perceive(_frame(tmp_path), _state())

    assert (await _saved(tmp_path)).estimated_cost_usd == pytest.approx(REPLY_COST)


@pytest.mark.parametrize("body", [b"<html>bad gateway</html>", b"[1]"])
async def test_a_reply_that_cannot_be_read_is_reserved_and_the_conversation_put_back(tmp_path: Path, body) -> None:
    script = Script(httpx.Response(200, content=body), _reply())
    backend = _backend(_client(script))

    with pytest.raises(BackendCompatibilityError) as raised:
        await backend.perceive(_frame(tmp_path), _state())

    cause = raised.value.__cause__
    assert isinstance(cause, AnthropicClientError) and cause.status == 200
    assert (await _saved(tmp_path)).lost_calls == 1
    await backend.perceive(_frame(tmp_path), _state())
    assert len(json.loads(script.requests[1].content)["messages"]) == 1


async def test_a_refusal_keeps_its_cost(tmp_path: Path) -> None:
    backend = _backend(_client(Script(_reply(stop_reason="refusal"))))

    with pytest.raises(ModelBlockedError):
        await backend.perceive(_frame(tmp_path), _state())

    assert (await _saved(tmp_path)).estimated_cost_usd == pytest.approx(REPLY_COST)


async def test_a_failed_zoom_turn_keeps_the_turns_before_it(tmp_path: Path) -> None:
    zoom = {"type": "tool_use", "id": "z1", "name": "zoom", "toolset_name": "computer",
            "input": {"region": [0, 0, 100, 100]}}
    script = Script(_reply(zoom, stop_reason="tool_use"), httpx.Response(400, json={"error": {"type": "x"}}))

    with pytest.raises(BackendCompatibilityError):
        await _backend(_client(script, zoom=True)).perceive(_frame(tmp_path), _state())

    assert (await _saved(tmp_path)).estimated_cost_usd == pytest.approx(REPLY_COST)


async def test_a_cancelled_step_keeps_its_cost_and_the_next_request_is_well_formed(tmp_path: Path) -> None:
    sent: list[dict] = []
    waiting = asyncio.Event()

    async def handle(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        if len(sent) == 1:
            waiting.set()
            await asyncio.sleep(60)
        return httpx.Response(200, json=_reply())

    client = AnthropicComputerUseHttpClient(api_key="fake", model=MODEL, transport=httpx.MockTransport(handle))
    backend = _backend(client)
    step = asyncio.create_task(backend.perceive(_frame(tmp_path), _state()))
    await waiting.wait()
    step.cancel()
    with pytest.raises(asyncio.CancelledError):
        await step

    assert (await _saved(tmp_path)).lost_calls == 1
    await backend.perceive(_frame(tmp_path), _state())
    assert [m["role"] for m in sent[1]["messages"]] == ["user"]
    # The step used the same folder again: what it spent the first time is still there.
    usage = await _saved(tmp_path)
    assert usage.lost_calls == 1 and usage.estimated_cost_usd == pytest.approx(REPLY_COST)
    assert usage.request_count == 2


async def test_a_step_folder_used_again_adds_to_its_usage(tmp_path: Path) -> None:
    backend = _backend(_client(Script(_reply(), _reply())))

    await backend.perceive(_frame(tmp_path), _state())
    await backend.perceive(_frame(tmp_path), _state())

    assert (await _saved(tmp_path)).estimated_cost_usd == pytest.approx(2 * REPLY_COST)


async def test_what_was_lost_is_saved_before_the_call_is_asked_again(tmp_path: Path) -> None:
    seen: list[int | None] = []
    usage_path = tmp_path / "step_1" / "computer_use_usage.json"

    def handle(request: httpx.Request) -> httpx.Response:
        if not seen:
            seen.append(None)
            raise httpx.ReadTimeout("slow")
        seen.append(ModelUsage.model_validate_json(usage_path.read_text("utf-8")).lost_calls)
        return httpx.Response(200, json=_reply())

    client = AnthropicComputerUseHttpClient(
        api_key="fake", model=MODEL, transport=httpx.MockTransport(handle), retry_backoff_seconds=0.0
    )
    await _backend(client).perceive(_frame(tmp_path), _state())

    assert seen == [None, 1]


async def test_a_declined_try_is_priced_at_its_own_model_and_the_answer_at_the_one_that_answered(tmp_path: Path) -> None:
    asked, answered = "claude-fable-5-2", "claude-opus-5-5"
    tries = [
        {"type": "message", "model": asked, "input_tokens": 1000, "output_tokens": 10},
        {"type": "fallback_message", "model": answered, "input_tokens": 1000, "output_tokens": 100},
    ]
    reply = _reply(model=answered, usage={"input_tokens": 1000, "output_tokens": 100, "iterations": tries})
    client = AnthropicComputerUseHttpClient(api_key="fake", model=asked, transport=Script(reply).transport)

    await client.generate_turn(system="s", messages=[])

    usage = client.latest_usage()
    # Fable $8/$40, Opus $4/$20.
    assert usage.estimated_cost_usd == pytest.approx((1000 * 8 + 10 * 40 + 1000 * 4 + 100 * 20) / 1_000_000)
    assert (usage.input_tokens, usage.output_tokens, usage.model) == (2000, 110, asked)


async def test_a_reply_served_by_another_model_is_priced_as_that_model() -> None:
    client = _client(Script(_reply(model="claude-opus-5-5")))

    await client.generate_turn(system="s", messages=[])

    assert client.latest_usage().estimated_cost_usd == pytest.approx((1000 * 4 + 100 * 20) / 1_000_000)


async def test_a_model_without_a_price_counts_at_the_dearest_claude_model() -> None:
    client = _client(Script(_reply(model="claude-unheard-of-9")))

    await client.generate_turn(system="s", messages=[])

    # claude-fable-5-1: $10 / $50.
    assert client.latest_usage().estimated_cost_usd == pytest.approx((1000 * 10 + 100 * 50) / 1_000_000)


async def test_a_dated_model_id_is_priced_as_its_model() -> None:
    client = _client(Script(_reply(model=f"{MODEL}-20261001")))

    await client.generate_turn(system="s", messages=[])

    assert client.latest_usage().estimated_cost_usd == pytest.approx(REPLY_COST)


@pytest.mark.parametrize("usage", [None, {}, {"input_tokens": 1000}])
async def test_a_reply_that_reports_no_usage_counts_as_lost(tmp_path: Path, usage) -> None:
    reply = _reply()
    if usage is None:
        del reply["usage"]
    else:
        reply["usage"] = usage

    await _backend(_client(Script(reply))).perceive(_frame(tmp_path), _state())

    saved = await _saved(tmp_path)
    assert (saved.lost_calls, saved.request_count) == (1, 1)
    assert saved.lost_call_max_usd > _most(1, 0)


async def test_the_planner_keeps_a_timed_out_call(monkeypatch: pytest.MonkeyPatch) -> None:
    script = Script(httpx.ReadTimeout("slow"))
    client = AnthropicHttpClient(api_key="fake", model=MODEL, transport=script.transport, max_retries=0)

    with pytest.raises(AnthropicClientError):
        await client.generate_judgement("plan", image_data="aGk=", media_type="image/png", max_tokens=4096)

    usage = client.latest_usage()
    assert usage.lost_calls == 1 and usage.lost_call_max_usd > 4096 * 10 / 1_000_000


def test_fallbacks_are_left_out_when_off_and_unchanged_when_on() -> None:
    on = AnthropicComputerUseHttpClient(api_key="fake", model=MODEL)
    off = AnthropicComputerUseHttpClient(api_key="fake", model=MODEL, fallbacks=False)

    asked = on.build_payload(system="s", messages=[])
    assert list(asked)[-3:] == ["cache_control", "fallbacks", "output_config"] and asked["fallbacks"] == "default"
    assert off.build_payload(system="s", messages=[]) == {k: v for k, v in asked.items() if k != "fallbacks"}


@pytest.mark.parametrize("fallbacks", [True, False])
async def test_the_fallback_beta_header_goes_only_with_fallbacks(fallbacks: bool) -> None:
    script = Script(_reply())

    await _client(script, fallbacks=fallbacks).generate_turn(system="s", messages=[])

    header = script.requests[0].headers.get("anthropic-beta")
    assert header == ("server-side-fallback-2026-07-01" if fallbacks else None)


def _anthropic(transport):
    client = AnthropicHttpClient(api_key="fake", model=MODEL, transport=transport, max_retries=0)
    return client, client.generate_policy("hi")


def _gemini_computer_use(transport):
    client = GeminiComputerUseHttpClient(api_key="fake", model="gemini-3.5-flash-lite", max_retries=0)
    client._client = httpx.AsyncClient(transport=transport)
    return client, client.generate_turn(contents=[])


def _gemini(transport):
    client = GeminiHttpClient(api_key="fake", max_retries=0)
    client._client = httpx.AsyncClient(transport=transport)
    return client, client.generate_policy("hi")


@pytest.mark.parametrize(
    ("key_name", "make", "body"),
    [
        ("ANTHROPIC_API_KEY", _anthropic, {"error": {"type": "authentication_error"}}),
        ("GEMINI_API_KEY", _gemini_computer_use, {"error": {"status": "PERMISSION_DENIED"}}),
        ("GEMINI_API_KEY", _gemini, {"error": {"status": "PERMISSION_DENIED"}}),
    ],
)
@pytest.mark.parametrize("padding", [0, 270])
async def test_an_echoed_key_reaches_neither_the_error_nor_the_console(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], key_name, make, body, padding
) -> None:
    """A short body and one where the cut would fall inside the key; the code is still read from the raw body."""
    monkeypatch.setenv(key_name, FAKE_KEY)
    echoed = {**body, "echo": "x" * padding + " " + FAKE_KEY + " " + "y" * 400 * bool(padding)}
    _, call = make(httpx.MockTransport(lambda request: httpx.Response(403, json=echoed)))

    with pytest.raises(Exception) as raised:
        await call

    logger = logging.getLogger("operon.kan626")
    handler = logging.StreamHandler()  # stands for the console: it masks nothing itself
    logger.addHandler(handler)
    try:
        logger.error("crash: %s", raised.value, exc_info=raised.value)
    finally:
        logger.removeHandler(handler)
    shown = str(raised.value) + capsys.readouterr().err
    assert FAKE_KEY[:20] not in shown
    assert raised.value.status == 403 and raised.value.error_code == next(iter(body["error"].values()))


async def test_an_echoed_key_reaches_no_openai_error_either(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    for reply in (httpx.Response(401, json={"echo": FAKE_KEY}), httpx.Response(200, json={"echo": FAKE_KEY})):
        client = OpenAIResponsesClient(load_registry()["gpt-6.2-sol"], transport=Script(reply).transport, max_retries=0)

        with pytest.raises(ModelTransportError) as raised:
            await client.create(input_items=[], tools=[], previous_response_id=None)

        assert FAKE_KEY[:20] not in str(raised.value)


async def test_an_echoed_key_in_a_connection_error_is_masked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    client = _client(Script(httpx.ReadError(f"header {FAKE_KEY}")), max_retries=0)

    with pytest.raises(AnthropicClientError) as raised:
        await client.generate_turn(system="s", messages=[])

    assert FAKE_KEY[:20] not in str(raised.value)


@pytest.mark.parametrize(
    "reply", [httpx.Response(401, text=FAKE_KEY), httpx.Response(200, text=FAKE_KEY), httpx.ReadError(FAKE_KEY)]
)
async def test_an_echoed_key_reaches_no_openai_compatible_error(monkeypatch: pytest.MonkeyPatch, reply) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    profile = ModelProfile(name="m", adapter="openai_compat", model="m1", base_url="http://gpu:8000/v1")
    client = OpenAICompatClient(profile, transport=Script(reply).transport, max_retries=0)

    with pytest.raises(ModelTransportError) as raised:
        await client.chat([], tools=None)

    assert FAKE_KEY[:20] not in str(raised.value)


async def test_an_echoed_key_reaches_no_done_check_result(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    checker = SimpleNamespace(generate_perception=AsyncMock(side_effect=RuntimeError(f"boom {FAKE_KEY}")))

    result = await check_done(checker, "task", "done", "shot.png")

    assert result.verdict == "error" and FAKE_KEY[:20] not in result.error


async def test_a_stored_key_stays_out_of_the_loops_trace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    monkeypatch.setenv("OPERON_TRACE", "1")
    traced: list[str] = []

    class Keep(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            traced.append(record.getMessage())

    reply = chat_reply(content=f"key {FAKE_KEY}", tool_calls=[tool_call("click", x=500, y=100)])
    loop, _ = _model_loop(tmp_path, [reply])
    handler = Keep()
    trace_logger().addHandler(handler)
    try:
        run = await loop.start_run(RunTaskRequest(intent="Open the Products page", max_steps=10))
        await loop.step_run(StepRequest(run_id=run.run_id))
    finally:
        trace_logger().removeHandler(handler)

    (line,) = [text for text in traced if "3 POLICY OK" in text]
    assert FAKE_KEY[:20] not in line
