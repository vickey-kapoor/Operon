"""KAN-543 points 17 and 18: GPT answers have a length limit, and no billed call is lost without a trace. Offline: a
fake HTTP transport."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from evals import bench_runner as br
from operon.agent.backends.base import BackendCompatibilityError
from operon.agent.backends.model_adapter.openai_native import OpenAIComputerUseBackend
from operon.agent.backends.model_adapter.registry import ModelProfile, Pricing
from operon.agent.backends.model_adapter.transports import (
    ModelTransportError,
    OpenAIResponsesClient,
)
from operon.api.run_usage import _merge_usage
from operon.core.paths import prompts_dir
from operon.models.policy import ActionType
from operon.models.usage import ModelUsage, UsageAggregate, merge_usage
from operon.store.background_writer import bg_writer

from .conftest import state

PROFILE = ModelProfile(name="openai-computer-use", adapter="openai_native", model="gpt-6.1-sol",
                       pricing=Pricing(input_per_mtok=2.0, output_per_mtok=8.0, cache_write_per_mtok=2.5))
USAGE = {"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100}
ANSWER = {"id": "r2", "usage": USAGE, "output": [
    {"type": "message", "content": [{"type": "output_text", "text": "Done."}]}]}
CUT = {"id": "r1", "status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"},
       "usage": {"input_tokens": 1000, "output_tokens": 25000, "total_tokens": 26000},
       "output": [{"type": "computer_call", "call_id": "c1", "actions": [{"type": "click", "x": 1, "y": 1}]},
                  {"type": "message", "content": [{"type": "output_text", "text": "half a sentence"}]}]}
TIMEOUT = httpx.ReadTimeout("secret words from the provider")


def _client(monkeypatch, *replies) -> tuple[OpenAIResponsesClient, list]:
    """A client whose transport answers with ``replies`` in turn (the last one repeats)."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret-key")
    monkeypatch.delenv("OPENAI_API_BASE_URL", raising=False)
    seen: list[dict] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        reply = replies[min(len(seen), len(replies)) - 1]
        if reply == "hang":
            await asyncio.sleep(60)
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, httpx.Response) else httpx.Response(200, json=reply)

    client = OpenAIResponsesClient(PROFILE, transport=httpx.MockTransport(handler), retry_backoff_seconds=0.0)
    return client, seen


async def _create(client):
    return await client.create(input_items=[{"role": "user", "content": "private prompt words"}], tools=[],
                               previous_response_id="r0")


async def test_a_request_carries_the_length_limit(monkeypatch) -> None:
    client, seen = _client(monkeypatch, ANSWER)
    await _create(client)
    assert seen[0]["max_output_tokens"] == 25_000
    assert client.latest_attempts() == [] and client.latest_usage().lost_calls == 0


async def test_a_timed_out_call_leaves_a_lost_record(monkeypatch) -> None:
    client, _ = _client(monkeypatch, TIMEOUT, ANSWER)
    await _create(client)
    (record,) = client.latest_attempts()
    assert (record["attempt"], record["reason"], record["outcome"]) == (1, "ReadTimeout", "lost")
    usage = client.latest_usage()
    assert (usage.lost_calls, usage.request_count, usage.input_tokens) == (1, 2, 1000)
    assert usage.estimated_cost_usd == pytest.approx((1000 * 2 + 100 * 8) / 1e6)  # known only, never the guess
    assert usage.lost_call_max_usd == pytest.approx((25_000 * 8 + 1000 * 2.5) / 1e6)


async def test_a_cut_off_answer_is_asked_again_and_both_are_counted(monkeypatch) -> None:
    client, seen = _client(monkeypatch, CUT, ANSWER)
    assert (await _create(client))["id"] == "r2"
    assert seen[1] == seen[0] and seen[1]["previous_response_id"] == "r0"
    usage = client.latest_usage()
    assert (usage.request_count, usage.output_tokens, usage.lost_calls) == (2, 25_100, 0)
    assert [a["outcome"] for a in client.latest_attempts()] == ["cut_off"]


@pytest.mark.parametrize(("reply", "message", "lost"), [(CUT, "reached the limit", 0), (TIMEOUT, "request failed", 3)])
async def test_when_every_try_fails_the_spend_is_still_known(monkeypatch, reply, message, lost) -> None:
    client, seen = _client(monkeypatch, reply)
    with pytest.raises(ModelTransportError, match=message):
        await _create(client)
    assert len(seen) == 3 and len(client.latest_attempts()) == 3
    usage = client.latest_usage()
    assert (usage.request_count, usage.lost_calls) == (3, lost)
    assert (usage.estimated_cost_usd is None) == bool(lost)


async def test_a_refused_call_is_recorded_but_not_lost(monkeypatch) -> None:
    client, _ = _client(monkeypatch, httpx.Response(429, text="slow down"), httpx.ConnectError("no route"), ANSWER)
    await _create(client)
    assert [(a["reason"], a["outcome"]) for a in client.latest_attempts()] == [
        ("HTTP 429", "refused"), ("ConnectError", "refused")]
    assert client.latest_usage().lost_calls == 0
    client, _ = _client(monkeypatch, httpx.Response(400, text="bad"))
    with pytest.raises(ModelTransportError):
        await _create(client)
    assert client.latest_usage() is None


async def test_an_unreadable_reply_is_lost(monkeypatch) -> None:
    client, _ = _client(monkeypatch, httpx.Response(200, text="<html>"))
    with pytest.raises(ModelTransportError):
        await _create(client)
    assert client.latest_usage().lost_calls == 1 and client.latest_usage().input_tokens is None


def _backend(client) -> OpenAIComputerUseBackend:
    return OpenAIComputerUseBackend(profile=PROFILE, client=client, environment="browser",
                                    task_prompt_path=prompts_dir() / "model_adapter_task_prompt.txt")


def _saved(step: Path, name: str) -> dict:
    return json.loads((step / name).read_text(encoding="utf-8"))


async def test_the_step_saves_the_retries_without_the_key_or_the_prompt(monkeypatch, frame) -> None:
    client, _ = _client(monkeypatch, TIMEOUT, ANSWER)
    backend = _backend(client)
    shot = frame("step_1")
    await backend.perceive(shot, state())
    await bg_writer.flush()
    step = Path(shot.artifact_path).parent
    saved = _saved(step, "model_retries.json")
    assert (saved["run_id"], saved["step"], saved["retries"][0]["outcome"]) == ("run-1", 1, "lost")
    assert _saved(step, "model_usage.json")["lost_calls"] == 1
    debug = backend.latest_debug_artifacts()
    assert debug.model_retries == saved["retries"] and debug.usage.lost_calls == 1
    text = (step / "model_retries.json").read_text(encoding="utf-8")
    assert not any(word in text for word in ("sk-test", "private", "secret words"))


async def test_a_cut_off_reply_is_never_acted_on_and_a_failed_step_says_so(monkeypatch, frame) -> None:
    client, _ = _client(monkeypatch, ANSWER, CUT)
    backend = _backend(client)
    await backend.perceive(frame("step_1"), state())
    shot = frame("step_2")
    with pytest.raises(BackendCompatibilityError, match="reached the limit"):
        await backend.perceive(shot, state((ActionType.CLICK, True)))
    await bg_writer.flush()
    step = Path(shot.artifact_path).parent
    assert not (step / "model_raw.json").exists() and not (step / "model_parsed.json").exists()
    assert _saved(step, "model_usage.json")["request_count"] == 3
    debug = backend.latest_debug_artifacts()
    assert debug.usage_artifact_path.endswith("model_usage.json") and "step_2" in debug.usage_artifact_path
    assert [a["outcome"] for a in debug.model_retries] == ["cut_off"] * 3


async def test_a_call_cancelled_while_waiting_leaves_the_record(monkeypatch, frame) -> None:
    client, seen = _client(monkeypatch, "hang")
    shot = frame("step_1")
    task = asyncio.create_task(_backend(client).perceive(shot, state()))
    while not seen:
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await bg_writer.flush()
    step = Path(shot.artifact_path).parent
    assert _saved(step, "model_retries.json")["retries"][0]["reason"] == "CancelledError"
    assert _saved(step, "model_usage.json")["lost_calls"] == 1


async def test_a_step_run_again_in_the_same_folder_keeps_the_earlier_spend(monkeypatch, frame) -> None:
    client, seen = _client(monkeypatch, "hang", TIMEOUT, ANSWER)
    backend = _backend(client)
    shot = frame("step_1")
    task = asyncio.create_task(backend.perceive(shot, state()))
    while not seen:
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await backend.perceive(shot, state())  # the step did not count, so the next one is step 1 again
    await bg_writer.flush()
    step = Path(shot.artifact_path).parent
    usage = _saved(step, "model_usage.json")
    assert (usage["lost_calls"], usage["request_count"], usage["input_tokens"]) == (2, 3, 1000)
    assert [a["reason"] for a in _saved(step, "model_retries.json")["retries"]] == ["CancelledError", "ReadTimeout"]
    assert backend.latest_debug_artifacts().usage.lost_calls == 2


def test_a_client_that_does_not_track_lost_calls_never_claims_none() -> None:
    other = ModelUsage(provider="gemini", model="m", request_kind="image")
    assert other.lost_calls is None and merge_usage(other, other).lost_calls is None
    tracked = other.model_copy(update={"lost_calls": 0})
    assert merge_usage(other, tracked).lost_calls == 0
    assert "lost_calls" not in br.call_usage(other)
    total = UsageAggregate()
    _merge_usage(total, other)
    assert total.lost_calls is None


@pytest.mark.parametrize(("status", "lost"), [(408, 1), (504, 1), (500, 0), (429, 0)])
async def test_only_a_timeout_status_is_lost(monkeypatch, status, lost) -> None:
    client, _ = _client(monkeypatch, httpx.Response(status, text="x"), ANSWER)
    await _create(client)
    assert client.latest_usage().lost_calls == lost


async def test_an_answer_without_usage_is_used_and_counted_lost(monkeypatch) -> None:
    client, _ = _client(monkeypatch, {k: v for k, v in ANSWER.items() if k != "usage"})
    assert (await _create(client))["id"] == "r2"
    usage = client.latest_usage()
    assert (usage.lost_calls, usage.request_count, usage.input_tokens) == (1, 1, None)
    assert [a["outcome"] for a in client.latest_attempts()] == ["no usage"]


async def test_with_no_input_count_the_estimate_counts_the_requests_text_and_screenshots(monkeypatch) -> None:
    client, _ = _client(monkeypatch, TIMEOUT, ANSWER)
    client._last_input_tokens = None
    client.max_retries = 0
    with pytest.raises(ModelTransportError):
        await client.create(input_items=[{"type": "input_text", "text": "a" * 4000},
                                         {"type": "input_image", "image_url": "data:image/png;base64," + "A" * 10**6}],
                            tools=[], previous_response_id=None)
    input_tokens = (client.latest_usage().lost_call_max_usd * 1e6 - 25_000 * 8) / 2.5
    assert 6000 <= input_tokens < 6200


@pytest.mark.parametrize("details", ["many", [1], 7])
async def test_odd_usage_details_are_unknown_not_an_error(monkeypatch, details) -> None:
    odd = {**USAGE, "input_tokens_details": details, "output_tokens_details": details}
    client, _ = _client(monkeypatch, {**ANSWER, "usage": odd})
    await _create(client)
    usage = client.latest_usage()
    assert usage.input_tokens == 1000 and usage.cache_read_input_tokens is None and usage.thoughts_tokens is None


@pytest.mark.parametrize("usage", [{"input_tokens": 1000}, {"output_tokens": 100}, {"input_tokens": "x"}])
async def test_usage_without_both_counts_is_a_lost_call_that_keeps_what_it_reported(monkeypatch, usage) -> None:
    client, _ = _client(monkeypatch, {**ANSWER, "usage": usage})
    assert (await _create(client))["id"] == "r2"
    got = client.latest_usage()
    assert (got.lost_calls, got.request_count) == (1, 1) and got.lost_call_max_usd > 0
    assert got.input_tokens == (1000 if usage.get("input_tokens") == 1000 else None)
    assert [a["outcome"] for a in client.latest_attempts()] == ["no usage"]


def _most_input(client) -> float:
    return (client.latest_usage().lost_call_max_usd * 1e6 / client.latest_usage().lost_calls - 25_000 * 8) / 2.5


async def test_the_most_a_lost_call_cost_is_never_below_what_the_request_sends(monkeypatch) -> None:
    client, _ = _client(monkeypatch, TIMEOUT)
    client.max_retries = 0
    image = [{"type": "input_image", "image_url": "data:image/png;base64,AAAA"}]

    async def lost(previous: str | None) -> float:
        with pytest.raises(ModelTransportError):
            await client.create(input_items=image, tools=[], previous_response_id=previous)
        return _most_input(client)

    client._last_input_tokens = 100
    estimate = await lost(None)
    assert estimate >= 5000  # a smaller last count never pulls it under the request's own size
    client._last_input_tokens = 20_000
    assert await lost(None) == pytest.approx(20_000)
    assert await lost("r0") == pytest.approx(20_000 + estimate, abs=20)  # a chain adds its new content


async def test_a_lost_call_followed_by_a_good_one_takes_that_replys_input_count(monkeypatch) -> None:
    client, _ = _client(monkeypatch, TIMEOUT, ANSWER)
    client._last_input_tokens = 90_000
    await _create(client)
    assert _most_input(client) == pytest.approx(1000)
