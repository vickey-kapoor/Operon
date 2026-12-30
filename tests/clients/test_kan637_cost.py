"""KAN-637 and KAN-596: a failed, stopped or cut-off Gemini computer use or open-weight call leaves a gap in the run's
cost and counts towards the dollar limit, and usage already received is kept. Scripted replies only."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from PIL import Image

from operon.agent.actions.zoom import ALWAYS, ZoomSettings
from operon.agent.backends.base import BackendCompatibilityError
from operon.agent.backends.browser_computer_use import BrowserComputerUseBackend
from operon.agent.backends.model_adapter.backend import ModelAdapterBackend
from operon.agent.backends.model_adapter.registry import ModelProfile
from operon.agent.backends.model_adapter.transports.openai_compat import (
    ModelTransportError,
    OpenAICompatClient,
)
from operon.agent.loop import AgentLoop
from operon.agent.policy.thin import OwnDoneVerifier, ThinPolicy, ThinRecovery
from operon.api import run_usage
from operon.clients.gemini_computer_use import (
    GeminiComputerUseError,
    GeminiComputerUseHttpClient,
)
from operon.clients.lost_calls import estimated_input
from operon.core.paths import prompts_dir
from operon.models.capture import CaptureFrame
from operon.models.common import RunStatus, RunTaskRequest, StepRequest, StopReason
from operon.models.state import AgentState
from operon.models.usage import ModelUsage, run_spend_usd
from operon.store.background_writer import bg_writer
from operon.store.run_store import FileBackedRunStore
from tests.agent.backends.model_adapter.conftest import chat_reply, tool_call

MODEL = "gemini-3.6-flash"
PROFILE = ModelProfile(
    name="qwen", adapter="openai_compat", model="Qwen/Qwen3", coords="relative_1000", base_url="http://model.invalid/v1",
    pricing={"input_per_mtok": 1.0, "output_per_mtok": 2.0},
)
USAGE = {"promptTokenCount": 1000, "candidatesTokenCount": 100, "totalTokenCount": 1100}


def _turn(*, usage: dict | None = USAGE) -> dict:
    call = {"name": "click_at", "args": {"x": 500, "y": 500}}
    body: dict = {"candidates": [{"content": {"parts": [{"function_call": call}]}, "finishReason": "STOP"}]}
    if usage is not None:
        body["usageMetadata"] = usage
    return body


class Script:
    """Replays replies (a dict, a Response, an exception, or "hang") through a mock transport."""

    def __init__(self, *replies: object) -> None:
        self.replies = list(replies)
        self.started = asyncio.Event()

    async def handle(self, request: httpx.Request) -> httpx.Response:
        reply = self.replies.pop(0)
        if reply == "hang":
            self.started.set()
            await asyncio.sleep(3600)
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, httpx.Response) else httpx.Response(200, json=reply)


def _gemini(script: Script, **kwargs) -> GeminiComputerUseHttpClient:
    kwargs.setdefault("max_retries", 0)
    return GeminiComputerUseHttpClient(
        model=MODEL, api_key="fake-test-key", retry_backoff_seconds=0, transport=httpx.MockTransport(script.handle),
        **kwargs,
    )


def _compat(script: Script, **kwargs) -> OpenAICompatClient:
    kwargs.setdefault("max_retries", 0)
    return OpenAICompatClient(PROFILE, retry_backoff_seconds=0, transport=httpx.MockTransport(script.handle), **kwargs)


async def _ask(client) -> None:
    if isinstance(client, OpenAICompatClient):
        await client.chat([{"role": "user", "content": "hi"}], tools=None)
    else:
        await client.generate_turn(contents=[{"role": "user", "parts": [{"text": "hi"}]}])


async def _cancel(client, script: Script) -> None:
    task = asyncio.create_task(_ask(client))
    await script.started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.parametrize("make", [_gemini, _compat])
@pytest.mark.parametrize(
    "reply",
    [
        httpx.ReadTimeout("slow"),
        httpx.RemoteProtocolError("dropped"),
        httpx.Response(408),
        httpx.Response(504),
        httpx.Response(200, text="not json"),
    ],
    ids=["timeout", "dropped", "http408", "http504", "not-json"],
)
async def test_a_call_that_may_be_billed_is_counted_as_lost(make, reply) -> None:
    client = make(Script(reply))
    with pytest.raises((GeminiComputerUseError, ModelTransportError)):
        await _ask(client)

    usage = client.latest_usage()
    assert usage is not None
    assert (usage.lost_calls, usage.request_count, usage.estimated_cost_usd) == (1, 1, None)
    assert usage.lost_call_max_usd is not None and usage.lost_call_max_usd > 0


@pytest.mark.parametrize("make", [_gemini, _compat])
@pytest.mark.parametrize(
    "reply",
    [httpx.ConnectError("no route"), httpx.ConnectTimeout("no route"), httpx.Response(400), httpx.Response(429),
     httpx.Response(500)],
    ids=["connect", "connect-timeout", "http400", "http429", "http500"],
)
async def test_a_call_never_sent_or_refused_is_not_lost(make, reply) -> None:
    client = make(Script(reply))
    with pytest.raises((GeminiComputerUseError, ModelTransportError)):
        await _ask(client)

    assert client.latest_usage() is None


@pytest.mark.parametrize("make", [_gemini, _compat])
async def test_a_cancelled_call_is_counted_as_lost(make) -> None:
    script = Script("hang")
    client = make(script)

    await _cancel(client, script)

    assert client.latest_usage().lost_calls == 1


async def test_a_failed_call_never_leaves_the_previous_record() -> None:
    client = _gemini(Script(_turn(), httpx.Response(400)))
    await _ask(client)
    assert client.latest_usage().lost_calls == 0
    with pytest.raises(GeminiComputerUseError):
        await _ask(client)

    assert client.latest_usage() is None


async def test_a_lost_try_is_added_to_the_reply_that_followed_it() -> None:
    client = _gemini(Script(httpx.ReadTimeout("slow"), _turn()), max_retries=1)
    await _ask(client)

    usage = client.latest_usage()
    assert (usage.input_tokens, usage.request_count, usage.lost_calls) == (1000, 2, 1)
    # Priced on the reply's input and a full 65536-token answer, at gemini-3.6-flash's rates.
    other = _gemini(Script(httpx.ReadTimeout("slow"), httpx.ReadTimeout("slow"), _turn()), max_retries=2)
    await _ask(other)
    assert other.latest_usage().lost_call_max_usd == pytest.approx(2 * usage.lost_call_max_usd)


@pytest.mark.parametrize(
    "make,reply",
    [(_gemini, _turn(usage=None)), (_compat, {"choices": [{"message": {"content": "ok"}}]})],
    ids=["gemini", "compat"],
)
async def test_a_reply_with_no_usage_is_lost(make, reply) -> None:
    client = make(Script(reply))
    await _ask(client)

    usage = client.latest_usage()
    assert (usage.lost_calls, usage.request_count) == (1, 1)


async def test_an_unreadable_reply_keeps_the_usage_it_reported() -> None:
    body = {"choices": [], "usage": {"prompt_tokens": 1000, "completion_tokens": 100}}
    client = _compat(Script(body))
    with pytest.raises(ModelTransportError):
        await _ask(client)

    usage = client.latest_usage()
    assert (usage.input_tokens, usage.lost_calls) == (1000, 0)
    assert usage.estimated_cost_usd == pytest.approx(0.0012)


async def test_an_unpriced_model_is_lost_without_a_figure() -> None:
    client = GeminiComputerUseHttpClient(
        model="gemini-unknown", api_key="fake-test-key", max_retries=0,
        transport=httpx.MockTransport(Script(httpx.ReadTimeout("slow")).handle),
    )
    with pytest.raises(GeminiComputerUseError):
        await _ask(client)

    assert (client.latest_usage().lost_calls, client.latest_usage().lost_call_max_usd) == (1, None)


def test_the_input_estimate_counts_gemini_images_and_not_their_bytes() -> None:
    payload = {"contents": [{"parts": [{"inline_data": {"mime_type": "image/png", "data": "A" * 400_000}}]}]}

    assert 5_000 <= estimated_input(payload) < 5_100


# ── the backends ─────────────────────────────────────────────────────────────


def _frame(tmp_path: Path, step: str = "step_1") -> CaptureFrame:
    path = tmp_path / step / "before.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (1000, 800), "white").save(path)
    return CaptureFrame(artifact_path=str(path), width=1000, height=800)


def _state() -> AgentState:
    return AgentState(run_id="run-1", intent="x", status=RunStatus.RUNNING)


def _gemini_backend(script: Script) -> BrowserComputerUseBackend:
    backend = BrowserComputerUseBackend(
        client=_gemini(script), prompt_path=prompts_dir() / "browser_computer_use_prompt.txt"
    )
    backend.zoom = ZoomSettings(mode=ALWAYS)
    return backend


def _compat_backend(script: Script) -> ModelAdapterBackend:
    return ModelAdapterBackend(
        profile=PROFILE, client=_compat(script), environment="browser",
        task_prompt_path=prompts_dir() / "model_adapter_task_prompt.txt",
    )


async def _saved(tmp_path: Path, name: str) -> ModelUsage:
    await bg_writer.flush()
    return ModelUsage.model_validate_json((tmp_path / "step_1" / name).read_text(encoding="utf-8"))


async def _stop_during(backend, script: Script, frame: CaptureFrame) -> None:
    task = asyncio.create_task(backend.perceive(frame, _state()))
    await script.started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_a_stop_during_the_zoom_keeps_the_turn_and_counts_the_zoom(tmp_path: Path) -> None:
    script = Script(_turn(), "hang")
    backend = _gemini_backend(script)

    await _stop_during(backend, script, _frame(tmp_path))

    usage = await _saved(tmp_path, "computer_use_usage.json")
    assert (usage.input_tokens, usage.request_count, usage.lost_calls) == (1000, 2, 1)
    assert backend.latest_debug_artifacts().usage == usage


async def test_a_failed_zoom_is_counted_once(tmp_path: Path) -> None:
    backend = _gemini_backend(Script(_turn(), httpx.ReadTimeout("slow")))

    await backend.perceive(_frame(tmp_path), _state())

    usage = await _saved(tmp_path, "computer_use_usage.json")
    assert (usage.input_tokens, usage.request_count, usage.lost_calls) == (1000, 2, 1)


async def test_a_failed_turn_leaves_the_gap(tmp_path: Path) -> None:
    backend = _gemini_backend(Script(httpx.ReadTimeout("slow")))

    with pytest.raises(BackendCompatibilityError):
        await backend.perceive(_frame(tmp_path), _state())

    usage = await _saved(tmp_path, "computer_use_usage.json")
    assert (usage.request_count, usage.lost_calls) == (1, 1)
    assert backend.latest_debug_artifacts().usage == usage


async def test_a_stop_during_the_stronger_retry_keeps_the_first_turn(tmp_path: Path) -> None:
    text = {"candidates": [{"content": {"parts": [{"text": ""}]}}], "usageMetadata": USAGE}
    script = Script(text, "hang")
    backend = _gemini_backend(script)

    await _stop_during(backend, script, _frame(tmp_path))

    usage = await _saved(tmp_path, "computer_use_usage.json")
    assert (usage.input_tokens, usage.request_count, usage.lost_calls) == (1000, 2, 1)


@pytest.mark.parametrize(
    "make,name,reply",
    [
        (_gemini_backend, "computer_use_usage.json", _turn()),
        (_compat_backend, "model_usage.json", {
            **chat_reply(tool_calls=[tool_call("wait", seconds=1)]),
            "usage": {"prompt_tokens": 1000, "completion_tokens": 100},
        }),
    ],
    ids=["gemini", "compat"],
)
async def test_a_reused_step_folder_adds_to_the_cancelled_call(tmp_path: Path, make, name, reply) -> None:
    script = Script("hang", reply)
    backend = make(script)
    if isinstance(backend, BrowserComputerUseBackend):
        backend.zoom = ZoomSettings(mode="off")
    frame = _frame(tmp_path)

    await _stop_during(backend, script, frame)
    assert (await _saved(tmp_path, name)).lost_calls == 1
    await backend.perceive(frame, _state())

    usage = await _saved(tmp_path, name)
    assert (usage.input_tokens, usage.request_count, usage.lost_calls) == (1000, 2, 1)
    assert backend.latest_debug_artifacts().usage == usage


async def test_an_open_weight_transport_error_leaves_the_gap(tmp_path: Path) -> None:
    backend = _compat_backend(Script(httpx.ReadTimeout("slow")))

    with pytest.raises(BackendCompatibilityError):
        await backend.perceive(_frame(tmp_path), _state())

    usage = await _saved(tmp_path, "model_usage.json")
    assert usage.lost_calls == 1 and usage.lost_call_max_usd > 0
    assert backend.latest_debug_artifacts().usage == usage


# ── the loop ─────────────────────────────────────────────────────────────────


async def test_a_call_cut_off_by_the_step_time_limit_counts_in_the_runs_spend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run_usage, "_runs_root", lambda: tmp_path / "runs")
    run_store = FileBackedRunStore(root_dir=tmp_path / "runs")
    backend = _gemini_backend(Script("hang"))

    async def capture(record) -> CaptureFrame:
        return _frame(run_store.root_dir / record.run_id, f"step_{record.step_count + 1}")

    loop = AgentLoop(
        capture_service=SimpleNamespace(capture=capture),
        perception_service=backend,
        run_store=run_store,
        policy_service=ThinPolicy(delegate=backend),
        executor=SimpleNamespace(execute=AsyncMock()),
        verifier_service=OwnDoneVerifier(),
        recovery_manager=ThinRecovery(),
        gemini_client=None,
    )
    run_id = (await loop.start_run(RunTaskRequest(intent="open it", max_step_seconds=1))).run_id

    await loop.step_run(StepRequest(run_id=run_id))

    record = await run_store.get_run(run_id)
    assert record.stop_reason is StopReason.TIME_LIMIT_REACHED
    await bg_writer.flush()
    assert run_spend_usd(run_store.root_dir / run_id) > 0
    summary = run_usage.summarize_run_usage(run_id)
    assert summary.lost_calls == 1 and run_usage.known_cost(summary, 4) is None
