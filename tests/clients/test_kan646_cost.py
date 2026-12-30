"""KAN-646: a failed, retried or stopped call of the text-only Gemini client leaves a gap in the run's cost and counts
towards the dollar limit, also through the done check, the intent check and the lesson call. Scripted replies only."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

import operon.clients.gemini as gemini
from evals.harness import run_scenario
from operon.agent.done_check import DoneCheckResult
from operon.agent.intent_check import IntentCheckResult
from operon.api import run_usage
from operon.api.run_usage import summarize_run_usage
from operon.clients.gemini import GeminiClientError, GeminiHttpClient
from operon.clients.lost_calls import estimated_input
from operon.core.runtime import current_runtime
from operon.models.common import StepRequest
from operon.models.usage import ModelUsage
from tests.agent import test_done_check, test_intent_check, test_kan572_lessons

MODEL = "gemini-3.6-flash"
USAGE = {"promptTokenCount": 1000, "candidatesTokenCount": 100, "totalTokenCount": 1100}


def _reply(*, usage: dict | None = USAGE, text: str | None = '{"ok": true}') -> dict:
    body: dict = {"candidates": [{"content": {"parts": [{"text": text}] if text else []}}]}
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
            await asyncio.Event().wait()  # not a sleep: the scenario harness cuts those short
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, httpx.Response) else httpx.Response(200, json=reply)


def _client(script: Script, **kwargs) -> GeminiHttpClient:
    kwargs.setdefault("max_retries", 0)
    kwargs.setdefault("model", MODEL)
    return GeminiHttpClient(
        api_key="fake-test-key", retry_backoff_seconds=0, transport=httpx.MockTransport(script.handle), **kwargs
    )


def _most(client: GeminiHttpClient, input_tokens: int, lost: int) -> float:
    input_price, output_price = client._prices(input_tokens)
    return round(lost * (65_536 * output_price + input_tokens * input_price) / 1_000_000, 8)


async def test_a_timeout_then_a_reply_counts_both() -> None:
    client = _client(Script(httpx.ReadTimeout("slow"), _reply()), max_retries=1)

    await client.generate_policy("hi")

    usage = client.latest_usage()
    assert usage is not None and usage.request_kind == "text"
    assert (usage.request_count, usage.lost_calls, usage.input_tokens) == (2, 1, 1000)
    assert usage.estimated_cost_usd is not None
    assert usage.lost_call_max_usd == pytest.approx(_most(client, 1000, 1))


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
async def test_a_failed_call_that_may_be_billed_is_counted_as_lost(reply) -> None:
    client = _client(Script(reply, reply), max_retries=1)
    attempts = 1 if isinstance(reply, httpx.Response) and reply.status_code == 200 else 2

    with pytest.raises(GeminiClientError):
        await client.generate_policy("hi")

    usage = client.latest_usage()
    assert usage is not None
    assert (usage.lost_calls, usage.request_count, usage.estimated_cost_usd) == (attempts, attempts, None)
    sent = client._with_thinking(client._build_text_payload("hi"))
    assert usage.lost_call_max_usd == pytest.approx(_most(client, estimated_input(sent), attempts))


@pytest.mark.parametrize("reply", [httpx.Response(500), httpx.Response(429), httpx.ConnectError("refused")],
                         ids=["http500", "http429", "never-sent"])
async def test_a_refused_or_unsent_call_counts_nothing(reply) -> None:
    client = _client(Script(reply))

    with pytest.raises(GeminiClientError):
        await client.generate_policy("hi")

    assert client.latest_usage() is None


@pytest.mark.parametrize("usage", [None, {}], ids=["no-usage", "no-counts"])
async def test_a_reply_without_token_counts_is_lost(usage) -> None:
    client = _client(Script(_reply(usage=usage)))

    await client.generate_policy("hi")

    record = client.latest_usage()
    assert record is not None and (record.lost_calls, record.request_count) == (1, 1)
    assert record.lost_call_max_usd


async def test_a_cancel_mid_call_is_counted() -> None:
    script = Script("hang")
    client = _client(script)
    task = asyncio.create_task(client.generate_policy("hi"))
    await script.started.wait()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    usage = client.latest_usage()
    assert usage is not None and usage.lost_calls == 1


async def test_a_second_request_does_not_count_the_first_again() -> None:
    client = _client(Script(httpx.ReadTimeout("slow"), httpx.Response(500), _reply()))
    with pytest.raises(GeminiClientError):
        await client.generate_policy("hi")

    with pytest.raises(GeminiClientError):
        await client.generate_policy("hi")
    assert client.latest_usage() is None

    await client.generate_policy("hi")
    usage = client.latest_usage()
    assert usage is not None and (usage.lost_calls, usage.request_count) == (0, 1)


def _hanging_clients(monkeypatch, script: Script) -> None:
    """Every ``GeminiHttpClient`` the loop builds for itself sends to ``script``."""
    real = gemini.GeminiHttpClient

    def build(**kwargs):
        return real(api_key="fake-test-key", transport=httpx.MockTransport(script.handle), **kwargs)

    monkeypatch.setattr(gemini, "GeminiHttpClient", build)


async def _stop_while_waiting(work, script: Script) -> None:
    task = asyncio.create_task(work)
    await asyncio.wait_for(script.started.wait(), timeout=20)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def _saved(root: Path, name: str) -> dict:
    (path,) = list(root.glob(f"**/step_*/{name}"))
    return json.loads(path.read_text(encoding="utf-8"))


def test_a_stop_during_the_done_check_keeps_the_calls_record(monkeypatch, tmp_path: Path) -> None:
    script = Script("hang")
    _hanging_clients(monkeypatch, script)
    monkeypatch.setenv("OPERON_DONE_CHECK", "on")

    async def run() -> None:
        await _stop_while_waiting(run_scenario(test_done_check._scenario(), root=tmp_path), script)

    asyncio.run(run())

    usage = _saved(tmp_path, "done_check_usage.json")
    assert usage["lost_calls"] == 1 and usage["lost_call_max_usd"] > 0


async def test_a_stop_during_the_intent_check_keeps_the_calls_record(monkeypatch, tmp_path: Path) -> None:
    current_runtime().runs.clear()
    script = Script("hang")
    _hanging_clients(monkeypatch, script)
    loop, _, _ = test_intent_check._setup(monkeypatch, tmp_path, [test_intent_check.PURCHASE], None)

    await _stop_while_waiting(loop.step_run(StepRequest(run_id="run-1")), script)

    usage = _saved(Path(loop.run_store.root_dir), "intent_check_usage.json")
    assert usage["lost_calls"] == 1 and usage["lost_call_max_usd"] > 0
    current_runtime().runs.clear()


async def test_a_stop_during_the_lesson_call_keeps_the_calls_record(monkeypatch, tmp_path: Path) -> None:
    current_runtime().runs.clear()
    monkeypatch.setenv("OPERON_LESSONS", "on")
    script = Script("hang")
    run = test_kan572_lessons.Run(monkeypatch, tmp_path, writer=_client(script))

    await _stop_while_waiting(run.step(), script)

    usage = _saved(tmp_path, "lesson_usage.json")
    assert usage["lost_calls"] == 1 and usage["lost_call_max_usd"] > 0
    current_runtime().runs.clear()


@pytest.mark.parametrize("check", ["done", "intent"])
def test_a_later_check_in_the_same_step_adds_to_the_usage_file(monkeypatch, tmp_path: Path, check: str) -> None:
    """A stopped step's folder is used again: the next check must not replace what the stopped one may have cost."""
    current_runtime().runs.clear()
    loop, _, _ = test_intent_check._setup(monkeypatch, tmp_path, [test_intent_check.PURCHASE], None)
    lost = ModelUsage(provider="gemini", model=MODEL, request_kind="image", lost_calls=1, lost_call_max_usd=0.5)
    billed = ModelUsage(
        provider="gemini", model=MODEL, request_kind="image", input_tokens=100, output_tokens=10,
        estimated_cost_usd=0.001, lost_calls=0,
    )
    ctx = SimpleNamespace(run_id="run-1", step_index=1, verification_debug=None)

    for number, usage in enumerate((lost, billed), 1):
        if check == "done":
            result = DoneCheckResult("error", error="x", usage=usage, prompt="p")
            loop._save_done_check(ctx, result, number, "done", None)
        else:
            result = IntentCheckResult("error", error="x", usage=usage, prompt="p")
            loop._save_intent_check("run-1", 1, result, "- click", None)

    step_dir = Path(loop._artifacts.before_path("run-1", 1)).resolve().parent
    saved = json.loads((step_dir / f"{check}_check_usage.json").read_text(encoding="utf-8"))
    assert (saved["lost_calls"], saved["lost_call_max_usd"], saved["request_count"]) == (1, 0.5, 2)
    assert (saved["input_tokens"], saved["estimated_cost_usd"]) == (100, 0.001)
    current_runtime().runs.clear()


LOST = ModelUsage(provider="gemini", model=MODEL, request_kind="image", lost_calls=1, lost_call_max_usd=0.5)


@pytest.mark.parametrize("billed", [True, False], ids=["billed", "no-usage"])
def test_the_done_checks_step_record_carries_what_the_usage_file_holds(monkeypatch, tmp_path: Path, billed) -> None:
    """The step log's record is what the run's usage is counted from, so it must hold the stopped check too."""
    current_runtime().runs.clear()
    loop, _, _ = test_intent_check._setup(monkeypatch, tmp_path, [test_intent_check.PURCHASE], None)
    step_dir = Path(loop._artifacts.before_path("run-1", 1)).resolve().parent
    step_dir.mkdir(parents=True, exist_ok=True)
    (step_dir / "done_check_usage.json").write_text(LOST.model_dump_json(), encoding="utf-8")
    ctx = SimpleNamespace(run_id="run-1", step_index=1, verification_debug=None)
    usage = test_done_check._usage() if billed else None

    loop._save_done_check(ctx, DoneCheckResult("error", error="x", usage=usage, prompt="p"), 2, "done", None)

    record = ctx.verification_debug.usage
    assert (record.lost_calls, record.request_count) == (1, 2 if billed else 1)
    assert ctx.verification_debug.usage_artifact_path == str(step_dir / "done_check_usage.json")
    current_runtime().runs.clear()


def _run_usage(monkeypatch, tmp_path: Path):
    (run_dir,) = [path.parent for path in (tmp_path / "runs").glob("*/state.json")]
    monkeypatch.setattr(run_usage, "_runs_root", lambda: tmp_path / "runs")
    return summarize_run_usage(run_dir.name)


def test_a_stopped_check_counts_in_the_run_total_when_the_next_one_answers(monkeypatch, tmp_path: Path) -> None:
    class AfterAStop(test_done_check.FakeChecker):
        async def generate_perception(self, prompt, screenshot_path):
            # What the stopped check left in this step's folder.
            (Path(screenshot_path).parent / "done_check_usage.json").write_text(LOST.model_dump_json(), encoding="utf-8")
            return await super().generate_perception(prompt, screenshot_path)

    checker = AfterAStop(test_done_check.ACCEPT, usage=test_done_check._usage())
    test_done_check._run(monkeypatch, tmp_path, test_done_check._scenario(), checker)

    assert _run_usage(monkeypatch, tmp_path).lost_calls == 1


@pytest.mark.parametrize("checked", [False, True], ids=["no-later-check", "later-check"])
def test_a_stopped_check_is_counted_once_in_a_logged_step(monkeypatch, tmp_path: Path, checked) -> None:
    """A resumed step may not check again: its log then has no record that points at the stopped check's file."""
    checker = test_done_check.FakeChecker(test_done_check.ACCEPT, usage=test_done_check._usage())
    test_done_check._run(monkeypatch, tmp_path, test_done_check._scenario(done_check_on=checked), checker)
    before = _run_usage(monkeypatch, tmp_path)
    if not checked:
        (run_dir,) = [path.parent for path in (tmp_path / "runs").glob("*/state.json")]
        (run_dir / "step_1" / "done_check_usage.json").write_text(LOST.model_dump_json(), encoding="utf-8")

    after = _run_usage(monkeypatch, tmp_path)

    assert after.request_count == before.request_count + (0 if checked else 1)
    assert after.lost_calls == (before.lost_calls if checked else (before.lost_calls or 0) + 1)


def test_a_windows_recorded_done_check_is_counted_once(monkeypatch, tmp_path: Path) -> None:
    checker = test_done_check.FakeChecker(test_done_check.ACCEPT, usage=test_done_check._usage())
    test_done_check._run(monkeypatch, tmp_path, test_done_check._scenario(), checker)
    before = _run_usage(monkeypatch, tmp_path)
    (run_dir,) = [path.parent for path in (tmp_path / "runs").glob("*/state.json")]
    entries = run_usage.load_entries(run_dir.name)
    (checked,) = [e for e in entries if getattr(e, "verification_debug", None) and e.verification_debug.usage]
    checked.verification_debug.usage_artifact_path = (
        rf"C:\Users\x\.operon\runs\{run_dir.name}\step_{checked.step_index}\done_check_usage.json"
    )

    parts = run_usage.usage_by_step(run_dir.name, entries)

    assert run_usage.total_usage(parts).request_count == before.request_count


@pytest.mark.parametrize("check", ["done", "intent"])
def test_the_checks_verdict_file_holds_what_its_usage_file_holds(monkeypatch, tmp_path: Path, check: str) -> None:
    current_runtime().runs.clear()
    loop, _, _ = test_intent_check._setup(monkeypatch, tmp_path, [test_intent_check.PURCHASE], None)
    step_dir = Path(loop._artifacts.before_path("run-1", 1)).resolve().parent
    ctx = SimpleNamespace(run_id="run-1", step_index=1, verification_debug=None)

    def save(usage: ModelUsage | None) -> object:
        if check == "done":
            result = DoneCheckResult("error", error="x", usage=usage, prompt="p")
            loop._save_done_check(ctx, result, 1, "done", None)
        else:
            loop._save_intent_check("run-1", 1, IntentCheckResult("error", error="x", usage=usage, prompt="p"), "- click", None)
        return json.loads((step_dir / f"{check}_check.json").read_text(encoding="utf-8"))["usage"]

    assert save(None) is None
    for usage in (LOST, test_done_check._usage(), None):
        kept = save(usage)
        assert kept == json.loads((step_dir / f"{check}_check_usage.json").read_text(encoding="utf-8"))
    assert (kept["lost_calls"], kept["request_count"]) == (1, 2)
    current_runtime().runs.clear()
