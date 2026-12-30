"""KAN-634: with ``OPERON_WAIT_BEFORE_GIVING_UP`` on a give-up waits for the person before the run ends."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image

from evals import replay as rp
from operon.agent import hitl
from operon.agent import loop as loop_module
from operon.agent.backends.browser_claude_computer_use import (
    BrowserClaudeComputerUseBackend,
)
from operon.agent.backends.model_adapter.registry import ModelProfile, resolve_profile
from operon.api.runtime.services import build_model_backend
from operon.clients.gemini_computer_use import GeminiComputerUseHttpClient
from operon.core.runtime import current_runtime
from operon.models.capture import CaptureFrame
from operon.models.common import (
    ModelErrorKind,
    RunFailureCause,
    RunStatus,
    RunTaskRequest,
    StepRequest,
    StopReason,
)
from operon.models.recovery import RecoveryStrategy
from operon.store.background_writer import bg_writer
from tests.agent.backends.model_adapter.conftest import (
    ScriptedChat,
    chat_reply,
    tool_call,
)
from tests.agent.backends.test_gemini_give_up import (
    ScriptedClient,
    _browser,
    _click,
    _give_up,
    _loop,
    _reply,
    _rows,
)

REASON = "the site needs a login I do not have"
TALK = "Which account should I use?"


class Hourglass:
    """The wait's sleep: nothing passes until the test says the 15 minutes are over."""

    def __init__(self) -> None:
        self.over = asyncio.Event()
        self.asked: list[float] = []

    async def sleep(self, seconds: float) -> None:
        self.asked.append(seconds)
        await self.over.wait()

    async def run_out(self, run_id: str) -> None:
        timer = current_runtime().run(run_id).give_up_timer
        assert timer is not None
        self.over.set()
        await timer


@pytest.fixture
def notices(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    told: list[str] = []
    monkeypatch.setattr(hitl, "notify_desktop", lambda **_: None)
    monkeypatch.setattr(hitl, "send_phone_notice", lambda title, intent, message: told.append(message))
    monkeypatch.setattr(hitl, "post_hitl_webhook", AsyncMock())
    monkeypatch.setattr(hitl, "start_escalation_timer", AsyncMock())
    return told


@pytest.fixture
def on(monkeypatch: pytest.MonkeyPatch, notices) -> Hourglass:
    monkeypatch.setenv("OPERON_WAIT_BEFORE_GIVING_UP", "on")
    hourglass = Hourglass()
    monkeypatch.setattr(loop_module, "_wait_sleep", hourglass.sleep)
    monkeypatch.setattr(loop_module, "_wait_clock", lambda: 1_000_000.0)
    return hourglass


def _ready(loop, executor: Mock):
    executor.aclose_run = AsyncMock()
    executor.stop_run_recording = AsyncMock()
    executor.restore_work_window = AsyncMock()
    return loop


def _gemini(tmp_path: Path, replies: list[dict]):
    backend, client = _browser(replies)
    loop, store, executor = _loop(tmp_path, backend)
    return _ready(loop, executor), store, executor, client


async def _start(loop, **limits) -> str:
    limits.setdefault("max_steps", 10)
    return (await loop.start_run(RunTaskRequest(intent="Buy the blue shirt", **limits))).run_id


async def _steps(loop, run_id: str, count: int):
    for _ in range(count):
        await loop.step_run(StepRequest(run_id=run_id))
    await bg_writer.flush()
    return await loop.run_store.get_run(run_id)


async def _waiting_run(tmp_path, replies=None, **limits):
    loop, store, executor, client = _gemini(tmp_path, replies or [_reply(_click()), _reply(_give_up())])
    run_id = await _start(loop, **limits)
    record = await _steps(loop, run_id, 2)
    assert record.status is RunStatus.WAITING_FOR_USER, record.status
    return loop, store, executor, client, run_id, record


def _ends(store, run_id: str) -> list[dict]:
    return [row for row in _rows(store, run_id) if row.get("kind") == "run_end" or "ended_at" in row]


async def test_a_give_up_waits_with_the_reason_and_ends_nothing(tmp_path, on, notices) -> None:
    loop, store, executor, client, run_id, record = await _waiting_run(tmp_path)

    assert record.stop_reason is StopReason.WAITING_FOR_USER
    assert record.failure_cause is None and record.failure_detail is None
    wait = record.give_up_wait
    assert (wait.said, wait.reason) == (REASON, f"Model gave up: {REASON}")
    assert wait.until == 1_000_000.0 + 900 and record.gave_up_waits == 1
    assert record.pause_reason == REASON == record.hitl_message and notices == [REASON]
    assert client.turns == 2 and _ends(store, run_id) == []
    executor.aclose_run.assert_not_awaited()
    step = [row for row in _rows(store, run_id) if "recovery_decision" in row][-1]
    assert step["recovery_decision"]["stop_reason"] == StopReason.WAITING_FOR_USER.value
    assert step["recovery_decision"]["strategy"] == RecoveryStrategy.STOP.value
    assert step["verification_result"]["stop_condition_met"] is False
    await asyncio.sleep(0)
    assert on.asked == [900.0]


async def test_fifteen_minutes_pass_and_the_run_ends_as_the_give_up_would_have(tmp_path, on) -> None:
    loop, store, executor, client, run_id, _ = await _waiting_run(tmp_path)
    ended: list[tuple[str, RunStatus]] = []
    loop.on_gave_up_ended = lambda run, status: ended.append((run, status))

    await on.run_out(run_id)
    await bg_writer.flush()
    record = await store.get_run(run_id)

    assert record.status is RunStatus.FAILED and record.stop_reason is StopReason.COMPLETION_UNVERIFIED
    assert record.failure_cause is RunFailureCause.MODEL_GAVE_UP
    assert record.failure_detail == f"Model gave up: {REASON}"
    assert record.give_up_wait is None and record.efficiency is not None
    [end] = _ends(store, run_id)
    assert end["status"] == "failed" and end["reason"] == record.failure_detail
    assert client.turns == 2 and ended == [(run_id, RunStatus.FAILED)]
    executor.aclose_run.assert_awaited_once_with(run_id)


async def test_end_task_ends_it_once_and_drops_the_timer(tmp_path, on) -> None:
    loop, store, executor, _, run_id, _ = await _waiting_run(tmp_path)
    timer = current_runtime().run(run_id).give_up_timer

    await loop.end_gave_up(run_id)
    with pytest.raises(ValueError):
        await loop.end_gave_up(run_id)
    await asyncio.sleep(0)

    record = await store.get_run(run_id)
    assert record.status is RunStatus.FAILED and record.failure_cause is RunFailureCause.MODEL_GAVE_UP
    assert timer.cancelled() and current_runtime().run(run_id).give_up_timer is None
    executor.aclose_run.assert_awaited_once_with(run_id)


async def test_words_only_waits_too_and_counts_again_from_zero(tmp_path, on) -> None:
    chat = ScriptedChat([chat_reply(content=TALK)])
    profile = ModelProfile(
        name="qwen3-vl-32b", adapter="openai_compat", model="Qwen/Qwen3-VL-32B-Instruct", coords="relative_1000"
    )
    loop, store, executor = _loop(tmp_path, build_model_backend("browser", profile=profile, client=chat))
    _ready(loop, executor)
    run_id = await _start(loop)

    record = await _steps(loop, run_id, 3)

    assert record.status is RunStatus.WAITING_FOR_USER
    assert record.give_up_wait.cause is RunFailureCause.MODEL_ONLY_TALKED
    assert record.pause_reason == TALK and "3 times in a row" in record.give_up_wait.reason
    await loop.resume_run(run_id, answer="Use the work one")
    record = await _steps(loop, run_id, 2)
    assert record.status is RunStatus.RUNNING and record.words_only_streak == 2
    record = await _steps(loop, run_id, 1)
    assert record.status is RunStatus.WAITING_FOR_USER and record.gave_up_waits == 2
    await loop.end_gave_up(run_id)
    record = await store.get_run(run_id)
    assert record.failure_cause is RunFailureCause.MODEL_ONLY_TALKED
    assert record.stop_reason is StopReason.MODEL_ONLY_TALKED


@pytest.mark.parametrize("how", ["approve", "bare_no"])
async def test_there_is_nothing_to_approve(tmp_path, on, how) -> None:
    loop, store, _, _, run_id, record = await _waiting_run(tmp_path)
    before = record.model_dump()

    with pytest.raises(ValueError, match="nothing to approve"):
        await loop.resume_run(run_id, approve_gated_action=how == "approve")

    assert (await store.get_run(run_id)).model_dump() == before
    assert current_runtime().run(run_id).give_up_timer is not None


async def test_a_second_give_up_waits_again_with_the_new_reason(tmp_path, on) -> None:
    replies = [_reply(_click()), _reply(_give_up()), _reply(_click()), _reply(_give_up("still a robot check"))]
    loop, store, _, _, run_id, first = await _waiting_run(tmp_path, replies)
    asked = first.question_id()

    await loop.resume_run(run_id, answer="try Bing")
    record = await _steps(loop, run_id, 2)

    assert record.status is RunStatus.WAITING_FOR_USER and record.gave_up_waits == 2
    assert record.pause_reason == "still a robot check" and record.question_id() != asked
    with pytest.raises(ValueError):
        await loop.end_gave_up(run_id, asked)  # an answer to the old question
    assert (await store.get_run(run_id)).status is RunStatus.WAITING_FOR_USER


async def test_no_limit_runs_while_the_person_is_in_control_and_hand_back_goes_on(tmp_path, on) -> None:
    replies = [_reply(_click()), _reply(_give_up()), _reply(_click())]
    loop, store, executor, client, run_id, _ = await _waiting_run(tmp_path, replies)
    timer = current_runtime().run(run_id).give_up_timer

    await loop.take_over(run_id)
    await asyncio.sleep(0)
    on.over.set()
    record = await store.get_run(run_id)

    assert timer.cancelled() and current_runtime().run(run_id).give_up_timer is None
    assert record.in_takeover and record.give_up_wait is None and record.status is RunStatus.WAITING_FOR_USER
    with pytest.raises(ValueError):
        await loop.end_gave_up(run_id)
    await loop.hand_back(run_id)
    record = await _steps(loop, run_id, 1)
    assert record.status is RunStatus.RUNNING and record.approval_count == 0 and record.takeover_count == 1
    assert client.turns == 3
    executor.aclose_run.assert_not_awaited()


@pytest.mark.parametrize("first", ["take_over", "timer"])
async def test_the_timer_and_take_over_at_the_same_moment_leave_one_of_them(tmp_path, on, first) -> None:
    loop, store, executor, _, run_id, record = await _waiting_run(tmp_path)
    question = record.question_id()
    calls = [loop.take_over(run_id), loop.end_gave_up(run_id, question)]
    if first == "timer":
        calls.reverse()

    results = await asyncio.gather(*calls, return_exceptions=True)
    record = await store.get_run(run_id)

    assert sum(isinstance(result, ValueError) for result in results) == 1
    if record.in_takeover:
        assert record.status is RunStatus.WAITING_FOR_USER
        executor.aclose_run.assert_not_awaited()
    else:
        assert record.status is RunStatus.FAILED and record.takeover_count == 0


def _says_done() -> list[dict]:
    done = {
        "perception": {"summary": "s", "page_hint": "unknown", "visible_elements": [], "confidence": 0.5},
        "action": {"action_type": "stop"}, "rationale": "All done.", "confidence": 0.9, "active_subgoal": "s",
        "model_content": {"parts": [{"text": "All done."}]},
    }
    return [_reply(_click()), done]


@pytest.mark.parametrize("why", ["finished", "stopped", "max_steps", "money", "task_time", "step_time", "off"])
async def test_no_wait(tmp_path, on, monkeypatch, why) -> None:
    replies = _says_done() if why == "finished" else [_reply(_click()), _reply(_give_up())]
    loop, store, executor, client = _gemini(tmp_path, replies)
    limits: dict = {
        "max_steps": {"max_steps": 2}, "money": {"max_cost_usd": 1.0}, "task_time": {"max_minutes": 1.0},
        "step_time": {"max_step_seconds": 60.0},
    }.get(why, {})
    now = [0.0]
    monkeypatch.setattr(loop_module, "_task_clock", lambda: now[0])
    monkeypatch.setattr(loop_module, "run_spend_usd", lambda _dir: 5.0 if why == "money" and client.turns == 2 else 0.0)
    real = client.generate_turn
    run_id = await _start(loop, **limits)

    async def turn(*, contents):
        if client.turns == 1:
            now[0] += 100.0 if why in ("task_time", "step_time") else 0.0
            if why == "stopped":
                await store.set_status(run_id, RunStatus.CANCELLED)
        return await real(contents=contents)

    client.generate_turn = turn
    if why == "off":
        monkeypatch.setenv("OPERON_WAIT_BEFORE_GIVING_UP", "off")

    record = await _steps(loop, run_id, 2)

    expected = {"finished": RunStatus.SUCCEEDED, "stopped": RunStatus.CANCELLED}.get(why, RunStatus.FAILED)
    assert record.status is expected
    assert record.give_up_wait is None and record.gave_up_waits == 0 and on.asked == []
    assert current_runtime().run(run_id).give_up_timer is None


class _Down(Exception):
    pass


def _fails(kind: str) -> Exception:
    from operon.agent.backends.base import ModelBlockedError
    from operon.agent.backends.model_adapter.transports.openai_compat import (
        ModelTransportError,
    )
    from operon.environments.base import EnvironmentUnavailableError

    return {
        "crashed": RuntimeError("boom"),
        "unreached": ModelTransportError("down", status=503),
        "refused": ModelBlockedError("no"),
        "computer": EnvironmentUnavailableError("gone"),
    }[kind]


@pytest.mark.parametrize("why", ["crashed", "unreached", "refused", "computer"])
async def test_no_wait_after_an_error(tmp_path, on, why) -> None:
    loop, store, _, client = _gemini(tmp_path, [_reply(_click())])
    run_id = await _start(loop)
    await _steps(loop, run_id, 1)

    async def turn(*, contents):
        raise _fails(why)

    client.generate_turn = turn
    record = await _steps(loop, run_id, 1)

    assert record.status is RunStatus.FAILED
    assert record.give_up_wait is None and record.gave_up_waits == 0 and on.asked == []
    if why == "unreached":
        assert record.model_error_kind is ModelErrorKind.SERVICE_PROBLEM


# -- going on: every answer format gets a valid next request with a new screenshot -------------


def _shades(loop, root: Path) -> None:
    """A different screen every step, so a fresh screenshot can be told from an old one."""
    count = [0]

    async def capture(record) -> CaptureFrame:
        count[0] += 1
        path = root / f"shade_{count[0]}.png"
        Image.new("RGB", (1280, 800), (count[0] * 40, 90, 120)).save(path)
        return CaptureFrame(artifact_path=str(path), width=1280, height=800)

    loop.capture_service = SimpleNamespace(capture=capture)


def _images(value) -> list[bytes]:
    """Every picture in a request, as the shade of its first pixel."""
    found: list[bytes] = []
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        for item in value:
            found += _images(item)
        return found
    data = value
    if isinstance(data, str) and data.startswith("data:image"):
        data = data.split(",", 1)[1]
    if isinstance(data, str) and data.startswith(("iVBOR", "/9j/")):
        data = base64.b64decode(data)
    if isinstance(data, bytes) and data.startswith((b"\x89PNG", b"\xff\xd8")):
        pixel = Image.open(io.BytesIO(data)).convert("RGB").getpixel((5, 5))
        found.append(bytes([round(pixel[0] / 40)]))
    return found


class _Kept:
    """Wraps a replay client's call and keeps a copy of what each request held."""

    def __init__(self, client, name: str) -> None:
        self.requests: list = []
        real = getattr(client, name)

        async def call(*args, **kwargs):
            kept = args[0] if args else kwargs.get("messages") or kwargs.get("input_items") or kwargs.get("contents")
            self.requests.append(list(kept))
            return await real(*args, **kwargs)

        setattr(client, name, call)


def _format(fmt: str, monkeypatch):
    """A backend of one answer format whose model clicks, gives up, then clicks."""
    if fmt == "gemini":
        client = ScriptedClient([_reply(_click()), _reply(_give_up()), _reply(_click())])
        backend, _ = _browser([])
        client.build_function_response_content = GeminiComputerUseHttpClient.build_function_response_content
        backend.client = client
        return backend, _Kept(client, "generate_turn")
    monkeypatch.setenv("OPERON_GIVE_UP_LINE", "on")
    words = f"Model gave up: {REASON}"
    if fmt == "claude":
        def used(number: int) -> dict:
            args = {"coordinate": [10, 10]}
            return {"content": [{"type": "tool_use", "id": f"t{number}", "name": "left_click", "toolset_name": "computer", "input": args}],
                    "stop_reason": "tool_use"}

        client = rp.ClaudeReplayClient(
            [used(1), {"content": [{"type": "text", "text": words}], "stop_reason": "end_turn"}, used(2)]
        )
        return (BrowserClaudeComputerUseBackend(client=client, prompt_path=_prompt("browser_claude_computer_use")),
                _Kept(client, "generate_turn"))
    if fmt == "openai_responses":
        def click(number: int) -> dict:
            call = {"type": "computer_call", "call_id": f"c{number}", "actions": [
                {"type": "click", "x": 10, "y": 10, "button": "left"}], "pending_safety_checks": []}
            return {"id": f"r{number}", "output": [call], "status": "completed"}

        said = {"id": "r2", "status": "completed", "output": [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": words}]}]}
        client = rp.ResponsesReplayClient([click(1), said, click(3)])
        backend = build_model_backend("browser", profile=resolve_profile("openai-computer-use"), client=client)
        return backend, _Kept(client, "create")
    client = rp.ChatReplayClient([
        chat_reply(tool_calls=[tool_call("click", "a", x=500, y=100)]),
        chat_reply(tool_calls=[tool_call("fail", "b", reason=REASON)]),
        chat_reply(tool_calls=[tool_call("click", "c", x=500, y=100)]),
    ])
    profile = ModelProfile(
        name="qwen3-vl-32b", adapter="openai_compat", model="Qwen/Qwen3-VL-32B-Instruct", coords="relative_1000"
    )
    return build_model_backend("browser", profile=profile, client=client), _Kept(client, "chat")


def _prompt(name: str) -> Path:
    from operon.core.paths import prompts_dir

    return prompts_dir() / f"{name}_prompt.txt"


def _unanswered(fmt: str, requests: list) -> set[str]:
    """The model's calls in the last request that no result answers."""
    asked: set[str] = set()
    answered: set[str] = set()

    def walk(value) -> None:
        if isinstance(value, list):
            for item in value:
                walk(item)
        if not isinstance(value, dict):
            return
        if value.get("type") == "tool_use":
            asked.add(value["id"])
        if value.get("type") == "tool_result":
            answered.add(value["tool_use_id"])
        for call in value.get("tool_calls") or []:
            asked.add(call["id"])
        if value.get("role") == "tool":
            answered.add(value["tool_call_id"])
        for item in value.values():
            walk(item)

    walk(requests[-1])
    if fmt == "gemini":
        parts = [part for content in requests[-1] for part in content.get("parts", [])]
        calls = sum("function_call" in part for part in parts)
        replies = sum("function_response" in part for part in parts)
        return set() if calls == replies else {f"{calls} calls, {replies} answers"}
    if fmt == "openai_responses":  # the service holds the calls: the input answers the last one
        answers = [item for item in requests[-1] if str(item.get("type", "")).endswith("call_output")]
        return {item["call_id"] for item in answers} - {"c1"} if answers else set()
    return asked - answered


@pytest.mark.parametrize("how", ["typed", "handed_back"])
@pytest.mark.parametrize("fmt", ["gemini", "claude", "openai_responses", "openai_chat"])
async def test_every_format_goes_on_with_a_valid_request_and_a_new_screenshot(
    tmp_path, on, monkeypatch, fmt, how
) -> None:
    backend, sent = _format(fmt, monkeypatch)
    loop, _, executor = _loop(tmp_path, backend)
    _ready(loop, executor)
    _shades(loop, tmp_path)
    run_id = await _start(loop)
    record = await _steps(loop, run_id, 2)
    assert record.status is RunStatus.WAITING_FOR_USER and record.pause_reason == REASON, record.status

    if how == "typed":
        await loop.resume_run(run_id, answer="try Bing")
    else:
        await loop.take_over(run_id)
        await loop.hand_back(run_id)
    record = await _steps(loop, run_id, 1)

    assert record.status is RunStatus.RUNNING and len(sent.requests) == 3
    last = sent.requests[-1]
    assert _unanswered(fmt, sent.requests) == set()
    assert _images(last[-1:] if fmt != "openai_responses" else last)[-1] == bytes([3])  # the third screen
    said = json.dumps(last, default=str)
    assert ("try Bing" if how == "typed" else "handed it back") in said
    assert ("You gave up, and the person answered" in said) is (how == "typed")


# -- what is kept of the reason ----------------------------------------------------------------


async def test_the_reason_is_masked_in_every_file_and_shows_no_hidden_characters(tmp_path, on, monkeypatch) -> None:
    from operon.core import vault

    value = "zq7" + "Xk9pw" + "Lm2"  # built from pieces so no scan reads it as a key
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("pw", value)
    reason = f"the box rejects {value} ‮now"
    loop, store, _, _, run_id, record = await _waiting_run(tmp_path, [_reply(_click()), _reply(_give_up(reason))])

    assert value not in record.pause_reason and "‮" not in record.pause_reason
    assert "\\u202e" in record.pause_reason
    await loop.end_gave_up(run_id)
    await bg_writer.flush()
    for path in (tmp_path / "runs").rglob("*"):
        if path.is_file():
            assert value.encode() not in path.read_bytes(), path


# -- a recording of a run a person helped ------------------------------------------------------


@pytest.mark.parametrize("helped", [True, False])
async def test_a_replay_passes_the_wait_the_run_had(tmp_path, on, helped) -> None:
    turns = [_reply(_click()), _reply(_give_up())] + ([_reply(_click())] if helped else [])

    with rp.loop_environment({"OPERON_WAIT_BEFORE_GIVING_UP": "true"}):
        run = await rp.run_turns(
            turns, mode="browser", intent="Buy the blue shirt", width=1280, height=800,
            root=tmp_path / "replay", max_steps=len(turns),
        )

    assert [action["action_type"] for action in run.actions] == ["click", "stop", "click"][: len(turns)]
    assert run.extra_turns == 0 and run.turns_used == len(turns)


async def test_the_reason_keeps_the_joiners_and_its_lines(tmp_path, on) -> None:
    joined = "\U0001f469\u200d\U0001f4bb \u0645\u06cc\u200c\u062e"
    *_, record = await _waiting_run(tmp_path, [_reply(_click()), _reply(_give_up(f"{joined}\r\nnext \x1b line"))])

    assert record.pause_reason == f"{joined}\nnext \\x1b line"
