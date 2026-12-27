"""KAN-550: a normal task stops by itself at a dollar limit and at a time limit."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image
from pydantic import ValidationError

from operon.agent import loop as loop_module
from operon.agent.backends.model_adapter.backend import (
    GAVE_UP_PREFIX,
    ModelAdapterBackend,
)
from operon.agent.backends.model_adapter.registry import ModelProfile
from operon.agent.loop import AgentLoop
from operon.agent.policy.thin import OwnDoneVerifier, ThinPolicy, ThinRecovery
from operon.core.paths import prompts_dir
from operon.core.settings import Settings
from operon.models.capture import CaptureFrame
from operon.models.common import (
    FailureCategory,
    RunFailureCause,
    RunStatus,
    RunTaskRequest,
    StepRequest,
    StopReason,
)
from operon.models.execution import ExecutedAction
from operon.models.policy import AgentAction
from operon.models.state import AgentState
from operon.models.usage import ModelUsage, run_spend_usd
from operon.store.run_store import FileBackedRunStore

from .backends.model_adapter.conftest import ScriptedChat, chat_reply, tool_call

PROFILE = ModelProfile(name="qwen3-vl-32b", adapter="openai_compat", model="Qwen/Qwen3-VL-32B-Instruct", coords="relative_1000")
WAIT = chat_reply(tool_calls=[tool_call("wait", seconds=1)])
DONE = chat_reply(tool_calls=[tool_call("done", summary="opened it")])


class PricedChat(ScriptedChat):
    """Every call costs ``cost`` dollars; ``delay`` seconds pass before it answers."""

    def __init__(self, replies, cost: float = 0.0, delay: float = 0.0) -> None:
        super().__init__(replies)
        self.cost, self.delay = cost, delay

    async def chat(self, messages, *, tools):
        if self.delay:
            await asyncio.sleep(self.delay)
        return await super().chat(messages, tools=tools)

    def latest_usage(self) -> ModelUsage:
        return ModelUsage(
            provider="openai_compat", model=PROFILE.model, request_kind="computer_use",
            input_tokens=1200, output_tokens=40, total_tokens=1240, estimated_cost_usd=self.cost,
        )


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    fake = Clock()
    monkeypatch.setattr(loop_module, "_task_clock", fake)
    return fake


def _loop(tmp_path: Path, client: ScriptedChat, on_execute=None) -> tuple[AgentLoop, FileBackedRunStore, Mock]:
    run_store = FileBackedRunStore(root_dir=tmp_path / "runs")
    backend = ModelAdapterBackend(
        profile=PROFILE, client=client, environment="browser",
        task_prompt_path=prompts_dir() / "model_adapter_task_prompt.txt",
    )

    async def capture(record) -> CaptureFrame:
        path = run_store.root_dir / record.run_id / f"step_{record.step_count + 1}" / "before.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (1280, 800), "white").save(path)
        return CaptureFrame(artifact_path=str(path), width=1280, height=800)

    async def execute(action: AgentAction) -> ExecutedAction:
        if on_execute is not None:
            await on_execute(action)
        return ExecutedAction(action=action, success=True, detail="ok")

    executor = Mock()
    executor.execute = AsyncMock(side_effect=execute)
    loop = AgentLoop(
        capture_service=SimpleNamespace(capture=capture),
        perception_service=backend,
        run_store=run_store,
        policy_service=ThinPolicy(backend),
        executor=executor,
        verifier_service=OwnDoneVerifier(gave_up_prefix=GAVE_UP_PREFIX),
        recovery_manager=ThinRecovery(),
    )
    return loop, run_store, executor


async def _start(loop: AgentLoop, **limits) -> str:
    run = await loop.start_run(RunTaskRequest(intent="Open the Products page", max_steps=10, **limits))
    return run.run_id


async def _step(loop: AgentLoop, run_id: str):
    return await loop.step_run(StepRequest(run_id=run_id))


def _last_row(run_store: FileBackedRunStore, run_id: str) -> dict:
    text = (run_store.root_dir / run_id / "run.jsonl").read_text(encoding="utf-8")
    return json.loads([line for line in text.splitlines() if line.strip()][-1])


async def _assert_stopped(run_store, run_id: str, reason: StopReason, cause: RunFailureCause, names: str) -> AgentState:
    state = await run_store.get_run(run_id)
    assert state.status is RunStatus.FAILED
    assert state.stop_reason is reason and state.failure_cause is cause
    assert names in (state.failure_detail or ""), state.failure_detail
    row = _last_row(run_store, run_id)
    assert row["record_type"] == "run_end" and row["failure_cause"] == cause.value
    assert row["failure"]["category"] == FailureCategory(reason.value).value
    return state


# --- dollars ---------------------------------------------------------------------------


async def test_the_dollar_limit_stops_the_run_and_the_next_action_does_not_run(tmp_path) -> None:
    client = PricedChat([WAIT], cost=0.6)
    loop, run_store, executor = _loop(tmp_path, client)
    run_id = await _start(loop, max_cost_usd=1.0)

    assert (await _step(loop, run_id)).status is RunStatus.RUNNING
    ran = executor.execute.await_count
    response = await _step(loop, run_id)

    assert response.status is RunStatus.FAILED
    assert executor.execute.await_count == ran
    state = await _assert_stopped(
        run_store, run_id, StopReason.COST_LIMIT_REACHED, RunFailureCause.COST_LIMIT, "OPERON_MAX_TASK_USD"
    )
    assert "$1.20" in state.failure_detail and "$1.00" in state.failure_detail
    assert len(client.requests) == 2


async def test_the_dollar_limit_comes_from_the_setting(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_MAX_TASK_USD", "0.5")
    loop, run_store, executor = _loop(tmp_path, PricedChat([WAIT], cost=0.6))
    run_id = await _start(loop)

    assert (await _step(loop, run_id)).status is RunStatus.FAILED
    executor.execute.assert_not_awaited()
    assert (await run_store.get_run(run_id)).max_cost_usd == 0.5


async def test_a_done_over_the_dollar_limit_is_not_thrown_away(tmp_path) -> None:
    loop, run_store, _ = _loop(tmp_path, PricedChat([DONE], cost=5.0))
    run_id = await _start(loop, max_cost_usd=1.0)

    assert (await _step(loop, run_id)).status is RunStatus.SUCCEEDED


async def test_money_already_spent_stops_the_step_before_any_model_call(tmp_path) -> None:
    client = PricedChat([WAIT])
    loop, run_store, _ = _loop(tmp_path, client)
    run_id = await _start(loop, max_cost_usd=1.0)
    (run_store.root_dir / run_id).mkdir(parents=True, exist_ok=True)
    (run_store.root_dir / run_id / "planner_usage.json").write_text(
        PricedChat([], cost=1.0).latest_usage().model_dump_json(), encoding="utf-8"
    )

    assert (await _step(loop, run_id)).status is RunStatus.FAILED
    assert client.requests == []


async def test_a_stop_that_lands_with_the_limit_wins(tmp_path) -> None:
    client = PricedChat([WAIT], cost=5.0)
    loop, run_store, executor = _loop(tmp_path, client)
    run_id = await _start(loop, max_cost_usd=1.0)
    answer = client.chat

    async def chat(messages, *, tools):
        await run_store.set_status(run_id, RunStatus.CANCELLED)
        return await answer(messages, tools=tools)

    client.chat = chat

    assert (await _step(loop, run_id)).status is RunStatus.CANCELLED
    state = await run_store.get_run(run_id)
    assert state.status is RunStatus.CANCELLED and state.failure_cause is None
    executor.execute.assert_not_awaited()


async def test_zero_turns_the_limits_off(tmp_path, clock) -> None:
    async def slow(action):
        clock.now += 10_000

    loop, run_store, _ = _loop(tmp_path, PricedChat([WAIT], cost=50.0), on_execute=slow)
    run_id = await _start(loop, max_cost_usd=0, max_minutes=0, max_step_seconds=0)

    for _ in range(3):
        assert (await _step(loop, run_id)).status is RunStatus.RUNNING
    state = await run_store.get_run(run_id)
    assert (state.max_cost_usd, state.max_minutes, state.max_step_seconds) == (None, None, None)


def test_spend_counts_every_usage_file_and_lost_calls_and_skips_what_it_cannot_price(tmp_path) -> None:
    def write(path: Path, **fields) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        usage = ModelUsage(provider="openai", model="m", request_kind="k", **fields)
        path.write_text(usage.model_dump_json(), encoding="utf-8")

    write(tmp_path / "planner_usage.json", estimated_cost_usd=0.5)
    write(tmp_path / "step_1" / "model_usage.json", estimated_cost_usd=0.25, lost_calls=1, lost_call_max_usd=2.0)
    write(tmp_path / "step_1" / "done_check_usage.json", estimated_cost_usd=0.125)
    write(tmp_path / "step_2" / "model_usage.json")  # an unpriced model
    (tmp_path / "step_2" / "intent_check_usage.json").write_text("{not json", encoding="utf-8")

    assert run_spend_usd(tmp_path) == pytest.approx(2.875)
    assert run_spend_usd(tmp_path / "no-such-run") == 0.0


# --- time ------------------------------------------------------------------------------


async def test_the_task_time_limit_stops_the_run(tmp_path, clock) -> None:
    async def slow(action):
        clock.now += 40

    loop, run_store, _ = _loop(tmp_path, PricedChat([WAIT]), on_execute=slow)
    run_id = await _start(loop, max_minutes=1)

    assert (await _step(loop, run_id)).status is RunStatus.RUNNING
    assert (await _step(loop, run_id)).status is RunStatus.FAILED
    state = await _assert_stopped(
        run_store, run_id, StopReason.TIME_LIMIT_REACHED, RunFailureCause.TIME_LIMIT, "OPERON_MAX_TASK_MINUTES"
    )
    assert state.active_seconds == pytest.approx(80)


async def test_time_already_used_up_ends_the_run_before_any_model_call(tmp_path) -> None:
    client = PricedChat([WAIT])
    loop, run_store, _ = _loop(tmp_path, client)
    run_id = await _start(loop, max_minutes=1)
    (await run_store.get_run(run_id)).active_seconds = 60

    assert (await _step(loop, run_id)).status is RunStatus.FAILED
    assert client.requests == []


async def test_waiting_for_the_person_does_not_count(tmp_path, clock) -> None:
    async def slow(action):
        clock.now += 10

    loop, run_store, _ = _loop(tmp_path, PricedChat([WAIT]), on_execute=slow)
    run_id = await _start(loop, max_minutes=1)
    await _step(loop, run_id)
    await loop.pause_run(run_id)
    clock.now += 3600
    await loop.resume_run(run_id)

    assert (await _step(loop, run_id)).status is RunStatus.RUNNING
    assert (await run_store.get_run(run_id)).active_seconds == pytest.approx(20)


async def test_a_hung_model_call_hits_the_step_limit(tmp_path) -> None:
    loop, run_store, executor = _loop(tmp_path, PricedChat([WAIT], delay=30))
    run_id = await _start(loop, max_step_seconds=0.3)

    response = await asyncio.wait_for(_step(loop, run_id), timeout=10)

    assert response.status is RunStatus.FAILED
    executor.execute.assert_not_awaited()
    state = await _assert_stopped(
        run_store, run_id, StopReason.TIME_LIMIT_REACHED, RunFailureCause.TIME_LIMIT, "OPERON_MAX_STEP_SECONDS"
    )
    assert state.active_seconds > 0.2


@pytest.mark.parametrize(
    ("limits", "names"),
    [({"max_step_seconds": 1.0}, "OPERON_MAX_STEP_SECONDS"),
     ({"max_minutes": 1 / 60, "max_step_seconds": 0}, "OPERON_MAX_TASK_MINUTES")],
)
async def test_typing_that_outlasts_a_limit_finishes_before_the_run_is_failed(tmp_path, limits, names) -> None:
    """An input thread cannot be cancelled: ending the run under it would leave it typing into a cleaned-up run."""
    events: list[str] = []

    def type_slowly() -> None:
        # Twice the 1 s limit. The limit must not fire before typing starts: the action started at most 0.22 s into
        # the step (8 processes at once on 4 CPUs, 160 runs), so the margin is about 4.5 times.
        time.sleep(2.0)
        events.append("typed")

    async def type_it(action):
        await asyncio.to_thread(type_slowly)

    click = chat_reply(tool_calls=[tool_call("click", x=5, y=5)])
    loop, run_store, executor = _loop(tmp_path, PricedChat([click]), on_execute=type_it)
    executor.aclose_run = AsyncMock(side_effect=lambda run_id: events.append("cleanup"))
    run_id = await _start(loop, **limits)

    response = await asyncio.wait_for(_step(loop, run_id), timeout=20)

    assert response.status is RunStatus.FAILED
    assert events == ["typed", "cleanup"]
    await _assert_stopped(run_store, run_id, StopReason.TIME_LIMIT_REACHED, RunFailureCause.TIME_LIMIT, names)


async def test_the_first_steps_navigation_is_not_cancelled_by_the_step_limit(tmp_path, monkeypatch) -> None:
    events: list[str] = []

    async def navigate_slowly(action):
        await asyncio.sleep(1.0)
        events.append(action.action_type.value)

    client = PricedChat([WAIT])
    loop, run_store, _ = _loop(tmp_path, client, on_execute=navigate_slowly)
    # The limit must not fire before the navigation starts: it started at most 0.012 s into the step (8 processes
    # at once on 4 CPUs, 160 runs), so 0.3 s is about 25 times that.
    run_id = await _start(loop, max_step_seconds=0.3)
    monkeypatch.setattr(loop, "_test_safe_mode_enabled", lambda: False)

    assert (await asyncio.wait_for(_step(loop, run_id), timeout=20)).status is RunStatus.FAILED
    assert events == ["navigate"]
    assert client.requests == []  # the step was already over its limit: no model call after it
    assert (await run_store.get_run(run_id)).failure_cause is RunFailureCause.TIME_LIMIT


@pytest.mark.parametrize("limits", [{"max_cost_usd": 1.0}, {"max_minutes": 1}, {"max_step_seconds": 5}])
async def test_a_limit_message_names_only_the_setting(tmp_path, clock, limits) -> None:
    async def slow(action):
        clock.now += 100

    loop, run_store, _ = _loop(tmp_path, PricedChat([WAIT], cost=0.6), on_execute=slow)
    run_id = await _start(loop, **{"max_cost_usd": 0, "max_minutes": 0, "max_step_seconds": 0, **limits})
    for _ in range(3):
        await _step(loop, run_id)

    detail = (await run_store.get_run(run_id)).failure_detail
    assert "OPERON_MAX_" in detail and "on one run" not in detail and "max_" not in detail


async def test_the_time_left_for_the_task_cuts_a_step_short(tmp_path) -> None:
    loop, run_store, _ = _loop(tmp_path, PricedChat([WAIT], delay=30))
    run_id = await _start(loop, max_minutes=0.005, max_step_seconds=0)

    assert (await asyncio.wait_for(_step(loop, run_id), timeout=10)).status is RunStatus.FAILED
    assert "OPERON_MAX_TASK_MINUTES" in (await run_store.get_run(run_id)).failure_detail


async def test_another_timeout_error_is_not_taken_for_the_limit(tmp_path, monkeypatch) -> None:
    loop, run_store, _ = _loop(tmp_path, PricedChat([WAIT]))
    run_id = await _start(loop)

    async def broken(record):
        raise TimeoutError("the screen grab gave up")

    monkeypatch.setattr(loop.capture_service, "capture", broken)

    with pytest.raises(TimeoutError, match="screen grab"):
        await _step(loop, run_id)
    assert (await run_store.get_run(run_id)).failure_cause is None


@pytest.mark.parametrize("error", [OSError("device closed"), AttributeError("a bug while unwinding")])
async def test_an_error_raised_while_the_deadline_unwinds_is_not_hidden(tmp_path, monkeypatch, error) -> None:
    loop, run_store, _ = _loop(tmp_path, PricedChat([WAIT]))
    run_id = await _start(loop, max_step_seconds=0.3)

    async def broken(record):
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            raise error from None

    monkeypatch.setattr(loop.capture_service, "capture", broken)

    if isinstance(error, AttributeError):  # a bug: strict errors (on in tests) raise it
        with pytest.raises(AttributeError, match="while unwinding"):
            await _step(loop, run_id)
        return
    assert (await _step(loop, run_id)).status is RunStatus.FAILED
    state = await run_store.get_run(run_id)
    assert state.failure_cause is RunFailureCause.TIME_LIMIT
    assert state.recovered_errors.get("step_deadline") == 1


async def test_the_deadlines_own_timeout_is_not_counted_as_an_error(tmp_path) -> None:
    loop, run_store, _ = _loop(tmp_path, PricedChat([WAIT], delay=30))
    run_id = await _start(loop, max_step_seconds=0.3)

    await asyncio.wait_for(_step(loop, run_id), timeout=20)

    assert "step_deadline" not in (await run_store.get_run(run_id)).recovered_errors


def test_a_usage_file_that_cannot_be_read_is_logged_and_a_missing_one_is_not(tmp_path, caplog) -> None:
    assert run_spend_usd(tmp_path) == 0.0  # no planner_usage.json: nothing to say
    assert caplog.records == []
    bad = tmp_path / "step_1" / "model_usage.json"
    bad.parent.mkdir()
    bad.write_text("{not json", encoding="utf-8")

    assert run_spend_usd(tmp_path) == 0.0
    assert [r.levelname for r in caplog.records] == ["WARNING"]
    assert "model_usage.json" in caplog.text


# --- settings, request and saved state -------------------------------------------------


def test_limit_settings_default_on_and_a_bad_value_never_means_no_limit() -> None:
    plain = Settings.from_env({})
    assert (plain.max_task_usd, plain.max_task_minutes, plain.max_step_seconds) == (1.0, 30.0, 300.0)
    off = Settings.from_env({"OPERON_MAX_TASK_USD": "0", "OPERON_MAX_TASK_MINUTES": "0", "OPERON_MAX_STEP_SECONDS": "0"})
    assert (off.max_task_usd, off.max_task_minutes, off.max_step_seconds) == (0.0, 0.0, 0.0)
    for bad in ("-1", "nan", "inf", "lots", ""):
        s = Settings.from_env({"OPERON_MAX_TASK_USD": bad, "OPERON_MAX_TASK_MINUTES": bad, "OPERON_MAX_STEP_SECONDS": bad})
        assert (s.max_task_usd, s.max_task_minutes, s.max_step_seconds) == (1.0, 30.0, 300.0), bad
        assert len(s.warnings) == 3, bad


@pytest.mark.parametrize("field", ["max_cost_usd", "max_minutes", "max_step_seconds"])
@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf")])
def test_the_request_refuses_a_bad_limit(field: str, bad: float) -> None:
    with pytest.raises(ValidationError):
        RunTaskRequest(intent="x", **{field: bad})


def test_a_state_saved_before_the_limits_has_none() -> None:
    state = AgentState.model_validate_json('{"run_id": "r", "intent": "t", "status": "running"}')
    assert (state.max_cost_usd, state.max_minutes, state.max_step_seconds, state.active_seconds) == (None, None, None, 0)
