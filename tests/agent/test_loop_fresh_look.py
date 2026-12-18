"""KAN-207: OPERON_FRESH_LOOK in the loop's execute attempt, with no screen and no server."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image, ImageDraw

from operon.agent.loop import AgentLoop
from operon.models.capture import CaptureFrame
from operon.models.common import FailureCategory
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction, PolicyDecision


def _save(path: Path, popup: bool = False) -> str:
    img = Image.new("RGB", (400, 300), (40, 40, 40))
    if popup:
        ImageDraw.Draw(img).rectangle((150, 100, 260, 200), fill=(240, 240, 240))
    img.save(path)
    return str(path)


def _frame(path: str, left: int = 0, top: int = 0) -> CaptureFrame:
    return CaptureFrame(artifact_path=path, width=400, height=300, monitor_left=left, monitor_top=top)


def _setup(tmp_path, monkeypatch, *, flag: bool, action: AgentAction, peek, left: int = 0):
    monkeypatch.setenv("OPERON_FRESH_LOOK", "on" if flag else "off")
    before = _save(tmp_path / "before.png")
    execute = AsyncMock(return_value=ExecutedAction(action=action, success=True, detail="ok"))
    executor = SimpleNamespace(execute=execute)
    if peek is not None:
        executor.peek_frame = peek
    hints = Mock()
    loop = AgentLoop(
        capture_service=Mock(),
        perception_service=SimpleNamespace(add_advisory_hints=hints),
        run_store=Mock(),
        policy_service=Mock(),
        executor=executor,
        verifier_service=Mock(),
        recovery_manager=Mock(),
    )
    loop.executor_adapter = SimpleNamespace(execute=execute)
    loop._run_cancelled = AsyncMock(return_value=False)  # type: ignore[method-assign]
    loop._current_url_for_trust_gate = AsyncMock(return_value=None)  # type: ignore[method-assign]
    loop._click_text_for_gate = AsyncMock(return_value=None)  # type: ignore[method-assign]
    loop.run_store = SimpleNamespace(root_dir=str(tmp_path))
    loop._persist_execution_trace = lambda run_id, step, ex: ex  # type: ignore[method-assign]
    ctx = SimpleNamespace(
        run_id="r1",
        step_index=1,
        record=SimpleNamespace(run_id="r1"),
        state=SimpleNamespace(intent="x", target_failure_counts={}, permission_mode=None),
        frame=_frame(before, left),
        record_stage=lambda name, t0: 0.0,
        approved_gates=frozenset(),
        fresh_look_ran=False,
        fresh_look_stale=None,
        after_artifact_path=str(tmp_path / "after.png"),
        decision=PolicyDecision(action=action, rationale="r", confidence=0.9, active_subgoal="s"),
        executed_action=None,
        after_captured=False,
    )
    return loop, ctx, execute, hints


async def _run(loop, ctx):
    """The gate stage (where the fresh look is taken) and then the execute attempt, as a step does."""
    early = await loop._gate_stage(ctx)
    if early is None:
        await loop._execute_attempt(ctx)
    return early


def _peek_returning(tmp_path, popup: bool):
    path = _save(tmp_path / "peek.png", popup=popup)
    return AsyncMock(return_value=_frame(path)), path


CLICK = AgentAction(action_type=ActionType.CLICK, x=200, y=150)


async def test_flag_off_never_peeks_and_runs(tmp_path, monkeypatch) -> None:
    peek, _ = _peek_returning(tmp_path, popup=True)
    loop, ctx, execute, _ = _setup(tmp_path, monkeypatch, flag=False, action=CLICK, peek=peek)
    await _run(loop, ctx)
    peek.assert_not_awaited()
    execute.assert_awaited_once()
    assert ctx.executed_action.success


async def test_same_frame_runs_the_action_and_deletes_the_peek(tmp_path, monkeypatch) -> None:
    peek, path = _peek_returning(tmp_path, popup=False)
    loop, ctx, execute, hints = _setup(tmp_path, monkeypatch, flag=True, action=CLICK, peek=peek)
    await _run(loop, ctx)
    peek.assert_awaited_once()
    execute.assert_awaited_once()
    hints.assert_not_called()
    assert not Path(path).exists()


async def test_changed_spot_skips_the_action_and_tells_the_model(tmp_path, monkeypatch) -> None:
    peek, _ = _peek_returning(tmp_path, popup=True)
    loop, ctx, execute, hints = _setup(tmp_path, monkeypatch, flag=True, action=CLICK, peek=peek)
    await _run(loop, ctx)
    execute.assert_not_awaited()
    done = ctx.executed_action
    assert done.success is False
    assert done.failure_category is FailureCategory.STALE_TARGET_BEFORE_ACTION
    assert done.detail.startswith("screen_changed:")
    assert done.artifact_path is None
    assert ctx.after_captured is False
    assert hints.call_args.kwargs["source"] == "fresh_look"
    assert "look again" in hints.call_args.args[0][0]


async def test_monitor_origin_is_subtracted(tmp_path, monkeypatch) -> None:
    peek, _ = _peek_returning(tmp_path, popup=True)
    action = AgentAction(action_type=ActionType.CLICK, x=1400, y=150)
    loop, ctx, execute, _ = _setup(tmp_path, monkeypatch, flag=True, action=action, peek=peek, left=1200)
    await _run(loop, ctx)
    execute.assert_not_awaited()


async def test_peek_returning_none_runs_the_action(tmp_path, monkeypatch) -> None:
    loop, ctx, execute, _ = _setup(tmp_path, monkeypatch, flag=True, action=CLICK, peek=AsyncMock(return_value=None))
    await _run(loop, ctx)
    execute.assert_awaited_once()
    assert ctx.executed_action.success


async def test_peek_error_is_counted_and_the_action_runs(tmp_path, monkeypatch) -> None:
    peek = AsyncMock(side_effect=RuntimeError("boom"))
    loop, ctx, execute, _ = _setup(tmp_path, monkeypatch, flag=True, action=CLICK, peek=peek)
    await _run(loop, ctx)
    execute.assert_awaited_once()
    assert ctx.executed_action.success
    assert loop._recovered_errors["r1"]


async def test_a_peek_that_fails_with_the_vm_error_still_runs_the_action(tmp_path, monkeypatch) -> None:
    """KAN-369: the OSWorld VM's screenshot failure is the new environment type; the look still fails open."""
    from operon.environments.base import EnvironmentUnavailableError

    peek = AsyncMock(side_effect=EnvironmentUnavailableError("OSWorld VM screenshot failed: HTTP 500"))
    loop, ctx, execute, _ = _setup(tmp_path, monkeypatch, flag=True, action=CLICK, peek=peek)
    await _run(loop, ctx)
    execute.assert_awaited_once()
    assert ctx.executed_action.success
    assert loop._recovered_errors["r1"]


async def test_an_approved_action_runs_without_a_peek(tmp_path, monkeypatch) -> None:
    """Real flow: a person's approval (as resume_run leaves it) is used up by the gate stage; the
    fresh look must still honor it, or an animated target could never be clicked."""
    peek, _ = _peek_returning(tmp_path, popup=True)
    loop, ctx, execute, _ = _setup(tmp_path, monkeypatch, flag=True, action=CLICK, peek=peek)
    loop._scratch("r1").approved_gate_action = (loop._gate_fingerprint(CLICK), frozenset({"coordinate_thrash"}))

    assert await loop._gate_stage(ctx) is None
    assert loop._peek("r1").approved_gate_action is None  # the gate stage used the approval up
    await loop._execute_attempt(ctx)

    peek.assert_not_awaited()
    execute.assert_awaited_once()


async def test_a_peek_from_another_monitor_counts_as_changed(tmp_path, monkeypatch) -> None:
    path = _save(tmp_path / "peek.png", popup=False)
    peek = AsyncMock(return_value=_frame(path, left=1920))
    loop, ctx, execute, _ = _setup(tmp_path, monkeypatch, flag=True, action=CLICK, peek=peek)
    await _run(loop, ctx)
    execute.assert_not_awaited()
    assert ctx.executed_action.failure_category is FailureCategory.STALE_TARGET_BEFORE_ACTION


async def test_non_pointer_action_does_not_peek(tmp_path, monkeypatch) -> None:
    peek, _ = _peek_returning(tmp_path, popup=True)
    wait = AgentAction(action_type=ActionType.WAIT, wait_ms=10)
    loop, ctx, execute, _ = _setup(tmp_path, monkeypatch, flag=True, action=wait, peek=peek)
    await _run(loop, ctx)
    peek.assert_not_awaited()
    execute.assert_awaited_once()


async def test_executor_without_peek_runs(tmp_path, monkeypatch) -> None:
    loop, ctx, execute, _ = _setup(tmp_path, monkeypatch, flag=True, action=CLICK, peek=None)
    await _run(loop, ctx)
    execute.assert_awaited_once()


async def test_flag_off_the_gate_stage_leaves_a_stored_approval_alone(tmp_path, monkeypatch) -> None:
    """Flag off: the gate stage must not touch an approval stored for another action."""
    wait = AgentAction(action_type=ActionType.WAIT_FOR_USER, text="help")
    loop, ctx, _, _ = _setup(tmp_path, monkeypatch, flag=False, action=wait, peek=None)
    stored = (loop._gate_fingerprint(CLICK), frozenset({"trust"}))
    loop._scratch("r1").approved_gate_action = stored
    loop._run_cancelled = AsyncMock(return_value=False)  # type: ignore[method-assign]
    loop._pause_for_user = AsyncMock(return_value="paused")  # type: ignore[method-assign]
    ctx.state = SimpleNamespace(intent="x", target_failure_counts={}, permission_mode=None)
    ctx.perception = ctx.perception_debug = ctx.policy_debug = ctx.before_artifact_path = None

    await loop._gate_stage(ctx)

    assert loop._peek("r1").approved_gate_action == stored


async def test_a_stop_during_the_fresh_look_keeps_the_action_from_running(tmp_path, monkeypatch) -> None:
    from operon.models.common import RunStatus

    peek, _ = _peek_returning(tmp_path, popup=False)
    loop, ctx, execute, _ = _setup(tmp_path, monkeypatch, flag=True, action=CLICK, peek=peek)
    state = {"stopped": False}

    async def stopped_after_peek(run_id):
        return state["stopped"]

    async def peek_then_stop():
        state["stopped"] = True
        return _frame(_save(tmp_path / "peek2.png"))

    loop.executor.peek_frame = peek_then_stop
    loop._run_cancelled = stopped_after_peek  # type: ignore[method-assign]
    loop._cancelled_response = lambda record: SimpleNamespace(status=RunStatus.CANCELLED)  # type: ignore[method-assign]

    early = await _run(loop, ctx)

    assert early.status is RunStatus.CANCELLED
    execute.assert_not_awaited()
    assert ctx.executed_action is None


async def test_a_stop_during_the_look_writes_no_trace_hint_or_no_progress_update(tmp_path, monkeypatch) -> None:
    """The spot changed AND the run was stopped meanwhile: nothing is recorded."""
    from operon.models.common import RunStatus

    loop, ctx, execute, hints = _setup(tmp_path, monkeypatch, flag=True, action=CLICK, peek=None)
    state = {"stopped": False}

    async def stopped(run_id):
        return state["stopped"]

    async def peek_changed_then_stop():
        state["stopped"] = True
        return _frame(_save(tmp_path / "peek2.png", popup=True))

    loop.executor.peek_frame = peek_changed_then_stop
    loop._run_cancelled = stopped  # type: ignore[method-assign]
    loop._cancelled_response = lambda record: SimpleNamespace(status=RunStatus.CANCELLED)  # type: ignore[method-assign]
    trace = Mock()
    no_progress = Mock()
    loop._persist_execution_trace = trace  # type: ignore[method-assign]
    loop._apply_no_progress_detection = no_progress  # type: ignore[method-assign]

    early = await _run(loop, ctx)

    assert early.status is RunStatus.CANCELLED
    trace.assert_not_called()
    no_progress.assert_not_called()
    hints.assert_not_called()
    execute.assert_not_awaited()
    assert ctx.fresh_look_stale is None


async def test_flag_on_the_gate_stage_leaves_a_stored_approval_alone(tmp_path, monkeypatch) -> None:
    wait = AgentAction(action_type=ActionType.WAIT_FOR_USER, text="help")
    loop, ctx, _, _ = _setup(tmp_path, monkeypatch, flag=True, action=wait, peek=None)
    stored = (loop._gate_fingerprint(CLICK), frozenset({"trust"}))
    loop._scratch("r1").approved_gate_action = stored
    loop._pause_for_user = AsyncMock(return_value="paused")  # type: ignore[method-assign]
    ctx.perception = ctx.perception_debug = ctx.policy_debug = ctx.before_artifact_path = None

    await loop._gate_stage(ctx)

    assert loop._peek("r1").approved_gate_action == stored


async def test_a_skipped_click_keeps_the_dialog_approval(tmp_path, monkeypatch) -> None:
    loop, ctx, execute, _ = _setup(tmp_path, monkeypatch, flag=True, action=CLICK, peek=None)
    loop._scratch("r1").dialog_approved = ("accept", "Delete?")
    loop._drop_stale_dialog = lambda ctx: None  # type: ignore[method-assign]
    loop._set_dialog_policy = lambda ctx: None  # type: ignore[method-assign]
    loop._disarm_dialog_accept = Mock()  # type: ignore[method-assign]
    loop._execute_attempt = AsyncMock()  # type: ignore[method-assign]
    for name in ("_absorb_dialog_message", "_note_cancelled_dialog", "_pass_on_change_note"):
        setattr(loop, name, lambda ctx: None)
    loop._verify_attempt = AsyncMock()  # type: ignore[method-assign]
    loop._check_done_claim = AsyncMock()  # type: ignore[method-assign]
    loop._check_expected_change = lambda ctx: None  # type: ignore[method-assign]

    ctx.fresh_look_stale = ExecutedAction(action=CLICK, success=False, detail="screen_changed: x")
    await loop._execute_and_verify_stage(ctx)
    assert loop._peek("r1").dialog_approved == ("accept", "Delete?")
    loop._disarm_dialog_accept.assert_called_with("r1")

    ctx.fresh_look_stale = None  # a click that ran uses the approval up
    await loop._execute_and_verify_stage(ctx)
    assert loop._peek("r1").dialog_approved is None


async def test_a_hung_peek_times_out_counted_and_the_action_runs(tmp_path, monkeypatch) -> None:
    import asyncio

    monkeypatch.setattr("operon.agent.loop.PEEK_TIMEOUT_S", 0.05, raising=False)

    async def hang():
        await asyncio.sleep(3600)

    loop, ctx, execute, _ = _setup(tmp_path, monkeypatch, flag=True, action=CLICK, peek=hang)
    # Margin: 30 s is hundreds of times the 0.05 s limit and far inside the 3600 s hang.
    await asyncio.wait_for(_run(loop, ctx), 30)
    execute.assert_awaited_once()
    assert ctx.executed_action.success
    assert loop._recovered_errors["r1"] == {"fresh_look": 1}


async def test_a_peek_that_finishes_after_the_bound_leaves_no_file(tmp_path, monkeypatch) -> None:
    import asyncio

    monkeypatch.setattr("operon.agent.loop.PEEK_TIMEOUT_S", 0.05, raising=False)
    late = tmp_path / "late.png"

    def slow_capture():
        time.sleep(0.3)  # about 6x the bound; a thread, so a cancel could not stop it
        _save(late)
        return _frame(str(late))

    async def slow_peek():
        return await asyncio.to_thread(slow_capture)

    loop, ctx, execute, _ = _setup(tmp_path, monkeypatch, flag=True, action=CLICK, peek=slow_peek)
    await _run(loop, ctx)
    execute.assert_awaited_once()
    await asyncio.sleep(1.5)  # the file lands about 0.25 s after the bound; 1.5 s is 6x that
    assert not late.exists()
    assert not loop._late_peeks


async def test_a_step_cancelled_while_waiting_on_the_peek_still_cleans_up_the_late_frame(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("operon.agent.loop.PEEK_TIMEOUT_S", 30, raising=False)
    late = tmp_path / "late2.png"

    def slow_capture():
        time.sleep(0.3)
        _save(late)
        return _frame(str(late))

    async def slow_peek():
        return await asyncio.to_thread(slow_capture)

    loop, ctx, execute, _ = _setup(tmp_path, monkeypatch, flag=True, action=CLICK, peek=slow_peek)
    step = asyncio.ensure_future(_run(loop, ctx))
    await asyncio.sleep(0.05)
    step.cancel()
    with pytest.raises(asyncio.CancelledError):
        await step
    assert len(loop._late_peeks) == 1  # held until it finishes
    await asyncio.sleep(1.5)
    assert not late.exists()
    assert not loop._late_peeks


async def test_the_fresh_look_stop_saves_efficiency(tmp_path, monkeypatch) -> None:
    from operon.models.common import RunStatus

    loop, ctx, _, _ = _setup(tmp_path, monkeypatch, flag=True, action=CLICK, peek=None)
    state = {"stopped": False}

    async def stopped(run_id):
        return state["stopped"]

    async def peek_then_stop():
        state["stopped"] = True
        return _frame(_save(tmp_path / "peek3.png"))

    loop.executor.peek_frame = peek_then_stop
    loop._run_cancelled = stopped  # type: ignore[method-assign]
    loop._cancelled_response = lambda record: SimpleNamespace(status=RunStatus.CANCELLED)  # type: ignore[method-assign]
    loop._save_efficiency = AsyncMock()  # type: ignore[method-assign]

    early = await loop._gate_stage(ctx)

    assert early.status is RunStatus.CANCELLED
    loop._save_efficiency.assert_awaited_once_with(ctx.record)


async def test_three_skipped_clicks_at_one_point_pause_the_run_next_time(tmp_path, monkeypatch) -> None:
    """A fresh-look skip feeds the same counter the coordinate-thrash gate reads."""
    loop, ctx, _, _ = _setup(tmp_path, monkeypatch, flag=True, action=CLICK, peek=None)
    verification = SimpleNamespace(failure_category=None)
    skipped = ExecutedAction(
        action=CLICK, success=False, detail="screen_changed: x", failure_category=FailureCategory.STALE_TARGET_BEFORE_ACTION
    )
    assert not loop._coordinate_thrash_detected(ctx.state, CLICK)
    for _ in range(3):
        loop._update_target_failure_signal(ctx.state, skipped, verification)
    assert loop._coordinate_thrash_detected(ctx.state, CLICK)
    # A different point is not affected.
    assert not loop._coordinate_thrash_detected(ctx.state, AgentAction(action_type=ActionType.CLICK, x=10, y=10))


def _stage_loop(tmp_path, monkeypatch):
    loop, ctx, _, _ = _setup(tmp_path, monkeypatch, flag=True, action=CLICK, peek=None)
    loop._scratch("r1").dialog_approved = ("accept", "Delete?")
    loop._drop_stale_dialog = lambda ctx: None  # type: ignore[method-assign]
    armed: list = []
    loop._set_dialog_policy = lambda ctx: armed.append(loop._peek("r1").dialog_approved)  # type: ignore[method-assign]
    loop._disarm_dialog_accept = Mock()  # type: ignore[method-assign]
    loop._execute_attempt = AsyncMock()  # type: ignore[method-assign]
    for name in ("_absorb_dialog_message", "_note_cancelled_dialog", "_pass_on_change_note"):
        setattr(loop, name, lambda ctx: None)
    loop._verify_attempt = AsyncMock()  # type: ignore[method-assign]
    loop._check_done_claim = AsyncMock()  # type: ignore[method-assign]
    loop._check_expected_change = lambda ctx: None  # type: ignore[method-assign]
    return loop, ctx, armed


async def test_a_kept_dialog_approval_is_armed_for_the_same_action_only(tmp_path, monkeypatch) -> None:
    loop, ctx, armed = _stage_loop(tmp_path, monkeypatch)
    ctx.fresh_look_stale = ExecutedAction(action=CLICK, success=False, detail="screen_changed: x")
    await loop._execute_and_verify_stage(ctx)
    assert loop._peek("r1").dialog_approved == ("accept", "Delete?")

    ctx.fresh_look_stale = None  # same action next step: armed, then used up
    await loop._execute_and_verify_stage(ctx)
    assert armed[-1] == ("accept", "Delete?")
    assert loop._peek("r1").dialog_approved is None


async def test_a_kept_dialog_approval_is_dropped_when_the_model_picks_another_action(tmp_path, monkeypatch) -> None:
    loop, ctx, armed = _stage_loop(tmp_path, monkeypatch)
    ctx.fresh_look_stale = ExecutedAction(action=CLICK, success=False, detail="screen_changed: x")
    await loop._execute_and_verify_stage(ctx)

    other = AgentAction(action_type=ActionType.DOUBLE_CLICK, x=200, y=150)
    ctx.decision = PolicyDecision(action=other, rationale="r", confidence=0.9, active_subgoal="s")
    ctx.fresh_look_stale = None
    await loop._execute_and_verify_stage(ctx)
    assert armed[-1] is None
    assert loop._peek("r1").dialog_approved is None


async def test_a_kept_dialog_approval_is_dropped_for_a_click_at_another_point(tmp_path, monkeypatch) -> None:
    loop, ctx, armed = _stage_loop(tmp_path, monkeypatch)
    ctx.fresh_look_stale = ExecutedAction(action=CLICK, success=False, detail="screen_changed: x")
    await loop._execute_and_verify_stage(ctx)

    elsewhere = AgentAction(action_type=ActionType.CLICK, x=CLICK.x + 40, y=CLICK.y + 40)
    ctx.decision = PolicyDecision(action=elsewhere, rationale="r", confidence=0.9, active_subgoal="s")
    ctx.fresh_look_stale = None
    await loop._execute_and_verify_stage(ctx)
    assert armed[-1] is None
    assert loop._peek("r1").dialog_approved is None


async def _kept_then(tmp_path, monkeypatch, next_action: AgentAction):
    loop, ctx, armed = _stage_loop(tmp_path, monkeypatch)
    ctx.decision = PolicyDecision(action=_BATCH, rationale="r", confidence=0.9, active_subgoal="s")
    ctx.fresh_look_stale = ExecutedAction(action=_BATCH, success=False, detail="screen_changed: x")
    await loop._execute_and_verify_stage(ctx)
    assert loop._peek("r1").dialog_approved == ("accept", "Delete?")
    ctx.decision = PolicyDecision(action=next_action, rationale="r", confidence=0.9, active_subgoal="s")
    ctx.fresh_look_stale = None
    await loop._execute_and_verify_stage(ctx)
    return armed[-1]


_BATCH = AgentAction(
    action_type=ActionType.BATCH,
    actions=[
        AgentAction(action_type=ActionType.CLICK, x=10, y=10),
        AgentAction(action_type=ActionType.CLICK, x=200, y=150),
    ],
)


async def test_a_kept_approval_is_dropped_when_only_a_later_batch_child_moves(tmp_path, monkeypatch) -> None:
    moved = AgentAction(
        action_type=ActionType.BATCH,
        actions=[
            AgentAction(action_type=ActionType.CLICK, x=10, y=10),
            AgentAction(action_type=ActionType.CLICK, x=300, y=250),
        ],
    )
    assert await _kept_then(tmp_path, monkeypatch, moved) is None


async def test_a_kept_approval_is_armed_for_an_identical_batch(tmp_path, monkeypatch) -> None:
    same = AgentAction.model_validate(_BATCH.model_dump())
    assert await _kept_then(tmp_path, monkeypatch, same) == ("accept", "Delete?")


async def test_a_kept_approval_is_dropped_when_only_a_drag_end_point_moves(tmp_path, monkeypatch) -> None:
    drag = AgentAction(action_type=ActionType.DRAG, x=10, y=10, x_end=100, y_end=100)
    loop, ctx, armed = _stage_loop(tmp_path, monkeypatch)
    ctx.decision = PolicyDecision(action=drag, rationale="r", confidence=0.9, active_subgoal="s")
    ctx.fresh_look_stale = ExecutedAction(action=drag, success=False, detail="screen_changed: x")
    await loop._execute_and_verify_stage(ctx)
    other = AgentAction(action_type=ActionType.DRAG, x=10, y=10, x_end=400, y_end=300)
    ctx.decision = PolicyDecision(action=other, rationale="r", confidence=0.9, active_subgoal="s")
    ctx.fresh_look_stale = None
    await loop._execute_and_verify_stage(ctx)
    assert armed[-1] is None


async def test_a_step_cancelled_as_the_peek_finishes_still_cleans_up_its_frame(tmp_path, monkeypatch) -> None:
    done_file = tmp_path / "done.png"

    async def quick_peek():
        return _frame(_save(done_file))

    loop, ctx, _, _ = _setup(tmp_path, monkeypatch, flag=True, action=CLICK, peek=quick_peek)

    async def cancelled_wait(tasks, timeout=None):
        await asyncio.gather(*tasks)  # the peek has finished, then the step is cancelled
        raise asyncio.CancelledError

    monkeypatch.setattr("operon.agent.loop.asyncio.wait", cancelled_wait)
    with pytest.raises(asyncio.CancelledError):
        await loop._gate_stage(ctx)
    await asyncio.sleep(0)
    assert not done_file.exists()


async def test_a_late_peek_still_running_skips_the_next_look_and_the_action_runs(tmp_path, monkeypatch) -> None:
    peek = AsyncMock()
    loop, ctx, execute, _ = _setup(tmp_path, monkeypatch, flag=True, action=CLICK, peek=peek)
    stuck = asyncio.ensure_future(asyncio.sleep(3600))
    loop._late_peeks.add(stuck)
    try:
        await _run(loop, ctx)
    finally:
        stuck.cancel()
    peek.assert_not_awaited()
    execute.assert_awaited_once()
    assert ctx.executed_action.success


async def test_a_stuck_peek_is_logged_and_counted_once_per_stuck_screenshot(tmp_path, monkeypatch, caplog) -> None:
    peek = AsyncMock()
    loop, ctx, execute, _ = _setup(tmp_path, monkeypatch, flag=True, action=CLICK, peek=peek)
    stuck = asyncio.ensure_future(asyncio.sleep(3600))
    loop._late_peeks.add(stuck)
    other = asyncio.ensure_future(asyncio.sleep(3600))
    try:
        with caplog.at_level("WARNING", logger="operon.agent.loop"):
            for _ in range(3):
                assert await loop._fresh_look_stale(ctx) is None
        assert len([r for r in caplog.records if "fresh_look_stuck" in r.getMessage()]) == 1
        assert loop._recovered_errors["r1"] == {"fresh_look_stuck": 1}
        # A second stuck screenshot is logged and counted once more.
        loop._late_peeks.add(other)
        with caplog.at_level("WARNING", logger="operon.agent.loop"):
            await loop._fresh_look_stale(ctx)
            await loop._fresh_look_stale(ctx)
        assert len([r for r in caplog.records if "earlier extra screenshot" in r.getMessage()]) == 2
        assert loop._recovered_errors["r1"] == {"fresh_look_stuck": 2}
    finally:
        stuck.cancel()
        other.cancel()
    peek.assert_not_awaited()


async def test_the_skip_log_keeps_the_changed_percentage(tmp_path, monkeypatch, caplog) -> None:
    async def peek():
        return _frame(_save(tmp_path / "fresh.png", popup=True))

    loop, ctx, _, _ = _setup(tmp_path, monkeypatch, flag=True, action=CLICK, peek=peek)
    with caplog.at_level("INFO", logger="operon.agent.loop"):
        await loop._gate_stage(ctx)
    assert any("changed (" in r.getMessage() and "%" in r.getMessage() for r in caplog.records)


def _with_context(action: AgentAction, **fields) -> AgentAction:
    return action.model_copy(update=fields)


def test_the_kept_approval_key_ignores_loop_added_fields_but_not_tool_args() -> None:
    from operon.models.selector import TargetSelectionContext

    key = AgentLoop._kept_approval_key
    context = TargetSelectionContext.model_construct(top_candidates=[], original_matched_signals=[])
    child = AgentAction(action_type=ActionType.CLICK, x=10, y=10)
    plain = AgentAction(action_type=ActionType.BATCH, actions=[child])
    decorated = _with_context(
        plain,
        actions=[_with_context(child, is_input_zone=True, target_context=context)],
        is_input_zone=True,
        target_context=context,
    )
    assert key(plain) == key(decorated)

    a = AgentAction(action_type=ActionType.TOOL, tool="t", tool_args={"target_context": 1})
    b = AgentAction(action_type=ActionType.TOOL, tool="t", tool_args={"target_context": 2})
    assert key(a) != key(b)


async def test_a_repeat_with_changed_input_zone_still_matches_the_kept_approval(tmp_path, monkeypatch) -> None:
    repeat = AgentAction.model_validate(_BATCH.model_dump())
    repeat = _with_context(
        repeat, is_input_zone=True, actions=[_with_context(c, is_input_zone=True) for c in repeat.actions or []]
    )
    assert await _kept_then(tmp_path, monkeypatch, repeat) == ("accept", "Delete?")


async def test_a_raise_in_the_kept_key_leaves_no_accept_armed(tmp_path, monkeypatch) -> None:
    loop, ctx, _ = _stage_loop(tmp_path, monkeypatch)
    ctx.fresh_look_stale = ExecutedAction(action=CLICK, success=False, detail="screen_changed: x")
    monkeypatch.setattr(AgentLoop, "_kept_approval_key", staticmethod(Mock(side_effect=RuntimeError("boom"))))
    with pytest.raises(RuntimeError):
        await loop._execute_and_verify_stage(ctx)
    loop._disarm_dialog_accept.assert_called_with("r1")
    assert loop._peek("r1").dialog_approved is None
    assert loop._peek("r1").dialog_skipped_fp is None


async def test_a_raise_in_the_kept_key_before_the_action_drops_the_approval(tmp_path, monkeypatch) -> None:
    loop, ctx, armed = _stage_loop(tmp_path, monkeypatch)
    loop._scratch("r1").dialog_skipped_fp = "kept"
    monkeypatch.setattr(AgentLoop, "_kept_approval_key", staticmethod(Mock(side_effect=RuntimeError("boom"))))
    with pytest.raises(RuntimeError):
        await loop._execute_and_verify_stage(ctx)
    assert armed == []
    loop._execute_attempt.assert_not_awaited()
    assert loop._peek("r1").dialog_approved is None
    assert loop._peek("r1").dialog_skipped_fp is None


async def test_a_raise_while_arming_still_drops_the_approval(tmp_path, monkeypatch) -> None:
    loop, ctx, _ = _stage_loop(tmp_path, monkeypatch)
    loop._scratch("r1").dialog_skipped_fp = loop._kept_approval_key(CLICK)  # same action: the kept key matches
    loop._set_dialog_policy = Mock(side_effect=RuntimeError("boom"))  # type: ignore[method-assign]
    with pytest.raises(RuntimeError):
        await loop._execute_and_verify_stage(ctx)
    loop._disarm_dialog_accept.assert_called_with("r1")
    assert loop._peek("r1").dialog_approved is None


async def test_in_ask_mode_the_look_never_runs(tmp_path, monkeypatch) -> None:
    # The pause half; after the approval, test_an_approved_action_runs_without_a_peek covers the run.
    from operon.agent.policy.trust_gate import PermissionMode

    peek, _ = _peek_returning(tmp_path, popup=True)
    loop, ctx, execute, _ = _setup(tmp_path, monkeypatch, flag=True, action=CLICK, peek=peek)
    ctx.state.permission_mode = PermissionMode.ASK
    ctx.perception = ctx.perception_debug = ctx.policy_debug = ctx.before_artifact_path = None
    paused = object()
    loop._pause_for_user = AsyncMock(return_value=paused)  # type: ignore[method-assign]
    assert await loop._gate_stage(ctx) is paused  # ask mode pauses every action before the look
    peek.assert_not_awaited()
    execute.assert_not_awaited()


async def test_the_click_text_stop_saves_efficiency(tmp_path, monkeypatch) -> None:
    from operon.models.common import RunStatus

    loop, ctx, _, _ = _setup(tmp_path, monkeypatch, flag=False, action=CLICK, peek=None)
    loop._click_reader = object()  # type: ignore[attr-defined]
    calls = iter([False, True])  # not stopped at the first check, stopped after the click text
    loop._run_cancelled = AsyncMock(side_effect=lambda run_id: next(calls))  # type: ignore[method-assign]
    loop._cancelled_response = lambda record: SimpleNamespace(status=RunStatus.CANCELLED)  # type: ignore[method-assign]
    loop._save_efficiency = AsyncMock()  # type: ignore[method-assign]

    early = await loop._gate_stage(ctx)

    assert early.status is RunStatus.CANCELLED
    loop._save_efficiency.assert_awaited_once_with(ctx.record)
