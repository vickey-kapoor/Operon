"""Permission modes (ask / risky / auto) and takeover in the loop (KAN-89)."""

from __future__ import annotations

import json

import pytest

from operon.agent import control
from operon.agent.policy.trust_gate import TrustGate
from operon.models.common import RunStatus, RunTaskRequest, StepRequest
from operon.models.policy import ActionType
from tests.fixtures.frontdoor import CLICK_SAVE, PURCHASE, build_loop
from tests.fixtures.override_hint import queued_hint


async def _start(loop, mode: str | None = None, max_steps: int = 10) -> str:
    response = await loop.start_run(RunTaskRequest(intent="Do the task", permission_mode=mode, max_steps=max_steps))
    return response.run_id


async def _step(loop, run_id: str):
    return await loop.step_run(StepRequest(run_id=run_id))


async def test_ask_mode_pauses_before_an_ordinary_action(monkeypatch, tmp_path) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    run_id = await _start(loop, "ask")

    response = await _step(loop, run_id)

    assert response.status is RunStatus.WAITING_FOR_USER
    assert executor.executed == []
    assert loop.pending_gate(run_id) == "trust"
    state = await loop.run_store.get_run(run_id)
    assert state.pause_reason.startswith("Approval needed (ask mode): click")


async def test_ask_mode_runs_the_action_once_approved_and_counts_it(monkeypatch, tmp_path) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    run_id = await _start(loop, "ask")

    await _step(loop, run_id)
    await loop.resume_run(run_id)
    await _step(loop, run_id)  # approved: runs
    third = await _step(loop, run_id)  # the next action asks again

    assert [a.action_type for a in executor.executed] == [ActionType.CLICK]
    assert third.status is RunStatus.WAITING_FOR_USER
    state = await loop.run_store.get_run(run_id)
    assert state.approval_count == 1


async def test_ask_mode_asks_even_with_the_gate_off(monkeypatch, tmp_path) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE], gate=TrustGate(enabled=False))
    run_id = await _start(loop, "ask")

    assert (await _step(loop, run_id)).status is RunStatus.WAITING_FOR_USER
    assert executor.executed == []


async def test_auto_mode_runs_a_confirm_list_action_without_asking(monkeypatch, tmp_path) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [PURCHASE])
    run_id = await _start(loop, "auto")

    response = await _step(loop, run_id)

    assert response.status is not RunStatus.WAITING_FOR_USER
    assert [a.text for a in executor.executed] == ["purchase now"]


async def test_auto_mode_never_relaxes_a_deny_rule(monkeypatch, tmp_path) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [PURCHASE], gate=TrustGate(enabled=True, deny=("purchase",)))
    run_id = await _start(loop, "auto")

    assert (await _step(loop, run_id)).status is RunStatus.WAITING_FOR_USER
    assert executor.executed == []


async def test_risky_mode_is_the_gate_as_configured(monkeypatch, tmp_path) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE, PURCHASE])
    run_id = await _start(loop, "risky")

    await _step(loop, run_id)  # an ordinary click runs
    second = await _step(loop, run_id)  # a confirm-list action waits

    assert [a.action_type for a in executor.executed] == [ActionType.CLICK]
    assert second.status is RunStatus.WAITING_FOR_USER


async def test_a_run_without_a_mode_uses_the_server_default(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OPERON_PERMISSION_MODE", "auto")
    loop, executor = build_loop(monkeypatch, tmp_path, [PURCHASE])
    run_id = await _start(loop, None)

    await _step(loop, run_id)

    assert [a.text for a in executor.executed] == ["purchase now"]


async def test_the_mode_is_stored_on_the_run(monkeypatch, tmp_path) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    run_id = await _start(loop, "ask")

    stored = json.loads((tmp_path / run_id / "state.json").read_text(encoding="utf-8"))
    assert stored["permission_mode"] == "ask"


async def test_takeover_pauses_the_run_and_no_step_runs(monkeypatch, tmp_path) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    run_id = await _start(loop, "auto")
    await _step(loop, run_id)

    state = await loop.take_over(run_id)
    captures_before = loop.capture_service.capture.await_count
    response = await _step(loop, run_id)

    assert state.in_takeover and state.takeover_count == 1
    assert response.status is RunStatus.WAITING_FOR_USER
    assert loop.capture_service.capture.await_count == captures_before  # no screenshot
    assert loop.policy_service.calls == 1  # no model call
    assert len(executor.executed) == 1


async def test_hand_back_resumes_and_tells_the_model_the_screen_changed(monkeypatch, tmp_path) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    run_id = await _start(loop, "auto")
    await loop.take_over(run_id)

    response = await loop.hand_back(run_id, "I logged in")

    state = await loop.run_store.get_run(run_id)
    assert response.status is RunStatus.RUNNING
    assert not state.in_takeover and state.force_fresh_perception
    hint = control.consume_override_hint(run_id)
    assert "handed it back" in hint and "I logged in" in hint


async def test_hand_back_after_a_gate_pause_does_not_approve_the_action(monkeypatch, tmp_path) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [PURCHASE])
    run_id = await _start(loop, "risky")
    await _step(loop, run_id)  # paused on the purchase
    await loop.take_over(run_id)
    await loop.hand_back(run_id)

    response = await _step(loop, run_id)

    assert executor.executed == []
    assert response.status is RunStatus.WAITING_FOR_USER


async def test_take_over_refuses_a_finished_run(monkeypatch, tmp_path) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    run_id = await _start(loop)
    await loop.run_store.set_status(run_id, RunStatus.SUCCEEDED)

    with pytest.raises(ValueError):
        await loop.take_over(run_id)


async def test_hand_back_refuses_a_run_not_taken_over(monkeypatch, tmp_path) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    run_id = await _start(loop)

    with pytest.raises(ValueError):
        await loop.hand_back(run_id)


async def test_takeover_waits_for_the_step_in_flight(monkeypatch, tmp_path) -> None:
    """Control passes only once the agent's current step has ended, so it never acts
    on a screen the person is already changing."""
    import asyncio

    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    run_id = await _start(loop, "auto")
    release = asyncio.Event()
    real_perceive = loop.perception_service.perceive

    looking = asyncio.Event()

    async def slow_perceive(*args, **kwargs):
        looking.set()
        await release.wait()
        return await real_perceive(*args, **kwargs)

    loop.perception_service.perceive = slow_perceive
    step = asyncio.create_task(_step(loop, run_id))
    await asyncio.wait_for(looking.wait(), 5)  # the step is now waiting on the model
    takeover = asyncio.create_task(loop.take_over(run_id))
    async with asyncio.timeout(5):  # take_over pauses the run, then waits for the step
        while (await loop.run_store.get_run(run_id)).status is not RunStatus.WAITING_FOR_USER:
            await asyncio.sleep(0.02)
    await asyncio.sleep(0.05)  # time for a wrong takeover to show

    assert not takeover.done()
    state = await loop.run_store.get_run(run_id)
    assert not state.in_takeover

    release.set()
    await step
    state = await takeover
    assert state.in_takeover and state.status is RunStatus.WAITING_FOR_USER


async def test_resume_brings_back_the_window_the_run_was_using(monkeypatch, tmp_path) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    restored: list[str] = []

    async def restore_work_window(run_id: str) -> bool:
        restored.append(run_id)
        return True

    executor.restore_work_window = restore_work_window
    run_id = await _start(loop, "ask")
    await _step(loop, run_id)  # paused; answering it puts the app in front

    await loop.resume_run(run_id)

    assert restored == [run_id]



async def test_hand_back_after_a_stop_during_the_takeover_is_refused_and_changes_nothing(monkeypatch, tmp_path) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    run_id = await _start(loop, "auto")
    await loop.take_over(run_id)
    await loop.run_store.set_status(run_id, RunStatus.CANCELLED)

    with pytest.raises(ValueError, match="not waiting_for_user"):
        await loop.hand_back(run_id, "done")

    state = await loop.run_store.get_run(run_id)
    assert state.in_takeover is True
    assert queued_hint(run_id) is None


def _track_driving(loop) -> dict[str, bool]:
    """Record the person-driving flag the loop last set for each run."""
    seen: dict[str, bool] = {}
    real = loop._set_person_driving

    def record(run_id: str, driving: bool) -> None:
        seen[run_id] = driving
        real(run_id, driving)

    loop._set_person_driving = record
    return seen


async def test_a_hand_back_whose_resume_is_refused_restores_the_earlier_note_and_the_takeover(
    monkeypatch, tmp_path
) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    run_id = await _start(loop, "auto")
    await loop.take_over(run_id)
    control.set_override_hint(run_id, "earlier note")

    async def refuse(*_args, **_kwargs):
        raise ValueError("refused")

    monkeypatch.setattr(loop, "resume_run", refuse)
    driving = _track_driving(loop)
    fresh_before = (await loop.run_store.get_run(run_id)).force_fresh_perception
    with pytest.raises(ValueError, match="refused"):
        await loop.hand_back(run_id, "done")

    state = await loop.run_store.get_run(run_id)
    assert state.in_takeover is True
    assert state.force_fresh_perception is fresh_before
    assert driving[run_id] is True
    assert queued_hint(run_id) == "earlier note"
    control.set_override_hint(run_id, None)


async def test_a_hand_back_refused_late_inside_resume_restores_the_note_and_the_takeover(
    monkeypatch, tmp_path
) -> None:
    from operon.store.owner import RunOwnedError

    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    run_id = await _start(loop, "auto")
    await loop.take_over(run_id)
    control.set_override_hint(run_id, "earlier note")

    def owned(*_args, **_kwargs):
        raise RunOwnedError("another process owns this run")

    # resume_run's own early checks pass; its later path refuses with a ValueError subclass.
    monkeypatch.setattr(loop, "restore_pending_approval", owned)
    driving = _track_driving(loop)
    fresh_before = (await loop.run_store.get_run(run_id)).force_fresh_perception
    with pytest.raises(RunOwnedError):
        await loop.hand_back(run_id, "done")

    state = await loop.run_store.get_run(run_id)
    assert state.in_takeover is True
    assert state.force_fresh_perception is fresh_before
    assert driving[run_id] is True
    assert queued_hint(run_id) == "earlier note"
    control.set_override_hint(run_id, None)


async def test_a_hand_back_refused_by_any_error_restores_the_note_and_the_takeover(
    monkeypatch, tmp_path
) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    run_id = await _start(loop, "auto")
    await loop.take_over(run_id)
    control.set_override_hint(run_id, "earlier note")

    def boom(*_args, **_kwargs):
        raise RuntimeError("not a ValueError")

    monkeypatch.setattr(loop, "restore_pending_approval", boom)
    driving = _track_driving(loop)
    fresh_before = (await loop.run_store.get_run(run_id)).force_fresh_perception
    with pytest.raises(RuntimeError):
        await loop.hand_back(run_id, "done")

    state = await loop.run_store.get_run(run_id)
    assert state.in_takeover is True
    assert state.force_fresh_perception is fresh_before
    assert driving[run_id] is True
    assert queued_hint(run_id) == "earlier note"
    control.set_override_hint(run_id, None)


async def test_an_error_after_the_resume_was_accepted_does_not_restore_the_takeover(
    monkeypatch, tmp_path
) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    run_id = await _start(loop, "auto")
    await loop.take_over(run_id)

    async def boom(*_args, **_kwargs):
        raise RuntimeError("after accept")

    monkeypatch.setattr(loop, "_flush_recovered_errors", boom)  # runs after set_status(RUNNING)
    with pytest.raises(RuntimeError, match="after accept"):
        await loop.hand_back(run_id, "done")

    state = await loop.run_store.get_run(run_id)
    assert state.status is RunStatus.RUNNING
    assert state.in_takeover is False
    assert queued_hint(run_id) is not None
    control.set_override_hint(run_id, None)


async def test_a_hand_back_cancelled_before_acceptance_restores_the_note_and_the_takeover(
    monkeypatch, tmp_path
) -> None:
    import asyncio

    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    run_id = await _start(loop, "auto")
    await loop.take_over(run_id)
    control.set_override_hint(run_id, "earlier note")

    def cancelled(*_args, **_kwargs):
        raise asyncio.CancelledError

    monkeypatch.setattr(loop, "restore_pending_approval", cancelled)
    driving = _track_driving(loop)
    with pytest.raises(asyncio.CancelledError):
        await loop.hand_back(run_id, "done")

    state = await loop.run_store.get_run(run_id)
    assert state.in_takeover is True
    assert driving[run_id] is True
    assert queued_hint(run_id) == "earlier note"
    control.set_override_hint(run_id, None)
