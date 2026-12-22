"""KAN-393: a run started with ``review_plan`` shows the model's plan and waits before its first action."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from operon.agent import control
from operon.core.running_plan_switch import running_plan_on
from operon.models.common import RunStatus, RunTaskRequest, StepRequest, StopReason
from operon.models.policy import ActionType, AgentAction
from tests.fixtures.frontdoor import CLICK_SAVE, build_loop

PLAN = "PLAN:\n[>] Click Save\n[ ] Check the page"


def _say(loop, text: str) -> list[bool]:
    """Every decision carries ``text`` as the model's words; returns what the switch said at each decision."""
    seen: list[bool] = []
    choose = loop.policy_service.choose_action

    async def choose_action(*args, **kwargs):
        seen.append(running_plan_on())
        decision = await choose(*args, **kwargs)
        return decision.model_copy(update={"rationale": text})

    loop.policy_service.choose_action = choose_action
    return seen


async def _start(loop, **body) -> str:
    run = await loop.start_run(RunTaskRequest(intent="Save the form", review_plan=True, **body))
    return run.run_id


async def _step(loop, run_id: str):
    await loop.step_run(StepRequest(run_id=run_id))
    return await loop.run_store.get_run(run_id)


@pytest.fixture(autouse=True)
def _flag_off(monkeypatch) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", "off")


async def test_the_run_pauses_before_the_first_action_with_the_plan(monkeypatch, tmp_path: Path) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    seen = _say(loop, PLAN)
    run_id = await _start(loop)
    record = await _step(loop, run_id)

    assert executor.executed == []
    assert record.status is RunStatus.WAITING_FOR_USER and record.plan_review == "waiting"
    assert [s.text for s in record.running_plan.steps] == ["Click Save", "Check the page"]
    assert record.pause_reason == "Check the plan before Operon starts. No action has run yet."
    assert loop.pending_gate(run_id) is None and record.pending_approval is None
    assert not loop._approval_audit_path(run_id).exists()
    assert seen == [True] and running_plan_on() is False  # on for this run's step only


async def test_a_plan_pause_says_what_it_asks_and_makes_no_model_call(monkeypatch, tmp_path: Path) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _say(loop, PLAN)
    loop.gemini_client = SimpleNamespace(generate_policy=AsyncMock(return_value="The agent is stuck."))
    record = await _step(loop, await _start(loop))

    loop.gemini_client.generate_policy.assert_not_called()
    assert record.hitl_message == record.pause_reason
    assert record.hitl_message == "Check the plan before Operon starts. No action has run yet."


async def test_an_ok_lets_the_action_run_and_counts_no_approval(monkeypatch, tmp_path: Path) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE, CLICK_SAVE])
    _say(loop, PLAN)
    run_id = await _start(loop)
    await _step(loop, run_id)
    loop._has_held_actions = lambda _: True  # a backend that holds the calls, as Gemini does
    await loop.resume_run(run_id)
    record = await _step(loop, run_id)

    assert [a.action_type for a in executor.executed] == [ActionType.CLICK]
    assert record.plan_review == "done" and record.approval_count == 0


async def test_an_ok_of_the_plan_approves_no_action(monkeypatch, tmp_path: Path) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE, CLICK_SAVE])
    _say(loop, PLAN)
    run_id = await _start(loop, permission_mode="ask")
    await _step(loop, run_id)
    await loop.resume_run(run_id)
    record = await _step(loop, run_id)

    assert executor.executed == [] and record.status is RunStatus.WAITING_FOR_USER
    assert loop.pending_gate(run_id) == "trust" and record.plan_review == "done"


async def test_a_no_means_the_next_decision_is_reviewed_again(monkeypatch, tmp_path: Path) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE, CLICK_SAVE])
    _say(loop, PLAN)
    run_id = await _start(loop)
    await _step(loop, run_id)
    await loop.resume_run(run_id, approve_gated_action=False)
    assert (await loop.run_store.get_run(run_id)).plan_review == "wanted"
    record = await _step(loop, run_id)

    assert executor.executed == [] and record.plan_review == "waiting"


async def test_a_hand_back_is_not_an_ok(monkeypatch, tmp_path: Path) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE, CLICK_SAVE])
    _say(loop, PLAN)
    run_id = await _start(loop)
    await _step(loop, run_id)
    await loop.take_over(run_id)
    await loop.hand_back(run_id)
    record = await _step(loop, run_id)

    assert executor.executed == [] and record.plan_review == "waiting"


async def test_a_done_needs_no_plan_review(monkeypatch, tmp_path: Path) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [AgentAction(action_type=ActionType.STOP)])
    _say(loop, PLAN)
    record = await _step(loop, await _start(loop))
    assert record.status is not RunStatus.WAITING_FOR_USER and record.plan_review == "wanted"


async def test_a_wait_with_no_plan_runs_and_an_action_with_no_plan_pauses(monkeypatch, tmp_path: Path) -> None:
    wait = AgentAction(action_type=ActionType.WAIT, wait_ms=500)
    loop, executor = build_loop(monkeypatch, tmp_path, [wait, CLICK_SAVE])
    _say(loop, "Looking first.")
    run_id = await _start(loop)
    record = await _step(loop, run_id)
    assert record.status is RunStatus.RUNNING
    record = await _step(loop, run_id)

    assert record.plan_review == "waiting" and record.running_plan is None
    assert record.pause_reason == (
        "Operon wrote no plan for this task. Write one, or start without one. No action has run yet."
    )
    assert [a.action_type for a in executor.executed] == [ActionType.WAIT]


async def test_without_the_option_nothing_changes(monkeypatch, tmp_path: Path) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    seen = _say(loop, PLAN)
    run_id = (await loop.start_run(RunTaskRequest(intent="Save the form"))).run_id
    record = await _step(loop, run_id)

    assert len(executor.executed) == 1 and record.plan_review is None and record.running_plan is None
    assert seen == [False]


@pytest.mark.parametrize("crashed_while", [RunStatus.WAITING_FOR_USER, RunStatus.RUNNING])
async def test_continuing_after_a_restart_never_oks_the_plan(monkeypatch, tmp_path: Path, crashed_while) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE, CLICK_SAVE])
    _say(loop, PLAN)
    run_id = await _start(loop)
    record = await _step(loop, run_id)
    record.status = RunStatus.WAITING_FOR_USER
    record.stop_reason = StopReason.INTERRUPTED
    record.interrupted_from = crashed_while
    await loop.run_store.save_state(record)
    reloaded = await loop.run_store.get_run(run_id)
    assert reloaded.plan_review == "waiting"
    await loop.resume_interrupted(run_id)
    record = await loop.run_store.get_run(run_id)

    assert executor.executed == []
    if crashed_while is RunStatus.WAITING_FOR_USER:  # still asking
        assert record.status is RunStatus.WAITING_FOR_USER and record.plan_review == "waiting"
        assert record.pause_reason.startswith("Resumed after a restart. Check the plan")
    else:
        assert record.plan_review == "wanted"


def test_a_plan_answer_keeps_only_the_persons_words() -> None:
    declined = control.PLAN_DECLINE_HINT + control.DECLINE_INSTEAD + "search first"
    assert control.person_words(declined) == "search first"
    assert control.person_words(control.PLAN_DECLINE_HINT) == ""
    edited = control.plan_edit_hint("[>] Open the menu\n[ ] the model's own line", ["Open the menu"], ["Buy it"])
    assert control.person_words(edited) == "Steps I wrote: Open the menu. Steps I took out: Buy it."
    reordered = control.plan_edit_hint("[>] b\n[ ] a", [], [])
    assert control.person_words(reordered) == "I changed the order of the steps."
