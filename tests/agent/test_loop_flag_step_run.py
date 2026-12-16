"""KAN-85 part c end to end: AgentLoop.step_run with a scripted model that repeats one click."""

from __future__ import annotations

import pytest

from operon.models.common import RunStatus, StepRequest
from operon.models.policy import ActionType, AgentAction
from tests.fixtures.frontdoor import CLICK_SAVE, build_loop

FINAL = AgentAction(action_type=ActionType.CLICK, x=77, y=88, target_element_id="other")


def _build(monkeypatch, tmp_path):
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE] * 12 + [FINAL])
    policy = loop.policy_service
    policy.pending, policy.seen = [], []
    choose = policy.choose_action

    async def choose_action(*args, **kwargs):
        policy.seen.append(list(policy.pending))  # the notes this turn's model input carries
        policy.pending.clear()
        return await choose(*args, **kwargs)

    policy.choose_action = choose_action
    loop.perception_service.add_advisory_hints = lambda hints, source="", run_id="": policy.pending.extend(
        f"{source}:{h}" for h in hints
    )
    return loop, executor, policy


async def _drive(loop, run_id: str, steps: int) -> None:
    for _ in range(steps):
        await loop.step_run(StepRequest(run_id=run_id))


@pytest.mark.parametrize("flag", ["on", "off"])
async def test_the_note_reaches_the_next_turn_and_the_action_runs_unchanged(monkeypatch, tmp_path, flag) -> None:
    monkeypatch.setenv("OPERON_LOOP_FLAG", flag)
    loop, executor, policy = _build(monkeypatch, tmp_path)
    run_id = loop.run_store.create_run("Save the form").run_id
    await _drive(loop, run_id, 8)
    state = await loop.run_store.get_run(run_id)
    assert state.status is not RunStatus.FAILED and state.stop_reason is None  # the run is not stopped
    assert len(executor.executed) == 8  # every action the model returned ran
    assert all(a == CLICK_SAVE for a in executor.executed)  # exactly as returned
    notes = [n for turn in policy.seen for n in turn if n.startswith("loop_flag:")]
    if flag == "off":
        assert notes == [] and state.loop_flag is None
        return
    assert len(notes) == 1 and "different approach" in notes[0]  # one note for the whole episode
    first = state.loop_flag["first_step"]
    assert state.loop_flag["count"] >= 2 and policy.seen[first] == [notes[0]]  # on the very next turn
    # The model then returns a different action, and it runs exactly as returned.
    policy.actions = [FINAL]
    await _drive(loop, run_id, 1)
    assert executor.executed[-1] == FINAL
