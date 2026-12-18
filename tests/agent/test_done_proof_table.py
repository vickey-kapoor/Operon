"""KAN-365: which steps can be proof is one table per action type and tool; hand-overs carry a typed flag."""

from __future__ import annotations

from typing import Any

from operon.agent import done_proof
from operon.agent.structure import STRUCTURE_TOOL_NAMES
from operon.agent.tools import TOOL_NAMES
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType


def test_every_action_type_has_a_decision() -> None:
    assert set(done_proof.CAN_BE_PROOF_BY_ACTION) == set(ActionType)


def test_every_registered_tool_has_a_decision() -> None:
    assert set(done_proof.CAN_BE_PROOF_BY_TOOL) == {*TOOL_NAMES, *STRUCTURE_TOOL_NAMES}


def test_the_table_keeps_the_looks_and_waits_out_of_proof() -> None:
    no = {t for t, ok in done_proof.CAN_BE_PROOF_BY_ACTION.items() if not ok}
    assert no == {
        ActionType.STOP, ActionType.WAIT, ActionType.WAIT_FOR_USER, ActionType.HOVER, ActionType.SCREENSHOT_REGION,
    }
    assert [t for t, ok in done_proof.CAN_BE_PROOF_BY_TOOL.items() if not ok] == ["read_controls"]


def _row(executed: dict[str, Any]) -> dict[str, Any]:
    return {"executed_action": {"success": True, "detail": "ran", "action": {"action_type": "click"}, **executed}}


def test_a_typed_hand_over_flag_is_no_proof_whatever_the_text() -> None:
    assert not done_proof._shows_something(_row({"handed_over": True, "detail": "Waiting for you: sign in"}))


def test_the_flag_false_wins_over_the_old_text() -> None:
    assert done_proof._shows_something(_row({"handed_over": False, "detail": "Paused for user: x"}))


def test_old_run_files_without_the_flag_fall_back_to_the_text() -> None:
    assert not done_proof._shows_something(_row({"detail": "Paused for user: sign in"}))


def test_the_loop_row_model_carries_the_flag() -> None:
    row = ExecutedAction.model_validate({
        "action": {"action_type": "wait_for_user", "text": "sign in"},
        "success": True,
        "detail": "x",
        "handed_over": True,
    })
    assert row.model_dump()["handed_over"] is True
    assert ExecutedAction.model_validate({"action": {"action_type": "click", "x": 1, "y": 1}, "success": True, "detail": "x"}).handed_over is None
