"""Keys held during a click, scroll or drag (KAN-292): the model field and how actions are described."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from operon.agent.loop import _describe_for_approval
from operon.agent.policy.progress_tracker import action_signature
from operon.agent.task_note import describe_action
from operon.models.policy import ActionType, AgentAction


@pytest.mark.parametrize(
    "action_type",
    [ActionType.CLICK, ActionType.DOUBLE_CLICK, ActionType.TRIPLE_CLICK, ActionType.RIGHT_CLICK],
)
def test_clicks_accept_held_keys(action_type: ActionType) -> None:
    action = AgentAction(action_type=action_type, x=1, y=2, modifiers=["Shift"])

    assert action.modifiers == ["Shift"]


def test_scroll_accepts_held_keys() -> None:
    action = AgentAction(action_type=ActionType.SCROLL, x=1, y=2, scroll_amount=-100, modifiers=["Control"])

    assert action.modifiers == ["Control"]


def test_held_keys_are_refused_on_type() -> None:
    with pytest.raises(ValidationError, match="modifiers are only valid on click"):
        AgentAction(action_type=ActionType.TYPE, text="x", modifiers=["Shift"])


def test_an_empty_list_of_held_keys_is_refused() -> None:
    with pytest.raises(ValidationError, match="modifiers must name one or more keys"):
        AgentAction(action_type=ActionType.CLICK, x=1, y=2, modifiers=[])


def test_the_task_note_names_the_held_keys() -> None:
    action = AgentAction(action_type=ActionType.CLICK, x=1, y=2, modifiers=["Control", "Shift"])

    assert describe_action(action) == "clicked (1,2) holding ctrl+shift"
    assert describe_action(AgentAction(action_type=ActionType.CLICK, x=1, y=2)) == "clicked (1,2)"


@pytest.mark.parametrize("spelling", ["Control", "ctrl", "Control_L", "control_right", "CTRL"])
def test_every_spelling_of_a_key_reads_the_same_everywhere(spelling: str) -> None:
    action = AgentAction(action_type=ActionType.CLICK, x=1, y=2, modifiers=[spelling])
    canonical = AgentAction(action_type=ActionType.CLICK, x=1, y=2, modifiers=["ctrl"])

    assert describe_action(action) == "clicked (1,2) holding ctrl"
    assert _describe_for_approval(action) == "click at (1, 2) holding ctrl"
    assert action_signature(action) == action_signature(canonical)


def test_the_approval_line_names_the_held_keys() -> None:
    action = AgentAction(action_type=ActionType.CLICK, x=1, y=2, modifiers=["Shift"])

    assert _describe_for_approval(action) == "click at (1, 2) holding shift"


def test_a_shift_click_is_not_a_repeat_of_a_plain_click() -> None:
    plain = AgentAction(action_type=ActionType.CLICK, x=1, y=2)
    shifted = AgentAction(action_type=ActionType.CLICK, x=1, y=2, modifiers=["Shift"])

    assert action_signature(plain) != action_signature(shifted)


def test_drag_and_hover_accept_held_keys_and_name_them_everywhere() -> None:
    drag = AgentAction(action_type=ActionType.DRAG, x=1, y=2, x_end=3, y_end=4, modifiers=["Shift"])
    hover = AgentAction(action_type=ActionType.HOVER, x=1, y=2, modifiers=["Shift"])

    assert _describe_for_approval(drag).endswith("holding shift")
    assert describe_action(hover) == "hovered (1,2) holding shift"
    assert action_signature(drag) != action_signature(drag.model_copy(update={"modifiers": None}))
    assert action_signature(hover) != action_signature(hover.model_copy(update={"modifiers": None}))


@pytest.mark.parametrize("keys", [["shift", "Shift_L"], ["Control", "ctrl"], ["win", "Meta"], ["alt", "Option"], ["Shift", "Shift"]])
def test_the_same_key_named_twice_is_refused(keys: list[str]) -> None:
    with pytest.raises(ValidationError, match="modifiers name the same key twice"):
        AgentAction(action_type=ActionType.CLICK, x=1, y=2, modifiers=keys)


def test_different_keys_are_not_duplicates() -> None:
    assert AgentAction(action_type=ActionType.CLICK, x=1, y=2, modifiers=["Control", "Shift"]).modifiers == ["Control", "Shift"]
