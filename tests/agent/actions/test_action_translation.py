from __future__ import annotations

import pytest

from operon.agent.actions.translation import (
    KeyHold,
    build_policy_decision,
    normalize_computer_use_actions,
    normalize_computer_use_function_call,
    translate_computer_use_action,
)
from operon.agent.backends.base import BackendCompatibilityError
from operon.models.policy import ActionType


def test_translate_click_action() -> None:
    action = translate_computer_use_action({"action_type": "click", "x": 100, "y": 200})

    assert action.action_type is ActionType.CLICK
    assert action.x == 100
    assert action.y == 200


def test_translate_keypress_hotkey_action() -> None:
    action = translate_computer_use_action({"action_type": "keypress", "key": "ctrl+l"})

    assert action.action_type is ActionType.HOTKEY
    assert action.key == "ctrl+l"


def test_build_policy_decision_uses_defaults() -> None:
    decision = build_policy_decision(
        {
            "action": {"action_type": "wait", "wait_ms": 1500},
        }
    )

    assert decision.action.action_type is ActionType.WAIT
    assert decision.action.wait_ms == 1500
    assert decision.active_subgoal == "browser step"
    assert decision.confidence == 0.7


def test_normalize_click_at_scales_from_documented_grid() -> None:
    payload = normalize_computer_use_function_call(
        {"name": "click_at", "args": {"x": 500, "y": 250}},
        screen_width=1200,
        screen_height=800,
    )

    assert payload["action_type"] == "click"
    assert payload["x"] == 600
    assert payload["y"] == 200


def test_normalize_click_at_clamps_to_viewport_bounds() -> None:
    payload = normalize_computer_use_function_call(
        {"name": "click_at", "args": {"x": 5000, "y": -20}},
        screen_width=1200,
        screen_height=800,
    )

    assert payload["action_type"] == "click"
    assert payload["x"] == 1199
    assert payload["y"] == 0


def test_normalize_type_text_at_preserves_documented_flags() -> None:
    payload = normalize_computer_use_function_call(
        {
            "name": "type_text_at",
            "args": {"x": 100, "y": 200, "text": "hello", "press_enter": False, "clear_before_typing": False},
        },
        screen_width=1000,
        screen_height=1000,
    )

    assert payload["action_type"] == "type"
    assert payload["press_enter"] is False
    assert payload["clear_before_typing"] is False


def test_normalize_multiple_function_calls_to_batch() -> None:
    payload = normalize_computer_use_actions(
        [
            {"name": "navigate", "args": {"url": "https://example.com"}},
            {"name": "wait_5_seconds", "args": {}},
        ],
        screen_width=1200,
        screen_height=800,
    )

    assert payload["action_type"] == "batch"
    assert [item["action_type"] for item in payload["actions"]] == ["navigate", "wait"]


def test_translate_batch_action() -> None:
    action = translate_computer_use_action(
        {
            "action_type": "batch",
            "actions": [
                {"action_type": "navigate", "url": "https://example.com"},
                {"action_type": "wait", "wait_ms": 5000},
            ],
        }
    )

    assert action.action_type is ActionType.BATCH
    assert action.actions is not None
    assert [item.action_type for item in action.actions] == [ActionType.NAVIGATE, ActionType.WAIT]


def test_normalize_safety_confirmation_to_wait_for_user() -> None:
    payload = normalize_computer_use_function_call(
        {
            "name": "click_at",
            "args": {
                "x": 50,
                "y": 50,
                "safety_decision": {
                    "decision": "require_confirmation",
                    "explanation": "Please confirm this action.",
                },
            },
        },
        screen_width=1200,
        screen_height=800,
    )

    assert payload["action_type"] == "wait_for_user"
    assert payload["text"] == "Please confirm this action."


def test_translate_rejects_unknown_action_type() -> None:
    with pytest.raises(ValueError, match="Unsupported computer use action type"):
        translate_computer_use_action({"action_type": "teleport"})


def test_normalize_rejects_unknown_tool_function() -> None:
    with pytest.raises(BackendCompatibilityError, match="Unsupported Computer Use function call"):
        normalize_computer_use_function_call(
            {"name": "mystery_tool", "args": {}},
            screen_width=1200,
            screen_height=800,
        )


@pytest.mark.parametrize(
    ("function_call", "action_type", "key"),
    [
        ({"name": "go_back", "args": {}}, ActionType.HOTKEY, "alt+left"),
        ({"name": "go_forward", "args": {}}, ActionType.HOTKEY, "alt+right"),
        ({"name": "key_combination", "args": {"keys": "Control+A"}}, ActionType.HOTKEY, "Control+A"),
        ({"name": "key_combination", "args": {"keys": "Enter"}}, ActionType.PRESS_KEY, "Enter"),
    ],
)
def test_normalized_key_calls_translate_to_actions(function_call, action_type, key) -> None:
    payload = normalize_computer_use_function_call(function_call, screen_width=1000, screen_height=1000)

    action = translate_computer_use_action(payload)

    assert action.action_type is action_type
    assert action.key == key


@pytest.mark.parametrize(("direction", "sign"), [("down", -1), ("up", 1)])
def test_scroll_document_uses_the_executor_sign_convention(direction, sign) -> None:
    """Executors scroll up for a positive amount; both scroll tools must agree."""
    document = normalize_computer_use_function_call(
        {"name": "scroll_document", "args": {"direction": direction}}, screen_width=1000, screen_height=1000
    )
    at = normalize_computer_use_function_call(
        {"name": "scroll_at", "args": {"x": 500, "y": 500, "direction": direction}}, screen_width=1000, screen_height=1000
    )

    assert document["scroll_amount"] * sign > 0
    assert at["scroll_amount"] * sign > 0


@pytest.mark.parametrize(
    ("function_call", "expected"),
    [
        ({"name": "click", "args": {"x": 500, "y": 500, "intent": "open it"}}, {"action_type": "click"}),
        ({"name": "right_click", "args": {"x": 500, "y": 500, "intent": "menu"}}, {"action_type": "right_click"}),
        ({"name": "move", "args": {"x": 500, "y": 500, "intent": "hover"}}, {"action_type": "hover"}),
        ({"name": "type", "args": {"text": "Ada", "intent": "name"}}, {"action_type": "type", "text": "Ada", "press_enter": False}),
        ({"name": "press_key", "args": {"key": "Enter", "intent": "submit"}}, {"action_type": "press_key", "key": "Enter"}),
        ({"name": "hotkey", "args": {"keys": ["Control", "a"], "intent": "select"}}, {"action_type": "hotkey", "key": "Control+a"}),
        ({"name": "wait", "args": {"seconds": 3, "intent": "load"}}, {"action_type": "wait", "wait_ms": 3000}),
        ({"name": "take_screenshot", "args": {"intent": "look"}}, {"action_type": "wait"}),
        ({"name": "scroll", "args": {"x": 500, "y": 500, "direction": "down", "magnitude_in_pixels": 400, "intent": "more"}}, {"action_type": "scroll", "scroll_amount": -400}),
        ({"name": "drag_and_drop", "args": {"start_x": 0, "start_y": 0, "end_x": 999, "end_y": 999, "intent": "move"}}, {"action_type": "drag", "x": 0, "x_end": 999}),
    ],
)
def test_gemini_3_computer_use_actions_translate(function_call, expected) -> None:
    payload = normalize_computer_use_function_call(function_call, screen_width=1000, screen_height=1000)

    assert {key: payload[key] for key in expected} == expected
    translate_computer_use_action(payload)



def test_key_down_and_up_are_not_unsupported() -> None:
    """Gemini 3.x's key_down / key_up used to switch the whole run to the fallback model."""
    hold = KeyHold()

    down = normalize_computer_use_function_call(
        {"name": "key_down", "args": {"key": "Control"}}, screen_width=1000, screen_height=1000, key_hold=hold
    )
    assert hold.keys == ["Control"]
    up = normalize_computer_use_function_call(
        {"name": "key_up", "args": {"key": "Control"}}, screen_width=1000, screen_height=1000, key_hold=hold
    )

    assert down["action_type"] == "wait"
    assert up["action_type"] == "wait"
    assert hold.keys == []
    translate_computer_use_action(down)


def test_held_key_joins_the_next_key_press_across_turns() -> None:
    hold = KeyHold()
    calls = [
        {"name": "key_down", "args": {"key": "Control"}},
        {"name": "press_key", "args": {"key": "a"}},
        {"name": "key_up", "args": {"key": "Control"}},
        {"name": "press_key", "args": {"key": "Delete"}},
    ]

    # One call per turn, as the run that hit this bug did.
    payloads = [
        normalize_computer_use_actions([call], screen_width=1000, screen_height=1000, key_hold=hold) for call in calls
    ]

    assert payloads[1] == {"action_type": "hotkey", "key": "Control+a"}
    assert payloads[3] == {"action_type": "press_key", "key": "Delete"}
    assert translate_computer_use_action(payloads[1]).action_type is ActionType.HOTKEY


@pytest.mark.parametrize("hold", [KeyHold(), None])
def test_held_key_in_one_batch_makes_a_hotkey(hold) -> None:
    """Also without a run-level hold: the batch shares one."""
    payload = normalize_computer_use_actions(
        [
            {"name": "key_down", "args": {"key": "Shift"}},
            {"name": "type", "args": {"text": "x"}},
            {"name": "key_up", "args": {"key": "Shift"}},
            {"name": "hotkey", "args": {"keys": ["Control", "s"]}},
        ],
        screen_width=1000,
        screen_height=1000,
        key_hold=hold,
    )

    assert payload["action_type"] == "batch"
    assert payload["actions"][1] == {"action_type": "hotkey", "key": "Shift+x"}
    assert payload["actions"][3] == {"action_type": "hotkey", "key": "Control+s"}


def test_held_modifier_is_added_to_a_hotkey_once() -> None:
    payload = normalize_computer_use_function_call(
        {"name": "hotkey", "args": {"keys": ["Control", "c"]}},
        screen_width=1000,
        screen_height=1000,
        key_hold=KeyHold(keys=["Control", "Shift"]),
    )

    assert payload == {"action_type": "hotkey", "key": "Shift+Control+c"}


def test_middle_click_with_a_key_held_is_skipped_not_run_plain() -> None:
    """The executors have no middle button; it must not silently become a plain click."""
    hold = KeyHold()

    payload = normalize_computer_use_actions(
        [
            {"name": "key_down", "args": {"key": "Control"}},
            {"name": "middle_click", "args": {"x": 500, "y": 500}},
            {"name": "key_up", "args": {"key": "Control"}},
            {"name": "click", "args": {"x": 500, "y": 500}},
        ],
        screen_width=1000,
        screen_height=1000,
        key_hold=hold,
    )

    # The batch ends at the skipped click: nothing after it runs on the unchanged screen.
    assert [a["action_type"] for a in payload["actions"]] == ["wait", "wait"]
    assert hold.skipped[0].startswith("middle_click with Control held")
    assert hold.keys == []


def test_calls_after_a_skipped_click_do_not_run() -> None:
    payload = normalize_computer_use_actions(
        [
            {"name": "key_down", "args": {"key": "Control"}},
            {"name": "middle_click", "args": {"x": 500, "y": 500}},
            {"name": "key_up", "args": {"key": "Control"}},
            {"name": "press_key", "args": {"key": "Delete"}},
        ],
        screen_width=1000,
        screen_height=1000,
    )

    assert all(a["action_type"] == "wait" for a in payload["actions"])


@pytest.mark.parametrize(
    ("call", "action_type"),
    [
        ({"name": "click", "args": {"x": 500, "y": 500}}, "click"),
        ({"name": "click_at", "args": {"x": 500, "y": 500}}, "click"),
        ({"name": "double_click", "args": {"x": 500, "y": 500}}, "double_click"),
        ({"name": "right_click", "args": {"x": 500, "y": 500}}, "right_click"),
        ({"name": "scroll", "args": {"x": 500, "y": 500, "direction": "down"}}, "scroll"),
        ({"name": "drag_and_drop", "args": {"start_x": 1, "start_y": 2, "end_x": 3, "end_y": 4}}, "drag"),
    ],
)
def test_a_mouse_call_with_a_modifier_held_runs_with_it_as_modifiers(call, action_type) -> None:
    hold = KeyHold()
    payload = normalize_computer_use_actions(
        [{"name": "key_down", "args": {"key": "Shift"}}, call, {"name": "key_up", "args": {"key": "Shift"}}],
        screen_width=1000,
        screen_height=1000,
        key_hold=hold,
    )

    assert [a["action_type"] for a in payload["actions"]] == ["wait", action_type, "wait"]
    assert payload["actions"][1]["modifiers"] == ["Shift"]
    assert hold.skipped == [] and hold.keys == []


def test_a_gemini_click_without_a_key_held_has_no_modifiers() -> None:
    payload = normalize_computer_use_actions(
        [{"name": "click", "args": {"x": 500, "y": 500}}], screen_width=1000, screen_height=1000
    )
    assert "modifiers" not in payload


@pytest.mark.parametrize(
    "call",
    [
        {"name": "click", "args": {"x": 5, "y": 5}},
        {"name": "click_at", "args": {"x": 5, "y": 5}},
        {"name": "scroll_document", "args": {"direction": "down"}},
    ],
)
def test_a_gemini_mouse_call_holding_a_non_modifier_is_skipped_not_raised(call) -> None:
    """Raising ends the run (terminal in the perceive stage); a skipped call is told to the model."""
    hold = KeyHold()

    payload = normalize_computer_use_actions(
        [{"name": "key_down", "args": {"key": "F4"}}, call],
        screen_width=1000,
        screen_height=1000,
        key_hold=hold,
    )

    assert [a["action_type"] for a in payload["actions"]] == ["wait", "wait"]
    assert len(hold.skipped) == 1
    assert hold.skipped[0].startswith(f"{call['name']} with F4 held (only shift, ctrl, alt")
    assert hold.keys == []


@pytest.mark.parametrize(
    "call",
    [
        {"name": "hover_at", "args": {"x": 5, "y": 5}},
        {"name": "move", "args": {"x": 5, "y": 5}},
        {"name": "type_text_at", "args": {"x": 5, "y": 5, "text": "hello"}},
    ],
)
def test_a_hover_or_a_type_with_a_key_held_is_skipped_not_run_plain(call) -> None:
    hold = KeyHold()

    payload = normalize_computer_use_actions(
        [{"name": "key_down", "args": {"key": "Control"}}, call],
        screen_width=1000,
        screen_height=1000,
        key_hold=hold,
    )

    assert [a["action_type"] for a in payload["actions"]] == ["wait", "wait"]
    assert hold.skipped[0].startswith(f"{call['name']} with Control held")
    assert hold.keys == []


@pytest.mark.parametrize(
    ("call", "action_type"),
    [
        ({"name": "hover_at", "args": {"x": 5, "y": 5}}, "hover"),
        ({"name": "move", "args": {"x": 5, "y": 5}}, "hover"),
        ({"name": "type_text_at", "args": {"x": 5, "y": 5, "text": "hi"}}, "type"),
    ],
)
def test_a_hover_or_a_type_with_no_key_held_still_runs(call, action_type) -> None:
    hold = KeyHold()

    payload = normalize_computer_use_actions([call], screen_width=1000, screen_height=1000, key_hold=hold)

    assert payload["action_type"] == action_type and "modifiers" not in payload
    assert hold.skipped == []


def test_a_gemini_scroll_document_with_a_key_held_carries_it() -> None:
    payload = normalize_computer_use_actions(
        [{"name": "key_down", "args": {"key": "Control"}}, {"name": "scroll_document", "args": {"direction": "down"}}],
        screen_width=1000,
        screen_height=800,
    )

    scroll = payload["actions"][1]
    assert scroll["action_type"] == "scroll" and scroll["modifiers"] == ["Control"]
    assert scroll["scroll_amount"] < 0 and (scroll["x"], scroll["y"]) == (500, 400)


def test_a_middle_click_with_no_key_held_is_skipped_not_run_as_a_left_click() -> None:
    hold = KeyHold()

    payload = normalize_computer_use_actions(
        [{"name": "middle_click", "args": {"x": 500, "y": 500}}], screen_width=1000, screen_height=1000, key_hold=hold
    )

    assert payload["action_type"] == "wait"
    assert hold.skipped and hold.skipped[0].startswith("middle_click")


def test_the_same_key_in_two_spellings_is_held_once_and_released_by_either() -> None:
    hold = KeyHold()
    for key in ("Shift", "Shift_L"):
        normalize_computer_use_actions(
            [{"name": "key_down", "args": {"key": key}}], screen_width=1000, screen_height=1000, key_hold=hold
        )
    assert hold.keys == ["Shift"]

    click = normalize_computer_use_actions(
        [{"name": "click", "args": {"x": 5, "y": 5}}], screen_width=1000, screen_height=1000, key_hold=hold
    )
    assert click["modifiers"] == ["Shift"]  # one key, so the click's action passes the duplicate check
    assert build_policy_decision({"action": click}).action.modifiers == ["Shift"]

    normalize_computer_use_actions(
        [{"name": "key_up", "args": {"key": "shift_right"}}], screen_width=1000, screen_height=1000, key_hold=hold
    )
    assert hold.keys == []


def test_a_gemini_shift_click_is_not_merged_into_the_type_after_it() -> None:
    payload = normalize_computer_use_actions(
        [
            {"name": "key_down", "args": {"key": "Shift"}},
            {"name": "click", "args": {"x": 500, "y": 500}},
            {"name": "key_up", "args": {"key": "Shift"}},
            {"name": "type", "args": {"text": "hi"}},
        ],
        screen_width=1000,
        screen_height=1000,
    )
    kinds = [a["action_type"] for a in payload["actions"]]
    assert kinds == ["wait", "click", "wait", "type"]
    assert "x" not in payload["actions"][3]


def test_a_gemini_type_of_text_with_a_key_held_is_skipped_not_typed_plain() -> None:
    hold = KeyHold()
    payload = normalize_computer_use_actions(
        [
            {"name": "key_down", "args": {"key": "Shift"}},
            {"name": "type", "args": {"text": "hello"}},
        ],
        screen_width=1000,
        screen_height=1000,
        key_hold=hold,
    )
    kinds = [a["action_type"] for a in payload.get("actions", [payload])]
    assert "type" not in kinds
    assert any("type with Shift held" in note for note in hold.skipped)


def test_a_gemini_key_combination_joins_the_held_key() -> None:
    payload = normalize_computer_use_actions(
        [
            {"name": "key_down", "args": {"key": "Control"}},
            {"name": "key_combination", "args": {"keys": "c"}},
        ],
        screen_width=1000,
        screen_height=1000,
    )
    assert payload["actions"][-1] == {"action_type": "hotkey", "key": "Control+c"}


@pytest.mark.parametrize(
    ("held", "call", "expected"),
    [
        ("Control", {"name": "key_combination", "args": {"keys": "control+c"}}, "control+c"),
        ("Shift_L", {"name": "key_combination", "args": {"keys": "shift+a"}}, "shift+a"),
        ("Control", {"name": "hotkey", "args": {"keys": ["control", "c"]}}, "control+c"),
        ("Shift_L", {"name": "hotkey", "args": {"keys": ["shift", "a"]}}, "shift+a"),
        ("Control", {"name": "key_combination", "args": {"keys": "Control"}}, "Control"),
        ("Control", {"name": "key_combination", "args": {"keys": "control"}}, "control"),
        ("Control", {"name": "press_key", "args": {"key": "control"}}, "control"),
        ("Shift_L", {"name": "press_key", "args": {"key": "Shift"}}, "Shift"),
    ],
)
def test_a_held_key_already_in_the_chord_is_not_added_twice(held, call, expected) -> None:
    payload = normalize_computer_use_actions(
        [{"name": "key_down", "args": {"key": held}}, call], screen_width=1000, screen_height=1000
    )
    assert payload["actions"][-1] == {"action_type": "hotkey", "key": expected}


@pytest.mark.parametrize(("direction", "sign"), [("right", 1), ("left", -1)])
def test_sideways_scroll_stays_horizontal_through_to_the_action(direction, sign) -> None:
    """A "scroll right" must not reach the executor as a vertical scroll (KAN-151)."""
    payload = normalize_computer_use_actions(
        [{"name": "scroll_document", "args": {"direction": direction}}], screen_width=1000, screen_height=800
    )

    action = build_policy_decision({"action": payload}).action

    assert action.action_type is ActionType.SCROLL
    assert action.horizontal is True
    assert action.scroll_amount * sign > 0
