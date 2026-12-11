"""KAN-329: Claude's key translation uses Playwright spellings for locks, print and side keys."""

from __future__ import annotations

import pytest

from operon.agent.actions.translation import key_action


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("caps lock", {"action_type": "press_key", "key": "CapsLock"}),
        ("num lock", {"action_type": "press_key", "key": "NumLock"}),
        ("scroll lock", {"action_type": "press_key", "key": "ScrollLock"}),
        ("print screen", {"action_type": "press_key", "key": "PrintScreen"}),
        ("Caps_Lock", {"action_type": "press_key", "key": "CapsLock"}),
        ("Num_Lock", {"action_type": "press_key", "key": "NumLock"}),
        ("Print", {"action_type": "press_key", "key": "PrintScreen"}),
        ("KP_Enter", {"action_type": "press_key", "key": "Enter"}),
        ("Super_L", {"action_type": "press_key", "key": "Meta"}),
        ("Control_L", {"action_type": "press_key", "key": "Control"}),
        ("Menu", {"action_type": "press_key", "key": "ContextMenu"}),
        ("shift+Print", {"action_type": "hotkey", "key": "Shift+PrintScreen"}),
        ("Arrow Up", {"action_type": "press_key", "key": "ArrowUp"}),
        ("alt+Left", {"action_type": "hotkey", "key": "alt+left"}),
        ("apps", {"action_type": "press_key", "key": "ContextMenu"}),
        ("prtsc", {"action_type": "press_key", "key": "PrintScreen"}),
    ],
)
def test_key_action_maps_lock_print_and_side_names(raw: str, expected: dict[str, str]) -> None:
    assert key_action(raw) == expected


def test_history_navigation_and_arrow_up_stay() -> None:
    """The alt+left / alt+right return stays; a dict edit must not swallow it."""
    assert key_action("alt+Left") == {"action_type": "hotkey", "key": "alt+left"}
    assert key_action("Arrow Up") == {"action_type": "press_key", "key": "ArrowUp"}
