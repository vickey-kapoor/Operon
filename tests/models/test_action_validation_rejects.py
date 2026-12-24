"""AgentAction's own validators refuse a malformed action when it is built (KAN-412).

One table of the one-case reject tests that used to sit in seven files. Each row is the
kwargs of an AgentAction that must not build, the exception it raises and, where the old
test pinned one, the message it matches. The row id is the old test's function name.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from operon.models.policy import ActionType, AgentAction

LONG_CHINESE = "东京是日本的首都，人口很多。" * 120  # 1680 characters, none with a key

_ANY = (ValidationError, ValueError)


def _row(name: str, exc: object, match: str | None = None, **kwargs: object) -> object:
    return pytest.param(kwargs, exc, match, id=name)


REJECTS = [
    # tests/agent/test_schema_validation.py
    _row("test_agent_action_click_rejects_invalid_payload", ValidationError,
         action_type=ActionType.CLICK, text="not allowed"),
    _row("test_agent_action_type_requires_text", ValidationError, action_type=ActionType.TYPE),
    _row("test_agent_action_stop_rejects_payload_fields", ValidationError,
         action_type=ActionType.STOP, target_element_id="send-button"),
    # tests/agent/test_scroll_and_json_parsing.py
    _row("test_horizontal_is_only_valid_on_scroll", ValueError,
         action_type=ActionType.CLICK, x=1, y=1, horizontal=True),
    # tests/executor/test_desktop.py
    _row("test_hotkey_rejects_missing_key", Exception, action_type=ActionType.HOTKEY),
    _row("test_launch_app_rejects_missing_text", Exception, action_type=ActionType.LAUNCH_APP),
    _row("test_type_rejects_missing_text", Exception, action_type=ActionType.TYPE, x=100, y=200),
    _row("test_press_key_rejects_missing_key", Exception, action_type=ActionType.PRESS_KEY),
    _row("test_drag_missing_endpoints_fails", _ANY, action_type=ActionType.DRAG, x=100, y=200),
    _row("test_scroll_without_coords_fails", _ANY, action_type=ActionType.SCROLL, scroll_amount=3),
    _row("test_hover_without_coords_fails", _ANY, action_type=ActionType.HOVER),
    _row("test_write_clipboard_missing_text_fails", _ANY, action_type=ActionType.WRITE_CLIPBOARD),
    # tests/executor/test_browser_native_more_actions.py
    _row("test_navigate_without_url_is_rejected_when_the_action_is_built", ValidationError,
         "navigate requires url", action_type=ActionType.NAVIGATE),
    _row("test_hover_without_coordinates_is_rejected_when_the_action_is_built", ValidationError,
         "hover requires x, y", action_type=ActionType.HOVER),
    # tests/api/test_desktop_routes.py
    _row("test_double_click_rejects_text", Exception,
         action_type=ActionType.DOUBLE_CLICK, x=100, y=200, text="bad"),
    _row("test_drag_missing_x_end_fails", Exception,
         action_type=ActionType.DRAG, x=10, y=20, y_end=400),
    _row("test_scroll_zero_amount_fails", Exception,
         action_type=ActionType.SCROLL, scroll_amount=0, x=100, y=200),
    _row("test_scroll_rejects_x_end", Exception,
         action_type=ActionType.SCROLL, scroll_amount=3, x=100, y=200, x_end=500),
    _row("test_read_clipboard_rejects_text", Exception,
         action_type=ActionType.READ_CLIPBOARD, text="bad"),
    _row("test_write_clipboard_rejects_coords", Exception,
         action_type=ActionType.WRITE_CLIPBOARD, text="hello", x=100, y=200),
    _row("test_existing_click_rejects_new_fields", Exception,
         action_type=ActionType.CLICK, x=100, y=200, x_end=300),
    _row("test_existing_stop_rejects_new_fields", Exception,
         action_type=ActionType.STOP, scroll_amount=5),
    # tests/models/test_action_modifiers.py
    _row("test_held_keys_are_refused_on_type", ValidationError, "modifiers are only valid on click",
         action_type=ActionType.TYPE, text="x", modifiers=["Shift"]),
    _row("test_an_empty_list_of_held_keys_is_refused", ValidationError,
         "modifiers must name one or more keys",
         action_type=ActionType.CLICK, x=1, y=2, modifiers=[]),
    # tests/environments/test_osworld.py: only a TYPE takes several commands, and a TYPE cannot
    # carry held keys, so no key is ever held across separate processes (KAN-292, KAN-301).
    _row("test_kan_301_a_long_type_can_never_hold_keys_across_its_commands", ValueError,
         "modifiers are only valid",
         action_type=ActionType.TYPE, text=LONG_CHINESE, x=1, y=2, modifiers=["shift"]),
]


@pytest.mark.parametrize(("kwargs", "exc", "match"), REJECTS)
def test_agent_action_validator_rejects(kwargs: dict[str, object], exc: type[Exception], match: str | None) -> None:
    with pytest.raises(exc, match=match):
        AgentAction(**kwargs)
