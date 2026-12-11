"""KAN-329: ContextMenu folds back to the desktop apps key."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from operon.agent.actions.translation import key_action
from operon.browser.keys import normalize_key as browser_normalize_key
from operon.core.key_names import KNOWN_KEYS, normalize_key
from operon.executor.desktop import _normalize_key_pyautogui
from operon.models.policy import ActionType, AgentAction
from tests.executor.test_desktop import _make_executor


def test_contextmenu_alias_folds_to_apps() -> None:
    assert normalize_key("ContextMenu") == "apps"
    assert normalize_key("contextmenu") == "apps"
    assert "apps" in KNOWN_KEYS


def test_desktop_normalizes_contextmenu_from_shared_key_action() -> None:
    assert _normalize_key_pyautogui("ContextMenu") == "apps"
    assert _normalize_key_pyautogui(key_action("Menu")["key"]) == "apps"
    assert _normalize_key_pyautogui(key_action("apps")["key"]) == "apps"


@pytest.mark.asyncio
async def test_press_key_contextmenu_presses_apps() -> None:
    executor = _make_executor()
    action = AgentAction(action_type=ActionType.PRESS_KEY, key="ContextMenu")
    with (
        patch("operon.executor.desktop.pyautogui.KEYBOARD_KEYS", ["apps"], create=True),
        patch("operon.executor.desktop.pyautogui.press") as mock_press,
        patch.object(executor, "_capture_after", new_callable=AsyncMock, return_value="after.png"),
    ):
        result = await executor.execute(action)
    assert result.success
    mock_press.assert_called_once_with("apps")


@pytest.mark.asyncio
async def test_hotkey_shift_contextmenu_presses_shift_and_apps() -> None:
    executor = _make_executor()
    action = AgentAction(action_type=ActionType.HOTKEY, key="shift+ContextMenu")
    with (
        patch("operon.executor.desktop.pyautogui.KEYBOARD_KEYS", ["shift", "apps"], create=True),
        patch("operon.executor.desktop.pyautogui.hotkey") as mock_hotkey,
        patch.object(executor, "_capture_after", new_callable=AsyncMock, return_value="after.png"),
    ):
        result = await executor.execute(action)
    assert result.success
    mock_hotkey.assert_called_once_with("shift", "apps")


def test_browser_and_claude_still_emit_contextmenu() -> None:
    assert browser_normalize_key("Menu") == "ContextMenu"
    assert key_action("Menu")["key"] == "ContextMenu"
