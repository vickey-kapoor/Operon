"""KAN-329: browser key names for locks, print screen and xdotool side keys."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import playwright
import pytest

from operon.browser.keys import normalize_key
from operon.executor.browser_native import NativeBrowserExecutor
from operon.models.policy import ActionType, AgentAction

# Playwright's own spelling. Spaced forms compact once the compact name is in the map.
_MAPPED = [
    ("numlock", "NumLock"),
    ("num_lock", "NumLock"),
    ("Num_Lock", "NumLock"),
    ("num lock", "NumLock"),
    ("scrolllock", "ScrollLock"),
    ("scroll_lock", "ScrollLock"),
    ("scroll lock", "ScrollLock"),
    ("caps_lock", "CapsLock"),
    ("Caps_Lock", "CapsLock"),
    ("caps lock", "CapsLock"),
    ("print", "PrintScreen"),
    ("Print", "PrintScreen"),
    ("printscreen", "PrintScreen"),
    ("prtsc", "PrintScreen"),
    ("prtscr", "PrintScreen"),
    ("prntscrn", "PrintScreen"),
    ("print screen", "PrintScreen"),
    ("menu", "ContextMenu"),
    ("Menu", "ContextMenu"),
    ("apps", "ContextMenu"),
    ("kp_enter", "Enter"),
    ("KP_Enter", "Enter"),
    ("numpadenter", "Enter"),
    ("numpad_enter", "Enter"),
    ("super_l", "Meta"),
    ("Super_L", "Meta"),
    ("super_r", "Meta"),
    ("win_l", "Meta"),
    ("win_r", "Meta"),
    ("control_l", "Control"),
    ("Control_L", "Control"),
    ("control_r", "Control"),
    ("ctrl_l", "Control"),
    ("ctrl_r", "Control"),
    ("alt_l", "Alt"),
    ("alt_r", "Alt"),
    ("shift_l", "Shift"),
    ("shift_r", "Shift"),
    ("shift+Print", "Shift+PrintScreen"),
    ("f5", "F5"),
]

_UNCHANGED = [
    ("un known", "un known"),
    ("f", "f"),
]

# Spellings the map emits. Modifiers live on the layout's "key" field (ControlLeft's key is
# Control), so the check reads that field as well as the layout's own key names.
_LAYOUT_SPELLINGS = (
    "NumLock",
    "ScrollLock",
    "PrintScreen",
    "CapsLock",
    "ContextMenu",
    "Enter",
    "Meta",
    "Control",
    "Shift",
    "Alt",
)


def _executor(tmp_path: Path, page) -> NativeBrowserExecutor:
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True)
    executor._current_page = AsyncMock(return_value=page)
    executor._capture_after = AsyncMock(return_value=str(tmp_path / "after.png"))
    return executor


def _playwright_layout_names() -> set[str]:
    lib = Path(playwright.__file__).parent / "driver" / "package" / "lib"
    for path in (lib / "coreBundle.js", lib / "server" / "usKeyboardLayout.js"):
        if not path.is_file():
            continue
        source = path.read_text(encoding="utf-8")
        layout = re.search(r"USKeyboardLayout = \{(.*?)\n\s*\};", source, re.S)
        if layout is None:
            continue
        codes = re.findall(r'^\s*"([^"]+)": \{', layout[1], re.M)
        shifted = re.findall(r'"shiftKey": (["\'])(.*?)\1', layout[1])
        named = re.findall(r'"key": (["\'])(.*?)\1', layout[1])
        return set(codes) | {value for _, value in shifted} | {value for _, value in named}
    pytest.fail(f"Could not find or parse the Playwright keyboard layout under {lib}")


@pytest.mark.parametrize(("raw", "expected"), [*_MAPPED, *_UNCHANGED])
def test_normalize_key_maps_lock_print_and_side_names(raw: str, expected: str) -> None:
    assert normalize_key(raw) == expected


@pytest.mark.parametrize(("raw", "expected"), _MAPPED)
async def test_mapped_name_is_pressed(tmp_path: Path, raw: str, expected: str) -> None:
    keyboard = SimpleNamespace(press=AsyncMock())
    page = SimpleNamespace(keyboard=keyboard, wait_for_load_state=AsyncMock())
    kind = ActionType.HOTKEY if "+" in raw else ActionType.PRESS_KEY

    result = await _executor(tmp_path, page).execute(AgentAction(action_type=kind, key=raw))

    assert result.success is True
    keyboard.press.assert_awaited_once_with(expected)


@pytest.mark.parametrize(
    ("raw", "token"),
    [
        ("f0", "f0"),
        ("F013", "F013"),
        ("f01", "f01"),
        ("ctrl+f0", "f0"),
        ("ctrl+F013", "F013"),
    ],
)
async def test_bad_function_key_is_refused_before_press(tmp_path: Path, raw: str, token: str) -> None:
    keyboard = SimpleNamespace(press=AsyncMock())
    page = SimpleNamespace(keyboard=keyboard, wait_for_load_state=AsyncMock())
    kind = ActionType.HOTKEY if "+" in raw else ActionType.PRESS_KEY

    result = await _executor(tmp_path, page).execute(AgentAction(action_type=kind, key=raw))

    assert result.success is False
    assert result.detail is not None
    assert "Playwright supports F1–F12" in result.detail
    assert token in result.detail
    keyboard.press.assert_not_awaited()
    with pytest.raises(ValueError, match="Playwright supports F1–F12") as caught:
        normalize_key(raw)
    assert token in str(caught.value)


def test_lock_and_print_spellings_are_playwright_keys() -> None:
    names = _playwright_layout_names()
    missing = [spelling for spelling in _LAYOUT_SPELLINGS if spelling not in names]
    assert missing == []
