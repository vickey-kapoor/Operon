"""KAN-151: browser executor fixes from the external audit (keys, load wait, upload)."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import playwright
import pytest

from operon.browser.keys import normalize_key
from operon.executor.browser_native import NativeBrowserExecutor
from operon.models.common import FailureCategory
from operon.models.policy import ActionType, AgentAction


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("ctrl+a", "Control+a"),
        ("control+shift+t", "Control+Shift+t"),
        ("Control+a", "Control+a"),
        ("cmd+c", "Meta+c"),
        ("alt+left", "Alt+ArrowLeft"),
        ("enter", "Enter"),
        ("f5", "F5"),
        ("a", "a"),
        ("+", "+"),
        ("Control++", "Control++"),
        ("Control+Shift++", "Control+Shift++"),
        ("Control+minus", "Control+Minus"),
        ("Control+plus", "Control++"),
        ("Control+plus+s", "Control+++s"),
        ("plus", "+"),
    ],
)
def test_normalize_key_spells_keys_the_way_playwright_accepts(raw: str, expected: str) -> None:
    assert normalize_key(raw) == expected


@pytest.mark.parametrize(("raw", "before"), [
    ("Enter", "Enter"), ("Return", "Enter"),
    ("Escape", "Escape"), ("Esc", "Escape"),
    ("Tab", "Tab"), ("Backspace", "Backspace"), ("Delete", "Delete"),
    ("Up", "ArrowUp"), ("Down", "ArrowDown"),
    ("Left", "ArrowLeft"), ("Right", "ArrowRight"),
    ("ArrowUp", "ArrowUp"), ("ArrowDown", "ArrowDown"),
    ("ArrowLeft", "ArrowLeft"), ("ArrowRight", "ArrowRight"),
    ("PageDown", "PageDown"), ("Page_Down", "PageDown"),
    *((f"F{i}", f"F{i}") for i in range(1, 13)),
    ("Control+a", "Control+a"), ("Ctrl+Shift+T", "Control+Shift+T"),
    ("Meta+l", "Meta+l"), ("Alt+Left", "Alt+ArrowLeft"),
    ("Space", "Space"), (" ", " "),
])
def test_normalize_key_preserves_previous_spellings(raw: str, before: str) -> None:
    assert normalize_key(raw) == before


@pytest.mark.parametrize(("alias", "expected"), [
    ("minus", "Minus"), ("plus", "+"),
    ("equal", "Equal"), ("equals", "Equal"), ("period", "Period"),
    ("comma", "Comma"), ("slash", "Slash"), ("semicolon", "Semicolon"),
    ("apostrophe", "Quote"), ("bracketleft", "BracketLeft"),
    ("bracketright", "BracketRight"), ("backslash", "Backslash"), ("grave", "Backquote"),
    ("asterisk", "*"), ("underscore", "_"), ("colon", ":"), ("quotedbl", '"'),
    ("exclam", "!"), ("at", "@"), ("numbersign", "#"), ("dollar", "$"),
    ("percent", "%"), ("asciicircum", "^"), ("ampersand", "&"),
    ("parenleft", "("), ("parenright", ")"), ("braceleft", "{"), ("braceright", "}"),
    ("bar", "|"), ("less", "<"), ("greater", ">"), ("question", "?"), ("asciitilde", "~"),
])
def test_punctuation_alias_is_a_playwright_key(alias: str, expected: str) -> None:
    assert normalize_key(alias) == expected
    assert normalize_key(f"ctrl+{alias}") == f"Control+{expected}"

    # Verify against the bundled driver's keyboard layout (required by the dev extra).
    lib = Path(playwright.__file__).parent / "driver" / "package" / "lib"
    for path in (lib / "coreBundle.js", lib / "server" / "usKeyboardLayout.js"):
        if path.is_file():
            source = path.read_text(encoding="utf-8")
            layout = re.search(r"USKeyboardLayout = \{(.*?)\n\s*\};", source, re.S)
            if layout:
                codes = re.findall(r'^\s*"([^"]+)": \{', layout[1], re.M)
                shifted = re.findall(r'"shiftKey": (["\'])(.*?)\1', layout[1])
                assert expected in codes or expected in {value for _, value in shifted}
                break
    else:
        pytest.fail(f"Could not find or parse the Playwright keyboard layout under {lib}")


def _executor(tmp_path: Path, page) -> NativeBrowserExecutor:
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True)
    executor._current_page = AsyncMock(return_value=page)
    executor._capture_after = AsyncMock(return_value=str(tmp_path / "after.png"))
    return executor


@pytest.mark.parametrize(
    ("key", "goes"),
    [
        ("alt+left", "go_back"),
        ("altleft+left", "go_back"),
        ("Alt_L+Left", "go_back"),
        ("left+alt", "go_back"),
        ("option+right", "go_forward"),
        ("AltRight + Right", "go_forward"),
    ],
)
async def test_back_and_forward_match_any_spelling_of_alt(tmp_path: Path, key: str, goes: str) -> None:
    keyboard = SimpleNamespace(press=AsyncMock())
    page = SimpleNamespace(
        keyboard=keyboard,
        go_back=AsyncMock(),
        go_forward=AsyncMock(),
        wait_for_load_state=AsyncMock(),
    )

    result = await _executor(tmp_path, page).execute(AgentAction(action_type=ActionType.HOTKEY, key=key))

    assert result.success is True
    getattr(page, goes).assert_awaited()
    keyboard.press.assert_not_called()


@pytest.mark.parametrize("key", ["alt++left", "alt+left+", "+alt+right"])
async def test_a_chord_with_an_empty_part_is_not_history_navigation(tmp_path: Path, key: str) -> None:
    keyboard = SimpleNamespace(press=AsyncMock())
    page = SimpleNamespace(
        keyboard=keyboard,
        go_back=AsyncMock(),
        go_forward=AsyncMock(),
        wait_for_load_state=AsyncMock(),
    )

    await _executor(tmp_path, page).execute(AgentAction(action_type=ActionType.HOTKEY, key=key))

    page.go_back.assert_not_awaited()
    page.go_forward.assert_not_awaited()


async def test_ctrl_alt_left_is_a_hotkey_not_history_navigation(tmp_path: Path) -> None:
    keyboard = SimpleNamespace(press=AsyncMock())
    page = SimpleNamespace(
        keyboard=keyboard,
        go_back=AsyncMock(),
        go_forward=AsyncMock(),
        wait_for_load_state=AsyncMock(),
    )

    result = await _executor(tmp_path, page).execute(
        AgentAction(action_type=ActionType.HOTKEY, key="ctrl+alt+left")
    )

    assert result.success is True
    page.go_back.assert_not_awaited()
    page.go_forward.assert_not_awaited()
    keyboard.press.assert_awaited()


@pytest.mark.parametrize(("kind", "key", "expected"), [
    (ActionType.HOTKEY, "ctrl+a", "Control+a"),
    (ActionType.HOTKEY, "ctrl+page down", "Control+PageDown"),
    (ActionType.HOTKEY, "ctrl+Page Up", "Control+PageUp"),
    (ActionType.HOTKEY, "ctrl++", "Control++"),
    (ActionType.HOTKEY, "ctrl+ +s", "Control+++s"),
    (ActionType.HOTKEY, "ctrl+ ", "Control+Space"),
    (ActionType.HOTKEY, "Control++", "Control++"),
    (ActionType.HOTKEY, "Control+Shift++", "Control+Shift++"),
    (ActionType.HOTKEY, "Control+minus", "Control+Minus"),
    (ActionType.PRESS_KEY, "+", "+"),
])
async def test_key_reaches_playwright_normalized(
    tmp_path: Path, kind: ActionType, key: str, expected: str,
) -> None:
    keyboard = SimpleNamespace(press=AsyncMock())
    page = SimpleNamespace(keyboard=keyboard, wait_for_load_state=AsyncMock())

    result = await _executor(tmp_path, page).execute(AgentAction(action_type=kind, key=key))

    assert result.success is True
    keyboard.press.assert_awaited_once_with(expected)


@pytest.mark.parametrize(("raw", "expected"), [
    ("page down", "PageDown"), ("Page Up", "PageUp"), ("caps lock", "CapsLock"),
    ("Arrow Up", "ArrowUp"), ("aRrOw DoWn", "ArrowDown"),
    ("Page_Down", "PageDown"), ("Page_Up", "PageUp"),
    ("pgdn", "PageDown"), ("pgup", "PageUp"), ("Prior", "PageUp"), ("Next", "PageDown"),
    ("\t", "Tab"), ("\n", "Enter"), ("\r", "Enter"), ("un known", "un known"),
])
def test_single_key_normalizes_known_names_only(raw: str, expected: str) -> None:
    assert normalize_key(raw) == expected


@pytest.mark.parametrize("raw", ["f13", "F24", "ctrl+f13", "ctrl+F24"])
async def test_unsupported_browser_function_key_refused_before_press(tmp_path: Path, raw: str) -> None:
    keyboard = SimpleNamespace(press=AsyncMock())
    page = SimpleNamespace(keyboard=keyboard, wait_for_timeout_handler=AsyncMock())
    kind = ActionType.HOTKEY if "+" in raw else ActionType.PRESS_KEY
    result = await _executor(tmp_path, page).execute(AgentAction(action_type=kind, key=raw))
    assert not result.success
    assert "Playwright supports F1–F12" in result.detail
    keyboard.press.assert_not_awaited()


async def test_a_slow_page_load_after_a_click_is_not_a_failed_click(tmp_path: Path) -> None:
    mouse = SimpleNamespace(click=AsyncMock())
    page = SimpleNamespace(mouse=mouse, wait_for_load_state=AsyncMock(side_effect=TimeoutError("5000ms")))

    result = await _executor(tmp_path, page).execute(AgentAction(action_type=ActionType.CLICK, x=10, y=20))

    assert result.success is True
    mouse.click.assert_awaited_once()


async def test_upload_file_without_coordinates_fails_instead_of_using_the_dom(tmp_path: Path) -> None:
    page = SimpleNamespace(locator=AsyncMock(), expect_file_chooser=AsyncMock())

    result = await _executor(tmp_path, page).execute(
        AgentAction(action_type=ActionType.UPLOAD_FILE, text=str(tmp_path / "cv.pdf"))
    )

    assert result.success is False
    assert result.failure_category is FailureCategory.EXECUTION_TARGET_NOT_FOUND
    page.locator.assert_not_called()
    page.expect_file_chooser.assert_not_called()


def test_upload_file_takes_the_upload_controls_coordinates() -> None:
    from operon.agent.loop import AgentLoop
    from operon.models.perception import UIElement, UIElementType

    action = AgentAction(action_type=ActionType.UPLOAD_FILE, text="/tmp/cv.pdf", target_element_id="upload")
    target = UIElement(
        element_id="upload", element_type=UIElementType.BUTTON, label="Upload",
        x=100, y=200, width=40, height=20, is_interactable=True, confidence=0.9,
    )

    placed = AgentLoop._normalize_action_target_coordinates(action, target)

    assert (placed.x, placed.y) == (120, 210)
