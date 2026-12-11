"""Key names for Playwright, which only accepts its own spelling ("Control", "Enter")."""

from __future__ import annotations

import re

from operon.core.key_names import hotkey_keys

# Common spellings a model or the live view may send, mapped to Playwright's names.
_PLAYWRIGHT_KEY_MAP: dict[str, str] = {
    "escape": "Escape",
    "esc": "Escape",
    "enter": "Enter",
    "return": "Enter",
    "backspace": "Backspace",
    "delete": "Delete",
    "del": "Delete",
    "tab": "Tab",
    "space": "Space",
    "arrowup": "ArrowUp",
    "up": "ArrowUp",
    "arrowdown": "ArrowDown",
    "down": "ArrowDown",
    "arrowleft": "ArrowLeft",
    "left": "ArrowLeft",
    "arrowright": "ArrowRight",
    "right": "ArrowRight",
    "pageup": "PageUp",
    "page_up": "PageUp",
    "pgup": "PageUp",
    "prior": "PageUp",
    "pagedown": "PageDown",
    "page_down": "PageDown",
    "pgdn": "PageDown",
    "next": "PageDown",
    "home": "Home",
    "end": "End",
    "insert": "Insert",
    "ctrl": "Control",
    "control": "Control",
    "alt": "Alt",
    "option": "Alt",
    "shift": "Shift",
    "meta": "Meta",
    "cmd": "Meta",
    "command": "Meta",
    "win": "Meta",
    "windows": "Meta",
    "super": "Meta",
    "capslock": "CapsLock",
    "caps_lock": "CapsLock",
    "numlock": "NumLock",
    "num_lock": "NumLock",
    "scrolllock": "ScrollLock",
    "scroll_lock": "ScrollLock",
    "print": "PrintScreen",
    "printscreen": "PrintScreen",
    "prtsc": "PrintScreen",
    "prtscr": "PrintScreen",
    "prntscrn": "PrintScreen",
    "menu": "ContextMenu",
    "apps": "ContextMenu",
    "kp_enter": "Enter",
    "numpadenter": "Enter",
    "numpad_enter": "Enter",
    "super_l": "Meta",
    "super_r": "Meta",
    "win_l": "Meta",
    "win_r": "Meta",
    "control_l": "Control",
    "control_r": "Control",
    "ctrl_l": "Control",
    "ctrl_r": "Control",
    "alt_l": "Alt",
    "alt_r": "Alt",
    "shift_l": "Shift",
    "shift_r": "Shift",
    "minus": "Minus",
    "plus": "+",
    "equal": "Equal",
    "equals": "Equal",
    "period": "Period",
    "comma": "Comma",
    "slash": "Slash",
    "semicolon": "Semicolon",
    "apostrophe": "Quote",
    "bracketleft": "BracketLeft",
    "bracketright": "BracketRight",
    "backslash": "Backslash",
    "grave": "Backquote",
    "asterisk": "*",
    "underscore": "_",
    "colon": ":",
    "quotedbl": '"',
    "exclam": "!",
    "at": "@",
    "numbersign": "#",
    "dollar": "$",
    "percent": "%",
    "asciicircum": "^",
    "ampersand": "&",
    "parenleft": "(",
    "parenright": ")",
    "braceleft": "{",
    "braceright": "}",
    "bar": "|",
    "less": "<",
    "greater": ">",
    "question": "?",
    "asciitilde": "~",
}

_FUNCTION_KEY = re.compile(r"f([1-9]|1[0-2])")
_KNOWN_NAMES = frozenset(name.lower() for name in _PLAYWRIGHT_KEY_MAP.values()) | frozenset(
    f"f{i}" for i in range(1, 13)
)


def normalize_key(key: str) -> str:
    """One key or a ``+``-joined combination, in Playwright's spelling.

    Unknown names (except unsupported function keys) pass through unchanged, so a single character ("a", "+") or a name
    already in Playwright's form keeps working."""
    if "+" in key:
        return "+".join(hotkey_keys(key, _normalize_one, _KNOWN_NAMES))
    if key in ("\t", "\n", "\r"):
        return "Tab" if key == "\t" else "Enter"
    name = _normalize_one(key.strip() or key)
    compact = key.replace(" ", "")
    if compact and compact != key:
        candidate = _normalize_one(compact)
        if candidate.lower() in _KNOWN_NAMES and name.lower() not in _KNOWN_NAMES:
            return candidate
    return name


def _normalize_one(key: str) -> str:
    lowered = key.lower()
    if lowered in _PLAYWRIGHT_KEY_MAP:
        return _PLAYWRIGHT_KEY_MAP[lowered]
    if _FUNCTION_KEY.fullmatch(lowered):
        return lowered.upper()
    if re.fullmatch(r"f\d+", lowered):
        raise ValueError(f"Unsupported browser function key: {key}; Playwright supports F1–F12")
    return key
