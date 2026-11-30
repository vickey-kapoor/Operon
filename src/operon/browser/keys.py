"""Key names for Playwright, which only accepts its own spelling ("Control", "Enter")."""

from __future__ import annotations

import re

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
    "pagedown": "PageDown",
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
}

# The only keys a click or scroll may hold (KAN-292): shift, ctrl, alt and the OS key. Every
# spelling the executors use (left/right variants, "option", "command", "windows") maps to one
# canonical name, and each executor presses its own name for it, so any allowed spelling works
# everywhere. Anything else held would smuggle a chord (alt+F4) past the hotkey block.
_HELD_CANONICAL: dict[str, str] = {
    "shift": "shift",
    "ctrl": "ctrl",
    "control": "ctrl",
    "alt": "alt",
    "option": "alt",
    "win": "os",
    "windows": "os",
    "super": "os",
    "meta": "os",
    "cmd": "os",
    "command": "os",
}
_SIDES = ("left", "right")

# Canonical name -> the name each kind of executor presses.
_HELD_PLAYWRIGHT = {"shift": "Shift", "ctrl": "Control", "alt": "Alt", "os": "Meta"}
_HELD_PYAUTOGUI = {"shift": "shift", "ctrl": "ctrl", "alt": "alt", "os": "win"}


def _held_canonical(key: str) -> str | None:
    squashed = re.sub(r"[\s_-]", "", key).lower()
    for side in _SIDES:
        if squashed.endswith(side) and squashed[: -len(side)] in _HELD_CANONICAL:
            squashed = squashed[: -len(side)]
            break
    return _HELD_CANONICAL.get(squashed)


def held_key_refusal(keys: list[str] | None) -> str | None:
    """A plain refusal naming the first key that is not a real modifier, or None when every
    key may be held during a click or scroll."""
    for key in keys or []:
        if _held_canonical(key) is None:
            return (
                "only shift, ctrl, alt or the Windows/command key can be held during a click; "
                f"got {key.strip().lower()!r}"
            )
    return None


def held_key_playwright(key: str) -> str:
    """Playwright's name (Shift, Control, Alt, Meta) for an allowed held key (others pass through)."""
    return _HELD_PLAYWRIGHT.get(_held_canonical(key) or "", key.strip())


def held_key_pyautogui(key: str) -> str:
    """pyautogui's name (shift, ctrl, alt, win) for an allowed held key, the same on
    Windows, Linux and the OSWorld VM."""
    return _HELD_PYAUTOGUI.get(_held_canonical(key) or "", key.strip().lower())


_FUNCTION_KEY = re.compile(r"f([1-9]|1[0-9]|2[0-4])")


def normalize_key(key: str) -> str:
    """One key or a ``+``-joined combination, in Playwright's spelling.

    Unknown names pass through unchanged, so a single character ("a", "+") or a name
    already in Playwright's form keeps working."""
    if "+" in key.strip("+") and len(key) > 1:
        return "+".join(_normalize_one(part.strip()) for part in key.split("+"))
    return _normalize_one(key.strip() or key)


def _normalize_one(key: str) -> str:
    lowered = key.lower()
    if lowered in _PLAYWRIGHT_KEY_MAP:
        return _PLAYWRIGHT_KEY_MAP[lowered]
    if _FUNCTION_KEY.fullmatch(lowered):
        return lowered.upper()
    return key
