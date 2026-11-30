"""Keys a click or scroll may hold down (KAN-292): one canonical name per allowed key and
the name each kind of executor presses for it. Neutral, so the browser, desktop and OSWorld
executors all import it from here."""

from __future__ import annotations

import re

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
_SIDES = ("left", "right", "l", "r")  # "l"/"r": xdotool's Shift_L, Control_R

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


def held_key_refusal(keys: list[str] | None, action: str = "mouse action") -> str | None:
    """A plain refusal naming the first key that is not a real modifier, or None when every
    key may be held during the action (``action`` names it: a click, scroll, drag or hover)."""
    for key in keys or []:
        if _held_canonical(key) is None:
            return (
                f"only shift, ctrl, alt or the Windows/command key can be held during a {action}; "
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
