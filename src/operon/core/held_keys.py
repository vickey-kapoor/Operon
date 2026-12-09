"""Keys a click, scroll or drag may hold down (KAN-292): one canonical name per allowed key and
the name each kind of executor presses for it. Neutral, so the browser, desktop and OSWorld
executors all import it from here."""

from __future__ import annotations

# The only keys a click, scroll or drag may hold (KAN-292): shift, ctrl, alt and the OS key. Every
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
# Exact suffixes only: "Shift_L", "Control_R", "ShiftLeft", "shift_left". "ctrl-l", "ctrl l" or
# "win r" are chords or typos, not a held key, and are refused instead of read as a bare modifier.
_SIDE_SUFFIXES = ("_left", "_right", "left", "right", "_l", "_r")

# Canonical name -> the name each kind of executor presses, and the name shown to people.
_HELD_PLAYWRIGHT = {"shift": "Shift", "ctrl": "Control", "alt": "Alt", "os": "Meta"}
_HELD_PYAUTOGUI = {"shift": "shift", "ctrl": "ctrl", "alt": "alt", "os": "win"}
_HELD_LABEL = _HELD_PYAUTOGUI


def _held_canonical(key: str) -> str | None:
    name = key.strip().lower()
    if name in _HELD_CANONICAL:
        return _HELD_CANONICAL[name]
    for suffix in _SIDE_SUFFIXES:
        if name.endswith(suffix) and name[: -len(suffix)] in _HELD_CANONICAL:
            return _HELD_CANONICAL[name[: -len(suffix)]]
    return None


def held_key_refusal(keys: list[str] | None, action: str = "mouse action") -> str | None:
    """A plain refusal naming the first key that is not a real modifier, or None when every
    key may be held during the action (``action`` names it: a click, scroll or drag)."""
    for key in keys or []:
        if _held_canonical(key) is None:
            return (
                f"only shift, ctrl, alt or the Windows/command key can be held during a {action}; "
                f"got {key.strip().lower()!r}"
            )
    return None


def same_held_key(a: str, b: str) -> bool:
    """True when two spellings are one key (``shift`` and ``Shift_L``)."""
    return (_held_canonical(a) or a.strip().lower()) == (_held_canonical(b) or b.strip().lower())


def held_key_duplicate(keys: list[str] | None) -> str | None:
    """The canonical label of the first key named twice (``shift`` and ``Shift_L`` are one key), or None."""
    seen: set[str] = set()
    for key in keys or []:
        canonical = _held_canonical(key) or key.strip().lower()
        if canonical in seen:
            return _HELD_LABEL.get(canonical, canonical)
        seen.add(canonical)
    return None


def playwright_modifier(key: str) -> str | None:
    """Playwright's name (Shift, Control, Alt, Meta) for a modifier spelling, else None.

    ``AltLeft``, ``option`` and ``alt`` are all ``Alt``. A key that is not a modifier
    (Enter, f4, left) is None, so a key map must not list modifier spellings itself."""
    canonical = _held_canonical(key)
    return None if canonical is None else _HELD_PLAYWRIGHT[canonical]


def pyautogui_modifier(key: str) -> str | None:
    """pyautogui's name (shift, ctrl, alt, win) for a modifier spelling, else None.

    The same names on Windows, Linux and the OSWorld VM. A key that is not a modifier is None."""
    canonical = _held_canonical(key)
    return None if canonical is None else _HELD_PYAUTOGUI[canonical]


def held_key_playwright(key: str) -> str:
    """Playwright's name (Shift, Control, Alt, Meta) for an allowed held key; ValueError otherwise."""
    name = playwright_modifier(key)
    if name is None:
        raise ValueError(f"{key.strip().lower()!r} is not a key that can be held (shift, ctrl, alt or the OS key)")
    return name


def held_key_pyautogui(key: str) -> str:
    """pyautogui's name (shift, ctrl, alt, win) for an allowed held key, the same on
    Windows, Linux and the OSWorld VM; ValueError otherwise."""
    name = pyautogui_modifier(key)
    if name is None:
        raise ValueError(f"{key.strip().lower()!r} is not a key that can be held (shift, ctrl, alt or the OS key)")
    return name


def held_keys_label(keys: list[str] | None) -> str:
    """``shift`` or ``ctrl+shift``: the keys held, by canonical name (Control, ctrl and
    Control_L all read ``ctrl``) so a fingerprint, an approval line and a note agree. A name
    that is no modifier is shown as written (lower-cased); an executor refuses it later."""
    return "+".join(_HELD_LABEL.get(_held_canonical(key) or "", key.strip().lower()) for key in keys or [])


def holding_phrase(keys: list[str] | None) -> str:
    """`` holding ctrl+shift`` for keys held down, else ""."""
    return f" holding {held_keys_label(keys)}" if keys else ""


def hover_refusal(keys: list[str] | None) -> str | None:
    """Holding keys over a hover is meaningless (they are released before the pointer settles
    and the screen is captured), so it is refused instead of run without them."""
    if not keys:
        return None
    return (
        "keys cannot be held during a hover: they would be released before the screen is read; "
        "drop the keys, or use a click, scroll or drag"
    )
