"""Key names shared by desktop, OSWorld, live takeover, browser normalization and Claude translation."""

from __future__ import annotations

from collections.abc import Callable, Collection

from operon.core.held_keys import held_keys_label

_KEY_ALIASES = {
    "control": "ctrl", "return": "enter", "escape": "esc", "page_down": "pagedown",
    "page_up": "pageup", "pgdn": "pagedown", "pgup": "pageup", "del": "delete", "super": "win",
    "cmd": "win", "meta": "win", "arrowup": "up", "arrowdown": "down", "arrowleft": "left",
    "arrowright": "right", "spacebar": "space",
    "minus": "-", "plus": "+", "equal": "=", "equals": "=",
    "period": ".", "comma": ",", "slash": "/", "semicolon": ";", "apostrophe": "'",
    "bracketleft": "[", "bracketright": "]", "backslash": "\\", "grave": "`",
    "asterisk": "*", "underscore": "_", "colon": ":", "quotedbl": '"',
    "exclam": "!", "at": "@", "numbersign": "#", "dollar": "$", "percent": "%",
    "asciicircum": "^", "ampersand": "&", "parenleft": "(", "parenright": ")",
    "braceleft": "{", "braceright": "}", "bar": "|", "less": "<", "greater": ">",
    "question": "?", "asciitilde": "~",
    "iso_left_tab": "tab",  # Shift is supplied separately.
    "kp_equal": "=", "kp_separator": "separator", "kp_delete": "delete",
    "kp_home": "home", "kp_end": "end", "kp_up": "up", "kp_down": "down",
    "kp_left": "left", "kp_right": "right", "kp_page_up": "pageup", "kp_page_down": "pagedown",
    "kp_prior": "pageup", "kp_next": "pagedown", "kp_insert": "insert",
    "kp_tab": "tab", "kp_space": "space",
    "caps_lock": "capslock", "num_lock": "numlock", "scroll_lock": "scrolllock",
    "super_l": "win", "super_r": "win", "win_l": "win", "win_r": "win",
    "control_l": "ctrl", "control_r": "ctrl", "ctrl_l": "ctrl", "ctrl_r": "ctrl",
    "alt_l": "alt", "alt_r": "alt", "shift_l": "shift", "shift_r": "shift",
    "menu": "apps", "contextmenu": "apps", "prior": "pageup", "next": "pagedown",
    "back_space": "backspace",
    **{f"{prefix}{i}": f"num{i}" for prefix in ("kp_", "numpad", "numpad_") for i in range(10)},
    **{f"{prefix}{name}": target
       for prefix in ("kp_", "numpad", "numpad_")
       for name, target in {"add": "add", "subtract": "subtract", "multiply": "multiply",
                            "divide": "divide", "decimal": "decimal", "enter": "enter"}.items()},
}


def normalize_key(name: str) -> str:
    low = (name if len(name) == 1 else name.strip()).lower()
    name = _KEY_ALIASES.get(low, low)
    if len(low) > 1 and name not in KNOWN_KEYS:
        compact = low.replace(" ", "")
        candidate = _KEY_ALIASES.get(compact, compact)
        if candidate in KNOWN_KEYS:
            return candidate
    return name


# From pyautogui 0.9.54 KEYBOARD_KEYS; importing pyautogui on a headless host needs a display.
# The VM checks its own list as well.
KNOWN_KEYS = frozenset(chr(i) for i in range(32, 127) if not chr(i).isupper()) | frozenset(
    ("\t", "\n", "\r")
) | frozenset(
    "accept add alt altleft altright apps backspace browserback browserfavorites browserforward "
    "browserhome browserrefresh browsersearch browserstop capslock clear convert ctrl ctrlleft "
    "ctrlright decimal del delete divide down end enter esc escape execute f1 f10 f11 f12 f13 f14 "
    "f15 f16 f17 f18 f19 f2 f20 f21 f22 f23 f24 f3 f4 f5 f6 f7 f8 f9 final fn hanguel hangul hanja "
    "help home insert junja kana kanji launchapp1 launchapp2 launchmail launchmediaselect left "
    "modechange multiply nexttrack nonconvert num0 num1 num2 num3 num4 num5 num6 num7 num8 num9 "
    "numlock pagedown pageup pause pgdn pgup playpause prevtrack print printscreen prntscrn prtsc "
    "prtscr return right scrolllock select separator shift shiftleft shiftright sleep space stop "
    "subtract tab up volumedown volumemute volumeup win winleft winright yen command option "
    "optionleft optionright".split()
)


def hotkey_keys(
    key: str, normalize: Callable[[str], str] = normalize_key,
    known_names: Collection[str] = KNOWN_KEYS,
) -> list[str]:
    """Split a chord, preserving literal punctuation and single whitespace keys.

    Known names are compared in lowercase, without changing the normalized spelling.
    A spaced plus between keys is a literal plus; spell an interior Space as "space".
    """
    def normalize_part(part: str) -> str:
        if part in (" ", "\t", "\n", "\r"):
            return normalize({" ": "space", "\t": "tab", "\n": "enter", "\r": "enter"}[part])
        name = normalize(part.strip())
        compact = normalize(part.replace(" ", "").strip())
        return compact if compact.lower() in known_names and name.lower() not in known_names else name

    def split_parts(chord: str) -> list[str]:
        parts = chord.split("+")
        # A spaced plus between chord keys denotes the literal plus, not Space.
        # An unspaced empty component remains invalid; use "space" explicitly
        # for an interior space key.
        return [
            "+" if 0 < i < len(parts) - 1 and part and not part.strip(" ")
            else normalize_part(part)
            for i, part in enumerate(parts)
        ]

    trimmed = key.rstrip()
    if trimmed.strip() == "+":
        return ["+"]
    if trimmed.endswith("+") and trimmed[:-1].rstrip().endswith("+"):
        return split_parts(trimmed[:-1].rstrip()[:-1]) + ["+"]
    return split_parts(key)


# Shortcuts the model may never press (KAN-315): alt+F4 closes the focused app (VS Code, the
# browser, Operon's own window). Each is a chord of canonical key names, modifiers first as people
# write it, matched against the keys of a hotkey however they are spelled or ordered (alt, altleft,
# altright and option are all alt), and with any extra keys around them (ctrl+alt+F4, alt+fn+F4).
_BLOCKED_CHORDS: tuple[tuple[str, ...], ...] = (("alt", "f4"),)


def chord_names(key: str) -> frozenset[str]:
    """Canonical names in one hotkey, ignoring spelling and order.

    ``AltLeft+F4``, ``f4+alt`` and ``ALTRIGHT + F4`` are all ``{'alt', 'f4'}``.
    A name that is not a modifier stays as written, lower-cased (``f4``, ``left``).
    A literal plus (``ctrl++``) is a key of its own, as in ``hotkey_keys``."""
    return frozenset(held_keys_label([part]) for part in hotkey_keys(key) if part.strip())


def history_direction(key: str) -> str | None:
    """``back`` or ``forward`` when ``key`` is exactly alt+left or alt+right, else None.

    A chord with an empty component (``alt++left``, ``alt+left+``) is malformed, not navigation."""
    parts = hotkey_keys(key)
    if not all(part.strip() for part in parts):
        return None
    names = chord_names(key)
    if names == {"alt", "left"}:
        return "back"
    if names == {"alt", "right"}:
        return "forward"
    return None


def blocked_chord(key: str) -> str | None:
    """The blocked shortcut (``alt+f4``) that hotkey ``key`` contains, else None."""
    names = chord_names(key)
    for chord in _BLOCKED_CHORDS:
        if set(chord) <= names:
            return "+".join(chord)
    return None


def unknown_keys(keys: list[str], known: object) -> list[str]:
    """Names pyautogui would silently ignore, when its key list is available."""
    if not isinstance(known, (list, tuple, set, frozenset)):
        return []
    return [key for key in keys if key not in known]


# Also used in the generated OSWorld guest script, which cannot import Operon.
UNKNOWN_KEY_MESSAGE = "Unknown key name(s) {} in '{}'; nothing was pressed"


def unknown_key_message(unknown: list[str], raw: str) -> str:
    return UNKNOWN_KEY_MESSAGE.format(", ".join(unknown), raw)


def empty_key_message(raw: str) -> str:
    return f"Empty key name in '{raw}'; nothing was pressed"


def blocked_chord_message(chord: str) -> str:
    return f"{chord} is blocked for safety — use the stop action instead of closing windows"
