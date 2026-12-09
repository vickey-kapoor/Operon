"""Key names shared by desktop, OSWorld, live takeover, browser normalization and Claude translation."""

from __future__ import annotations

from collections.abc import Callable, Collection

from operon.core.held_keys import held_keys_label, pyautogui_modifier

# Modifier spellings are not in this table. ``pyautogui_modifier`` is the only map for them
# (shift, ctrl, alt, win, and every left/right spelling). A second table is how alt+F4 and
# GPT's held keys got a private list of spellings.
_KEY_ALIASES = {
    "return": "enter", "escape": "esc", "page_down": "pagedown",
    "page_up": "pageup", "pgdn": "pagedown", "pgup": "pageup", "del": "delete",
    "arrowup": "up", "arrowdown": "down", "arrowleft": "left",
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
    "menu": "apps", "prior": "pageup", "next": "pagedown",
    "back_space": "backspace",
    **{f"{prefix}{i}": f"num{i}" for prefix in ("kp_", "numpad", "numpad_") for i in range(10)},
    **{f"{prefix}{name}": target
       for prefix in ("kp_", "numpad", "numpad_")
       for name, target in {"add": "add", "subtract": "subtract", "multiply": "multiply",
                            "divide": "divide", "decimal": "decimal", "enter": "enter"}.items()},
}


def normalize_key(name: str) -> str:
    spelled = name if len(name) == 1 else name.strip()
    if (mod := pyautogui_modifier(spelled)) is not None:
        return mod
    low = spelled.lower()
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

    ``AltLeft+F4``, ``f4+alt`` and ``ALTRIGHT + F4`` all contain ``alt`` and ``f4``.
    A name that is not a modifier stays as ``hotkey_keys`` spelled it (``f4``, ``left``).
    Compare this set. An equality check against the raw text misses every other spelling."""
    return frozenset(held_keys_label([part]) for part in hotkey_keys(key) if part.strip())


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
