"""Key names shared by desktop, OSWorld, live takeover, browser normalization and Claude translation."""

from __future__ import annotations

from collections.abc import Callable, Collection
from typing import NamedTuple

from operon.core.held_keys import held_keys_label


class Key(NamedTuple):
    """One key, every spelling in one place (KAN-339).

    ``canonical``  the name desktop and OSWorld use after ``normalize_key``.
    ``playwright`` Playwright's spelling, or None when the key has none (numpad keys).
    ``aliases``    other spellings every surface folds to ``canonical``.
    ``also``       extra names the browser and Claude's translation accept for ``playwright`` that
                   desktop must keep as written (``print`` and ``command`` are pyautogui keys).
    ``claude_skip`` names Claude's translation leaves as written although the browser maps them.
    """

    canonical: str
    playwright: str | None = None
    aliases: tuple[str, ...] = ()
    also: tuple[str, ...] = ()
    claude_skip: tuple[str, ...] = ()


def _numpad(canonical: str, *names: str) -> Key:
    return Key(canonical, None, tuple(f"{p}{n}" for p in ("kp_", "numpad", "numpad_") for n in names))


# Add a spelling here, once. The shared alias table, Playwright's names and Claude's names below
# are views of this table. A canonical name of one character (punctuation) is not a name the browser
# or Claude maps: only its word aliases ("plus", "minus") are, and Claude leaves those as
# written because a chord such as "ctrl+plus" is split on its "+".
KEYS: tuple[Key, ...] = (
    Key("ctrl", "Control", ("control", "control_l", "control_r", "ctrl_l", "ctrl_r")),
    Key("enter", "Enter", ("return", "kp_enter", "numpadenter", "numpad_enter")),
    Key("esc", "Escape", ("escape",)),
    Key("pagedown", "PageDown", ("page_down", "pgdn", "kp_page_down", "kp_next", "next"),
        claude_skip=("pgdn",)),
    Key("pageup", "PageUp", ("page_up", "pgup", "kp_page_up", "kp_prior", "prior"),
        claude_skip=("pgup",)),
    Key("delete", "Delete", ("del", "kp_delete"), claude_skip=("del",)),
    Key("win", "Meta", ("super", "cmd", "meta", "super_l", "super_r", "win_l", "win_r", "windows"),
        also=("command",), claude_skip=("win", "command", "windows")),
    Key("up", "ArrowUp", ("arrowup", "kp_up")),
    Key("down", "ArrowDown", ("arrowdown", "kp_down")),
    Key("left", "ArrowLeft", ("arrowleft", "kp_left")),
    Key("right", "ArrowRight", ("arrowright", "kp_right")),
    Key("space", "Space", ("spacebar", "kp_space")),
    Key("tab", "Tab", ("iso_left_tab", "kp_tab")),  # Shift is supplied separately.
    Key("home", "Home", ("kp_home",)),
    Key("end", "End", ("kp_end",)),
    Key("insert", "Insert", ("kp_insert",)),
    Key("backspace", "Backspace", ("back_space",)),
    Key("capslock", "CapsLock", ("caps_lock",)),
    Key("numlock", "NumLock", ("num_lock",)),
    Key("scrolllock", "ScrollLock", ("scroll_lock",)),
    Key("alt", "Alt", ("alt_l", "alt_r"), also=("option",), claude_skip=("option",)),
    Key("shift", "Shift", ("shift_l", "shift_r")),
    Key("apps", "ContextMenu", ("menu", "contextmenu")),
    Key("print", "PrintScreen", also=("printscreen", "prtsc", "prtscr", "prntscrn")),
    Key("separator", None, ("kp_separator",)),
    Key("-", "Minus", ("minus",)),
    Key("+", "+", ("plus",)),
    Key("=", "Equal", ("equal", "equals", "kp_equal")),
    Key(".", "Period", ("period",)),
    Key(",", "Comma", ("comma",)),
    Key("/", "Slash", ("slash",)),
    Key(";", "Semicolon", ("semicolon",)),
    Key("'", "Quote", ("apostrophe",)),
    Key("[", "BracketLeft", ("bracketleft",)),
    Key("]", "BracketRight", ("bracketright",)),
    Key("\\", "Backslash", ("backslash",)),
    Key("`", "Backquote", ("grave",)),
    Key("*", "*", ("asterisk",)),
    Key("_", "_", ("underscore",)),
    Key(":", ":", ("colon",)),
    Key('"', '"', ("quotedbl",)),
    Key("!", "!", ("exclam",)),
    Key("@", "@", ("at",)),
    Key("#", "#", ("numbersign",)),
    Key("$", "$", ("dollar",)),
    Key("%", "%", ("percent",)),
    Key("^", "^", ("asciicircum",)),
    Key("&", "&", ("ampersand",)),
    Key("(", "(", ("parenleft",)),
    Key(")", ")", ("parenright",)),
    Key("{", "{", ("braceleft",)),
    Key("}", "}", ("braceright",)),
    Key("|", "|", ("bar",)),
    Key("<", "<", ("less",)),
    Key(">", ">", ("greater",)),
    Key("?", "?", ("question",)),
    Key("~", "~", ("asciitilde",)),
    *(_numpad(f"num{i}", str(i)) for i in range(10)),
    *(_numpad(name, name) for name in ("add", "subtract", "multiply", "divide", "decimal")),
)

_KEY_ALIASES = {alias: key.canonical for key in KEYS for alias in key.aliases}


def _browser_names(key: Key) -> tuple[str, ...]:
    own = (key.canonical,) if len(key.canonical) > 1 else ()
    return own + key.aliases + key.also


# Lower-case name -> Playwright's spelling ("escape" -> "Escape"): what the browser accepts.
PLAYWRIGHT_KEY_NAMES: dict[str, str] = {
    name: key.playwright for key in KEYS if key.playwright for name in _browser_names(key)
}

# Claude's xdotool-style names ("Return", "Page_Down") in Playwright's spelling: the browser's
# names without the punctuation words and the few names it leaves as written.
CLAUDE_KEY_NAMES: dict[str, str] = {
    name: key.playwright
    for key in KEYS
    if key.playwright and len(key.canonical) > 1
    for name in _browser_names(key)
    if name not in key.claude_skip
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


def presses_enter(key: str | None) -> bool:
    """True when ``key`` presses Enter, in any spelling the executors know, alone or in a chord."""
    return "enter" in hotkey_keys(key or "")


def text_presses_enter(text: str | None) -> bool:
    """True when typed ``text`` holds a line break, which the executors type as Enter."""
    return "\n" in (text or "") or "\r" in (text or "")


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
