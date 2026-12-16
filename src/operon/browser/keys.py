"""Key names for Playwright, which only accepts its own spelling ("Control", "Enter")."""

from __future__ import annotations

import re

from operon.core.key_names import PLAYWRIGHT_KEY_NAMES, hotkey_keys

# Common spellings a model or the live view may send, mapped to Playwright's names. The table is
# core/key_names.py's KEYS (KAN-339): add a new spelling there.
_PLAYWRIGHT_KEY_MAP: dict[str, str] = PLAYWRIGHT_KEY_NAMES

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
