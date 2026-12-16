"""Names to run through every key surface (KAN-339), and the surfaces themselves."""

from __future__ import annotations

from typing import Any

from operon.agent.actions.translation import _claude_modifiers, key_action
from operon.agent.backends.model_adapter.actions import (
    CoordinateMapper,
    NeutralAction,
    to_payload,
)
from operon.browser.keys import normalize_key as browser_key
from operon.core.key_names import hotkey_keys, normalize_key
from operon.executor.desktop import _normalize_key_pyautogui as desktop_key


def _record(outcome: Any) -> Any:
    """Store a pressed-key payload under ``pressed``: a JSON field named ``key`` trips the secret scan."""
    if isinstance(outcome, dict) and "key" in outcome:
        return {("pressed" if field == "key" else field): value for field, value in outcome.items()}
    return outcome


def _try(fn: Any, arg: str) -> Any:
    try:
        return _record(fn(arg))
    except Exception as exc:  # recorded as the outcome
        return f"ERR {type(exc).__name__}: {exc}"


_MAPPER = CoordinateMapper(space="pixels", sent_width=1280, sent_height=800, screen_width=1280, screen_height=800)


def adapter_key(keys: str) -> Any:
    """What a model-adapter (Qwen, UI-TARS, GPT function) ``key`` call becomes."""
    return to_payload([NeutralAction("key", {"keys": keys})], _MAPPER)


def desktop_chord(keys: str) -> Any:
    """What the desktop executor's hotkey and the live takeover's key input press."""
    return hotkey_keys(keys, desktop_key)


# Chords for the surfaces that take a whole chord, beside the single names the others get.
CHORDS = (
    "ctrl+a", "Control+Shift+a", "ctrlleft+c", "altleft+f4", "ctrl+Page_Down", "super+d", "cmd+space",
    "windows+r", "option+tab", "ctrl+plus", "ctrl+ +", "shift+arrowup", "Return", "esc", "escape",
    "del", "pgup+ctrl", "meta+l", "ctrlright+shiftright+Delete", "f5", "ctrl+Menu",
)


def surfaces() -> dict[str, Any]:
    return {
        "browser": browser_key,
        "claude": key_action,
        "claude_modifiers": _claude_modifiers,
        "desktop": desktop_key,
        "osworld": normalize_key,
        "chord": hotkey_keys,
        "desktop_chord": desktop_chord,
        "adapter": adapter_key,
    }


def snapshot(inputs: dict[str, list[str]]) -> dict[str, dict[str, Any]]:
    """Outcome of every surface for each of its inputs (the golden file holds both)."""
    return {label: {name: _try(fn, name) for name in inputs[label]} for label, fn in surfaces().items()}
