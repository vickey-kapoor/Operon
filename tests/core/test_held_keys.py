"""The held-key names (KAN-292): exact spellings only, one canonical label, helpers that refuse
anything that is not a modifier."""

from __future__ import annotations

import pytest

from operon.core.held_keys import (
    held_key_playwright,
    held_key_pyautogui,
    held_key_refusal,
    held_keys_label,
    holding_phrase,
    hover_refusal,
)

CHORDS = ["ctrl-l", "ctrl l", "alt-l", "shift-r", "win-r", "win r"]


@pytest.mark.parametrize("key", CHORDS)
def test_a_chord_shaped_key_is_refused_not_read_as_a_bare_modifier(key: str) -> None:
    assert held_key_refusal([key], "click") == (
        f"only shift, ctrl, alt or the Windows/command key can be held during a click; got {key!r}"
    )


@pytest.mark.parametrize("key", CHORDS + ["alt-f4", "f4", "a", "Enter", "hyper", "", "  "])
def test_the_helpers_raise_for_anything_that_is_not_a_modifier(key: str) -> None:
    with pytest.raises(ValueError):
        held_key_pyautogui(key)
    with pytest.raises(ValueError):
        held_key_playwright(key)


@pytest.mark.parametrize(
    "key",
    [
        "shift", "shift_l", "Shift_R", "shiftleft", "shiftright", "shift_left", "shift_right",
        "ctrl", "control", "Control_L", "controlright", "alt", "option", "Alt_R",
        "win", "windows", "super", "Super_L", "meta", "cmd", "command", " Shift ",
    ],
)
def test_every_exact_spelling_is_accepted(key: str) -> None:
    assert held_key_refusal([key]) is None
    assert held_key_pyautogui(key) in {"shift", "ctrl", "alt", "win"}
    assert held_key_playwright(key) in {"Shift", "Control", "Alt", "Meta"}


def test_the_label_is_built_from_canonical_names() -> None:
    assert held_keys_label(["Control", "Shift_L"]) == "ctrl+shift"
    assert held_keys_label(["Control_L"]) == held_keys_label(["ctrl"]) == "ctrl"
    assert held_keys_label(["Super_R", "option"]) == "win+alt"
    assert held_keys_label(["Hyper "]) == "hyper"  # a refused key is shown as written
    assert held_keys_label(None) == ""
    assert holding_phrase(["Control"]) == " holding ctrl"
    assert holding_phrase(None) == ""


def test_keys_over_a_hover_are_refused() -> None:
    assert hover_refusal(None) is None
    assert "cannot be held during a hover" in (hover_refusal(["shift"]) or "")
