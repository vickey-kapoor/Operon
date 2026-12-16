"""The held-key names (KAN-292): exact spellings only, one canonical label, helpers that refuse
anything that is not a modifier."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from operon.core.held_keys import (
    held_key_playwright,
    held_key_pyautogui,
    held_key_refusal,
    held_keys_label,
    holding_phrase,
    hover_refusal,
)
from operon.core.key_names import chord_names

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


@pytest.mark.parametrize(
    "key",
    ["alt+f4", "altleft+f4", "Alt_L+F4", "option+f4", "f4+alt", "ctrl+alt+f4", "alt+fn+F4", "ALTRIGHT + F4"],
)
def test_chord_names_reads_alt_f4_however_it_is_spelled(key: str) -> None:
    assert {"alt", "f4"} <= chord_names(key)


def test_chord_names_reads_back_and_forward_however_alt_is_spelled() -> None:
    assert chord_names("altleft+left") == chord_names("left+alt") == {"alt", "left"}
    assert chord_names("option+right") == {"alt", "right"}
    assert chord_names("ctrl+alt+left") == {"ctrl", "alt", "left"}


# A hotkey compared to raw text ("alt+f4", "alt+left") misses every other spelling.
# Introduced in f813a6c as `if normalised in ("alt+f4", "alt+fn+f4")`.
_CHORD_TEXT = re.compile(r"[A-Za-z0-9]+\+[A-Za-z0-9+]+")
_SRC = Path(__file__).resolve().parents[2] / "src" / "operon"


def _string_consts(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.Tuple | ast.List | ast.Set):
        return [text for elt in node.elts for text in _string_consts(elt)]
    return []


def _raw_chord_compares(source: str, rel: str) -> list[str]:
    out: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Compare):
            continue
        for text in (
            item for comp in (node.left, *node.comparators) for item in _string_consts(comp)
        ):
            if _CHORD_TEXT.search(text):
                out.append(
                    f"{rel}:{node.lineno} compares a hotkey to raw text {text!r}. "
                    "Compare chord_names(key) instead, so altleft+f4 and f4+alt cannot slip past "
                    "an exact 'alt+f4' check (KAN-315)."
                )
    return out


def test_hotkey_chords_are_not_compared_as_raw_text() -> None:
    violations: list[str] = []
    for path in sorted(_SRC.rglob("*.py")):
        # utf-8-sig: a BOM is U+FEFF and must not stop this scan. The BOM itself is a separate check.
        text = path.read_text(encoding="utf-8-sig")
        violations += _raw_chord_compares(text, path.relative_to(_SRC.parent.parent).as_posix())
    assert not violations, "\n".join(violations)


def test_raw_chord_guard_detects_the_old_alt_f4_check() -> None:
    # The check as it was written from f813a6c until KAN-315 (#419).
    old = (
        "def block(normalised):\n"
        "    if normalised in (\"alt+f4\", \"alt+fn+f4\"):\n"
        "        return 'blocked'\n"
    )
    found = _raw_chord_compares(old, "src/executor/desktop.py")
    assert len(found) == 2
    assert _raw_chord_compares("def ok(key):\n    return chord_names(key) == {'alt', 'left'}\n", "ok.py") == []


def test_a_literal_plus_is_a_key_of_its_own_in_a_chord() -> None:
    assert chord_names("alt+left++") == {"alt", "left", "+"}
    assert chord_names("alt+left++") != {"alt", "left"}


def test_every_held_modifier_spelling_is_the_same_key_in_the_shared_key_table() -> None:
    # KAN-339: the held-key tables are a deliberate narrow allowlist and stay apart from KEYS,
    # but a spelling they accept must mean the same modifier in KEYS, so the two cannot drift.
    from operon.core.held_keys import _HELD_CANONICAL, _HELD_PYAUTOGUI
    from operon.core.key_names import KEYS

    owner = {name.lower(): key.canonical for key in KEYS for name in (key.canonical, *key.aliases, *key.also)}
    wrong = {
        spelling: (owner.get(spelling), _HELD_PYAUTOGUI[canonical])
        for spelling, canonical in _HELD_CANONICAL.items()
        if owner.get(spelling) != _HELD_PYAUTOGUI[canonical]
    }
    assert not wrong, wrong
