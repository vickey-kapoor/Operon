"""One key model: chord_names() for hotkeys, held_keys for modifier spellings.

A raw compare against "alt+f4" or "alt+left" misses every other spelling (KAN-315, from
f1a90d8). A second modifier alias table (GPT's _KEY_ALIASES, #418) drifts from that model.
"""

from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

import pytest

from operon.core.held_keys import _held_canonical
from operon.core.key_names import chord_names

_REPO = Path(__file__).resolve().parents[2]
_SRC = _REPO / "src" / "operon"
_HELD_KEYS = "src/operon/core/held_keys.py"
_CHORD_TEXT = re.compile(r"[A-Za-z0-9]+\+[A-Za-z0-9+]+")

# The alt+F4 text compare, still in desktop.py at this commit (parent of #419).
_ALT_F4_COMMIT = "f1a90d8d708432b98b716e06664dce8607523cb0"
# main before this rule: browser history still compared "alt+left", and the GPT adapter
# still had its own modifier spellings.
_BEFORE_THIS_RULE = "25f9f15a7089ef361acc3fac76e0655ad4fb1048"


# Copied from f1a90d8 src/operon/executor/desktop.py. The block matched only this text.
_ALT_F4_LINE = '        if normalised in ("alt+f4", "alt+fn+f4"):\n'
_ALT_F4_MODULE = """\
def block(normalised):
    if normalised in ("alt+f4", "alt+fn+f4"):
        return "blocked"
"""
# Copied from 25f9f15 src/operon/executor/browser_native.py.
_ALT_LEFT_LINES = """\
                normalized = action.key.lower().replace(" ", "")
                if normalized == "alt+left":
                    await page.go_back()
                elif normalized == "alt+right":
"""
_ALT_LEFT_MODULE = """\
async def hotkey(action, page):
    normalized = action.key.lower().replace(" ", "")
    if normalized == "alt+left":
        await page.go_back()
    elif normalized == "alt+right":
        await page.go_forward()
"""
# Copied from 25f9f15 src/operon/agent/backends/model_adapter/actions.py.
_GPT_ALIASES = """\
# Key names other models use (pyautogui, UI-TARS, browsers) that the executor's
# xdotool-style names spell differently.
_KEY_ALIASES = {
    "arrowup": "up", "arrowdown": "down", "arrowleft": "left", "arrowright": "right",
    "pageup": "page_up", "pagedown": "page_down", "pgup": "page_up", "pgdn": "page_down",
    "win": "super", "windows": "super", "command": "cmd", "option": "alt", "del": "delete",
    "ctrlleft": "ctrl", "ctrlright": "ctrl", "shiftleft": "shift", "shiftright": "shift",
    "altleft": "alt", "altright": "alt",
}

"""


def _has_commit(rev: str) -> bool:
    """False on a depth-1 CI checkout, which does not contain older commits."""
    completed = subprocess.run(
        ["git", "cat-file", "-e", f"{rev}^{{commit}}"],
        cwd=_REPO,
        capture_output=True,
    )
    return completed.returncode == 0


def _historical(rev: str, path: str, snippet: str, module: str) -> str:
    """``module`` is the old lines, wrapped so they parse without the rest of the file.

    A depth-1 checkout scans ``module``. A full clone scans the blob and requires ``snippet``
    to still be that blob's text.
    """
    if not _has_commit(rev):
        return module
    blob = subprocess.check_output(["git", "show", f"{rev}:{path}"], cwd=_REPO, text=True)
    assert snippet in blob, f"{rev}:{path} no longer contains the checked-in lines"
    return blob


def _string_consts(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.Tuple | ast.List | ast.Set):
        return [text for elt in node.elts for text in _string_consts(elt)]
    return []


def raw_chord_compares(source: str, rel: str) -> list[str]:
    """Lines that compare a hotkey to raw chord text. The fix is chord_names(key)."""
    out: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Compare):
            continue
        for text in (item for comp in (node.left, *node.comparators) for item in _string_consts(comp)):
            if _CHORD_TEXT.search(text):
                out.append(
                    f"{rel}:{node.lineno} compares a hotkey to raw text {text!r}. "
                    "Compare chord_names(key) instead, so altleft+f4 and f4+alt cannot slip past "
                    "an exact 'alt+f4' or 'alt+left' check (KAN-315)."
                )
    return out


# These words are also an app name or a JSON field ("cmd.exe", a shell "command"). A dict that
# uses one of them once is not a key table. Any other spelling, or two modifier keys together, is.
_PLAIN_MODIFIER_WORDS = frozenset({"shift", "ctrl", "alt", "win", "cmd", "command", "os"})


def _modifier_key(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and _held_canonical(node.value) is not None:
        return node.value
    return None


def modifier_alias_dicts(source: str, rel: str) -> list[str]:
    """Dicts that invent a modifier alias table outside held_keys.py.

    The fix is playwright_modifier / pyautogui_modifier in operon.core.held_keys.
    """
    if rel.replace("\\", "/") == _HELD_KEYS:
        return []
    out: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Dict):
            continue
        keys = [text for key in node.keys if (text := _modifier_key(key)) is not None]
        variants = [text for text in keys if text.strip().lower() not in _PLAIN_MODIFIER_WORDS]
        if len(keys) < 2 and not variants:
            continue
        for key in node.keys:
            text = _modifier_key(key)
            if text is None:
                continue
            out.append(
                f"{rel}:{key.lineno} lists modifier spelling {text!r} in its own alias table. "
                "Add it to operon.core.held_keys and call playwright_modifier or pyautogui_modifier "
                "(#418 put GPT's spellings in model_adapter/actions.py and they drifted)."
            )
    return out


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


def test_hotkey_chords_are_not_compared_as_raw_text() -> None:
    violations: list[str] = []
    for path in sorted(_SRC.rglob("*.py")):
        text = path.read_text(encoding="utf-8-sig")
        violations += raw_chord_compares(text, path.relative_to(_REPO).as_posix())
    assert not violations, "\n".join(violations)


def test_modifier_spellings_live_only_in_held_keys() -> None:
    violations: list[str] = []
    for path in sorted(_SRC.rglob("*.py")):
        text = path.read_text(encoding="utf-8-sig")
        violations += modifier_alias_dicts(text, path.relative_to(_REPO).as_posix())
    assert not violations, "\n".join(violations)


def test_the_chord_scan_flags_the_alt_f4_check_at_f1a90d8() -> None:
    """The check as written until KAN-315 (#419). This commit still has it."""
    source = _historical(
        _ALT_F4_COMMIT, "src/operon/executor/desktop.py", _ALT_F4_LINE, _ALT_F4_MODULE,
    )
    found = raw_chord_compares(source, "src/operon/executor/desktop.py")
    found += raw_chord_compares(_ALT_F4_MODULE, "src/operon/executor/desktop.py")
    assert any("alt+f4" in line for line in found)
    assert raw_chord_compares(
        "def ok(key):\n    return chord_names(key) == {'alt', 'left'}\n", "ok.py",
    ) == []


def test_the_chord_scan_flags_alt_left_on_main_before_this_rule() -> None:
    source = _historical(
        _BEFORE_THIS_RULE, "src/operon/executor/browser_native.py", _ALT_LEFT_LINES, _ALT_LEFT_MODULE,
    )
    found = raw_chord_compares(source, "src/operon/executor/browser_native.py")
    found += raw_chord_compares(_ALT_LEFT_MODULE, "src/operon/executor/browser_native.py")
    assert any("alt+left" in line for line in found)


def test_the_alias_scan_flags_the_gpt_modifier_table_on_main_before_this_rule() -> None:
    source = _historical(
        _BEFORE_THIS_RULE, "src/operon/agent/backends/model_adapter/actions.py", _GPT_ALIASES, _GPT_ALIASES,
    )
    found = modifier_alias_dicts(source, "src/operon/agent/backends/model_adapter/actions.py")
    found += modifier_alias_dicts(_GPT_ALIASES, "src/operon/agent/backends/model_adapter/actions.py")
    assert any("altleft" in line for line in found)
