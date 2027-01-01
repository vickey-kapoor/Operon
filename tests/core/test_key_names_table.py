"""KAN-339: one key table (``KEYS`` in core/key_names.py) and every surface reads it.

``key_surfaces_golden.json`` holds what each surface returned on main's code, before the three
hand-written tables were merged (recorded by running ``tests/core/key_surfaces.py`` against main). The only
differences allowed are the names in ``NEWLY_MAPPED``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from operon.agent.actions.translation import key_action
from operon.browser.keys import normalize_key as browser_key
from operon.core.key_names import (
    CLAUDE_KEY_NAMES,
    KEYS,
    KNOWN_KEYS,
    PLAYWRIGHT_KEY_NAMES,
    normalize_key,
    presses_enter,
)
from operon.executor.desktop import _normalize_key_pyautogui as desktop_key
from tests.core.key_surfaces import snapshot

GOLDEN = json.loads((Path(__file__).with_name("key_surfaces_golden.json")).read_text(encoding="utf-8"))

# Names whose old answer was "left as written" (the browser then failed in Playwright with
# "Unknown key", or desktop refused it) and that the merged table now maps. Anything else must match.
NEWLY_MAPPED = frozenset({
    "back_space", "contextmenu", "iso_left_tab", "spacebar", "windows",
    "kp_delete", "kp_down", "kp_end", "kp_equal", "kp_home", "kp_insert", "kp_left", "kp_next",
    "kp_page_down", "kp_page_up", "kp_prior", "kp_right", "kp_space", "kp_tab", "kp_up",
    "windows+r",  # the "windows" part of a chord, on the desktop_chord surface
})

# Keys with no Playwright name in the table. Playwright does have NumpadN names, but the browser has
# never mapped these, and a name added here must be added to KEYS with its spelling instead.
NO_BROWSER_NAME = frozenset({"separator", *(f"num{i}" for i in range(10)),
                             "add", "subtract", "multiply", "divide", "decimal"})


def test_every_surface_still_answers_as_before() -> None:
    new = snapshot({label: list(outcomes) for label, outcomes in GOLDEN.items()})
    changed = []
    for label, outcomes in GOLDEN.items():
        for name, old in outcomes.items():
            if new[label][name] == old:
                continue
            left = {name, name.lower()}
            was_left_as_written = (
                (isinstance(old, str) and old in left) or old == {"action_type": "press_key", "pressed": name}
                or (isinstance(old, list) and len(old) == 1 and old[0] in left)
                or (isinstance(old, list) and old == name.lower().split("+"))
            )
            if name.lower() in NEWLY_MAPPED and was_left_as_written:
                continue
            changed.append((label, name, old, new[label][name]))
    assert not changed, changed[:10]


def _spellings(key):
    return (key.canonical, *key.aliases, *key.also)


def _every_name():
    return [name for key in KEYS for name in _spellings(key)]


def test_a_name_is_in_one_row_only() -> None:
    names = [name.lower() for name in _every_name()]
    assert len(names) == len(set(names)), "a spelling is listed in two rows of KEYS"


def test_claude_names_are_a_view_of_the_browser_names() -> None:
    assert set(CLAUDE_KEY_NAMES) <= set(PLAYWRIGHT_KEY_NAMES)
    assert all(PLAYWRIGHT_KEY_NAMES[n] == v for n, v in CLAUDE_KEY_NAMES.items())


def test_the_no_browser_name_list_is_exactly_the_rows_without_one() -> None:
    assert {key.canonical for key in KEYS if key.playwright is None} == NO_BROWSER_NAME


def test_every_name_means_the_same_key_on_every_surface() -> None:
    playwright_names = {key.playwright.lower() for key in KEYS if key.playwright}
    problems = []
    for key in KEYS:
        for name in _spellings(key):
            checks = {
                "desktop": desktop_key(name) in KNOWN_KEYS,
                "osworld": normalize_key(name) in KNOWN_KEYS,
                "claude then desktop": desktop_key(key_action(name)["key"]) in KNOWN_KEYS,
            }
            if key.canonical not in NO_BROWSER_NAME:
                checks["browser"] = browser_key(name).lower() in playwright_names or len(browser_key(name)) == 1
                checks["claude then browser"] = (
                    browser_key(key_action(name)["key"]).lower() in playwright_names
                    or len(browser_key(key_action(name)["key"])) == 1
                )
            problems += [f"{name!r}: {surface} refuses it" for surface, ok in checks.items() if not ok]
    if problems:
        pytest.fail(
            "a surface refuses a name another accepts: add this name to core/key_names.py (KEYS) so all "
            "surfaces map it, or list the allowed difference in this test:\n" + "\n".join(problems)
        )


@pytest.mark.parametrize("name", next(("enter", *key.aliases) for key in KEYS if key.canonical == "enter"))
def test_every_spelling_of_enter_presses_enter(name: str) -> None:
    assert presses_enter(name) and presses_enter(f"ctrl+{name.upper()}")


@pytest.mark.parametrize("key", (None, "", "ctrl+s"))
def test_other_keys_do_not_press_enter(key: str | None) -> None:
    assert not presses_enter(key)
