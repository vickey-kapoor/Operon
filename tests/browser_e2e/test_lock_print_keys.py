"""KAN-329: headless Chromium accepts the Playwright spellings and rejects f0 / F013."""

from __future__ import annotations

from urllib.parse import quote

import pytest
from playwright.sync_api import sync_playwright

from operon.browser.keys import normalize_key

_PAGE = """<!doctype html><html><body><script>
window.events = [];
document.addEventListener('keydown', (e) => {
  window.events.push({key: e.key, shift: e.shiftKey});
});
</script></body></html>"""

# raw name, e.key, whether shiftKey is true on that keydown
_PRESSES = [
    ("num lock", "NumLock", False),
    ("scroll lock", "ScrollLock", False),
    ("print screen", "PrintScreen", False),
    ("Caps_Lock", "CapsLock", False),
    ("Num_Lock", "NumLock", False),
    ("Print", "PrintScreen", False),
    ("KP_Enter", "Enter", False),
    ("Super_L", "Meta", False),
    ("Control_L", "Control", False),
    ("Menu", "ContextMenu", False),
    ("shift+Print", "PrintScreen", True),
    ("caps lock", "CapsLock", False),
]


def test_lock_print_and_side_keys_reach_chromium(chromium: None) -> None:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            page = browser.new_page()
            page.goto("data:text/html," + quote(_PAGE))
            for raw, expected_key, shift in _PRESSES:
                spelling = normalize_key(raw)
                page.evaluate("() => { window.events = []; }")
                page.keyboard.press(spelling)
                events = page.evaluate("() => window.events")
                assert any(
                    event["key"] == expected_key and event["shift"] is shift for event in events
                ), (raw, spelling, events)
            for bad in ("f0", "F013"):
                with pytest.raises(Exception, match="Unknown key"):
                    page.keyboard.press(bad)
                with pytest.raises(ValueError, match="Playwright supports F1–F12"):
                    normalize_key(bad)
        finally:
            browser.close()
