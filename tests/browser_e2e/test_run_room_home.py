"""KAN-581: the new Home and task list in a real Chromium, against the real API and a scripted model ($0).

No sideways scroll on a wide window, at 200% zoom (640px) or on a phone; the page's own fonts load from this
server; and the options, the narrow list and Settings work from the keyboard.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from .harness import say
from .run_room_server import KEY, serve_run_room

LONG = "Open https://example.com/" + "a-very-long-address-with-no-break/" * 4 + " and read it"


@pytest.fixture
def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.setenv("OPERON_TASK_FILES", "on")
    with serve_run_room(tmp_path, monkeypatch, [say("The task is complete.")]) as (url, _client):
        yield url


def _resize(page, width: int, height: int) -> None:
    """Resize and wait until the page has handled it. ``set_viewport_size`` returns before the page's media query
    listeners have run (they run with the next frame), and a late one closes a list opened in the meantime."""
    page.set_viewport_size({"width": width, "height": height})
    page.evaluate("() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")


def _fits(page, where: str) -> None:
    for width, height in ((1280, 800), (640, 400), (360, 740)):
        _resize(page, width, height)
        assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth"), (where, width)
        inner = page.evaluate(
            "[...document.querySelectorAll('.main, .sidebar')].every(e => e.scrollWidth <= e.clientWidth)")
        assert inner, (where, width)
    _resize(page, 1280, 800)


def _fits_here(page, where: str) -> None:
    """The page as it is, on a phone: no sideways scroll, and no button too small for a finger."""
    assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth"), where
    assert page.evaluate("[...document.querySelectorAll('button')].filter(b => b.offsetParent)"
                         ".every(b => b.getBoundingClientRect().height >= 44)"), where


def test_home_fits_loads_its_fonts_and_works_from_the_keyboard(server: str) -> None:
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_context(viewport={"width": 1280, "height": 800}).new_page()
            problems: list[str] = []
            page.on("console", lambda msg: problems.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: problems.append(str(exc)))
            asked: list[str] = []
            page.on("request", lambda req: asked.append(req.url))

            page.goto(f"{server}/app#key={KEY}")
            options = page.locator("#options-btn")
            expect(options).to_have_text("Options")
            expect(page.locator("#recent")).to_have_text("Your tasks will show up here.")
            _fits(page, "home")
            page.evaluate("document.fonts.ready")
            page.wait_for_function(
                # One word with no space: a space is also in the latin-ext files, which this page has no need to load.
                "() => document.fonts.check('15px Inter', 'Operon')"
                " && document.fonts.check('500 46px \"Space Grotesk\"', 'Operon')"
                " && [...document.fonts].filter(f => f.status === 'loaded').length >= 2")
            assert any(url.endswith("/app/static/inter-latin.woff2") for url in asked)
            assert all(url.startswith((server, "data:", "blob:")) for url in asked), asked

            # keyboard: from the task box to Options, open, tick, and start
            page.fill("#task-input", LONG)
            page.keyboard.press("Tab")  # the "+" button sits before Options in the box
            expect(page.locator("#add-btn")).to_be_focused()
            page.keyboard.press("Tab")
            expect(options).to_be_focused()
            page.keyboard.press("Enter")
            expect(options).to_have_attribute("aria-expanded", "true")
            expect(options).to_have_text("Hide options")
            _fits(page, "options open")
            page.locator("#review-plan").focus()
            page.keyboard.press("Space")
            options.press("Enter")
            expect(options).to_contain_text("Plan first")
            _fits(page, "options closed")
            options.press("Enter")
            page.locator("#review-plan").press("Space")
            page.locator("#send").press("Enter")
            page.wait_for_url("**/app/runs/*")
            expect(page.locator("#status-pill")).to_be_visible(timeout=30_000)
            page.locator("#history-btn").click()
            expect(page.locator("#recent a[aria-current='page']")).to_be_visible(timeout=30_000)
            page.keyboard.press("Escape")
            _fits(page, "run")

            # a phone: the top bar's button swaps the page for the list, and Escape gives the focus back
            _resize(page, 360, 740)
            tasks = page.get_by_role("button", name="Your tasks")
            expect(page.locator("#sidebar")).to_be_hidden()
            tasks.press("Enter")
            expect(page.locator("#sidebar")).to_be_visible()
            expect(page.locator("#work")).to_be_hidden()
            expect(page.locator("#new-run")).to_be_focused()
            toggle = page.locator("#sidebar-toggle")
            expect(toggle).to_have_text("Close")
            expect(toggle).to_have_attribute("aria-expanded", "true")
            page.keyboard.press("Escape")
            expect(page.locator("#sidebar")).to_be_hidden()
            expect(toggle).to_be_focused()
            expect(toggle).to_have_text("Your tasks")

            # Settings on a phone: a page from its top, and Done gives the focus to the button that is still there
            page.evaluate("document.getElementById('main').scrollTop = 10000")
            tasks.press("Enter")
            page.locator("#settings-btn").press("Enter")
            expect(page.get_by_role("heading", name="Settings")).to_be_visible()
            expect(page.locator("#sidebar")).to_be_hidden()
            expect(page.locator("#set-mode")).to_be_focused()
            expect(page.get_by_role("heading", name="Settings")).to_be_in_viewport()
            _fits_here(page, "settings")
            page.get_by_role("button", name="Done").click()
            expect(toggle).to_be_focused()

            # Settings takes the focus and gives it back
            _resize(page, 1280, 800)
            history = page.locator("#history-btn")
            history.click()
            settings = page.locator("#settings-btn")
            expect(settings).to_be_visible()
            settings.press("Enter")
            expect(page.locator("#set-mode")).to_be_focused()
            expect(page.locator("#set-mode")).to_have_value("risky")
            expect(settings).to_have_attribute("aria-expanded", "true")
            expect(page.locator("#run")).to_be_hidden()
            expect(page.locator("#recent a[aria-current='page']")).to_have_count(0)
            _fits(page, "settings")
            page.keyboard.press("Escape")
            expect(page.locator("#settings-panel")).to_be_hidden()
            expect(history).to_be_focused()  # the list closed with Settings, so its button has the keyboard
            expect(page.locator("#run")).to_be_visible()

            # the browser's Back returns from Settings too
            history.click()
            settings.press("Enter")
            page.go_back()
            expect(page.locator("#settings-panel")).to_be_hidden()
            expect(page.locator("#home")).to_be_visible()
            assert problems == []
        finally:
            browser.close()
