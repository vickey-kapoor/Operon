"""KAN-628: Home and the task list in the chat look, in a real Chromium against the real API ($0).

The task box fits a wide window with Options open, nothing scrolls sideways at 360 px, the box works from the
keyboard alone, and the list over a task page has the same look as beside Home.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from .harness import say
from .run_room_server import KEY, serve_run_room


@pytest.fixture
def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.setenv("OPERON_TASK_FILES", "on")
    with serve_run_room(tmp_path, monkeypatch, [say("The task is complete.")]) as (url, _client):
        yield url


def _resize(page, width: int, height: int) -> None:
    page.set_viewport_size({"width": width, "height": height})
    page.evaluate("() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")


def _no_sideways_scroll(page, where: str) -> None:
    assert page.evaluate("[document.documentElement, ...document.querySelectorAll('.main, .sidebar:not([hidden])')]"
                         ".every(e => e.scrollWidth <= e.clientWidth)"), where


def _every_button_is_reachable(page, where: str) -> None:
    """Each shown button is inside the window's width, 44 px high and holds its words."""
    bad = page.evaluate("""[...document.querySelectorAll('button')].filter(b => b.offsetParent).filter(b => {
        const r = b.getBoundingClientRect();
        return r.left < 0 || r.right > innerWidth || r.height < 44
            || (getComputedStyle(b).fontSize !== '0px' && b.scrollWidth > b.clientWidth);
    }).map(b => b.id || b.textContent)""")
    assert bad == [], (where, bad)


def _in_view(page, selector: str) -> bool:
    return page.evaluate("""selector => { const r = document.querySelector(selector).getBoundingClientRect();
        const main = document.getElementById('main').getBoundingClientRect();
        return r.top >= main.top && r.bottom <= main.bottom; }""", selector)


def _home(page, expect) -> None:
    """Every size, with Options open and closed, and the whole box by keyboard."""
    options, plus, task = page.locator("#options-btn"), page.locator("#add-btn"), page.locator("#task-input")
    expect(page.get_by_role("heading", name="What should I do?")).to_be_visible()
    expect(plus).to_be_visible()  # the server's answer that it takes files is in
    for width, height in ((1366, 700), (1440, 900), (360, 740)):
        _resize(page, width, height)
        for opened in (False, True):
            if opened:
                options.click()
            where = f"{width}x{height}, Options {'open' if opened else 'closed'}"
            _no_sideways_scroll(page, where)
            _every_button_is_reachable(page, where)
            if width > 760:  # no scrolling needed to reach the box and the arrow
                assert page.evaluate("document.getElementById('main').scrollTop") == 0, where
                assert _in_view(page, "#task-input") and _in_view(page, "#send"), where
                if opened:
                    assert _in_view(page, ".card"), where
        options.click()
        expect(page.locator("#options")).to_be_hidden()
    _resize(page, 1440, 900)
    # a little above the middle when nothing else is on the page
    above, below = page.evaluate("""(() => { const c = document.querySelector('.card').getBoundingClientRect(),
        m = document.getElementById('main').getBoundingClientRect(); return [c.top - m.top, m.bottom - c.bottom]; })()""")
    assert above < below

    # open Options: the two labels share a line, the same way under the thin line, and the columns line up
    options.click()
    tops = page.evaluate("""['#options legend', 'label[for=mode-select]', '#options input[name=env]', '#mode-select']
        .map(s => document.querySelector(s).getBoundingClientRect())
        .map(r => [Math.round(r.top), Math.round(r.top + r.height / 2)])""")
    assert tops[0][0] == tops[1][0] and abs(tops[2][1] - tops[3][1]) <= 1, tops
    options.click()

    # the model, closed: its name alone; the select over it keeps the keyboard, and the ring is drawn around both
    model = page.locator("#model-select")
    if model.is_visible():
        name = model.evaluate("s => s.options[s.selectedIndex].text.split(',')[0]")
        expect(page.locator("#model-name")).to_have_text(name)
        assert model.evaluate("s => getComputedStyle(s).opacity") == "0" and model.bounding_box()["height"] >= 44
        assert name not in model.get_attribute("title") and "million tokens" in model.get_attribute("title")

    # the task box has no drag corner, grows with its words and stops at 40% of the window
    height = "() => document.getElementById('task-input').offsetHeight"
    assert task.evaluate("t => getComputedStyle(t).resize") == "none"
    task.fill("")
    empty = page.evaluate(height)
    task.fill("one line")
    assert page.evaluate(height) == empty
    task.fill("a line\n" * 5)
    assert page.evaluate(height) > empty
    task.fill("a line\n" * 60)
    assert page.evaluate(height) <= 0.4 * 900 + 1
    assert task.evaluate("t => t.scrollHeight > t.clientHeight")
    task.fill("")
    assert page.evaluate(height) == empty

    # suggestions, by keyboard: they fill the box and start nothing
    research = page.get_by_role("button", name="Research", exact=True)
    research.press("Enter")
    expect(task).to_have_value("Compare three quiet keyboards under $100 and tell me which to buy")
    expect(task).to_be_focused()
    assert "/app/runs/" not in page.url

    # the walk: task, "+", Options, Tools (KAN-639), the model if it can be picked, the arrow
    page.keyboard.press("Tab")
    expect(plus).to_be_focused()
    page.keyboard.press("Enter")
    expect(page.locator("#upload-btn")).to_be_focused()
    _no_sideways_scroll(page, "plus menu")
    page.keyboard.press("Tab")
    expect(page.locator("#folder-btn")).to_be_focused()
    page.keyboard.press("Escape")
    expect(page.locator("#add-menu")).to_be_hidden()
    expect(plus).to_be_focused()
    page.keyboard.press("Enter")
    page.locator(".headline").click()  # a click outside
    expect(page.locator("#add-menu")).to_be_hidden()
    expect(plus).to_be_focused()
    page.keyboard.press("Tab")
    expect(options).to_be_focused()
    page.keyboard.press("Tab")
    expect(page.locator("#tools-btn")).to_be_focused()
    page.keyboard.press("Tab")
    if page.locator("#model-select").is_visible():
        expect(page.locator("#model-select")).to_be_focused()
        page.keyboard.press("Tab")
    expect(page.get_by_role("button", name="Start", exact=True)).to_be_focused()
    if model.is_visible():
        page.keyboard.press("Shift+Tab")
        assert page.evaluate("getComputedStyle(document.getElementById('model-opt')).outlineStyle") == "solid"

    # an attached file is a chip in the box, with Options closed
    page.locator("#file-input").set_input_files({"name": "a-long-price-list-name-for-the-chip.csv",
                                                 "mimeType": "text/csv", "buffer": b"a,1"})
    expect(page.locator("#file-chips .file-chip-name")).to_be_visible()
    expect(options).to_have_text("Options")
    _resize(page, 360, 740)
    _no_sideways_scroll(page, "a chip at 360")
    _every_button_is_reachable(page, "a chip at 360")
    _resize(page, 1440, 900)
    page.get_by_role("button", name="Remove a-long-price-list-name-for-the-chip.csv").press("Enter")
    expect(plus).to_be_focused()


def test_home_in_the_chat_look_fits_and_works_from_the_keyboard(server: str) -> None:
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_context(viewport={"width": 1366, "height": 700}).new_page()
            problems: list[str] = []
            page.on("console", lambda msg: problems.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: problems.append(str(exc)))
            page.goto(f"{server}/app#key={KEY}")
            _home(page, expect)

            # one task, then the list over its page
            page.fill("#task-input", "Read the page title")
            page.locator("#send").press("Enter")
            page.wait_for_url("**/app/runs/*")
            expect(page.locator("#report-btn")).to_be_visible(timeout=30_000)
            page.locator("#history-btn").press("Enter")
            side = page.locator("#sidebar")
            expect(side.get_by_role("heading", name="Today")).to_be_visible(timeout=15_000)
            expect(side.locator("a[aria-current='page']")).to_contain_text("Read the page title")
            expect(side.locator("a[aria-current='page'] .r-intent")).to_have_text("Read the page title")
            assert side.evaluate("e => [getComputedStyle(e).backgroundColor, e.offsetWidth]") == [
                "rgb(249, 249, 249)", 264]
            _no_sideways_scroll(page, "history")
            page.keyboard.press("Escape")
            expect(page.locator("#history-btn")).to_be_focused()

            _resize(page, 360, 740)
            page.locator("#sidebar-toggle").press("Enter")
            expect(side).to_be_visible()
            _no_sideways_scroll(page, "the list at 360")
            _every_button_is_reachable(page, "the list at 360")
            assert problems == []
        finally:
            browser.close()
