"""The Run room page (KAN-389) in a real Chromium, against the real API and a scripted model ($0).

The real FastAPI app runs on a free loopback port in a background thread. Only two things are set
up by the test: the browser loop the API starts runs is the production-wired loop of ``harness.py``
over a ``ScriptedClient`` (so no model call is made), and the front door starts the run in batch
mode, which does not need the CDP port 9222 that an observable run owns. The page itself is driven
by Playwright exactly as a person would: open it with the key in the URL fragment, type a task,
press Start, watch the run, reload, find the run in the task list.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from .harness import call, say
from .run_room_server import KEY as _KEY
from .run_room_server import fits, open_options, serve_run_room
from .site import BOX, VIEWPORT, grid_point

INTENT = "Click the button labelled B"
# Longer than the 80-character action summary, so the step log has to show the whole answer.
ANSWER = ("The task is complete. I clicked the button labelled B, and the page now shows that "
          "button as pressed, so nothing else is left to do.")


@pytest.fixture
def server(tmp_path: Path, site, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    script = [call("navigate", url=site.url("/t/buttons")), call("click_at", **grid_point("btn_bravo")),
              say(ANSWER)]
    with serve_run_room(tmp_path, monkeypatch, script) as (url, _client):
        yield url


def _pointer_is_on(page, name: str) -> None:
    """Operon's pointer tip lies within a few pixels of the fixture box, on the letterboxed picture."""
    x, y, w, h = BOX[name]
    page.wait_for_function(
        """([cx, cy]) => { const i = document.getElementById('step-img'), p = document.getElementById('pointer');
        if (p.hidden || !i.naturalWidth) return false;
        const r = i.getBoundingClientRect(), at = p.getBoundingClientRect();
        const s = Math.min(r.width / i.naturalWidth, r.height / i.naturalHeight);
        const x = r.left + (r.width - i.naturalWidth * s) / 2 + cx * i.naturalWidth * s;
        const y = r.top + (r.height - i.naturalHeight * s) / 2 + cy * i.naturalHeight * s;
        return Math.abs(at.left - x) < 5 && Math.abs(at.top - y) < 5; }""",
        arg=[(x + w / 2) / VIEWPORT[0], (y + h / 2) / VIEWPORT[1]], timeout=15_000,
    )


def test_start_a_run_from_the_page_and_find_it_again(server: str) -> None:
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_context(viewport={"width": 1280, "height": 800}).new_page()
            problems: list[str] = []
            page.on("console", lambda msg: problems.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: problems.append(str(exc)))

            def slow_once(route):  # hold the first start and the first status read so their states can be seen
                time.sleep(0.8)
                route.continue_()

            starts: list[int] = []

            def slow_start(route):
                starts.append(1)
                slow_once(route)

            page.route("**/app/api/runs", lambda route: slow_start(route) if route.request.method == "POST" else route.continue_())
            page.route("**/app/api/runs/*", lambda route: (slow_once(route) if not seen_status else route.continue_())
                       or seen_status.append(1))
            seen_status: list[int] = []

            page.goto(f"{server}/app#key={_KEY}")
            expect(page.get_by_role("heading", name="What should Operon do?")).to_be_visible()
            assert page.evaluate("window.location.hash") == ""  # the key left the address
            assert _KEY not in page.url
            expect(page.get_by_placeholder("For example: find the opening hours of the Field Museum")).to_be_visible()

            page.get_by_role("button", name="Open example.com and read me the page title").click()
            assert page.input_value("#task-input") == "Open example.com and read me the page title"
            page.fill("#task-input", INTENT)
            open_options(page)
            page.select_option("#mode-select", "auto")
            page.get_by_role("button", name="Start", exact=True).click()
            expect(page.locator("#send")).to_have_text("Starting")
            page.locator("#task-input").press("Control+Enter")  # a second start while the first is in flight

            page.wait_for_url("**/app/runs/*")
            run_url = page.url
            expect(page.locator("#status-pill")).to_be_hidden()  # no state is known before the first answer
            expect(page.locator("#live-note")).to_have_text("Loading...")
            expect(page.locator("#run-title")).to_have_text(INTENT)
            expect(page.locator("#status-pill")).to_have_text("Working", timeout=20_000)
            expect(page.locator("#live-caption")).to_have_text("On screen now", timeout=20_000)
            expect(page.get_by_text("Operon can make mistakes. Watch it and step in if needed.")).to_be_visible()
            expect(page.locator("#composer")).to_be_attached()

            # the run ends: the pill shows the outcome and a picture of the screen is on the page
            expect(page.locator("#status-pill")).to_have_text("Finished", timeout=60_000)
            expect(page.locator("#live-caption")).to_have_text("The screen after step 3", timeout=15_000)
            expect(page.locator("#live-img")).to_be_visible(timeout=15_000)
            expect(page.locator("#steps-fold")).to_have_text("Show 3 steps")  # the steps of a task that is over fold up
            assert len(starts) == 1, "a repeated Ctrl+Enter started the task twice"
            expect(page.locator("#steps .step-row .step-answer")).to_have_text("Final answer: " + ANSWER)  # in the row, whole, not 80 characters

            # the step log (KAN-390, KAN-582): a button per step; picking one shows its picture and its Details
            page.locator("#steps-fold").click()
            rows = page.locator("#steps .step-row")
            expect(rows).to_have_count(3)
            for i in range(3):
                expect(rows.nth(i)).to_be_visible()
            clicked = page.locator("#steps .step-button", has_text="Clicked").first
            expect(clicked).to_be_visible(timeout=15_000)
            expect(page.locator("#steps .step-more:visible")).to_have_count(0)
            clicked.click()
            expect(clicked).to_have_attribute("aria-pressed", "true")
            expect(page.locator("#step-caption")).to_have_text("The screen after step 2")
            expect(page.locator("#step-img")).to_be_visible(timeout=15_000)
            expect(page.locator("#live-box")).to_be_hidden()
            _pointer_is_on(page, "btn_bravo")
            more = page.locator("#steps .step-more:visible")
            expect(more).to_have_count(1)
            expect(more).to_contain_text("How it acted: Pixels")
            expect(more).to_contain_text("Using web browser")
            expect(more).to_contain_text("Clicked (")
            thought = more.locator("details.thought")
            expect(thought).to_be_attached()
            assert thought.get_attribute("open") is None
            thought.locator("summary").click()
            expect(thought).to_have_attribute("open", "")
            page.locator("#expand").click()
            expect(page.locator("#large #step-img")).to_be_visible()
            page.keyboard.press("Escape")
            expect(page.locator("#large")).to_be_hidden()
            expect(page.locator("#expand")).to_be_focused()
            assert "Step 1" not in page.locator("#steps").inner_text()  # the old "Step N: action" lines are gone
            page.get_by_role("button", name="Show the last picture").click()
            expect(page.locator("#live-img")).to_be_visible()
            expect(page.locator("#step-box")).to_be_hidden()

            for width in (1280, 640, 360):
                page.set_viewport_size({"width": width, "height": 800})
                assert page.evaluate("() => [document.getElementById('main'), document.documentElement]"
                                     ".every((box) => box.scrollWidth <= box.clientWidth)"), width
            page.set_viewport_size({"width": 1280, "height": 800})

            # a reload comes back to the same run, and the run is in the task list
            page.reload()
            assert page.url == run_url
            expect(page.locator("#run-title")).to_have_text(INTENT)
            expect(page.locator("#recent a").first).to_contain_text(INTENT)
            expect(page.locator("#recent a").first).to_contain_text("3 steps")

            # the live toggle and the larger picture work without a running run
            page.get_by_role("button", name="Larger picture").click()
            expect(page.locator("#large #live-img")).to_be_visible(timeout=15_000)
            page.get_by_role("button", name="Close", exact=True).click()
            expect(page.locator("#large")).to_be_hidden()
            page.get_by_role("button", name="Hide picture", exact=True).click()
            expect(page.locator("#live-toggle")).to_have_attribute("aria-pressed", "false")
            expect(page.locator("#live-img")).to_be_hidden()
            page.get_by_role("button", name="Show picture", exact=True).click()  # back on: the picture comes back
            expect(page.locator("#live-img")).to_be_visible(timeout=15_000)

            # moving to another run (here one that does not exist) never keeps this run's picture
            before = len(problems)
            page.evaluate("history.pushState(null, '', '/app/runs/no-such-run');"
                          "window.dispatchEvent(new PopStateEvent('popstate'))")
            expect(page.locator("#live-img")).to_be_hidden()
            page.wait_for_timeout(500)
            assert all("404" in text for text in problems[before:]), problems[before:]  # that run is unknown
            del problems[before:]

            # a wrong key opens the Connect panel instead of failing quietly
            page.evaluate("localStorage.setItem('operon.apiKey', 'wrong')")
            page.goto(f"{server}/app")
            connect = page.get_by_role("dialog", name="Connect to Operon")
            expect(connect).to_be_visible()
            field = connect.get_by_label("Access key")
            expect(field).to_be_focused()
            assert page.evaluate("document.getElementById('work').inert")
            field.fill("half typed")
            page.wait_for_timeout(5_500)  # the list is read again, and refused again
            expect(field).to_have_value("half typed")
            field.fill("")
            connect.get_by_role("button", name="Connect").click()
            expect(connect.get_by_role("alert")).to_have_text("Paste the access key first.")
            expect(field).to_have_attribute("aria-invalid", "true")
            fits(page, "connect")
            field.fill("wrong again")
            connect.get_by_role("button", name="Connect").click()
            expect(connect.get_by_role("alert")).to_have_text("That access key is not right. Check it and try again.")
            field.fill(_KEY)
            connect.get_by_role("button", name="Connect").click()
            expect(connect).to_be_hidden()
            assert not page.evaluate("document.getElementById('work').inert")
            assert not problems or all("401" in text for text in problems), problems
        finally:
            browser.close()
