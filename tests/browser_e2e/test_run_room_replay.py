"""The Run room's replay of a run (KAN-567), in a real Chromium against the real API and a scripted model ($0).

The run types into a password field, so that step's screen is private and is never shown. One step's
pictures are then deleted from disk, so its fetch answers 404. Both show a note and no picture.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from .harness import call, say
from .run_room_server import KEY, open_options, serve_run_room
from .site import grid_point

INTENT = "Type the password and click the button labelled B"
SAID = 'The title of the page is **"Example Domain"**.'  # KAN-609: what the model says, with marks
ANSWER = 'The title of the page is "Example Domain".'  # and what the page shows
NOTE = "There is no picture for this step. It may be private, or it was not kept."


def test_a_finished_run_replays_step_by_step(tmp_path: Path, site, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright.sync_api import expect, sync_playwright

    script = [
        call("navigate", url=site.url("/t/login")),
        call("type_text_at", text="love" + "lace", press_enter=False, **grid_point("login_pass")),
        call("navigate", url=site.url("/t/buttons")),
        call("click_at", **grid_point("btn_bravo")),
        say(SAID),
    ]
    with serve_run_room(tmp_path, monkeypatch, script) as (url, _model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            problems: list[str] = []
            page.on("console", lambda msg: problems.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: problems.append(str(exc)))

            page.goto(f"{url}/app#key={KEY}")
            replay_button = page.locator("#replay-btn")
            expect(replay_button).to_be_hidden()  # no step to replay yet
            page.fill("#task-input", INTENT)
            open_options(page)
            page.select_option("#mode-select", "auto")
            page.get_by_role("button", name="Start", exact=True).click()
            page.wait_for_url("**/app/runs/*")
            run_url = page.url
            expect(page.locator("#ended-answer")).to_have_text(ANSWER, timeout=60_000)
            expect(page.locator("#steps .step-row .step-label")).to_have_count(5, timeout=15_000)
            labels = page.locator("#steps .step-row .step-label").all_inner_texts()
            assert labels[-1] == "Gave the answer"
            expect(page.locator("#steps .step-answer")).to_have_text(f"Final answer: {ANSWER}")

            bar = page.locator("#replay-bar")
            img, note = page.locator("#step-img"), page.locator("#step-note")
            count, label = page.locator("#replay-count"), page.locator("#replay-label")

            def shows(number: int) -> None:
                expect(count).to_have_text(f"Step {number} of 5")
                expect(label).to_have_text(labels[number - 1])

            def picture() -> str:
                expect(img).to_be_visible()
                page.wait_for_function("() => { const i = document.getElementById('step-img'); return !i.hidden && i.naturalWidth > 0; }")
                return img.screenshot().hex()

            play = page.locator("#replay-play")
            replay_button.click()
            play.click()  # it starts by itself: pause
            expect(play).to_have_text("Play")
            shows(1)
            first = picture()
            expect(page.locator("#replay-back")).to_be_disabled()
            page.locator("#replay-next").click()  # the step that typed the password: private
            shows(2)
            expect(note).to_have_text(NOTE)
            expect(img).to_be_hidden()
            page.locator("#replay-next").click()
            shows(3)
            third = picture()
            assert third != first
            page.keyboard.press("ArrowLeft")
            shows(2)
            expect(img).to_be_hidden()
            page.keyboard.press("ArrowRight")
            page.keyboard.press("ArrowRight")
            page.keyboard.press("ArrowRight")
            shows(5)  # the stop, with the final answer
            expect(page.locator("#ended-answer")).to_have_text(ANSWER)
            expect(page.locator("#replay-next")).to_be_disabled()
            picture()
            page.locator("#replay-back").click()
            shows(4)

            # Play on the last step starts over, walks to the end by itself and stops there.
            page.keyboard.press("ArrowRight")
            shows(5)
            play.click()
            expect(play).to_have_text("Pause")
            shows(1)
            shows(2)
            expect(img).to_be_hidden()
            shows(3)
            play.click()  # pause
            expect(play).to_have_text("Play")
            page.wait_for_timeout(2_000)
            shows(3)
            play.click()
            expect(bar).to_be_hidden(timeout=10_000)  # past the last step it ends by itself
            expect(replay_button).to_be_focused()

            # It fits a phone, and Escape closes it.
            replay_button.click()
            play.click()
            page.set_viewport_size({"width": 390, "height": 700})
            assert bar.evaluate("c => c.scrollWidth <= c.clientWidth && c.getBoundingClientRect().right <= 390")
            page.locator("#replay-done").scroll_into_view_if_needed()
            expect(page.locator("#replay-done")).to_be_in_viewport()
            page.keyboard.press("Escape")
            expect(bar).to_be_hidden()
            page.set_viewport_size({"width": 1280, "height": 800})
            assert problems == []

            # A picture deleted since the page read the steps: the note, never the last picture.
            run_dir = tmp_path / "runs" / run_url.rsplit("/", 1)[1]
            deleted = list((run_dir / "step_3").glob("*.png"))
            assert deleted, sorted(run_dir.rglob("*.png"))
            for path in deleted:
                path.unlink()
            page.reload()  # the page keeps the pictures it already fetched
            replay_button.click()
            play.click()
            shows(1)
            picture()
            page.locator("#replay-next").click()
            page.locator("#replay-next").click()
            shows(3)
            expect(note).to_have_text(re.compile("There is no picture for this step|The picture could not be loaded"))
            expect(img).to_be_hidden()

            # Leaving the run closes the player.
            page.go_back()
            expect(bar).to_be_hidden()
            expect(replay_button).to_be_hidden()
            assert all("404" in text for text in problems), problems
        finally:
            browser.close()
