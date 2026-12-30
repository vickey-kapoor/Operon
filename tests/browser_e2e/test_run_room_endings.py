"""KAN-622: the three ways a task ends on the Run room's page, in a real Chromium against the real API and
a scripted model ($0): a marked answer, a give-up, and an ending with no words.

The silent turn is what Gemini computer use makes of a reply whose only part is an empty text with a clean
finish after it has acted: a STOP with a blank rationale.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from .harness import call, say
from .run_room_server import KEY, open_options, serve_run_room

REASON = "the page needs a **login** I do not have"
# The step row is titled "Gave up", so its line does not say it again (KAN-634).
ROW_REASON = "the page needs a login I do not have"
ANSWER = "The title is Example Domain"
# last turn, state button, headline (None: the server's title for a failed run), last label, answer line
ENDINGS = {
    "answer": (say("The title is **Example Domain**"), "Run again", ANSWER, "Gave the answer", f"Final answer: {ANSWER}"),
    "give up": (call("give_up", reason=REASON), "Try again", None, "Gave up", ROW_REASON),
    "silent": (say(""), "Run again", "Operon finished this task", "Ended the task", ""),
}


@pytest.mark.parametrize("ending", list(ENDINGS))
def test_how_a_task_ended_reads_the_same_everywhere(
    tmp_path: Path, site, monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    from playwright.sync_api import expect, sync_playwright

    last, again, headline, label, line = ENDINGS[ending]
    script = [call("navigate", url=site.url("/t/buttons")), last]
    with serve_run_room(tmp_path, monkeypatch, script) as (url, _model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            page.goto(f"{url}/app#key={KEY}")
            page.fill("#task-input", "Read the title of the page")
            open_options(page)
            page.select_option("#mode-select", "auto")
            page.get_by_role("button", name="Start", exact=True).click()
            # The button is in the page from the start, hidden and already worded: wait for it to show.
            expect(page.locator("#again-btn")).to_be_visible(timeout=60_000)
            expect(page.locator("#again-btn")).to_have_text(again)
            if headline is not None:
                expect(page.locator("#ended-answer" if ending == "answer" else "#run-live")).to_have_text(headline)

            rows = page.locator("#steps .step-row")
            expect(rows).to_have_count(2, timeout=15_000)
            expect(rows.last.locator(".step-label")).to_have_text(label)
            # CSS hides the row's line while the page shows the words elsewhere, so its text is checked.
            for cls in (".step-answer", ".detail-answer"):
                if line:
                    expect(rows.last.locator(cls)).to_have_text(line)
                else:
                    expect(rows.last.locator(cls)).to_have_count(0)

            page.locator("#replay-btn").click()
            page.locator("#replay-play").click()  # it starts by itself: pause
            page.locator("#replay-next").click()
            expect(page.locator("#replay-label")).to_have_text(label)
            expect(page.locator("#ended")).to_be_visible()  # how it ended stays beside the replay
            if ending == "answer":
                expect(page.locator("#ended-answer")).to_have_text(ANSWER)
            page.keyboard.press("Escape")

            page.locator("#report-btn").click()
            report = page.locator("#report")
            expect(report).to_be_visible()
            if ending == "give up":
                # The run's saved error is the reason, so the report holds it once, word for word.
                expect(report.locator(".raw-error-text")).to_have_text(f"Model gave up: {REASON}")
                expect(page.locator("#run")).not_to_contain_text("Final answer")
            if ending == "silent":
                expect(page.locator("#ended-answer")).to_have_text("Operon gave no final answer.", timeout=15_000)
                expect(page.locator("#run")).not_to_contain_text("Acknowledged stop")
        finally:
            browser.close()
