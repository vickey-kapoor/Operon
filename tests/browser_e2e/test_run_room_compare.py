"""KAN-640: comparing two runs on the Run room page, in a real Chromium against the real API and a
scripted model ($0): Compare, pick, click a step, download, the keyboard alone, and a phone."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from .harness import call, say
from .run_room_server import KEY, open_options, serve_run_room
from .site import grid_point

INTENT = "Click the button labelled B"
ANSWER = "The task is complete."


def _run(page, url: str, intent: str) -> str:
    """One task from Home to its end; its id."""
    from playwright.sync_api import expect

    page.goto(f"{url}/app#key={KEY}")
    page.fill("#task-input", intent)
    open_options(page)
    page.select_option("#mode-select", "auto")
    page.get_by_role("button", name="Start", exact=True).click()
    page.wait_for_url("**/app/runs/*")
    expect(page.locator("#status-pill")).to_have_text("Finished", timeout=60_000)
    return page.url.rsplit("/", 1)[1]


def _one_row(page) -> None:
    """The end buttons of the task page share one line."""
    boxes = [button.bounding_box() for button in page.locator("#finish button:visible").all()]
    assert len(boxes) == 4 and len({round(box["y"]) for box in boxes}) == 1, boxes


def _level(page, selector: str) -> None:
    """The same part of both columns starts at the same height."""
    tops = [box.bounding_box()["y"] for box in page.locator(f".cmp-run {selector}").all()]
    assert len(tops) == 2 and abs(tops[0] - tops[1]) < 1, (selector, tops)


@pytest.mark.parametrize(("width", "height"), [(1366, 768), (1440, 900)])
def test_two_runs_are_compared_picked_and_downloaded_with_the_keyboard(
    tmp_path: Path, site, monkeypatch: pytest.MonkeyPatch, width: int, height: int
) -> None:
    from playwright.sync_api import expect, sync_playwright

    button = grid_point("btn_bravo")
    go = call("navigate", url=site.url("/t/buttons"))
    script = [
        go, call("click_at", **button), say(ANSWER),           # another task
        go, call("click_at", **button), say(ANSWER),           # the first run
        go, say(ANSWER),                                       # the second run
    ]
    with serve_run_room(tmp_path, monkeypatch, script) as (url, _model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            context = browser.new_context(viewport={"width": width, "height": height}, accept_downloads=True)
            page = context.new_page()
            problems: list[str] = []
            page.on("console", lambda msg: problems.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: problems.append(str(exc)))

            other = _run(page, url, "Press the B button once")
            first = _run(page, url, INTENT)
            second = _run(page, url, INTENT)

            _one_row(page)
            # Compare, by keyboard: the newest other run of the same task is already picked.
            page.locator("#compare-btn").press("Enter")
            page.wait_for_url(f"**/app/runs/{second}/compare/{first}")
            columns = page.locator(".cmp-run")
            expect(columns).to_have_count(2)
            expect(columns.nth(0).locator("h2")).to_have_text("First run")
            expect(columns.nth(1).locator("h2")).to_have_text("Second run")
            expect(columns.nth(0).locator("#cmp-pick")).to_have_count(1)  # over the run the person did not come from
            expect(page.locator("#cmp-title")).to_have_text(INTENT)
            expect(page.locator("#cmp-sum")).to_contain_text("The second run took 1 step fewer")
            expect(page.locator("#cmp-sum")).to_contain_text("One run each can be luck.")
            expect(page.locator(".cmp-split")).to_have_count(2)
            for part in (".cmp-head", ".cmp-outcome", ".cmp-numbers", ".cmp-shot"):
                _level(page, part)
            expect(page.locator(".cmp-picture img")).to_have_count(2, timeout=15_000)
            assert page.evaluate("[...document.querySelectorAll('.cmp-picture img')].every(i => i.naturalWidth > 0)")
            assert page.locator("#main").evaluate("e => e.scrollWidth <= e.clientWidth")

            # A step's screen, by keyboard; the keyboard stays on the step.
            step = page.locator("#cmp-first-0")
            step.press("Space")
            expect(step).to_have_attribute("aria-pressed", "true")
            expect(step).to_be_focused()
            expect(columns.nth(0).locator("figcaption")).to_contain_text("step 1")

            # Another pick: the two-task words, and the keyboard is still on the picker.
            page.locator("#cmp-pick").focus()
            page.select_option("#cmp-pick", other)
            expect(page.locator("#cmp-sum")).to_contain_text("These are two different tasks.")
            expect(page.locator("#cmp-pick")).to_be_focused()
            expect(page.locator("#cmp-title")).to_be_hidden()
            expect(page.locator(".cmp-split")).to_have_count(0)
            page.select_option("#cmp-pick", first)
            expect(page.locator("#cmp-title")).to_have_text(INTENT)

            # The download, by keyboard.
            with page.expect_download() as saved:
                page.locator("#cmp-download").press("Enter")
            with zipfile.ZipFile(saved.value.path()) as bundle:
                assert bundle.namelist() == ["comparison.txt", "first-run.zip", "second-run.zip"]
            expect(page.locator("#cmp-download")).to_be_focused()

            # A reload keeps the pair; a phone has one column and no sideways scroll.
            page.reload()
            expect(columns).to_have_count(2)
            page.set_viewport_size({"width": 360, "height": 740})
            assert page.evaluate("[document.documentElement, document.getElementById('main')]"
                                 ".every(e => e.scrollWidth <= e.clientWidth)")
            assert columns.nth(1).bounding_box()["y"] > columns.nth(0).bounding_box()["y"] + 200
            for control in ("#cmp-back", "#cmp-download", "#cmp-pick", "#cmp-first-0"):
                assert page.locator(control).bounding_box()["height"] >= 44, control

            # Back to the task the person came from.
            page.locator("#cmp-back").press("Enter")
            page.wait_for_url(f"**/app/runs/{second}")
            expect(page.locator("#ended-answer")).to_have_text(ANSWER)
            assert problems == []
        finally:
            browser.close()
