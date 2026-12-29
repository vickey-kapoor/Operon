"""KAN-628: the task page as a chat, in a real Chromium against the real API and a scripted model ($0):
what a wide window holds with a long task, a phone, the keyboard, and one walk from Home to the answer.
"""

from __future__ import annotations

import base64
import time
from pathlib import Path

import pytest

from .harness import call, say
from .run_room_server import KEY, open_options, serve_run_room
from .site import grid_point

# One grey pixel: the page needs a picture to lay out, not a screen.
PIXEL = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGNoAAAAggCBd81ytgAAAABJRU5ErkJggg==")
ANSWER = "The title is Example Domain"


def _long_run() -> dict:
    """A working task with 50 steps, a plan and a long task text, as the server sends it."""
    steps = [{"step": n, "label": f"Clicked button number {n} of the long list", "ok": True, "tools": [],
              "screenshot_url": f"/app/shot-stub/{n}"} for n in range(1, 51)]
    return {"run_id": "stub-1", "intent": "Read the figures from every row of the long list. " * 6,
            "environment": "browser", "live_view": False, "status": "running", "state": "working",
            "state_label": "Working", "over": False, "done": False, "step_count": 50, "waiting": None,
            "recent_steps": steps, "plan": {"steps": [{"text": f"Plan step {n}", "status": ""} for n in range(20)]}}


def _open_long_run(page, url: str) -> None:
    from playwright.sync_api import expect

    page.route("**/app/api/runs/stub-1", lambda route: route.fulfill(json=_long_run()))
    page.route("**/app/shot-stub/*", lambda route: route.fulfill(body=PIXEL, content_type="image/png"))
    page.goto(f"{url}/app/runs/stub-1#key={KEY}")
    expect(page.locator("#steps .step-row")).to_have_count(50, timeout=15_000)


@pytest.mark.parametrize(("width", "height"), [(1366, 700), (1440, 900)])
def test_a_long_task_keeps_every_part_in_view_on_a_wide_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, width: int, height: int
) -> None:
    from playwright.sync_api import expect, sync_playwright

    with serve_run_room(tmp_path, monkeypatch, []) as (url, _model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_context(viewport={"width": width, "height": height}).new_page()
            _open_long_run(page, url)
            for part in ("#headline-text", "#message-input", "#message-send", "#screen-title", "#status-pill",
                         "#frame", "#shots", "#control-btn", "#stop-run", "#history-btn"):
                expect(page.locator(part)).to_be_in_viewport(ratio=1)
            expect(page.locator("#steps .step-row").last).to_be_in_viewport()  # it follows the newest step
            assert page.evaluate(
                "[document.documentElement, document.getElementById('main')].every("
                "e => e.scrollWidth <= e.clientWidth && e.scrollHeight <= e.clientHeight)"), "the page scrolls"
        finally:
            browser.close()


def test_a_long_task_on_a_phone_has_no_sideways_scroll_and_finger_sized_buttons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from playwright.sync_api import sync_playwright

    with serve_run_room(tmp_path, monkeypatch, []) as (url, _model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_context(viewport={"width": 360, "height": 740}).new_page()
            _open_long_run(page, url)
            assert page.evaluate("[document.documentElement, document.getElementById('main')]"
                                 ".every(e => e.scrollWidth <= e.clientWidth)")
            small = page.evaluate(
                "['control-btn', 'stop-run', 'message-send', 'sidebar-toggle', 'expand', 'live-toggle']"
                ".filter(id => document.getElementById(id).getBoundingClientRect().height < 44)")
            assert small == []
        finally:
            browser.close()


def test_the_history_and_the_larger_picture_work_from_the_keyboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from playwright.sync_api import expect, sync_playwright

    with serve_run_room(tmp_path, monkeypatch, []) as (url, _model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_context(viewport={"width": 1366, "height": 700}).new_page()
            _open_long_run(page, url)
            history = page.locator("#history-btn")
            history.press("Enter")
            expect(page.locator("#side-close")).to_be_focused()
            for _ in range(12):  # Tab stays in the list
                page.keyboard.press("Tab")
                assert page.evaluate("document.getElementById('sidebar').contains(document.activeElement)")
            page.keyboard.press("Escape")
            expect(page.locator("#sidebar")).to_be_hidden()
            expect(history).to_be_focused()

            expand = page.locator("#expand")
            expand.press("Enter")
            expect(page.locator("#large #stage")).to_be_visible()
            page.keyboard.press("Escape")
            expect(page.locator("#large")).to_be_hidden()
            expect(expand).to_be_focused()
        finally:
            browser.close()


def test_one_walk_from_home_to_the_answer(tmp_path: Path, site, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright.sync_api import expect, sync_playwright

    monkeypatch.setenv("OPERON_ASK_USER", "on")
    question = "Which button do you mean?"
    script = [call("navigate", url=site.url("/t/buttons")), call("ask_user", question=question),
              call("click_at", **grid_point("btn_bravo")), say(ANSWER)]
    with serve_run_room(tmp_path, monkeypatch, script) as (url, _model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_context(viewport={"width": 1366, "height": 700}).new_page()
            problems: list[str] = []
            page.on("pageerror", lambda exc: problems.append(str(exc)))
            page.goto(f"{url}/app#key={KEY}")
            page.fill("#task-input", "Click a button and read the title")
            open_options(page)
            page.select_option("#mode-select", "ask")
            page.get_by_role("button", name="Start", exact=True).click()
            page.wait_for_url("**/app/runs/*")

            yes = page.locator(".approve-actions .btn-approve")
            expect(yes).to_be_visible(timeout=30_000)  # the OK for the first step
            yes.click()
            expect(page.locator("#message-input")).to_be_focused()

            question_card = page.locator(".question-card")
            deadline = time.monotonic() + 30
            while not question_card.count() and time.monotonic() < deadline:
                if yes.count() and yes.is_enabled():
                    yes.click()
                page.wait_for_timeout(200)
            expect(page.locator("#ask-title")).to_have_text(question)

            control = page.locator("#control-btn")
            control.click()
            expect(control).to_have_text("Hand back", timeout=15_000)
            expect(page.locator("#status-pill")).to_have_text("Your turn", timeout=15_000)
            control.click()
            expect(control).to_have_text("Take over", timeout=15_000)

            answer = page.locator("#ended-answer")
            deadline = time.monotonic() + 40
            while not answer.is_visible() and time.monotonic() < deadline:
                if yes.count() and yes.is_enabled():
                    yes.click()
                page.wait_for_timeout(200)
            expect(answer).to_have_text(ANSWER)
            expect(page.locator("#status-pill")).to_have_text("Finished")
            expect(page.locator("#message-input")).to_have_attribute("placeholder", "What should I do next?")
            assert problems == []
        finally:
            browser.close()
