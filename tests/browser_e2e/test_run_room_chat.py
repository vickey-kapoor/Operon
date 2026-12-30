"""KAN-628: the task page as a chat, in a real Chromium against the real API and a scripted model ($0):
what a wide window holds with a long task, a phone, the keyboard, and one walk from Home to the answer.
"""

from __future__ import annotations

import base64
import time
from pathlib import Path

import pytest

from .harness import call, say
from .run_room_server import KEY, open_options, press_yes, serve_run_room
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


def _open_stub(page, url: str, run: dict) -> None:
    page.route("**/app/api/runs/stub-1", lambda route: route.fulfill(json=run))
    page.route("**/app/shot-stub/*", lambda route: route.fulfill(body=PIXEL, content_type="image/png"))
    page.goto(f"{url}/app/runs/stub-1#key={KEY}")


def _open_long_run(page, url: str) -> None:
    from playwright.sync_api import expect

    _open_stub(page, url, _long_run())
    expect(page.locator("#steps .step-row")).to_have_count(50, timeout=15_000)


def _footer_is_under_the_message_box(page) -> None:
    assert page.evaluate("""() => { const box = (s) => document.querySelector(s).getBoundingClientRect();
        const foot = box('.footer'), chat = box('.chat'), composer = box('#composer'), screen = box('.screen');
        return foot.left >= chat.left - 1 && foot.right <= chat.right + 1 && foot.top >= composer.bottom - 1
          && foot.bottom <= window.innerHeight && Math.abs(window.innerHeight - screen.bottom - 12) <= 1; }""")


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
            _footer_is_under_the_message_box(page)
            row = page.locator("#steps .step-button").last
            assert row.bounding_box()["height"] == 36
            assert row.evaluate("e => getComputedStyle(e.parentNode).fontSize") == "16px"
        finally:
            browser.close()


def test_a_plan_that_waits_shows_no_screen_and_its_box_stays_above_the_buttons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from playwright.sync_api import expect, sync_playwright

    run = dict(_long_run(), status="waiting_for_user", state="needs_you", state_label="Needs you", step_count=0,
               recent_steps=[], waiting={"kind": "plan", "question": "q1", "reason": "Check the plan first."})
    with serve_run_room(tmp_path, monkeypatch, []) as (url, _model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_context(viewport={"width": 1366, "height": 700}).new_page()
            _open_stub(page, url, run)
            expect(page.locator("#live-note")).to_have_text("The screen shows here once Operon starts.")
            assert page.locator("#stage").evaluate(
                "e => [getComputedStyle(e).borderTopStyle, getComputedStyle(e).boxShadow]") == ["dashed", "none"]
            page.get_by_role("button", name="Change").click()
            box, start = page.locator("#plan-edit"), page.get_by_role("button", name="Start", exact=True)
            expect(start).to_be_in_viewport(ratio=1)
            expect(box).to_be_in_viewport(ratio=1)
            assert box.bounding_box()["y"] + box.bounding_box()["height"] <= start.bounding_box()["y"]
            assert box.evaluate("e => e.scrollHeight > e.clientHeight")  # 20 lines scroll inside the box
        finally:
            browser.close()


def test_an_ended_task_opens_at_its_top_with_the_follow_up_hint_in_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from playwright.sync_api import expect, sync_playwright

    run = _long_run()
    run["recent_steps"][1].update(ok=False, label="Tried to click (10, 10)")
    run.update(status="failed", state="couldnt_finish", state_label="Couldn't finish", over=True, done=True,
               state_note={"title": "Operon reached its step limit", "text": "Try again with a smaller task."})
    with serve_run_room(tmp_path, monkeypatch, []) as (url, _model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_context(viewport={"width": 1366, "height": 700}).new_page()
            _open_stub(page, url, run)
            for part in ("#run-title", "#steps-fold", "#ended", "#message-input", "#follow-hint", ".footer"):
                expect(page.locator(part)).to_be_in_viewport(ratio=1)
            _footer_is_under_the_message_box(page)
            page.locator("#steps-fold").click()
            colour = "e => getComputedStyle(e).color"
            rows = page.locator("#steps .step-row")
            assert rows.nth(1).locator(".step-label").evaluate(colour) == rows.nth(0).locator(".step-label").evaluate(colour)
            assert rows.nth(1).locator(".step-mark").evaluate(colour) == "rgb(179, 38, 30)"
            rows.nth(1).locator(".step-button").click()
            back, frame = page.locator("#live-back"), page.locator("#stage").bounding_box()
            expect(back).to_have_css("background-color", "rgb(13, 13, 13)")
            at = back.bounding_box()
            assert abs(frame["x"] + frame["width"] - at["x"] - at["width"] - 10) <= 2
            assert abs(frame["y"] + frame["height"] - at["y"] - at["height"] - 10) <= 2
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


def test_on_a_phone_the_report_is_brought_into_sight_on_each_press(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from playwright.sync_api import expect, sync_playwright

    run = _long_run()
    run.update(status="succeeded", state="finished", state_label="Finished", over=True, done=True,
               state_note={"title": "Finished", "text": "Nothing double-checked it."})
    report = {"run_id": "stub-1", "state": "finished", "cost_usd": 0.04,
              "summary_card": {"done": ["Read the rows"], "values": [], "checked": [], "could_not": [], "final_answer": ""}}
    with serve_run_room(tmp_path, monkeypatch, []) as (url, _model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_context(viewport={"width": 360, "height": 740}).new_page()
            page.route("**/app/api/runs/stub-1/report", lambda route: route.fulfill(json=report))
            _open_stub(page, url, run)
            button = page.locator("#report-btn")
            for _ in range(2):  # the first time, and again after it was hidden
                button.click()
                expect(page.locator("#report")).to_be_in_viewport()
                assert page.evaluate("document.getElementById('report').getBoundingClientRect().top") >= 0
                button.click()
                expect(page.locator("#report")).to_be_hidden()
                page.evaluate("document.getElementById('main').scrollTop = 0")
        finally:
            browser.close()


def test_a_refused_answer_does_not_take_the_keyboard_from_the_message_box(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from playwright.sync_api import expect, sync_playwright

    run = _long_run()
    run.update(status="waiting_for_user", state="needs_you", state_label="Needs you",
               waiting={"kind": "approval", "reason": "Why.", "question": "q1"})
    sent: list = []
    with serve_run_room(tmp_path, monkeypatch, []) as (url, _model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_context(viewport={"width": 1366, "height": 700}).new_page()
            page.on("dialog", lambda dialog: dialog.accept())
            page.route("**/app/api/runs/stub-1/approve", sent.append)  # held until answered below
            _open_stub(page, url, run)
            page.locator("#run-ask .btn-approve").press("Enter")
            box = page.locator("#message-input")
            expect(box).to_be_focused()
            box.press_sequentially("wait")
            deadline = time.monotonic() + 20
            while not sent and time.monotonic() < deadline:
                page.wait_for_timeout(50)
            assert sent, "Approve never reached the server"
            sent[0].fulfill(status=409, json={"detail": "The run moved on."})
            expect(page.locator("#run-ask .btn-approve")).to_be_enabled()
            expect(box).to_be_focused()
            box.press_sequentially(" no")
            expect(box).to_have_value("wait no")
            assert len(sent) == 1, "the space in the words pressed Yes again"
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
            for _ in range(4):  # and in the larger picture
                page.keyboard.press("Tab")
                assert page.evaluate("document.getElementById('large').contains(document.activeElement)")
            page.keyboard.press("Escape")
            expect(page.locator("#large")).to_be_hidden()
            expect(expand).to_be_focused()

            box = page.locator("#message-input")
            box.focus()  # one ring, around the whole box
            expect(box).to_have_css("outline-style", "none")
            expect(page.locator(".composer-row")).to_have_css("outline-style", "solid")
        finally:
            browser.close()


def test_closing_the_larger_picture_leaves_the_focus_where_the_person_put_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from playwright.sync_api import expect, sync_playwright

    with serve_run_room(tmp_path, monkeypatch, []) as (url, _model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_context(viewport={"width": 1366, "height": 700}).new_page()
            _open_long_run(page, url)
            page.locator("#expand").press("Enter")
            expect(page.locator("#large #stage")).to_be_visible()
            # The close event comes later than close(), so the focus moves in between every time.
            page.evaluate("""() => new Promise((done) => {
                const large = document.getElementById("large");
                large.addEventListener("close", () => done(), { once: true });
                large.close();
                document.getElementById("message-input").focus();
            })""")
            expect(page.locator("#frame #stage")).to_be_attached()
            expect(page.locator("#message-input")).to_be_focused()
        finally:
            browser.close()


def test_a_covered_yes_is_not_pressed(tmp_path: Path) -> None:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_page()
            page.set_content("""<section class="approve-card"><button class="btn-approve">Yes</button></section>
                <div id="over" style="position:fixed;inset:0"></div>
                <script>window.pressed = 0; document.querySelector("button").onclick = () => window.pressed++;</script>""")
            press_yes(page)
            assert page.evaluate("window.pressed") == 0
            page.evaluate("document.getElementById('over').remove()")
            press_yes(page)
            assert page.evaluate("window.pressed") == 1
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
                press_yes(page)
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
                press_yes(page)
                page.wait_for_timeout(200)
            expect(answer).to_have_text(ANSWER)
            expect(page.locator("#status-pill")).to_have_text("Finished")
            expect(page.locator("#message-input")).to_have_attribute("placeholder", "What should I do next?")
            assert problems == []
        finally:
            browser.close()


def test_a_question_is_answered_by_a_button_by_typing_or_skipped(
    tmp_path: Path, site, monkeypatch: pytest.MonkeyPatch
) -> None:
    from playwright.sync_api import expect, sync_playwright

    monkeypatch.setenv("OPERON_ASK_USER", "on")
    offers = [("Which account by mouse?", ["Work one", "Home one"]), ("Which by keyboard?", ["First", "Second"]),
              ("Which by typing?", ["Red", "Blue"]), ("Which to skip?", ["Now", "Later"])]
    asks = [call("ask_user", question=question, choices=choices) for question, choices in offers]
    # It opens a page first: a task that only talks ends as "took no action", not with its answer.
    script = [call("navigate", url=site.url("/t/buttons")), *asks, say(ANSWER)]
    with serve_run_room(tmp_path, monkeypatch, script) as (url, model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_context(viewport={"width": 1366, "height": 700}).new_page()
            problems: list[str] = []
            page.on("pageerror", lambda exc: problems.append(str(exc)))
            page.goto(f"{url}/app#key={KEY}")
            page.fill("#task-input", "Ask me before you go on")
            page.get_by_role("button", name="Start", exact=True).click()
            page.wait_for_url("**/app/runs/*")
            card, title = page.locator(".question-card"), page.locator("#ask-title")
            said = page.locator(".said .said-text")

            expect(title).to_have_text(offers[0][0], timeout=30_000)
            card.get_by_role("button", name="Home one", exact=True).click()
            expect(said.last).to_have_text("Home one")

            expect(title).to_have_text(offers[1][0], timeout=30_000)
            second = card.get_by_role("button", name="Second", exact=True)
            second.focus()
            second.press("Enter")
            expect(said.last).to_have_text("Second")

            expect(title).to_have_text(offers[2][0], timeout=30_000)
            box = page.locator("#message-input")
            box.fill("Green, please")
            box.press("Enter")
            expect(said.last).to_have_text("Green, please")

            expect(title).to_have_text(offers[3][0], timeout=30_000)
            card.get_by_role("button", name="Skip", exact=True).click()

            expect(page.locator("#ended-answer")).to_have_text(ANSWER, timeout=30_000)
            told = model.requests[-1]
            assert all(words in told for words in ("Home one", "Second", "Green, please", "without answering"))
            assert problems == []
        finally:
            browser.close()


def test_many_choices_do_not_cover_the_question_on_a_short_window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright.sync_api import expect, sync_playwright

    choices = ["Small", "Medium, as in your last order here", "Large", "W" * 40]
    run = {**_long_run(), "status": "waiting_for_user", "state": "needs_you", "state_label": "Needs you",
           "recent_steps": [], "plan": None,
           "waiting": {"kind": "question", "gate": None, "question": "q1", "choices": choices,
                       "reason": "Which size should I order?\nThe shop has all of these in stock today."}}
    with serve_run_room(tmp_path, monkeypatch, []) as (url, _model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_context(viewport={"width": 1366, "height": 620}).new_page()
            _open_stub(page, url, run)
            expect(page.locator(".question-card button")).to_have_count(5, timeout=15_000)
            assert page.evaluate("""() => [...document.querySelectorAll('.question-card :is(h2, p)')].every((e) => {
                const at = e.getBoundingClientRect();
                return e.contains(document.elementFromPoint(at.left + 5, at.top + 5)); })""")
            skip = page.locator(".question-card").get_by_role("button", name="Skip", exact=True)
            expect(skip).to_have_css("border-top-color", "rgba(0, 0, 0, 0)")  # words only, beside the choices
            expect(skip).to_have_css("color", "rgb(93, 93, 93)")
            assert skip.bounding_box()["height"] >= 44
            skip.focus()
            expect(skip).to_have_css("outline-style", "solid")
        finally:
            browser.close()
