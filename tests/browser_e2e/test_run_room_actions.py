"""Approve, steer and stop in the Run room page (KAN-391), in a real Chromium against the real API
and a scripted model ($0).

A run in "ask" mode pauses before each action. The test approves the first pause on the page, sends
a steering message while the run waits at the second, approves that, checks the model's next request
carried the message, and presses Stop.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import pytest

from operon.api.runtime_config import browser_mode_config

from .harness import call, say
from .run_room_server import KEY, fits, open_options, serve_run_room
from .site import grid_point

NOTE = "prefer the second button please"


def test_approve_a_risky_step_steer_the_run_and_stop_it(tmp_path: Path, site, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright.sync_api import expect, sync_playwright

    script = [call("navigate", url=site.url("/t/buttons")), call("click_at", **grid_point("btn_bravo")),
              call("click_at", **grid_point("btn_charlie")), say("The task is complete.")]
    with serve_run_room(tmp_path, monkeypatch, script) as (url, model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_context(viewport={"width": 1280, "height": 800}).new_page()
            problems: list[str] = []
            page.on("console", lambda msg: problems.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: problems.append(str(exc)))
            hold: list[float] = []

            def status_read(route):  # lets the grey "You approved" line be seen before the next poll
                if hold and route.request.method == "GET":
                    time.sleep(hold.pop())
                route.continue_()

            page.route("**/app/api/runs/*", status_read)

            page.goto(f"{url}/app#key={KEY}")
            page.fill("#task-input", "Click the button labelled B")
            open_options(page)
            page.select_option("#mode-select", "ask")
            page.get_by_role("button", name="Start", exact=True).click()
            page.wait_for_url("**/app/runs/*")

            # 1. The first action waits for approval: the card asks and says why, with Yes and No.
            card = page.locator(".approve-card")
            expect(card).to_be_visible(timeout=30_000)
            # Built from the server's own words for the held action, not the page's fallback.
            expect(page.locator("#ask-title")).to_have_text("Can I open 127.0.0.1?")
            expect(card.get_by_role("button", name="Yes, open it")).to_be_visible()
            expect(card.locator(".approve-why")).to_contain_text("Approval needed")
            expect(page.locator("#status-pill")).to_have_text("Needs you")
            expect(page.get_by_placeholder("No, do this instead\u2026")).to_be_visible()
            assert model.turns == 1  # the model has planned the first action, nothing has run yet
            page.fill("#message-input", "a-very-long-word-with-no-break-at-all/" * 6)
            fits(page, "approval")
            page.fill("#message-input", "")  # words typed for a No are never sent as anything else

            hold.append(1.5)
            card.get_by_role("button", name=re.compile("^Yes")).click()
            expect(page.locator(".answered-line")).to_have_text("You approved. Continuing\u2026")

            # 2. The run goes on and pauses at the next action. Say no, and say what to do instead.
            expect(page.locator(".approve-card")).to_be_visible(timeout=30_000)
            expect(page.locator(".answered-line")).to_have_count(0)
            expect(page.locator("#ask-title")).to_have_text("Can I click on the page?")
            page.locator("#history-btn").click()
            page.locator("#settings-btn").click()
            expect(page.locator("#model-line")).to_contain_text(browser_mode_config().primary_model)
            page.locator("#settings-close").click()
            turns_before = model.turns
            page.fill("#message-input", NOTE)
            hold.append(1.5)  # so the grey line is seen before the next card
            page.press("#message-input", "Enter")
            expect(page.locator(".answered-line")).to_have_text("You said no. Continuing\u2026")
            expect(page.locator("#message-input")).to_have_value("")

            # 3. The next step carries the note to the model; the model's own action is untouched.
            expect(page.locator(".approve-card")).to_be_visible(timeout=30_000)
            deadline = time.monotonic() + 20
            while model.turns <= turns_before and time.monotonic() < deadline:
                time.sleep(0.1)
            assert model.turns > turns_before
            assert any(NOTE in request for request in model.requests[turns_before:])
            assert not any(NOTE in request for request in model.requests[:turns_before])
            assert [s["function_call"]["name"] for s in model.served[:3]] == ["navigate", "click_at", "click_at"]

            # 4. Stop ends the run and the composer takes a follow-up task (KAN-554).
            page.locator("#stop-run").click()
            page.get_by_role("button", name="Stop task", exact=True).click()
            expect(page.locator("#status-pill")).to_have_text("Stopped", timeout=20_000)
            expect(page.locator("#message-input")).to_be_enabled()
            expect(page.locator("#message-input")).to_have_attribute("placeholder", "What should I do next?")
            expect(page.locator("#message-input")).to_have_value("")
            expect(page.locator("#follow-hint")).to_contain_text("Starts a new task right away.")
            expect(page.locator(".approve-card")).to_have_count(0)
            assert problems == []
        finally:
            browser.close()


def test_a_late_poll_does_not_draw_the_answered_card_again(tmp_path: Path, site, monkeypatch: pytest.MonkeyPatch) -> None:
    """A status read already in flight when Approve is clicked still says "waiting". The page must keep
    "You approved" and not bring the old card back (it did, and a second click then hit a card that was
    already answered, so the real next card never got its approval)."""
    from playwright.sync_api import expect, sync_playwright

    script = [call("navigate", url=site.url("/t/buttons")), call("click_at", **grid_point("btn_bravo")),
              call("click_at", **grid_point("btn_charlie")), say("The task is complete.")]
    with serve_run_room(tmp_path, monkeypatch, script) as (url, model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_context(viewport={"width": 1280, "height": 800}).new_page()
            last_waiting: list[str] = []
            replay: list[bool] = []
            served: list[bool] = []
            held: list = []
            holding = [True]

            def approve(route):
                response = route.fetch()
                replay.append(True)  # the server has taken the answer, the page has not heard yet
                route.fulfill(response=response)

            def status_read(route):
                if route.request.method != "GET":
                    route.continue_()
                    return
                if replay and last_waiting:
                    replay.clear()
                    served.append(True)
                    route.fulfill(status=200, content_type="application/json", body=last_waiting[0])
                    return
                if served and holding:  # no newer read until the page has been checked against the old one
                    held.append(route)
                    return
                response = route.fetch()
                body = response.text()
                if '"waiting_for_user"' in body:
                    last_waiting[:] = [body]
                route.fulfill(response=response, body=body)

            page.route("**/app/api/runs/*", status_read)
            page.route("**/app/api/runs/*/approve", approve)
            page.goto(f"{url}/app#key={KEY}")
            page.fill("#task-input", "Click the button labelled B")
            open_options(page)
            page.select_option("#mode-select", "ask")
            page.get_by_role("button", name="Start", exact=True).click()
            page.wait_for_url("**/app/runs/*")
            card = page.locator(".approve-card")
            expect(card).to_be_visible(timeout=30_000)
            card.get_by_role("button", name=re.compile("^Yes")).click()
            expect(page.locator(".answered-line")).to_have_text("You approved. Continuing\u2026")
            deadline = time.monotonic() + 20  # the page asks on its own time, maybe after the line shows
            while not served and time.monotonic() < deadline:
                page.wait_for_timeout(50)
            assert served  # the stale read was served
            page.wait_for_timeout(300)
            expect(page.locator(".approve-card")).to_have_count(0)
            expect(page.locator(".answered-line")).to_have_count(1)
            expect(page.locator("#ask-title")).to_have_count(0)  # the old question is gone
            holding.clear()
            for route in held:
                route.continue_()
            expect(page.locator(".approve-card")).to_be_visible(timeout=30_000)  # the real next pause
        finally:
            browser.close()


def _stub(waiting: dict | None) -> dict:
    """A run status as the server sends it, waiting for the person or still working."""
    return {"run_id": "stub-1", "intent": "Send the figures", "environment": "browser", "live_view": False,
            "status": "waiting_for_user" if waiting else "running", "state": "needs_you" if waiting else "working",
            "state_label": "Needs you" if waiting else "Working", "over": False, "done": False, "step_count": 2,
            "waiting": waiting, "recent_steps": [],
            "plan": {"steps": [{"text": f"Plan step number {n}", "status": ""} for n in range(20)]}}


LONG_WORD = "a-very-long-word-with-no-break-at-all_" * 4
CARDS = {
    "question": {"kind": "question", "question": "q1", "reason": f"Which one?\n{LONG_WORD}"},
    "blocked": {"kind": "approval", "question": "q2", "verdict": "deny", "category": "payment",
                "action": {"do": f"press {LONG_WORD}", "yes": "press it", "named": True},
                "reason": f"Blocked by policy: {LONG_WORD}"},
}


@pytest.mark.parametrize("card", list(CARDS))
@pytest.mark.parametrize("covered_by", ["nothing", "list", "settings"])
def test_a_new_card_brings_its_question_into_view_on_a_phone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, card: str, covered_by: str
) -> None:
    """The card's title holds the question: with the page scrolled to the bottom, the new card must bring it back.
    Also: the question and blocked cards do not scroll sideways."""
    from playwright.sync_api import expect, sync_playwright

    with serve_run_room(tmp_path, monkeypatch, []) as (url, _model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_context(viewport={"width": 360, "height": 740}).new_page()
            waiting: list[dict] = []
            page.route("**/app/api/runs/stub-1",
                       lambda route: route.fulfill(json=_stub(waiting[0] if waiting else None)))
            page.goto(f"{url}/app/runs/stub-1#key={KEY}")
            expect(page.locator("#plan-box")).to_contain_text("Plan step number 19")
            page.locator("#plan-count").click()  # the open plan makes the page long enough to scroll
            page.evaluate("document.getElementById('main').scrollTop = 100000")
            expect(page.locator("#run-title")).not_to_be_in_viewport()

            if covered_by != "nothing":  # the run is not shown while the card arrives
                page.locator("#sidebar-toggle").click()
            if covered_by == "settings":
                page.locator("#settings-btn").click()
            waiting.append(CARDS[card])
            expect(page.locator(".approve-card")).to_be_attached(timeout=10_000)
            if covered_by != "nothing":
                page.wait_for_timeout(300)  # the deferred scroll has run, and could not scroll
                page.locator("#settings-close" if covered_by == "settings" else "#sidebar-toggle").click()
            expect(page.locator(".approve-card")).to_be_visible()
            expect(page.locator("#ask-title")).to_be_in_viewport(ratio=1)
            fits(page, card)
        finally:
            browser.close()
