"""Approve, steer and stop in the Run room page (KAN-391), in a real Chromium against the real API
and a scripted model ($0).

A run in "ask" mode pauses before each action. The test approves the first pause on the page, sends
a steering message while the run waits at the second, approves that, checks the model's next request
carried the message, and presses Stop.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from .harness import call, say
from .run_room_server import KEY, serve_run_room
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
            page.select_option("#mode-select", "ask")
            page.get_by_role("button", name="Send").click()
            page.wait_for_url("**/app/runs/*")

            # 1. The first action waits for approval: the card says what and why, with Approve and Decline.
            card = page.locator(".approve-card")
            expect(card).to_be_visible(timeout=30_000)
            expect(card.locator(".approve-title")).to_have_text("Operon wants to take a risky step")
            expect(card.locator(".approve-why")).to_contain_text("Approval needed")
            expect(page.locator("#status-pill")).to_have_text("Waiting for you")
            expect(page.get_by_placeholder("Type a message, or press Stop")).to_be_visible()
            assert model.turns == 1  # the model has planned the first action, nothing has run yet

            hold.append(1.5)
            card.get_by_role("button", name="Approve").click()
            expect(page.locator(".answered-line")).to_have_text("You approved. Continuing\u2026")

            # 2. The run goes on and pauses at the next action. Steer it while it waits.
            expect(page.locator(".approve-card")).to_be_visible(timeout=30_000)
            expect(page.locator(".answered-line")).to_have_count(0)
            page.fill("#message-input", NOTE)
            page.press("#message-input", "Enter")
            expect(page.locator("#message-note")).to_have_text("Sent. Operon will read it on its next step.")
            assert page.input_value("#message-input") == ""
            turns_before = model.turns
            page.locator(".approve-card").get_by_role("button", name="Approve").click()

            # 3. The next step carries the note to the model; the model's own action is untouched.
            expect(page.locator(".approve-card")).to_be_visible(timeout=30_000)
            deadline = time.monotonic() + 20
            while model.turns <= turns_before and time.monotonic() < deadline:
                time.sleep(0.1)
            assert model.turns > turns_before
            assert any(NOTE in request for request in model.requests[turns_before:])
            assert not any(NOTE in request for request in model.requests[:turns_before])
            assert [s["function_call"]["name"] for s in model.served[:3]] == ["navigate", "click_at", "click_at"]

            # 4. Stop ends the run and the composer is switched off.
            page.once("dialog", lambda dialog: dialog.accept())
            page.locator("#composer-stop").click()
            expect(page.locator("#status-pill")).to_have_text("Stopped", timeout=20_000)
            expect(page.locator("#message-input")).to_be_disabled()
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

            def status_read(route):
                if route.request.method != "GET":
                    route.continue_()
                    return
                if replay and last_waiting:
                    replay.clear()
                    route.fulfill(status=200, content_type="application/json", body=last_waiting[0])
                    return
                response = route.fetch()
                body = response.text()
                if '"waiting_for_user"' in body:
                    last_waiting[:] = [body]
                route.fulfill(response=response, body=body)

            page.route("**/app/api/runs/*", status_read)
            page.goto(f"{url}/app#key={KEY}")
            page.fill("#task-input", "Click the button labelled B")
            page.select_option("#mode-select", "ask")
            page.get_by_role("button", name="Send").click()
            page.wait_for_url("**/app/runs/*")
            card = page.locator(".approve-card")
            expect(card).to_be_visible(timeout=30_000)
            replay.append(True)  # the first status read after the click is the old "waiting" one
            card.get_by_role("button", name="Approve").click()
            expect(page.locator(".answered-line")).to_have_text("You approved. Continuing\u2026")
            assert not replay  # the stale read was served
            page.wait_for_timeout(300)
            expect(page.locator(".approve-card")).to_have_count(0)
            expect(page.locator(".answered-line")).to_have_count(1)
            expect(page.locator(".approve-card")).to_be_visible(timeout=30_000)  # the real next pause
        finally:
            browser.close()


def wait_until(check, seconds: float = 30.0) -> None:  # the page's CSP forbids wait_for_function
    deadline = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.05)


_REORDER_POLLS = """
(() => {
  const realFetch = window.fetch.bind(window);
  const st = window.__reorder = { armed: false, last: null, held: null, release: null, stubbed: 0 };
  const json = (body) => new Response(JSON.stringify(body), { status: 200 });
  window.fetch = async (path, init) => {
    const isStatus = /\\/app\\/api\\/runs\\/[^/?]+$/.test(String(path)) && (!init || !init.method || init.method === "GET");
    if (!isStatus) return realFetch(path, init);
    if (!st.armed) {
      const res = await realFetch(path, init);
      const body = await res.json();
      if (body.status === "waiting_for_user") st.last = body;
      return json(body);
    }
    if (!st.held) {
      st.held = st.last;  // the first read after the answer: a slow one that still says "waiting", delivered late
      await new Promise((resolve) => { st.release = resolve; });
      return json(st.held);
    }
    st.stubbed += 1;  // every newer read says the run moved on, until the late one has landed
    return json({ ...st.held, status: "running", waiting: null, step_count: st.held.step_count + 1 });
  };
})();
"""


def test_a_slow_read_landing_after_a_newer_one_does_not_bring_the_answered_card_back(
    tmp_path: Path, site, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two status reads can overlap (the timer's, and the one an answer asks for), and a slow one can land after
    a newer one. Once the newer one showed the run moving on, the late "waiting" read drew the card the person
    had already answered; a click on it then hit a run that was not waiting yet, and the real next pause was
    never approved (the flaky failure of test_approve_a_risky_step_steer_the_run_and_stop_it, KAN-391)."""
    from playwright.sync_api import expect, sync_playwright

    script = [call("navigate", url=site.url("/t/buttons")), call("click_at", **grid_point("btn_bravo")),
              call("click_at", **grid_point("btn_charlie")), say("The task is complete.")]
    with serve_run_room(tmp_path, monkeypatch, script) as (url, model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_context(viewport={"width": 1280, "height": 800}).new_page()
            page.add_init_script(_REORDER_POLLS)
            page.goto(f"{url}/app#key={KEY}")
            page.fill("#task-input", "Click the button labelled B")
            page.select_option("#mode-select", "ask")
            page.get_by_role("button", name="Send").click()
            page.wait_for_url("**/app/runs/*")
            card = page.locator(".approve-card")
            expect(card).to_be_visible(timeout=30_000)
            page.evaluate("window.__reorder.armed = true")
            card.get_by_role("button", name="Approve").click()
            expect(page.locator(".answered-line")).to_have_text("You approved. Continuing\u2026")
            wait_until(lambda: page.evaluate("window.__reorder.held !== null && window.__reorder.stubbed > 0"))
            # A newer read (the one the answer asks for) says the run moved on: the answered line goes.
            expect(page.locator(".answered-line")).to_have_count(0)
            page.evaluate("window.__reorder.release()")  # now the old "waiting" read lands
            page.wait_for_timeout(500)
            expect(page.locator(".approve-card")).to_have_count(0)
            page.evaluate("window.__reorder.armed = false")
            expect(page.locator(".approve-card")).to_be_visible(timeout=30_000)  # the real next pause
        finally:
            browser.close()
