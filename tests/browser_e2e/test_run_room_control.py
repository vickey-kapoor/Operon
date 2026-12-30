"""Take control and hand back in the Run room page (KAN-392), in a real Chromium against the real API
and a scripted model ($0).

A run in "ask" mode pauses before its second action. The test presses Control, clicks the fixture
site's button C through the live image (the page maps the click to the screenshot's own pixels), types,
sends a chord and scrolls, then presses Hand back and sees the run go on and finish. The site's own
state shows what reached the run's browser, and the page never sends input while the agent drives.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import pytest

from .harness import call, say
from .run_room_server import KEY, open_options, serve_run_room
from .site import BOX, VIEWPORT, grid_point


def _box_center_on_image(page, name: str) -> tuple[float, float]:
    """The page position of a fixture box, found from the displayed (letterboxed) live image.

    A frame that is still loading reports size 0, so this reads the size in the same look that finds one loaded.
    """
    geo = page.wait_for_function(
        """() => { const i = document.getElementById('live-img'); const r = i.getBoundingClientRect();
        return i.naturalWidth && i.naturalHeight && r.width && r.height &&
          {l: r.left, t: r.top, w: r.width, h: r.height, nw: i.naturalWidth, nh: i.naturalHeight}; }"""
    ).json_value()
    scale = min(geo["w"] / geo["nw"], geo["h"] / geo["nh"])
    off_x = (geo["w"] - geo["nw"] * scale) / 2
    off_y = (geo["h"] - geo["nh"] * scale) / 2
    x, y, w, h = BOX[name]
    return (geo["l"] + off_x + (x + w / 2) / VIEWPORT[0] * geo["nw"] * scale,
            geo["t"] + off_y + (y + h / 2) / VIEWPORT[1] * geo["nh"] * scale)


def test_take_control_click_and_hand_back(tmp_path: Path, site, app, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright.sync_api import expect, sync_playwright

    script = [call("navigate", url=site.url("/t/buttons")), call("click_at", **grid_point("btn_bravo")),
              say("The task is complete.")]
    with serve_run_room(tmp_path, monkeypatch, script) as (url, model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_context(viewport={"width": 1280, "height": 800}).new_page()
            problems: list[str] = []
            page.on("console", lambda msg: problems.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: problems.append(str(exc)))
            inputs: list[str] = []
            page.on("request", lambda req: inputs.append(req.post_data or "") if req.url.endswith("/input") else None)

            page.goto(f"{url}/app#key={KEY}")
            page.fill("#task-input", "Click the button labelled C")
            open_options(page)
            page.select_option("#mode-select", "ask")
            page.get_by_role("button", name="Start", exact=True).click()
            page.wait_for_url("**/app/runs/*")

            # The first action (navigate) waits for approval; approve it so the browser has a page.
            card = page.locator(".approve-card")
            expect(card).to_be_visible(timeout=30_000)
            card.get_by_role("button", name=re.compile("^Yes")).click()
            deadline = time.monotonic() + 30
            while model.turns < 2 and time.monotonic() < deadline:  # the model has planned its click
                page.wait_for_timeout(100)
            assert model.turns == 2
            expect(card).to_be_visible(timeout=30_000)
            expect(page.locator("#status-pill")).to_have_text("Needs you", timeout=30_000)
            img = page.locator("#live-img")
            expect(img).to_be_visible(timeout=30_000)
            control = page.locator("#control-btn")
            expect(control).to_have_text("Take over")
            expect(page.locator("#control-banner")).to_be_hidden()

            # Not in control: a click on the picture sends nothing.
            img.click(position={"x": 20, "y": 20})
            assert inputs == []

            # Control: the banner says so, and the capture field takes the focus.
            control.click()
            expect(control).to_have_text("Hand back", timeout=15_000)
            expect(page.locator("#control-banner")).to_contain_text("You're in control")
            expect(page.locator("#status-pill")).to_have_text("Your turn", timeout=15_000)
            expect(page.locator("#live-keys")).to_be_focused()

            # A click on the picture reaches the run's own browser: the fixture site saw button C.
            x, y = _box_center_on_image(page, "btn_charlie")
            page.mouse.click(x, y)
            deadline = time.monotonic() + 15
            while app.state()["picks"] != ["C"] and time.monotonic() < deadline:
                page.wait_for_timeout(100)
            assert app.state()["picks"] == ["C"]

            # Keys and the wheel go through the same path; the server's answer is shown, never hidden.
            page.locator("#live-keys").focus()
            page.keyboard.type("hi")
            page.keyboard.press("Enter")
            page.keyboard.press("Control+a")
            page.mouse.move(x, y)
            page.mouse.wheel(0, 200)
            deadline = time.monotonic() + 15
            while len(inputs) < 6 and time.monotonic() < deadline:
                page.wait_for_timeout(100)  # lets the page's own timers and Playwright's events run
            sent = " ".join(inputs)
            assert '"input_type":"type"' in sent and '"text":"h"' in sent
            assert '"key":"Enter"' in sent and '"key":"ctrl+a"' in sent and '"input_type":"scroll"' in sent
            expect(page.locator("#control-error")).to_have_text("")

            # Hand back (it drops the pending ask): the button and banner go back, and the run goes on to its end.
            control.click()
            expect(control).to_have_text("Take over", timeout=15_000)
            expect(page.locator("#control-banner")).to_be_hidden()
            sent_before = len(inputs)
            deadline = time.monotonic() + 40
            while page.locator("#status-pill").inner_text() != "Finished" and time.monotonic() < deadline:
                if page.locator(".approve-card").is_visible():  # the run may ask again for its own click
                    page.locator(".approve-card").get_by_role("button", name=re.compile("^Yes")).click()
                page.wait_for_timeout(300)
            expect(page.locator("#status-pill")).to_have_text("Finished")
            expect(control).to_be_hidden()
            assert len(inputs) == sent_before
            assert problems == []
        finally:
            browser.close()


def _reach_the_second_pause(page, url: str, model) -> None:
    """Start an ask-mode run, approve the first action and wait at the second one."""
    from playwright.sync_api import expect

    page.goto(f"{url}/app#key={KEY}")
    page.fill("#task-input", "Click the button labelled C")
    open_options(page)
    page.select_option("#mode-select", "ask")
    page.get_by_role("button", name="Start", exact=True).click()
    page.wait_for_url("**/app/runs/*")
    card = page.locator(".approve-card")
    expect(card).to_be_visible(timeout=30_000)
    card.get_by_role("button", name=re.compile("^Yes")).click()
    deadline = time.monotonic() + 30
    while model.turns < 2 and time.monotonic() < deadline:
        page.wait_for_timeout(100)
    expect(page.locator("#status-pill")).to_have_text("Needs you", timeout=30_000)
    expect(page.locator("#live-img")).to_be_visible(timeout=30_000)


def _patch_status(page, fields: dict) -> None:
    """Make the run's status read say something else (a desktop run, a run that lost the live view)."""
    import json

    def patch(route):
        if route.request.method != "GET" or route.request.url.rsplit("/", 1)[-1] in {"report", "steps"}:
            return route.continue_()
        response = route.fetch()
        try:
            body = response.json()
        except ValueError:
            return route.fulfill(response=response)
        if isinstance(body, dict) and "in_takeover" in body:
            body.update(fields)
        return route.fulfill(response=response, body=json.dumps(body))

    page.route("**/app/api/runs/*", patch)


def _control_session(tmp_path, site, monkeypatch, patch, body):
    from playwright.sync_api import expect, sync_playwright

    script = [call("navigate", url=site.url("/t/buttons")), call("click_at", **grid_point("btn_bravo")),
              say("The task is complete.")]
    with serve_run_room(tmp_path, monkeypatch, script) as (url, model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_context(viewport={"width": 1280, "height": 800}).new_page()
            inputs: list[str] = []
            page.on("request", lambda req: inputs.append(req.post_data or "") if req.url.endswith("/input") else None)
            _reach_the_second_pause(page, url, model)
            if patch is not None:
                _patch_status(page, patch)
            page.locator("#control-btn").click()
            expect(page.locator("#control-btn")).to_have_text("Hand back", timeout=15_000)
            body(page, url, model, inputs)
        finally:
            browser.close()


def test_a_click_and_a_scroll_made_while_the_next_frame_loads_are_sent(
        tmp_path: Path, site, app, monkeypatch: pytest.MonkeyPatch) -> None:
    """KAN-431: Chromium reports size 0 for a frame that is still loading; the page dropped input made then."""
    def body(page, url, model, inputs):
        x, y = _box_center_on_image(page, "btn_charlie")
        for kind, made in (("click", "new MouseEvent('click', {detail: 1, ...at})"),
                           ("scroll", "new WheelEvent('wheel', {deltaY: 200, ...at})")):
            size = page.evaluate(
                """async ([x, y]) => {
                const i = document.getElementById('live-img');
                const c = document.createElement('canvas'); c.width = i.naturalWidth || 1000; c.height = i.naturalHeight || 800;
                const blob = await new Promise((done) => c.toBlob(done, 'image/jpeg'));
                i.src = URL.createObjectURL(blob);  // what the page does for each live frame
                await null;  // the image drops the old frame's size here, before the new one has loaded
                const size = i.naturalWidth;
                const at = {clientX: x, clientY: y, bubbles: true, cancelable: true};
                i.dispatchEvent(MADE);
                return size; }""".replace("MADE", made), [x, y])
            assert size == 0  # the moment this test is about
            deadline = time.monotonic() + 15
            while f'"input_type":"{kind}"' not in " ".join(inputs) and time.monotonic() < deadline:
                page.wait_for_timeout(100)
            assert f'"input_type":"{kind}"' in " ".join(inputs)
        deadline = time.monotonic() + 15
        while app.state()["picks"] != ["C"] and time.monotonic() < deadline:
            page.wait_for_timeout(100)
        assert app.state()["picks"] == ["C"]

    _control_session(tmp_path, site, monkeypatch, None, body)


def test_a_desktop_run_with_a_live_view_takes_input(tmp_path: Path, site, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright.sync_api import expect

    def body(page, url, model, inputs):
        expect(page.locator("#control-hint")).to_contain_text("Click and type in the picture", timeout=15_000)
        page.locator("#live-img").click(position={"x": 100, "y": 100})
        deadline = time.monotonic() + 15
        while not inputs and time.monotonic() < deadline:
            page.wait_for_timeout(100)
        assert inputs and '"input_type":"click"' in inputs[0]

    _control_session(tmp_path, site, monkeypatch, {"environment": "desktop", "live_view": True}, body)


def test_without_a_live_view_a_click_sends_nothing(tmp_path: Path, site, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright.sync_api import expect

    def body(page, url, model, inputs):
        expect(page.locator("#control-hint")).to_contain_text("cannot be sent from here", timeout=15_000)
        page.locator("#live-img").click(position={"x": 100, "y": 100})
        page.keyboard.type("x")
        page.wait_for_timeout(600)
        assert inputs == []

    _control_session(tmp_path, site, monkeypatch, {"live_view": False}, body)


def test_a_desktop_run_without_a_live_view_says_to_use_your_own_mouse(
        tmp_path: Path, site, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright.sync_api import expect

    def body(page, url, model, inputs):
        expect(page.locator("#control-hint")).to_contain_text("own mouse and keyboard", timeout=15_000)

    _control_session(tmp_path, site, monkeypatch, {"environment": "desktop", "live_view": False}, body)


def test_hand_back_with_a_note_from_the_composer(tmp_path: Path, site, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright.sync_api import expect

    def body(page, url, model, inputs):
        handbacks: list[str] = []
        page.on("request", lambda req: handbacks.append(req.post_data or "") if req.url.endswith("/handback") else None)
        expect(page.locator("#message-input")).to_have_attribute("placeholder", "Tell me what you did")
        page.fill("#message-input", "use the third button")
        page.locator("#message-send").click()
        expect(page.locator("#control-btn")).to_have_text("Take over", timeout=15_000)
        assert handbacks == ['{"note":"use the third button"}']
        expect(page.locator("#message-input")).not_to_have_attribute("placeholder", "Tell me what you did")
        deadline = time.monotonic() + 40
        while not any("use the third button" in r for r in model.requests[2:]) and time.monotonic() < deadline:
            if page.locator(".approve-card").is_visible():
                page.locator(".approve-card").get_by_role("button", name=re.compile("^Yes")).click()
            page.wait_for_timeout(300)
        assert any("use the third button" in r for r in model.requests[2:])

    _control_session(tmp_path, site, monkeypatch, None, body)


def test_the_hand_back_button_sends_the_composer_text_as_its_note(
        tmp_path: Path, site, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright.sync_api import expect

    def body(page, url, model, inputs):
        handbacks: list[str] = []
        page.on("request", lambda req: handbacks.append(req.post_data or "") if req.url.endswith("/handback") else None)
        page.fill("#message-input", "go on")
        page.locator("#control-btn").click()
        expect(page.locator("#control-btn")).to_have_text("Take over", timeout=15_000)
        assert handbacks == ['{"note":"go on"}']

    _control_session(tmp_path, site, monkeypatch, None, body)


def test_an_altgr_character_is_typed_not_sent_as_a_chord(tmp_path: Path, site, monkeypatch: pytest.MonkeyPatch) -> None:
    def body(page, url, model, inputs):
        page.evaluate(
            """() => { const i = document.getElementById('live-keys'); i.focus();
            i.dispatchEvent(new KeyboardEvent('keydown', {key: '@', ctrlKey: true, altKey: true, bubbles: true, cancelable: true})); }"""
        )
        deadline = time.monotonic() + 15
        while not inputs and time.monotonic() < deadline:
            page.wait_for_timeout(100)
        assert inputs == ['{"input_type":"type","text":"@"}'] or (
            len(inputs) == 1 and '"input_type":"type"' in inputs[0] and '"text":"@"' in inputs[0])

    _control_session(tmp_path, site, monkeypatch, None, body)
