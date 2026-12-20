"""Take control and hand back in the Run room page (KAN-392), in a real Chromium against the real API
and a scripted model ($0).

A run in "ask" mode pauses before its second action. The test presses Control, clicks the fixture
site's button C through the live image (the page maps the click to the screenshot's own pixels), types,
sends a chord and scrolls, then presses Hand back and sees the run go on and finish. The site's own
state shows what reached the run's browser, and the page never sends input while the agent drives.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from .harness import call, say
from .run_room_server import KEY, serve_run_room
from .site import BOX, VIEWPORT, grid_point


def _box_center_on_image(page, name: str) -> tuple[float, float]:
    """The page position of a fixture box, found from the displayed (letterboxed) live image."""
    geo = page.evaluate(
        """() => { const i = document.getElementById('live-img'); const r = i.getBoundingClientRect();
        return {l: r.left, t: r.top, w: r.width, h: r.height, nw: i.naturalWidth, nh: i.naturalHeight}; }"""
    )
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
            page.select_option("#mode-select", "ask")
            page.get_by_role("button", name="Send").click()
            page.wait_for_url("**/app/runs/*")

            # The first action (navigate) waits for approval; approve it so the browser has a page.
            card = page.locator(".approve-card")
            expect(card).to_be_visible(timeout=30_000)
            card.get_by_role("button", name="Approve").click()
            deadline = time.monotonic() + 30
            while model.turns < 2 and time.monotonic() < deadline:  # the model has planned its click
                page.wait_for_timeout(100)
            assert model.turns == 2
            expect(card).to_be_visible(timeout=30_000)
            expect(page.locator("#status-pill")).to_have_text("Waiting for you", timeout=30_000)
            img = page.locator("#live-img")
            expect(img).to_be_visible(timeout=30_000)
            control = page.locator("#control-btn")
            expect(control).to_have_text("Control")
            expect(page.locator("#control-banner")).to_be_hidden()

            # Not in control: a click on the picture sends nothing.
            img.click(position={"x": 20, "y": 20})
            assert inputs == []

            # Control: the banner says so, and the picture takes the focus.
            control.click()
            expect(control).to_have_text("Hand back", timeout=15_000)
            expect(page.locator("#control-banner")).to_contain_text("You have control")
            expect(page.locator("#status-pill")).to_have_text("You have control", timeout=15_000)
            expect(img).to_be_focused()

            # A click on the picture reaches the run's own browser: the fixture site saw button C.
            x, y = _box_center_on_image(page, "btn_charlie")
            page.mouse.click(x, y)
            deadline = time.monotonic() + 15
            while app.state()["picks"] != ["C"] and time.monotonic() < deadline:
                page.wait_for_timeout(100)
            assert app.state()["picks"] == ["C"]

            # Keys and the wheel go through the same path; the server's answer is shown, never hidden.
            img.focus()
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
            expect(control).to_have_text("Control", timeout=15_000)
            expect(page.locator("#control-banner")).to_be_hidden()
            sent_before = len(inputs)
            deadline = time.monotonic() + 40
            while page.locator("#status-pill").inner_text() != "Model says done" and time.monotonic() < deadline:
                if page.locator(".approve-card").count():  # the run may ask again for its own click
                    page.locator(".approve-card").get_by_role("button", name="Approve").click()
                page.wait_for_timeout(300)
            expect(page.locator("#status-pill")).to_have_text("Model says done")
            expect(control).to_be_hidden()
            assert len(inputs) == sent_before
            assert problems == []
        finally:
            browser.close()
