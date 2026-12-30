"""KAN-634: Operon gives up on a robot check and waits; the person takes over, ticks the box, hands back
and the run finishes. Real Chromium against the real API, scripted model ($0)."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from .harness import call, say
from .run_room_server import KEY, serve_run_room
from .test_run_room_control import _box_center_on_image


def _gave_up_mark(page) -> None:
    """The "Gave up" row has a neutral dot, never the green tick."""
    from playwright.sync_api import expect

    mark = page.locator(".step-row.gave-up .step-mark")
    expect(mark).to_have_text("\u00b7")
    expect(mark).to_have_css("color", "rgb(93, 93, 93)")


def test_give_up_take_over_tick_the_box_and_finish(tmp_path: Path, site, app, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright.sync_api import expect, sync_playwright

    monkeypatch.setenv("OPERON_WAIT_BEFORE_GIVING_UP", "on")
    script = [call("navigate", url=site.url("/t/robot")),
              call("give_up", reason="A robot check asks me to prove I am a person."),
              say("The task is complete.")]
    with serve_run_room(tmp_path, monkeypatch, script) as (url, model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_context(viewport={"width": 1440, "height": 900}, color_scheme="light").new_page()
            problems: list[str] = []
            page.on("console", lambda msg: problems.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: problems.append(str(exc)))

            page.goto(f"{url}/app#key={KEY}")
            page.fill("#task-input", "Read the page behind the robot check")
            page.get_by_role("button", name="Start", exact=True).click()
            page.wait_for_url("**/app/runs/*")

            card = page.locator(".gave-up-card")
            expect(card).to_be_visible(timeout=30_000)
            expect(card).to_contain_text("I can't go on.")
            expect(card).to_contain_text("A robot check asks me to prove I am a person.")
            expect(card).to_contain_text("If nobody helps, this task ends at ")
            expect(page.locator("#status-pill")).to_have_text("Needs you", timeout=30_000)
            expect(page.locator("#message-input")).to_have_attribute("placeholder", "Or tell Operon what to try")
            expect(page.locator("#live-img")).to_be_visible(timeout=30_000)
            assert model.turns == 2
            # One Take over, on the card; Stop stays under the picture.
            expect(page.get_by_role("button", name="Take over", exact=True)).to_have_count(1)
            expect(page.locator("#control-btn")).to_be_hidden()
            expect(page.locator("#stop-run")).to_be_visible()
            reason = page.get_by_text("A robot check asks me to prove I am a person.")
            expect(reason.locator("visible=true")).to_have_count(1)
            _gave_up_mark(page)

            card.get_by_role("button", name="Take over", exact=True).click()
            control = page.locator("#control-btn")
            expect(control).to_have_text("Hand back", timeout=15_000)
            expect(card).to_be_hidden()
            expect(page.locator(".step-row.gave-up .step-answer")).to_have_text(
                "A robot check asks me to prove I am a person.")
            expect(reason.locator("visible=true")).to_have_count(1)
            _gave_up_mark(page)
            page.mouse.click(*_box_center_on_image(page, "robot_box"))
            deadline = time.monotonic() + 15
            while app.state()["events"] != ["robot:ticked"] and time.monotonic() < deadline:
                page.wait_for_timeout(100)
            assert app.state()["events"] == ["robot:ticked"]
            assert model.turns == 2  # nothing is asked of the model while waiting or in control

            control.click()
            expect(page.locator("#status-pill")).to_have_text("Finished", timeout=40_000)
            assert model.turns == 3 and "handed it back" in model.requests[-1]
            assert problems == []
        finally:
            browser.close()


def test_end_task_keeps_the_neutral_mark_and_says_the_reason_once(
        tmp_path: Path, site, app, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright.sync_api import expect, sync_playwright

    monkeypatch.setenv("OPERON_WAIT_BEFORE_GIVING_UP", "on")
    script = [call("navigate", url=site.url("/t/robot")), call("give_up", reason="Only a person can pass.")]
    with serve_run_room(tmp_path, monkeypatch, script) as (url, _), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_context(viewport={"width": 1440, "height": 900}).new_page()
            page.goto(f"{url}/app#key={KEY}")
            page.fill("#task-input", "Read the page behind the robot check")
            page.get_by_role("button", name="Start", exact=True).click()
            page.locator(".gave-up-card").get_by_role("button", name="End task", exact=True).click()
            expect(page.locator("#status-pill")).to_have_text("Couldn't finish", timeout=30_000)
            page.get_by_role("button", name="Show 2 steps").click()
            _gave_up_mark(page)
            expect(page.get_by_text("Only a person can pass.").locator("visible=true")).to_have_count(1)
        finally:
            browser.close()
