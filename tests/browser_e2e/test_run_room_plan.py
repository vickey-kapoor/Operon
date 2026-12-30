"""See and edit the plan before a run starts (KAN-393), in a real Chromium against the real API and a
scripted model ($0)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from .harness import call, call_saying, say
from .run_room_server import KEY, fits, open_options, serve_run_room
from .site import grid_point

PLAN = "PLAN:\n[>] Open the buttons page\n[ ] Click button B"
ADDED = "Click button C instead"


def _start(page, url: str) -> None:
    page.goto(f"{url}/app#key={KEY}")
    page.fill("#task-input", "Click the button labelled B")
    open_options(page)
    page.check("#review-plan")
    page.get_by_role("button", name="Start", exact=True).click()
    page.wait_for_url("**/app/runs/*")


def test_edit_the_plan_then_start(tmp_path: Path, site, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright.sync_api import expect, sync_playwright

    script = [call_saying(PLAN, "navigate", url=site.url("/t/form")),
              call("navigate", url=site.url("/t/buttons")), say("The task is complete.")]
    with serve_run_room(tmp_path, monkeypatch, script) as (url, model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_context(viewport={"width": 390, "height": 800}).new_page()
            problems: list[str] = []
            page.on("pageerror", lambda exc: problems.append(str(exc)))
            _start(page, url)

            card = page.locator(".plan-review")
            expect(card).to_be_visible(timeout=30_000)
            expect(page.locator("#ask-title")).to_have_text("Check the plan before Operon starts")
            expect(page.locator("#control-btn")).to_be_hidden()
            box = card.locator("textarea.plan-edit")
            card.get_by_role("button", name="Change").click()
            expect(box).to_be_focused()
            expect(box).to_have_value("Open the buttons page\nClick button B")
            assert model.turns == 1 and not list(tmp_path.glob("runs/*/step_1/after.png"))  # nothing ran

            box.fill(f"Open the buttons page\n{ADDED}")
            page.wait_for_timeout(3_500)  # two polls: the typed text stays
            expect(box).to_have_value(f"Open the buttons page\n{ADDED}")
            expect(card.get_by_role("button", name="Ask for a new plan")).to_have_count(0)  # the message box does it
            expect(page.locator("#message-input")).to_have_attribute("placeholder", "Ask for a different plan")
            fits(page, "plan")
            card.get_by_role("button", name="Start", exact=True).click()

            expect(page.locator("#status-pill")).to_have_text("Finished", timeout=60_000)
            assert ADDED in model.requests[1]  # the next request holds the edited line
            [log] = tmp_path.glob("runs/*/run.jsonl")
            rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
            opened = [row["executed_action"]["action"]["url"] for row in rows
                      if row.get("executed_action", {}).get("action", {}).get("action_type") == "navigate"]
            assert opened == [site.url("/t/buttons")]  # the action held at the pause was never run
            assert problems == []
        finally:
            browser.close()


def test_start_with_the_plan_as_it_is(tmp_path: Path, site, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright.sync_api import expect, sync_playwright

    script = [call_saying(PLAN, "navigate", url=site.url("/t/buttons")),
              call("click_at", **grid_point("btn_bravo")), say("The task is complete.")]
    with serve_run_room(tmp_path, monkeypatch, script) as (url, model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_context(viewport={"width": 1280, "height": 800}).new_page()
            _start(page, url)
            card = page.locator(".plan-review")
            expect(card).to_be_visible(timeout=30_000)
            card.get_by_role("button", name="Start", exact=True).click()
            expect(page.locator("#status-pill")).to_have_text("Finished", timeout=60_000)
            assert model.turns == 3  # the held navigate ran with no second model call
        finally:
            browser.close()
