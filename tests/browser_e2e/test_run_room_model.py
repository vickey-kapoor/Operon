"""KAN-625: pick another Gemini model for one task by keyboard, on a phone, against the real API ($0).

The scripted client records which model it was asked with; no model call is made.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from operon.clients.gemini_computer_use import current_model_override

from .harness import say
from .run_room_server import KEY, open_options, serve_run_room


def _fits(page, where: str) -> None:
    assert page.evaluate("[document.documentElement, document.querySelector('.main')]"
                         ".every(e => e.scrollWidth <= e.clientWidth)"), where


def test_a_model_picked_in_options_runs_the_task_and_is_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright.sync_api import expect, sync_playwright

    with serve_run_room(tmp_path, monkeypatch, [say("The task is complete.")]) as (url, client):
        asked: list[str | None] = []
        generate = client.generate_turn

        async def recording(*, contents: list[dict]) -> dict:
            asked.append(current_model_override())
            return await generate(contents=contents)

        monkeypatch.setattr(client, "generate_turn", recording)
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            try:
                page = browser.new_context(viewport={"width": 360, "height": 740}).new_page()
                problems: list[str] = []
                page.on("pageerror", lambda exc: problems.append(str(exc)))
                page.goto(f"{url}/app#key={KEY}")
                page.fill("#task-input", "Read the page title")
                open_options(page)
                select = page.locator("#model-select")
                expect(select).to_be_visible()
                usual = select.input_value()
                select.focus()
                page.keyboard.press("ArrowDown")
                expect(select).not_to_have_value(usual)
                picked = select.input_value()
                name = select.locator("option:checked").inner_text().split(",")[0]
                _fits(page, "options")
                page.locator("#send").press("Enter")
                page.wait_for_url("**/app/runs/*")
                expect(page.locator("#run-model")).to_contain_text(name, timeout=30_000)
                expect(page.locator("#report-btn")).to_be_visible(timeout=30_000)
                page.locator("#report-btn").press("Enter")
                expect(page.locator("#report .report-part", has_text="Model").get_by_text(name, exact=True)
                       ).to_be_visible(timeout=30_000)
                _fits(page, "report")
                assert asked and set(asked) == {picked}
                assert problems == []
            finally:
                browser.close()
