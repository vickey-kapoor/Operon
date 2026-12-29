"""KAN-556: schedule a task from the Run room in a real Chromium, see it listed, and remove it ($0)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from .run_room_server import KEY as _KEY
from .run_room_server import open_options, serve_run_room


@pytest.fixture
def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    with serve_run_room(tmp_path, monkeypatch, []) as (url, _client):
        yield url


def test_schedule_a_task_and_remove_it(server: str) -> None:
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_context(viewport={"width": 1280, "height": 800}).new_page()
            problems: list[str] = []
            page.on("console", lambda msg: problems.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: problems.append(str(exc)))

            page.goto(f"{server}/app#key={_KEY}")
            expect(page.locator("#schedule-at")).to_be_hidden()
            page.fill("#task-input", "Read the news")
            open_options(page)
            page.check("#schedule-on")
            page.fill("#schedule-at", "2999-01-04T08:00")
            page.check("#schedule-weekly")
            page.locator("#send").click()

            expect(page.locator("#schedule-note")).to_have_text("Scheduled for 2999-01-04 08:00.")
            row = page.locator("#scheduled-list li")
            expect(row).to_contain_text("Read the news")
            expect(row).to_contain_text("every week")
            assert "/app/runs/" not in page.url  # nothing was started
            row.get_by_role("button", name="Remove").click()
            expect(page.locator("#scheduled")).to_be_hidden()
            assert problems == []
        finally:
            browser.close()
