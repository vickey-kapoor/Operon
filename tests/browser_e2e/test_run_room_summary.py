"""The finished-run summary in the Run room page (KAN-394), in a real Chromium against the real API
and a scripted model ($0).

A run ends on the page: the last screen stays, the banner, the final answer and the summary card
show. The test then goes home, opens the run again from the past-runs sidebar, sees the same report,
and downloads the cleaned bundle with the key (kept in localStorage, so the page fetches it).
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from .harness import call, say
from .run_room_server import KEY, open_options, serve_run_room
from .site import grid_point

INTENT = "Click the button labelled B"
ANSWER = "The task is complete."


def test_a_finished_run_shows_its_summary_and_reopens_from_the_sidebar(tmp_path: Path, site, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright.sync_api import expect, sync_playwright

    script = [call("navigate", url=site.url("/t/buttons")), call("click_at", **grid_point("btn_bravo")), say(ANSWER)]
    with serve_run_room(tmp_path, monkeypatch, script) as (url, _model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            context = browser.new_context(viewport={"width": 1280, "height": 800}, accept_downloads=True)
            page = context.new_page()
            problems: list[str] = []
            page.on("console", lambda msg: problems.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: problems.append(str(exc)))

            page.goto(f"{url}/app#key={KEY}")
            page.fill("#task-input", INTENT)
            open_options(page)
            page.select_option("#mode-select", "auto")
            page.get_by_role("button", name="Start", exact=True).click()
            page.wait_for_url("**/app/runs/*")
            run_url = page.url

            # 1. The run ends: the last screen stays, then the banner, the final answer and the summary card.
            banner = page.locator("#finish .banner")
            expect(banner).to_be_visible(timeout=60_000)
            assert banner.inner_text().startswith("Finished"), banner.inner_text()
            expect(page.locator("#live-img")).to_be_visible(timeout=15_000)
            expect(page.locator("#finish .final-answer")).to_have_text(ANSWER)
            card = page.locator("#finish .summary-card")
            for heading in ("What it did", "Values it used", "How I checked it was done", "What it couldn't do"):
                expect(card.get_by_role("heading", name=heading)).to_be_visible()
            expect(card).to_contain_text("Nothing left over.")
            expect(card.locator("li", has_text="Visited ")).to_be_visible()

            times = page.locator("#finish details.step-times")
            expect(times.locator("table")).to_be_hidden()  # closed until asked for
            times.get_by_text("Time, cost and model per step").click()
            expect(times.locator("tbody tr", has_text="Visited ")).to_contain_text(" s")
            expect(times.locator("tbody tr").last).to_contain_text("Total")
            page.set_viewport_size({"width": 390, "height": 800})
            assert page.locator("#finish").evaluate("box => box.scrollWidth <= box.clientWidth")
            page.set_viewport_size({"width": 1280, "height": 800})

            # 2. Go home: the past run is in the sidebar with its outcome, steps and cost.
            page.locator("#new-run").click()
            expect(page.locator("#finish")).to_be_hidden()
            entry = page.locator("#recent a").first
            expect(entry).to_contain_text(INTENT)
            expect(entry).to_contain_text("3 steps")
            expect(entry.locator(".r-status")).to_contain_text("cost not recorded")  # the scripted model saves no usage: a gap, not $0

            # 3. Opening it replays its log and shows its report.
            entry.click()
            page.wait_for_url(run_url)
            expect(page.locator("#finish .final-answer")).to_have_text(ANSWER, timeout=15_000)
            expect(page.locator("#steps .step-row .step-label", has_text="Visited ").first).to_be_visible(timeout=15_000)

            # 4. The cleaned bundle downloads, fetched with the key.
            with page.expect_download() as info:
                page.get_by_role("button", name="Download cleaned bundle").click()
            download = info.value
            assert download.suggested_filename.endswith(".zip")
            path = tmp_path / "bundle.zip"
            download.save_as(path)
            assert zipfile.is_zipfile(path)
            assert problems == []
        finally:
            browser.close()
