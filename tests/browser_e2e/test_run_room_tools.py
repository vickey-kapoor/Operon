"""KAN-639: choose the abilities of a task in the Run room, in a real Chromium against the real API and a
scripted model ($0).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from .harness import call, say
from .run_room_server import KEY, open_options, serve_run_room

_CLAUDE = "claude-sonnet-5-5"


def _open(page) -> None:
    page.locator("#tools-btn").focus()
    page.keyboard.press("Enter")
    page.locator("#tools-list").wait_for(state="visible")


def _switch(page, name: str):
    return page.get_by_role("switch", name=name, exact=True)


def test_choose_the_tools_of_a_task(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright.sync_api import expect, sync_playwright

    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-test-key")  # so a Claude model can be picked; never called
    click = call("click_at", x=500, y=500)
    script = [click, say("Done."), click, say("Done.")]
    with serve_run_room(tmp_path, monkeypatch, script) as (url, _model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_context(viewport={"width": 1280, "height": 800}).new_page()
            problems: list[str] = []
            page.on("console", lambda msg: problems.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: problems.append(str(exc)))
            sent: list[dict] = []
            page.on("request", lambda r: sent.append(json.loads(r.post_data))
                    if r.method == "POST" and r.url.endswith("/app/api/runs") else None)
            page.goto(f"{url}/app#key={KEY}")
            button, count = page.locator("#tools-btn"), page.locator("#tools-count")
            checked = page.locator("#tools-rows input:checked")
            add = page.locator("#add-btn")

            # Open by keyboard; the count is what is on; Escape closes and gives the keyboard back.
            _open(page)
            expect(page.locator("#tools-rows input")).to_have_count(26)
            usual = checked.count()
            expect(count).to_have_text(str(usual))
            expect(button).to_have_attribute("aria-label", f"Tools, {usual} on")
            expect(page.locator("#tools-normal")).to_be_disabled()
            expect(_switch(page, "Zoom in")).to_be_disabled()
            expect(page.locator('[data-id="zoom"] small')).to_contain_text("2000 pixels or wider")
            page.keyboard.press("Tab")
            expect(page.locator("#tools-all-on")).to_be_focused()
            page.keyboard.press("Escape")
            expect(page.locator("#tools-list")).to_be_hidden()
            expect(button).to_be_focused()

            # All on leaves the two with a warning alone; All off; Back to normal.
            expect(add).to_be_hidden()
            _open(page)
            page.locator("#tools-all-on").click()
            expect(_switch(page, "Run commands")).not_to_be_checked()
            expect(_switch(page, "Use saved passwords")).not_to_be_checked()
            expect(_switch(page, "Notice going in circles")).to_be_checked()
            expect(page.locator("#tools-foot")).to_contain_text("stay as they were")
            expect(add).to_be_visible()  # the attach button follows "Use my files or a folder"
            page.locator("#tools-all-off").click()
            expect(checked).to_have_count(0)
            expect(count).to_have_text("0")
            expect(add).to_be_hidden()
            page.locator("#tools-normal").click()
            expect(count).to_have_text(str(usual))
            expect(page.locator("#tools-all-on")).to_be_focused()

            # The folder picker opens for a task that switched files on, though the server has them off.
            _switch(page, "Use my files or a folder").check()
            page.keyboard.press("Escape")
            add.click()
            page.locator("#folder-btn").click()
            expect(page.locator("#folder-list li").first).to_be_visible()
            expect(page.locator("#folder-error")).to_be_hidden()
            page.locator("#folder-cancel").click()
            _open(page)
            page.locator("#tools-normal").click()

            # Rows are judged again for the model and "Ask me".
            expect(_switch(page, "Double-check risky steps")).to_be_disabled()
            page.keyboard.press("Escape")
            open_options(page)
            page.select_option("#mode-select", "auto")
            _open(page)
            expect(_switch(page, "Double-check risky steps")).to_be_enabled()
            page.keyboard.press("Escape")
            page.select_option("#mode-select", "risky")
            page.select_option("#model-select", _CLAUDE)
            _open(page)
            expect(_switch(page, "Read files")).to_be_disabled()
            expect(_switch(page, "Read files")).not_to_be_checked()
            expect(page.locator('[data-id="read_file"] small')).to_have_text("Needs a Gemini model.")
            for name in ("Read buttons by name", "Click by name", "Run commands", "Use my files or a folder"):
                expect(_switch(page, name)).to_be_disabled()
            expect(page.locator('[data-id="smart_capture"] small')).to_have_text("Not with a Claude model.")
            page.keyboard.press("Escape")
            page.select_option("#model-select", index=0)

            # Untouched after "Back to normal": nothing is sent. Then a choice, kept over a reload.
            _open(page)
            _switch(page, "Click by name").check()
            expect(_switch(page, "Read buttons by name")).to_be_checked()
            _switch(page, "Write files").uncheck()
            _switch(page, "Run commands").check()
            expect(page.locator('[data-id="run_shell"] em')).to_contain_text("Can change or delete things")
            chosen = count.inner_text()
            page.reload()
            expect(count).to_have_text(chosen)
            _open(page)
            expect(_switch(page, "Click by name")).to_be_checked()
            for width in (1280, 360):
                page.set_viewport_size({"width": width, "height": 800})
                page.evaluate("() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")
                box = page.locator("#tools-list").bounding_box()
                assert box["x"] >= 0 and box["x"] + box["width"] <= width and box["y"] + box["height"] <= 800, box
                assert page.evaluate("(() => { const r = document.getElementById('tools-rows');"
                                     " return r.scrollWidth <= r.clientWidth; })()"), width
            page.set_viewport_size({"width": 1280, "height": 800})
            page.keyboard.press("Escape")

            # A task saved for later says so in the scheduled list.
            page.fill("#task-input", "Read the news later")
            open_options(page)
            page.check("#schedule-on")
            page.fill("#schedule-at", "2999-01-04T08:00")
            page.locator("#send").click()
            row = page.locator("#scheduled-list li")
            expect(row).to_contain_text(f"{chosen} tools on, 4 changed")
            row.get_by_role("button", name="Remove").click()
            page.uncheck("#schedule-on")

            page.fill("#task-input", "Say done")
            page.locator("#send").click()
            page.wait_for_url("**/app/runs/*")
            assert sent[-1]["abilities"] == {
                "structure": True, "structure_read": True, "write_file": False, "run_shell": True}

            # The task page names them, and so does the report.
            line = page.locator("#run-tools")
            expect(line).to_contain_text(re.compile(rf"{chosen} tools on, 4 changed"), timeout=30_000)
            line.click()
            used = page.locator("#run-tools-used")
            expect(used).to_contain_text("You turned onRead buttons by name, Click by name, Run commands")
            expect(used).to_contain_text("You turned offWrite files")
            expect(used).to_contain_text("Also on")
            expect(page.locator("#status-pill")).to_have_text(re.compile("Finished|Done"), timeout=30_000)
            page.locator("#report-btn").click()
            expect(page.locator("#report")).to_contain_text("Click by name")

            # "Run again" fills the list in, though the device's own choice changed since.
            page.evaluate("localStorage.setItem('operon.settings', JSON.stringify({tools: {}}))")
            page.reload()
            page.locator("#again-btn").click()
            expect(count).to_have_text(chosen)
            _open(page)
            expect(_switch(page, "Write files")).not_to_be_checked()
            page.locator("#tools-normal").click()
            page.keyboard.press("Escape")

            # A person who did not change the list sends nothing.
            page.fill("#task-input", "Say done again")
            page.locator("#send").click()
            page.wait_for_url(re.compile(r".*/app/runs/.+"))
            expect(page.locator("#status-pill")).to_have_text(re.compile("Finished|Done"), timeout=30_000)
            assert "abilities" not in sent[-1]
            expect(line).to_be_hidden()
            assert problems == []
        finally:
            browser.close()


def test_start_waits_for_the_list_of_the_model_picked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright.sync_api import expect, sync_playwright

    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-test-key")  # so a Claude model can be picked; never called
    script = [call("click_at", x=500, y=500), say("Done.")]
    with serve_run_room(tmp_path, monkeypatch, script) as (url, _model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_context().new_page()
            sent: list[dict] = []
            page.on("request", lambda r: sent.append(json.loads(r.post_data))
                    if r.method == "POST" and r.url.endswith("/app/api/runs") else None)
            page.goto(f"{url}/app#key={KEY}")
            _open(page)
            _switch(page, "Write files").uncheck()
            page.keyboard.press("Escape")

            # The list shown is Claude's, which cannot have "Write files"; the next model's is held back.
            open_options(page)
            page.select_option("#model-select", _CLAUDE)
            _open(page)
            expect(_switch(page, "Write files")).to_be_disabled()
            page.keyboard.press("Escape")
            ids = page.locator("#model-select option:not([disabled])").evaluate_all("all => all.map(o => o.value)")
            other = [name for name in ids if name.startswith("gemini-")][1]  # not the server's own model
            held: list = []
            page.route(lambda address: f"/app/api/defaults?model={other}" in address, held.append)
            page.select_option("#model-select", other)
            page.fill("#task-input", "Say done")
            send, error = page.locator("#send"), page.locator("#home-error")

            # The list cannot be read: nothing starts, the words stay and the page says so.
            send.click()
            expect(send).to_have_text("Starting")
            held.pop().fulfill(status=500, json={"detail": "broken"})
            expect(error).to_contain_text("nothing started")
            expect(page.locator("#task-input")).to_have_value("Say done")
            assert sent == []

            # Pressed again: nothing is sent until the list is there, then the task starts with the tool off.
            send.click()
            expect(send).to_have_text("Starting")
            assert sent == []
            held.pop().continue_()
            page.wait_for_url("**/app/runs/*")
            assert [(body["model"], body["abilities"]) for body in sent] == [(other, {"write_file": False})]
        finally:
            browser.close()
