"""Give a task files or a folder from the Run room (KAN-397), in a real Chromium against the real API, the
real file tools and a scripted model ($0)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from tests.fixtures.pdfs import pdf_bytes

from .harness import call, calls, say
from .run_room_server import KEY, serve_run_room

TOOLS = ("read_file", "list_dir")


@pytest.fixture(autouse=True)
def _settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPERON_TASK_FILES", "on")
    monkeypatch.setenv("OPERON_TOOLS", ",".join(TOOLS))
    monkeypatch.delenv("OPERON_ALLOWED_FILE_ROOTS", raising=False)


def _read_the_named_files(contents: list[dict]) -> dict:
    """The model's first turn: read every file the prompt names."""
    text = "".join(part.get("text", "") for content in contents for part in content.get("parts", []))
    paths = [json.loads(line) for line in re.findall(r'^"[^\n]*"$', text, re.MULTILINE)]
    return calls(*(call("read_file", path=path) for path in paths))


def _no_sideways_scroll(page) -> None:
    for width in (390, 1280):
        page.set_viewport_size({"width": width, "height": 800})
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), width


def _open(browser, url: str, problems: list[str]):
    page = browser.new_context(viewport={"width": 390, "height": 800}).new_page()
    page.on("pageerror", lambda exc: problems.append(str(exc)))
    page.goto(f"{url}/app#key={KEY}")
    return page


def test_upload_two_files_and_the_model_reads_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright.sync_api import expect, sync_playwright

    csv = tmp_path / "a rather long name for a table of sales figures by region and month.csv"
    csv.write_text("region,total\nnorth,4711\n", encoding="utf-8")
    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(pdf_bytes("Quarterly total is 8123"))
    extra = tmp_path / "extra.txt"
    extra.write_text("not wanted", encoding="utf-8")

    script = [_read_the_named_files, say("The task is complete.")]
    with serve_run_room(tmp_path, monkeypatch, script, TOOLS) as (url, model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            problems: list[str] = []
            page = _open(browser, url, problems)
            expect(page.get_by_role("button", name="Upload File")).to_be_visible()
            page.locator("#file-input").set_input_files([str(csv), str(extra)])
            page.locator("#file-input").set_input_files(str(pdf))
            chips = page.locator("#file-chips .file-chip-name")
            expect(chips).to_have_text([csv.name, "extra.txt", "report.pdf"])
            expect(page.get_by_role("button", name="Work in Folder")).to_be_disabled()
            page.get_by_role("button", name="Remove extra.txt").click()
            expect(chips).to_have_text([csv.name, "report.pdf"])
            _no_sideways_scroll(page)

            page.fill("#task-input", "Add up the totals")
            page.get_by_role("button", name="Send", exact=True).click()
            page.wait_for_url("**/app/runs/*")
            expect(page.locator("#run-files .file-chip-name")).to_have_text([csv.name, "report.pdf"])
            expect(page.locator("#run-files button")).to_have_count(0)
            expect(page.locator(".banner")).to_be_visible(timeout=60_000)
            _no_sideways_scroll(page)

            page.set_viewport_size({"width": 390, "height": 800})
            left = page.locator(".run-left").bounding_box()
            composer = page.locator("#composer").bounding_box()
            assert composer["y"] + composer["height"] <= left["y"] + left["height"] + 1  # not over the live view
            assert "north,4711" not in model.requests[0]
            assert "north,4711" in model.requests[1] and "Quarterly total is 8123" in model.requests[1]
            assert "not wanted" not in model.requests[1]
            page.get_by_role("button", name="New run").first.click()
            expect(page.locator("#file-chips .file-chip")).to_have_count(0)
            assert problems == []
        finally:
            browser.close()


def test_work_in_a_folder_and_not_outside_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright.sync_api import expect, sync_playwright

    home = tmp_path / "home"
    work = home / "project"
    work.mkdir(parents=True)
    (work / "notes.txt").write_text("the launch code word is heron", encoding="utf-8")
    outside = home / "outside.txt"
    outside.write_text("the outside word is walrus", encoding="utf-8")
    # Playwright finds its browsers from the home folder, so look before moving it.
    if "PLAYWRIGHT_BROWSERS_PATH" not in os.environ:
        with sync_playwright() as p:
            executable = p.chromium.executable_path
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(Path(executable).parents[2]))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))

    script = [
        call("list_dir", path=str(work)),
        call("read_file", path=str(work / "notes.txt")),
        call("read_file", path=str(outside)),
        say("The task is complete."),
    ]
    with serve_run_room(tmp_path, monkeypatch, script, TOOLS) as (url, model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            problems: list[str] = []
            page = _open(browser, url, problems)
            page.get_by_role("button", name="Work in Folder").click()
            panel = page.get_by_role("dialog", name="Work in Folder")
            expect(panel.locator("#folder-path")).to_have_value(str(home))
            expect(panel.get_by_role("button", name="Use this folder")).to_be_disabled()  # the home folder
            panel.get_by_role("button", name="project", exact=True).press("Enter")
            expect(panel.locator("#folder-path")).to_have_value(str(work))
            _no_sideways_scroll(page)
            panel.get_by_role("button", name="Use this folder").press("Enter")
            expect(panel).to_be_hidden()
            expect(page.locator("#file-chips .file-chip-name")).to_have_text([str(work)])
            expect(page.get_by_role("button", name="Upload File")).to_be_disabled()
            _no_sideways_scroll(page)

            page.fill("#task-input", "Tell me the launch code word")
            page.get_by_role("button", name="Send", exact=True).click()
            page.wait_for_url("**/app/runs/*")
            expect(page.locator("#run-files .file-chip-name")).to_have_text([f"Folder: {work}"])
            expect(page.locator(".approve-card")).to_be_visible(timeout=60_000)  # the read outside pauses
            _no_sideways_scroll(page)

            assert "notes.txt" in model.requests[1] and "heron" in model.requests[2]
            assert model.turns == 3 and not any("walrus" in request for request in model.requests)
            assert problems == []
        finally:
            browser.close()
