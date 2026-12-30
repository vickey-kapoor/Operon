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
from .run_room_server import KEY, fits, open_options, serve_run_room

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
            open_options(page)
            _add_menu(page)
            expect(page.get_by_role("button", name="Add files", exact=True)).to_be_visible()
            page.keyboard.press("Escape")
            page.locator("#file-input").set_input_files([str(csv), str(extra)])
            page.locator("#file-input").set_input_files(str(pdf))
            chips = page.locator("#file-chips .file-chip-name")
            expect(chips).to_have_text([csv.name, "extra.txt", "report.pdf"])
            _add_menu(page)
            expect(page.get_by_role("button", name="Use a folder")).to_be_disabled()
            page.keyboard.press("Escape")
            page.get_by_role("button", name="Remove extra.txt").click()
            expect(chips).to_have_text([csv.name, "report.pdf"])
            _no_sideways_scroll(page)

            page.fill("#task-input", "Add up the totals")
            page.get_by_role("button", name="Start", exact=True).click()
            page.wait_for_url("**/app/runs/*")
            expect(page.locator("#run-files .file-chip-name")).to_have_text([csv.name, "report.pdf"])
            expect(page.locator("#run-files button")).to_have_count(0)
            expect(page.locator("#status-pill")).to_have_text("Finished", timeout=60_000)
            _no_sideways_scroll(page)

            page.set_viewport_size({"width": 390, "height": 800})
            expect(page.locator("#sidebar")).to_be_hidden()  # the page has handled the narrow window
            picture = page.locator("#frame").bounding_box()
            composer = page.locator("#composer").bounding_box()
            assert (composer["y"] >= picture["y"] + picture["height"] - 1
                    or composer["y"] + composer["height"] <= picture["y"] + 1)  # not over the live view
            assert "north,4711" not in model.requests[0]
            assert "north,4711" in model.requests[1] and "Quarterly total is 8123" in model.requests[1]
            assert "not wanted" not in model.requests[1]
            page.get_by_role("button", name="Your tasks").click()  # the list takes the page on a phone
            page.get_by_role("button", name="New task").click()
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
            open_options(page)
            _add_menu(page)
            page.get_by_role("button", name="Use a folder").click()
            panel = page.get_by_role("dialog", name="Pick a folder to work in")
            expect(panel.locator("#folder-path")).to_have_value(str(home))
            expect(panel.get_by_role("button", name="Use this folder")).to_be_disabled()  # the home folder
            expect(panel.get_by_role("button", name="Open", exact=True)).to_be_hidden()  # nothing typed yet
            panel.get_by_role("button", name="project", exact=True).press("Enter")
            expect(panel.locator("#folder-path")).to_have_value(str(work))
            expect(panel.get_by_text("No folders inside this one.")).to_be_visible()
            fits(page, "folder")
            page.set_viewport_size({"width": 390, "height": 800})
            panel.get_by_role("button", name="Use this folder").press("Enter")
            expect(panel).to_be_hidden()
            expect(page.locator("#file-chips .file-chip-name")).to_have_text([str(work)])
            _add_menu(page)
            expect(page.get_by_role("button", name="Add files", exact=True)).to_be_disabled()
            page.keyboard.press("Escape")
            _no_sideways_scroll(page)

            page.fill("#task-input", "Tell me the launch code word")
            page.get_by_role("button", name="Start", exact=True).click()
            page.wait_for_url("**/app/runs/*")
            expect(page.locator("#run-files .file-chip-name")).to_have_text([f"Folder: {work}"])
            expect(page.locator(".approve-card")).to_be_visible(timeout=60_000)  # the read outside pauses
            _no_sideways_scroll(page)

            assert "notes.txt" in model.requests[1] and "heron" in model.requests[2]
            assert model.turns == 3 and not any("walrus" in request for request in model.requests)
            assert problems == []
        finally:
            browser.close()


def _add_menu(page) -> None:
    """Open the "+" menu of the task box, where "Add files" and "Use a folder" are."""
    page.locator("#add-btn").click()


def _use_a_folder(page, button) -> None:
    _add_menu(page)
    button.click()


def _focus_is_in_the_dialog(page) -> bool:
    return page.evaluate("!!document.activeElement.closest('#folder-panel')")


def test_the_folder_dialog_holds_the_focus_and_files_and_a_folder_exclude_each_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from playwright.sync_api import expect, sync_playwright

    home = tmp_path / "home"
    (home / "project").mkdir(parents=True)
    extra = tmp_path / "extra.txt"
    extra.write_text("x", encoding="utf-8")
    if "PLAYWRIGHT_BROWSERS_PATH" not in os.environ:  # as above: look before moving the home folder
        with sync_playwright() as p:
            executable = p.chromium.executable_path
        monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(Path(executable).parents[2]))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))

    with serve_run_room(tmp_path, monkeypatch, [], TOOLS) as (url, _model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            problems: list[str] = []
            page = _open(browser, url, problems)
            open_options(page)
            button = page.get_by_role("button", name="Use a folder")
            panel = page.get_by_role("dialog", name="Pick a folder to work in")

            _use_a_folder(page, button)
            expect(panel.locator("#folder-path")).to_have_value(str(home))
            typed = panel.get_by_role("button", name="Open", exact=True)
            panel.locator("#folder-path").fill(str(home / "project"))
            expect(typed).to_be_visible()  # only for a path typed and not yet listed
            panel.locator("#folder-path").press("Enter")
            expect(typed).to_be_hidden()
            panel.get_by_role("button", name="Up").click()
            expect(panel.locator("#folder-path")).to_have_value(str(home))
            for key in ("Tab", "Shift+Tab"):
                for _ in range(12):
                    page.keyboard.press(key)
                    assert _focus_is_in_the_dialog(page), key
            page.keyboard.press("Escape")
            expect(panel).to_be_hidden()
            expect(page.locator("#add-btn")).to_be_focused()  # "Use a folder" is in the menu, which has closed

            # files that arrive while the picker is open: the folder is not taken too
            _use_a_folder(page, button)
            panel.get_by_role("button", name="project", exact=True).click()
            expect(panel.locator("#folder-path")).to_have_value(str(home / "project"))
            page.locator("#file-input").set_input_files(str(extra))
            panel.get_by_role("button", name="Use this folder").click()
            expect(panel.get_by_role("alert")).to_have_text("Files are attached. Remove them to work in a folder.")
            panel.get_by_role("button", name="Cancel").click()
            expect(page.locator("#file-chips .file-chip-name")).to_have_text(["extra.txt"])

            # and the other way round
            page.get_by_role("button", name="Remove extra.txt").click()
            _use_a_folder(page, button)
            panel.get_by_role("button", name="project", exact=True).click()
            expect(panel.locator("#folder-path")).to_have_value(str(home / "project"))
            panel.get_by_role("button", name="Use this folder").click()
            page.locator("#file-input").set_input_files(str(extra))
            expect(page.locator("#home-error")).to_have_text("A folder is picked. Remove it to add files.")
            expect(page.locator("#file-chips .file-chip-name")).to_have_text([str(home / "project")])

            # a refused key inside the picker closes it, so the Connect panel is reachable
            page.route("**/app/api/folders*", lambda route: route.fulfill(status=401, json={"detail": "no"}))
            _use_a_folder(page, button)
            expect(panel).to_be_hidden()
            page.locator("#connect-key").click()
            expect(page.locator("#connect-key")).to_be_focused()
            assert problems == []
        finally:
            browser.close()
