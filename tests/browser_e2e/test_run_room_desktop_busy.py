"""KAN-645: a second desktop task is refused on the page, in a real Chromium against the real API ($0).

The desktop loop is scripted (no real screen): the first task stops at a step that needs a yes, so it holds
the desktop until the person stops it.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from operon.api.runtime import loops
from operon.core.runtime import current_runtime
from operon.models.common import RunStatus, StopReason
from operon.store.run_store import FileBackedRunStore
from tests.fixtures.frontdoor import PURCHASE, build_loop

from .harness import say
from .run_room_server import KEY, open_options, serve_run_room

WORDS = "Another task is using this PC's desktop. Wait for it to end, or stop it."


class _Desktop:
    """The scripted desktop loop the server holds; ``restart`` gives it the empty store of a new process."""

    def __init__(self, loop, root: Path) -> None:
        self.loop, self.root = loop, root

    def restart(self, *old: str) -> None:
        for run_id in old:
            current_runtime().forget_run(run_id)
        self.loop.run_store = FileBackedRunStore(self.root, environment="desktop")


@pytest.fixture
def desktop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[str, _Desktop]]:
    monkeypatch.setenv("OPERON_TASK_FILES", "on")
    monkeypatch.setenv("OPERON_CHECKPOINTS", "on")  # the Resume list and card
    with serve_run_room(tmp_path, monkeypatch, [say("unused")]) as (url, _client):
        loop, _ = build_loop(monkeypatch, tmp_path / "runs", [PURCHASE])
        holder = _Desktop(loop, tmp_path / "runs")
        holder.restart()
        current_runtime().desktop_loop = loop
        monkeypatch.setattr(loops, "get_desktop_agent_loop", lambda: loop)
        monkeypatch.setattr(loops, "ensure_desktop_provider", AsyncMock())
        monkeypatch.setattr(loops, "replace_dead_desktop", AsyncMock())
        try:
            yield url, holder
        finally:
            current_runtime().desktop_loop = None


@pytest.fixture
def server(desktop) -> str:
    return desktop[0]


def test_a_second_desktop_task_is_refused_with_a_link_to_the_first(
    tmp_path: Path, server: str, chromium
) -> None:
    from playwright.sync_api import expect, sync_playwright

    note = tmp_path / "note.txt"
    note.write_text("figures", encoding="utf-8")
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900}, color_scheme="light")
        page.goto(f"{server}/app#key={KEY}")
        task, error = page.locator("#task-input"), page.locator("#home-error")
        link = page.get_by_role("link", name="Open that task")

        def start(words: str) -> None:
            open_options(page)
            page.locator('input[name="env"][value="desktop"]').check()
            task.fill(words)
            page.locator("#send").click()

        start("Send the figures")
        page.wait_for_url("**/app/runs/**")
        first = page.url
        expect(page.locator(".approve-card")).to_be_visible()

        page.goto(f"{server}/app")
        page.locator("#file-input").set_input_files(str(note))
        start("Write the summary")
        expect(error).to_have_text(f"{WORDS} Open that task")
        expect(task).to_have_value("Write the summary")
        expect(page.get_by_text("note.txt")).to_be_visible()
        if shots := os.environ.get("KAN645_SHOTS"):
            page.screenshot(path=f"{shots}/home-refused-1440.png")

        link.click()
        page.wait_for_url(first)
        expect(page.locator(".approve-card")).to_be_visible()

        page.go_back()
        expect(task).to_have_value("Write the summary")
        expect(page.get_by_text("note.txt")).to_be_visible()
        expect(page.locator('input[name="env"][value="desktop"]')).to_be_checked()

        page.go_forward()
        page.locator("#stop-run").click()
        page.locator("#stop-yes").click()
        expect(page.locator("#composer")).to_be_visible()
        expect(page.locator("#stop-run")).to_be_hidden()
        page.go_back()
        page.locator("#send").click()
        page.wait_for_url(lambda url: "/app/runs/" in url and url != first)
        second = page.url
        expect(page.locator(".approve-card")).to_be_visible()

        # The follow-up box of the stopped task says the same, and keeps its words.
        page.goto(first)
        box = page.locator("#message-input")
        # Until the task has loaded, the box is for a message to a running one and holds the words back (KAN-705).
        expect(page.locator("#message-label")).to_have_text("What should I do next?")
        box.fill("Now send it too")
        page.locator("#message-send").click()
        expect(page.locator("#message-note")).to_have_text(f"{WORDS} Open that task")
        expect(box).to_have_value("Now send it too")
        link.click()
        page.wait_for_url(second)
        browser.close()


def test_every_other_refusal_links_to_the_task_that_has_the_desktop(desktop, chromium) -> None:
    """Approving an old task, the Resume list, the Resume card and "Run again with changes"."""
    from playwright.sync_api import expect, sync_playwright

    url, server_desktop = desktop
    headers = {"X-API-Key": KEY}
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900}, color_scheme="light")
        page.goto(f"{url}/app#key={KEY}")
        link = page.get_by_role("link", name="Open that task")

        def start(words: str) -> str:
            response = page.request.post(
                f"{url}/app/api/runs", headers=headers, data={"intent": words, "environment": "desktop"})
            assert response.status == 202, response.text()
            return response.json()["run_id"]

        def status(run_id: str) -> dict:
            return page.request.get(f"{url}/app/api/runs/{run_id}", headers=headers).json()

        def wait_until_paused(run_id: str) -> None:
            for _ in range(200):
                if status(run_id)["status"] == "waiting_for_user":
                    return
                page.wait_for_timeout(50)
            raise AssertionError(status(run_id))

        def stop(run_id: str) -> None:
            assert page.request.post(f"{url}/app/api/runs/{run_id}/stop", headers=headers).status == 200

        def open_that_task(line: str, holder: str) -> None:
            expect(page.locator(line)).to_contain_text(f"{WORDS} Open that task")
            link.click()
            page.wait_for_url(f"{url}/app/runs/{holder}")

        ended = start("Count the files")
        wait_until_paused(ended)
        stop(ended)
        old = start("Send the figures")
        wait_until_paused(old)
        cut_off = start_cut_off(server_desktop, old, start, wait_until_paused, stop)
        server_desktop.restart(old, cut_off)
        holder = start("Write the summary")
        wait_until_paused(holder)

        page.goto(f"{url}/app/runs/{old}")
        page.locator(".approve-card .btn-approve").click()
        open_that_task("#message-note", holder)

        page.goto(f"{url}/app")
        page.locator("#interrupted-list button").click()
        open_that_task("#interrupted-error", holder)

        page.goto(f"{url}/app/runs/{cut_off}")
        page.locator(".approve-card").get_by_role("button", name="Resume").click()
        open_that_task(".approve-card .error-line", holder)

        page.goto(f"{url}/app/runs/{ended}/compare")
        page.locator("#cmp-again").click()
        page.locator("#redo-mode").select_option("auto")
        page.locator("#redo-start").click()
        open_that_task("#redo-error", holder)
        expect(page.locator("#redo-box")).to_be_hidden()
        browser.close()


def start_cut_off(server_desktop: _Desktop, waiting: str, start, wait_until_paused, stop) -> str:
    """A second saved run, marked as cut off by a restart. ``waiting`` is set aside while it is made."""
    server_desktop.restart(waiting)
    run_id = start("Fill the form")
    wait_until_paused(run_id)
    # By id: the set-aside run's own task may still read it, which loads it into this new store too.
    record = next(run for run in server_desktop.loop.run_store.held_runs() if run.run_id == run_id)
    record.status, record.stop_reason = RunStatus.WAITING_FOR_USER, StopReason.INTERRUPTED
    record.interrupted_from = RunStatus.RUNNING
    server_desktop.loop.run_store._write_state(record)
    return run_id
