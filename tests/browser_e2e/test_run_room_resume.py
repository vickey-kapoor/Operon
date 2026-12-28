"""Resume a run a restart interrupted from the Run room page (KAN-558), in a real Chromium against
the real API and a scripted model ($0)."""

from __future__ import annotations

import json
import socket
from pathlib import Path

import pytest

from operon.models.common import RunStatus
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction
from operon.store.run_store import FileBackedRunStore

from .harness import call, say
from .run_room_server import KEY, serve_run_room
from .site import grid_point

TASK = "Click the button labelled B"


def _crashed_run(root: Path, start_url: str) -> str:
    """A run a dead process left on disk after two steps."""
    store = FileBackedRunStore(root)
    state = store.create_run(TASK, max_steps=10)
    state.status = RunStatus.RUNNING
    state.start_url = start_url
    state.step_count = 2
    wait = AgentAction(action_type=ActionType.WAIT, wait_ms=10)
    state.action_history = [ExecutedAction(action=wait, success=True, detail="ok") for _ in range(2)]
    store._write_state_sync(state)
    owner = {"pid": 2_000_000_000, "created": 1, "host": socket.gethostname()}  # no such process
    (root / state.run_id / "owner.json").write_text(json.dumps(owner), encoding="utf-8")
    return state.run_id


def test_an_interrupted_run_resumes_from_the_home_page(tmp_path: Path, site, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright.sync_api import expect, sync_playwright

    monkeypatch.delenv("OPERON_CHECKPOINTS", raising=False)
    run_id = _crashed_run(tmp_path / "runs", site.url("/t/buttons"))
    script = [call("click_at", **grid_point("btn_bravo")), say("The task is complete.")]
    with serve_run_room(tmp_path, monkeypatch, script) as (url, model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_context(viewport={"width": 1280, "height": 800}).new_page()
            problems: list[str] = []
            page.on("console", lambda msg: problems.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda exc: problems.append(str(exc)))

            page.goto(f"{url}/app#key={KEY}")
            section = page.locator("#interrupted")
            expect(section).to_be_visible(timeout=20_000)
            expect(section).to_contain_text(TASK)
            expect(section).to_contain_text("2 steps done \u00b7 browser")
            assert model.turns == 0  # nothing resumes by itself

            section.get_by_role("button", name="Resume").click()

            page.wait_for_url(f"**/app/runs/{run_id}")
            expect(page.locator("#status-pill")).to_have_text("Finished", timeout=60_000)
            expect(page.locator("#step-counter")).to_contain_text("\u00b7 4 steps")  # the cost follows with the report
            assert model.turns == 2
            assert problems == []
        finally:
            browser.close()
