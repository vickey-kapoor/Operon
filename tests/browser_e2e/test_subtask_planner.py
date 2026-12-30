"""KAN-396 end to end: a scripted planner model gives the scripted screen model its subtasks ($0).

The real loop, backend and executor on headless Chromium; both models are scripts. The screen model reports
after each subtask, the planner gives the next one, and the run ends only when the planner says done."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from operon.api.run_usage import summarize_run_usage
from operon.models.common import RunStatus
from operon.models.usage import ModelUsage

from .harness import call, run_script, say
from .run_room_server import KEY, serve_run_room

pytestmark = pytest.mark.browser_e2e

FIRST = "Open the form page"
SECOND = "Open the buttons page"
ANSWER = "Both pages were opened."


def _reply(status: str, first: str, second: str, answer: str = "") -> str:
    return json.dumps({"status": status, "answer": answer, "reason": "scripted",
                       "subtasks": [{"text": FIRST, "status": first}, {"text": SECOND, "status": second}]})


class ScriptedPlanner:
    def __init__(self) -> None:
        self.replies = [_reply("continue", "now", "todo"), _reply("continue", "done", "now"),
                        _reply("done", "done", "done", ANSWER)]
        self.prompts: list[str] = []
        self._usage: ModelUsage | None = None

    async def generate_judgement(self, prompt: str, **_kwargs) -> str:
        self.prompts.append(prompt)
        self._usage = ModelUsage(provider="anthropic", model="claude-opus-5-5", request_kind="judgement",
                                 input_tokens=100, output_tokens=10, estimated_cost_usd=0.25)
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]

    def latest_usage(self) -> ModelUsage | None:
        return self._usage


def _script(site) -> list[dict]:
    return [call("navigate", url=site.url("/t/form")), say("The form page is open."),
            call("navigate", url=site.url("/t/buttons")), say("The buttons page is open.")]


def test_two_subtasks_end_with_the_planners_answer(monkeypatch, tmp_path: Path, site) -> None:
    monkeypatch.setenv("OPERON_SUBTASK_PLANNER", "on")
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path / "runs"))
    planner = ScriptedPlanner()
    result = asyncio.run(run_script(tmp_path, "Open both pages", _script(site), start_url=site.url("/t/form"),
                                    planner=planner))

    assert result.status is RunStatus.SUCCEEDED and len(planner.prompts) == 3
    assert "The form page is open." in planner.prompts[1]
    plan = result.state.running_plan
    assert [s.status for s in plan.steps] == ["done", "done"] and plan.answer == ANSWER
    rows = result.trace()
    assert [row["executed_action"]["action"]["action_type"] for row in rows] == [
        "navigate", "stop", "navigate", "stop"]
    assert rows[1]["verification_result"]["status"] == "uncertain"
    assert rows[-1]["plan_answer"] == ANSWER
    assert len(list(result.run_dir.glob("step_*/subtask_planner_*_usage.json"))) == 3


def test_the_run_room_shows_the_subtasks_as_the_plan(tmp_path: Path, site, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright.sync_api import expect, sync_playwright

    monkeypatch.setenv("OPERON_SUBTASK_PLANNER", "on")
    planner = ScriptedPlanner()
    with serve_run_room(tmp_path, monkeypatch, _script(site), planner=planner) as (url, model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_context(viewport={"width": 1280, "height": 800}).new_page()
            problems: list[str] = []
            page.on("pageerror", lambda exc: problems.append(str(exc)))
            page.goto(f"{url}/app#key={KEY}")
            page.fill("#task-input", "Open both pages")
            page.get_by_role("button", name="Start", exact=True).click()

            expect(page.locator("#status-pill")).to_have_text("Finished", timeout=90_000)
            expect(page.locator(".plan-item.done")).to_have_count(2)
            summary = page.locator("#run-plan summary")  # a finished run keeps its plan folded under this line
            expect(summary).to_have_text("Plan \u00b7 2 of 2 done")
            summary.click()
            expect(page.locator("#run-plan").get_by_text(SECOND)).to_be_visible()
            expect(page.locator(".step-answer")).to_have_count(1)
            expect(page.locator(".step-answer")).to_contain_text(ANSWER)
            # Three planner calls at $0.25 are in the run's cost. The scripted screen model records no usage, so
            # the page itself rightly says "cost not recorded".
            run_id = page.url.rsplit("/", 1)[-1].split("#")[0]
            usage = summarize_run_usage(run_id)
            assert usage.request_count == 3 and usage.estimated_cost_usd == 0.75
            note = "Your current subtask from the planner (it replaces any earlier one): "
            assert note + FIRST in model.requests[0] and note + SECOND in model.requests[2]
            assert problems == []
        finally:
            browser.close()
