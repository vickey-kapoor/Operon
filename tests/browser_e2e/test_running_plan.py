"""KAN-388 end to end: with OPERON_RUNNING_PLAN on, the model's plan is written, updated and saved.

The scripted model writes a plan in its reasoning text with a click, rewrites it with a step ticked on the next
turn, and ends with an ANSWER line. The run state and run.jsonl hold the updated plan, and the loop ran each
action exactly as the model returned it. Free: the model is a script."""

from __future__ import annotations

import asyncio

import pytest

from operon.models.common import RunStatus

from .harness import call_saying, run_script, say
from .site import grid_point

pytestmark = pytest.mark.browser_e2e

PLAN_1 = "PLAN:\n[>] Fill in the form\n[ ] Send it\n[ ] Say what was sent"
PLAN_2 = "PLAN:\n[x] Fill in the form\n[>] Send it\n[ ] Say what was sent"
PLAN_3 = "PLAN:\n[x] Fill in the form\n[x] Send it\n[x] Say what was sent\nANSWER: Sent the form for Ada."


def test_the_plan_is_written_updated_and_saved(monkeypatch, tmp_path, site, app) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", "on")
    script = [
        call_saying(PLAN_1, "type_text_at", **grid_point("field_name"), text="Ada", press_enter=False),
        call_saying(PLAN_2, "click_at", **grid_point("form_submit")),
        call_saying(PLAN_3, "click_at", **grid_point("form_submit")),
        say("The task is complete."),
    ]
    result = asyncio.run(run_script(tmp_path, "Fill in the form and send it", script, start_url=site.url("/t/form")))
    assert result.status is RunStatus.SUCCEEDED
    assert app.state()["form"]["name"] == "Ada"  # the actions ran as returned
    plan = result.state.running_plan
    assert plan is not None and [s.status for s in plan.steps] == ["done", "done", "done"]
    assert plan.answer == "Sent the form for Ada."
    saved = [row["running_plan"] for row in result.trace()]
    assert saved[0]["steps"][0]["status"] == "now"  # step 1: the plan as first written
    assert saved[1]["steps"][0]["status"] == "done" and saved[1]["steps"][1]["status"] == "now"  # step 2: rewritten
    assert saved[2]["answer"] == "Sent the form for Ada."


def test_with_the_flag_off_nothing_is_saved(monkeypatch, tmp_path, site) -> None:
    monkeypatch.delenv("OPERON_RUNNING_PLAN", raising=False)
    script = [call_saying(PLAN_1, "click_at", **grid_point("form_submit")), say("The task is complete.")]
    result = asyncio.run(run_script(tmp_path, "Send the form", script, start_url=site.url("/t/form")))
    assert result.state.running_plan is None
    assert all(row["running_plan"] is None for row in result.trace())
