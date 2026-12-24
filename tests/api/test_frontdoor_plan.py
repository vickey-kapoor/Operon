"""KAN-393: the plan pause through the run API: OK it, edit it, or ask for another."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from operon.agent import control
from operon.api import frontdoor, plan_view
from operon.api.runtime import tasks
from operon.core.vault import SecretError
from operon.models.common import RunStatus, StepRequest
from operon.models.plan import PlanStep, RunningPlan
from operon.models.policy import ActionType
from tests.api.test_frontdoor import _client, _start, _use
from tests.fixtures.frontdoor import CLICK_SAVE, build_loop

LONG = "Fill in the form " + "x" * 300
PLAN = f"PLAN:\n[x] Open the page\n[>] {LONG}\n[ ] Place the order"


@pytest.fixture
def scheduled(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    monkeypatch.setattr(tasks, "schedule_auto_run", lambda loop, run_id, max_steps: calls.append(run_id))
    return calls


async def _paused(monkeypatch, tmp_path, client):
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE, CLICK_SAVE])
    choose = loop.policy_service.choose_action

    async def choose_action(*args, **kwargs):
        return (await choose(*args, **kwargs)).model_copy(update={"rationale": PLAN})

    loop.policy_service.choose_action = choose_action
    _use(monkeypatch, loop)
    run_id = (await _start(client, review_plan=True))["run_id"]
    await loop.step_run(StepRequest(run_id=run_id))
    return loop, executor, run_id


def _lines(status: dict) -> list[str]:
    return [step["text"] for step in status["plan"]["steps"]]


async def test_the_status_says_it_waits_on_the_plan(monkeypatch, tmp_path, scheduled) -> None:
    async with _client() as client:
        loop, _, run_id = await _paused(monkeypatch, tmp_path, client)
        status = (await client.get(f"/app/api/runs/{run_id}")).json()

    assert status["waiting"] == {
        "question": (await loop.run_store.get_run(run_id)).question_id(),
        "kind": "plan", "gate": None, "reason": "Check the plan before Operon starts. No action has run yet.",
    }
    assert _lines(status)[0] == "Open the page" and _lines(status)[1].endswith("…")


@pytest.mark.parametrize("unchanged", [False, True])
async def test_an_ok_with_no_body_or_the_shown_lines_runs_the_held_action(
    monkeypatch, tmp_path, scheduled, unchanged
) -> None:
    async with _client() as client:
        loop, executor, run_id = await _paused(monkeypatch, tmp_path, client)
        shown = _lines((await client.get(f"/app/api/runs/{run_id}")).json())
        body = {"json": {"plan": [f"  {line} " for line in shown] + [""]}} if unchanged else {}
        response = await client.post(f"/app/api/runs/{run_id}/approve", **body)
        assert response.status_code == 200, response.text
        record = await loop.run_store.get_run(run_id)
        assert record.plan_review == "done" and record.running_plan.steps[1].text == LONG
        assert control.consume_override_hint(run_id) is None
        await loop.step_run(StepRequest(run_id=run_id))

    assert [a.action_type for a in executor.executed] == [ActionType.CLICK]


async def test_an_edit_keeps_the_full_lines_and_tells_the_model(monkeypatch, tmp_path, scheduled) -> None:
    async with _client() as client:
        loop, _, run_id = await _paused(monkeypatch, tmp_path, client)
        shown = _lines((await client.get(f"/app/api/runs/{run_id}")).json())
        response = await client.post(
            f"/app/api/runs/{run_id}/approve", json={"plan": ["Sign   in first", shown[1], shown[0]]}
        )
        assert response.status_code == 200, response.text
        record = await loop.run_store.get_run(run_id)

    assert [(s.text, s.status) for s in record.running_plan.steps] == [
        ("Sign in first", "todo"), (LONG, "now"), ("Open the page", "done"),
    ]
    assert record.plan_review == "done" and record.running_plan.answer is None
    hint = control.consume_override_hint(run_id)
    assert hint.startswith(control.PLAN_EDIT_HINT) and f"[>] {LONG}" in hint
    assert control.person_words(hint) == "Steps I wrote: Sign in first. Steps I took out: Place the order."


async def test_removing_the_current_step_moves_now_to_the_first_not_done(monkeypatch, tmp_path, scheduled) -> None:
    async with _client() as client:
        loop, _, run_id = await _paused(monkeypatch, tmp_path, client)
        await client.post(f"/app/api/runs/{run_id}/approve", json={"plan": ["Open the page", "Place the order"]})
        record = await loop.run_store.get_run(run_id)

    assert [(s.text, s.status) for s in record.running_plan.steps] == [
        ("Open the page", "done"), ("Place the order", "now"),
    ]


def test_a_masked_line_keeps_the_real_text(monkeypatch) -> None:
    record = SimpleNamespace(running_plan=RunningPlan(steps=[PlanStep(text="Type hunter2", status="now")]))
    monkeypatch.setattr(frontdoor, "plan_field", lambda _: {"steps": [{"text": "Type ***", "status": "now"}]})
    assert frontdoor._edited_plan(record, ["Type ***"]) is None
    plan, _ = frontdoor._edited_plan(record, ["Type ***", "Press Enter"])
    assert [(s.text, s.status) for s in plan.steps] == [("Type hunter2", "now"), ("Press Enter", "todo")]


async def test_a_withheld_plan_cannot_be_edited_but_can_be_okd(monkeypatch, tmp_path, scheduled) -> None:
    def unreadable():
        raise SecretError("unreadable")

    async with _client() as client:
        _, _, run_id = await _paused(monkeypatch, tmp_path, client)
        monkeypatch.setattr(plan_view, "default_masker", lambda: SimpleNamespace(needles=unreadable))
        refused = await client.post(f"/app/api/runs/{run_id}/approve", json={"plan": ["Do it"]})
        assert refused.status_code == 409 and "cannot be edited" in refused.json()["detail"]
        assert (await client.post(f"/app/api/runs/{run_id}/approve")).status_code == 200


@pytest.mark.parametrize("plan", [[], ["", "  "], [f"s{i}" for i in range(9)], ["y" * 501]])
async def test_a_bad_plan_is_422_and_changes_nothing(monkeypatch, tmp_path, scheduled, plan) -> None:
    async with _client() as client:
        loop, _, run_id = await _paused(monkeypatch, tmp_path, client)
        response = await client.post(f"/app/api/runs/{run_id}/approve", json={"plan": plan})
        record = await loop.run_store.get_run(run_id)

    assert response.status_code == 422, response.text
    assert record.status is RunStatus.WAITING_FOR_USER and record.plan_review == "waiting"


async def test_a_plan_for_a_run_that_is_not_waiting_on_one_is_409(monkeypatch, tmp_path, scheduled) -> None:
    async with _client() as client:
        loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
        _use(monkeypatch, loop)
        run_id = (await _start(client, permission_mode="ask"))["run_id"]
        await loop.step_run(StepRequest(run_id=run_id))
        response = await client.post(f"/app/api/runs/{run_id}/approve", json={"plan": ["Do it"]})
        record = await loop.run_store.get_run(run_id)

    assert response.status_code == 409 and record.status is RunStatus.WAITING_FOR_USER
    assert executor.executed == [] and record.running_plan is None


async def test_a_refused_resume_puts_the_plan_back(monkeypatch, tmp_path, scheduled) -> None:
    async def refuse(*args, **kwargs):
        raise ValueError("not now")

    async with _client() as client:
        loop, _, run_id = await _paused(monkeypatch, tmp_path, client)
        monkeypatch.setattr(tasks, "resume_and_schedule", refuse)
        response = await client.post(f"/app/api/runs/{run_id}/approve", json={"plan": ["Do something else"]})
        record = await loop.run_store.get_run(run_id)

    assert response.status_code == 409
    assert record.plan_review == "waiting" and record.running_plan.steps[1].text == LONG
    assert control.peek_override_hint(run_id) is None


async def test_decline_asks_for_a_new_plan(monkeypatch, tmp_path, scheduled) -> None:
    async with _client() as client:
        loop, executor, run_id = await _paused(monkeypatch, tmp_path, client)
        await client.post(f"/app/api/runs/{run_id}/decline", json={"note": "search first"})
        hint = control.peek_override_hint(run_id)
        record = await loop.run_store.get_run(run_id)

    assert hint == control.PLAN_DECLINE_HINT + control.DECLINE_INSTEAD + "search first"
    assert record.plan_review == "wanted" and executor.executed == []
