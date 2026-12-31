"""KAN-473: a yes counts only for the question the person saw.

The person presses Pause while a step is in flight; the step then stops at a question of its own. The
old "Continue" must not answer that question, neither before nor after it is saved."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from operon.agent import control
from operon.agent.policy.trust_gate import TrustGate
from operon.api import ws_stream
from operon.api.routes import browser, desktop
from operon.api.runtime import loops, tasks
from operon.models.common import RunStatus, StepRequest
from operon.models.policy import ActionType, AgentAction
from tests.api.test_frontdoor import _client, _start, _use
from tests.fixtures.frontdoor import CLICK_SAVE, PURCHASE, build_loop


@pytest.fixture
def scheduled(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    monkeypatch.setattr(tasks, "schedule_auto_run", lambda loop, run_id, max_steps: calls.append(run_id))
    return calls


class _Held:
    """Holds the model call (and the pause message) until the test lets them go."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, loop) -> None:
        self.deciding, self.decide = asyncio.Event(), asyncio.Event()
        self.writing, self.write = asyncio.Event(), asyncio.Event()
        choose = loop.policy_service.choose_action

        async def slow_choose(*args, **kwargs):
            self.deciding.set()
            await self.decide.wait()
            return await choose(*args, **kwargs)

        async def slow_message(**_kwargs):
            self.writing.set()
            await self.write.wait()
            return "help"

        loop.policy_service.choose_action = slow_choose
        monkeypatch.setattr("operon.agent.hitl.generate_hitl_message", slow_message)


async def _paused_in_flight(monkeypatch, client, loop, held: _Held | None = None, **body):
    """A run paused by the person while its first step asks the model. Returns (run_id, held, step, waiting)."""
    held = held or _Held(monkeypatch, loop)
    run_id = (await _start(client, **body))["run_id"]
    step = asyncio.create_task(loop.step_run(StepRequest(run_id=run_id)))
    await held.deciding.wait()
    paused = (await client.post(f"/app/api/runs/{run_id}/pause")).json()
    assert paused["waiting"]["reason"].startswith("Paused by you")
    return run_id, held, step, paused["waiting"]


async def _status(client, run_id: str) -> dict:
    return (await client.get(f"/app/api/runs/{run_id}")).json()


async def _approve(client, run_id: str, **body):
    return await client.post(f"/app/api/runs/{run_id}/approve", json=body or None)


async def test_an_old_continue_does_not_approve_the_question_asked_after_it(monkeypatch, tmp_path, scheduled) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [PURCHASE])
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id, held, step, old = await _paused_in_flight(monkeypatch, client, loop)
        held.write.set()
        held.decide.set()
        await step

        refused = await _approve(client, run_id, question=old["question"])

        assert refused.status_code == 409 and "something else" in refused.json()["detail"]
        now = await _status(client, run_id)
        assert now["status"] == "waiting_for_user" and now["waiting"]["gate"] == "trust"
        assert now["waiting"]["question"] != old["question"]
        assert executor.executed == [] and scheduled == []
        assert (await loop.run_store.get_run(run_id)).approval_count == 0

        ok = await _approve(client, run_id, question=now["waiting"]["question"])
        assert ok.status_code == 200
        await loop.step_run(StepRequest(run_id=run_id))

    assert len(executor.executed) == 1


async def test_no_yes_counts_while_the_question_is_being_written(monkeypatch, tmp_path, scheduled) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [PURCHASE])
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id, held, step, old = await _paused_in_flight(monkeypatch, client, loop)
        held.decide.set()
        await held.writing.wait()

        mid = await _status(client, run_id)
        assert mid["waiting"] == {"kind": "asking", "gate": None, "reason": "Operon is still writing its question; look again in a moment."}
        for body in ({"question": old["question"]}, {}):
            refused = await _approve(client, run_id, **body)
            assert refused.status_code == 409 and "still writing" in refused.json()["detail"], body

        held.write.set()
        await step
        assert (await _status(client, run_id))["waiting"]["kind"] == "approval"
        declined = await client.post(f"/app/api/runs/{run_id}/decline", json={})
        assert declined.status_code == 200
        await loop.step_run(StepRequest(run_id=run_id))

    assert executor.executed == []


async def test_a_held_gate_that_is_not_saved_yet_takes_no_yes(monkeypatch, tmp_path, scheduled) -> None:
    """The gate is armed before the pause is entered; a yes in between is refused too."""
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id = (await _start(client))["run_id"]
        await client.post(f"/app/api/runs/{run_id}/pause")
        loop._scratch(run_id).pending_gate = (loop._gate_fingerprint(PURCHASE), "trust", "", "confirm")

        assert (await _status(client, run_id))["waiting"]["kind"] == "asking"
        assert (await _approve(client, run_id)).status_code == 409
        assert loop._scratch(run_id).approved_gate_action is None


async def test_the_old_continue_still_works_when_the_step_finishes_normally(monkeypatch, tmp_path, scheduled) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id, held, step, old = await _paused_in_flight(monkeypatch, client, loop)
        held.decide.set()
        await step

        now = await _status(client, run_id)
        assert now["step_count"] == 1 and now["waiting"]["question"] == old["question"]
        assert (await _approve(client, run_id, question=old["question"])).status_code == 200

    assert len(executor.executed) == 1


@pytest.mark.parametrize("plan", [None, ["Click Save"]])
async def test_an_old_continue_does_not_ok_a_plan(monkeypatch, tmp_path, scheduled, plan) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id, held, step, old = await _paused_in_flight(monkeypatch, client, loop, review_plan=True)
        held.write.set()
        held.decide.set()
        await step

        body = {"question": old["question"], **({} if plan is None else {"plan": plan})}
        refused = await _approve(client, run_id, **body)

        assert refused.status_code == 409 and "something else" in refused.json()["detail"]
        record = await loop.run_store.get_run(run_id)
        assert record.status is RunStatus.WAITING_FOR_USER and record.plan_review == "waiting"
        assert control.peek_override_hint(run_id) is None and executor.executed == []

        question = (await _status(client, run_id))["waiting"]["question"]
        assert (await _approve(client, run_id, **{**body, "question": question})).status_code == 200


async def test_an_old_continue_does_not_answer_the_models_own_question(monkeypatch, tmp_path, scheduled) -> None:
    ask = AgentAction(action_type=ActionType.WAIT_FOR_USER, text="Which account should I use?")
    loop, _ = build_loop(monkeypatch, tmp_path, [ask])
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id, held, step, old = await _paused_in_flight(monkeypatch, client, loop)
        held.write.set()
        held.decide.set()
        await step

        assert (await _approve(client, run_id, question=old["question"])).status_code == 409
        now = (await _status(client, run_id))["waiting"]
        assert now["kind"] == "needs_you" and now["reason"] == "Which account should I use?"
        assert (await _approve(client, run_id, question=now["question"])).status_code == 200


async def test_the_question_id_is_the_same_after_a_restart(monkeypatch, tmp_path, scheduled) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [PURCHASE])
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id = (await _start(client))["run_id"]
        await loop.step_run(StepRequest(run_id=run_id))
        before = (await _status(client, run_id))["waiting"]["question"]

        restarted, executor = build_loop(monkeypatch, tmp_path, [PURCHASE])
        _use(monkeypatch, restarted)
        assert (await _status(client, run_id))["waiting"]["question"] == before
        assert (await _approve(client, run_id, question=before)).status_code == 200
        await restarted.step_run(StepRequest(run_id=run_id))

    assert len(executor.executed) == 1


async def test_a_yes_with_no_question_still_answers_a_saved_one(monkeypatch, tmp_path, scheduled) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [PURCHASE])
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id = (await _start(client))["run_id"]
        await loop.step_run(StepRequest(run_id=run_id))
        assert (await _approve(client, run_id)).status_code == 200


async def _waiting_at_a_gate(monkeypatch, tmp_path: Path):
    loop, _ = build_loop(monkeypatch, tmp_path, [PURCHASE], gate=TrustGate(enabled=True, confirm=("purchase",)))
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id = (await _start(client))["run_id"]
    await loop.step_run(StepRequest(run_id=run_id))
    return loop, run_id


async def test_resume_refuses_another_question_with_409(monkeypatch, tmp_path, scheduled) -> None:
    loop, run_id = await _waiting_at_a_gate(monkeypatch, tmp_path)
    monkeypatch.setattr(browser, "get_agent_loop", lambda: loop)
    async with _client() as client:
        refused = await client.post("/resume", json={"run_id": run_id, "question": "0" * 16})
        assert refused.status_code == 409 and "something else" in refused.json()["detail"]
        question = (await _status(client, run_id))["waiting"]["question"]
        assert (await client.post("/resume", json={"run_id": run_id, "question": question})).status_code == 200


async def test_desktop_resume_refuses_another_question_before_it_starts_a_machine(
    monkeypatch, tmp_path, scheduled
) -> None:
    loop, run_id = await _waiting_at_a_gate(monkeypatch, tmp_path)
    started: list[str] = []

    async def ensure(saved) -> None:
        started.append(saved.run_id)

    async def saved_run(wanted: str):
        return await loop.run_store.get_run(wanted)

    monkeypatch.setattr(desktop, "_saved_run", saved_run)
    monkeypatch.setattr(loops, "ensure_desktop_provider_for_run", ensure)
    monkeypatch.setattr(desktop, "get_desktop_agent_loop", lambda: loop)
    async with _client() as client:
        refused = await client.post("/desktop/resume", json={"run_id": run_id, "question": "0" * 16})
    assert refused.status_code == 409 and started == []


async def test_the_live_view_resume_passes_the_question(monkeypatch, tmp_path, scheduled) -> None:
    loop, run_id = await _waiting_at_a_gate(monkeypatch, tmp_path)
    events: list[dict] = []
    monkeypatch.setattr(ws_stream, "publish_event", events.append)
    ws_stream.set_active_run(run_id, loop=loop)

    await ws_stream._handle_control({"type": "resume", "run_id": run_id, "question": "0" * 16})

    assert "something else" in events[-1]["error"]
    assert (await loop.run_store.get_run(run_id)).status is RunStatus.WAITING_FOR_USER
    record = await loop.run_store.get_run(run_id)
    await ws_stream._handle_control({"type": "resume", "run_id": run_id, "question": record.question_id()})
    assert "error" not in events[-1]


async def test_the_same_words_asked_twice_are_two_questions(monkeypatch, tmp_path, scheduled) -> None:
    ask = AgentAction(action_type=ActionType.WAIT_FOR_USER, text="Which account should I use?")
    loop, _ = build_loop(monkeypatch, tmp_path, [ask])
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id = (await _start(client))["run_id"]
        await loop.step_run(StepRequest(run_id=run_id))
        first = (await _status(client, run_id))["waiting"]["question"]
        assert (await _approve(client, run_id, question=first)).status_code == 200
        await loop.step_run(StepRequest(run_id=run_id))

        refused = await _approve(client, run_id, question=first)

        assert refused.status_code == 409 and "something else" in refused.json()["detail"]
        second = (await _status(client, run_id))["waiting"]["question"]
        assert (await _approve(client, run_id, question=second)).status_code == 200


async def test_an_opening_start_page_is_not_a_question_to_answer(monkeypatch, tmp_path, scheduled) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    opening, finish = asyncio.Event(), asyncio.Event()

    async def slow_open(run_id: str, url: str) -> None:
        opening.set()
        await finish.wait()

    monkeypatch.setattr(loop, "_open_approved_start_url", slow_open)
    async with _client() as client:
        run_id = (await _start(client, permission_mode="ask", start_url="https://example.com"))["run_id"]
        question = (await _status(client, run_id))["waiting"]["question"]
        first = asyncio.create_task(_approve(client, run_id, question=question))
        await opening.wait()

        said = "Operon is opening the start page you approved."
        assert (await _status(client, run_id))["waiting"] == {"kind": "asking", "gate": None, "reason": said}
        again = await _approve(client, run_id, question=question)
        assert again.status_code == 409 and again.json()["detail"] == said

        finish.set()
        assert (await first).status_code == 200


@pytest.mark.parametrize("answer", ["approve", "decline"])
async def test_a_later_pause_does_not_show_the_answered_question(monkeypatch, tmp_path, scheduled, answer) -> None:
    loop, run_id = await _waiting_at_a_gate(monkeypatch, tmp_path)
    async with _client() as client:
        old = (await _status(client, run_id))["waiting"]["reason"]
        assert (await client.post(f"/app/api/runs/{run_id}/{answer}", json={})).status_code == 200
        await loop.pause_run(run_id)  # POST /run/{id}/pause, the live view's pause, a takeover in flight

        assert (await loop.run_store.get_run(run_id)).hitl_message is None
        now = (await _status(client, run_id))["waiting"]
        assert now["reason"] == "Paused." and now["reason"] != old


async def test_words_for_another_question_are_not_kept(monkeypatch, tmp_path, scheduled) -> None:
    loop, run_id = await _waiting_at_a_gate(monkeypatch, tmp_path)
    async with _client() as client:
        refused = await client.post(
            f"/app/api/runs/{run_id}/decline", json={"note": "savings, go ahead", "question": "0" * 16}
        )
        assert refused.status_code == 409 and "something else" in refused.json()["detail"]
        assert control.peek_override_hint(run_id) is None and scheduled == []
        record = await loop.run_store.get_run(run_id)
        assert record.status is RunStatus.WAITING_FOR_USER and record.pending_approval is not None

        question = (await _status(client, run_id))["waiting"]["question"]
        accepted = await client.post(
            f"/app/api/runs/{run_id}/decline", json={"note": "savings, go ahead", "question": question}
        )
        assert accepted.status_code == 200
        assert "savings, go ahead" in control.peek_override_hint(run_id)


async def test_a_bare_no_is_accepted_whatever_question_it_names(monkeypatch, tmp_path, scheduled) -> None:
    loop, run_id = await _waiting_at_a_gate(monkeypatch, tmp_path)
    async with _client() as client:
        declined = await client.post(f"/app/api/runs/{run_id}/decline", json={"note": "  ", "question": "0" * 16})
    assert declined.status_code == 200
    assert (await loop.run_store.get_run(run_id)).status is RunStatus.RUNNING


async def test_words_are_not_taken_while_the_question_is_being_written(monkeypatch, tmp_path, scheduled) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [PURCHASE])
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id, held, step, old = await _paused_in_flight(monkeypatch, client, loop)
        held.decide.set()
        await held.writing.wait()

        refused = await client.post(f"/app/api/runs/{run_id}/decline", json={"note": "go ahead"})

        assert refused.status_code == 409 and "still writing" in refused.json()["detail"]
        assert control.peek_override_hint(run_id) is None
        held.write.set()
        await step
