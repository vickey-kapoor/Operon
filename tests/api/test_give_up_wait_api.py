"""KAN-634: how the routes, the phone, the report and the CLI show and answer a run that gave up and waits."""

from __future__ import annotations

import asyncio
from datetime import datetime

import pytest

from operon import cli
from operon.agent import control
from operon.agent.policy.thin import OwnDoneVerifier, ThinRecovery
from operon.api.routes import browser, desktop
from operon.api.runtime import loops, tasks
from operon.api.runtime.loops import close_built_runtime
from operon.core.runtime import current_runtime, reset_runtime
from operon.models.common import RunStatus, StepRequest
from operon.models.policy import ActionType, AgentAction
from operon.store import owner as run_owner
from operon.store.checkpoints import mark_interrupted_runs
from tests.api.test_frontdoor import _client, _start, _use
from tests.fixtures.frontdoor import CLICK_SAVE, ScriptedPolicy, build_loop
from tests.fixtures.remote import client as phone
from tests.fixtures.remote import pair_device, set_up_remote

WHY = "a robot check is in the way"
STOP = AgentAction(action_type=ActionType.STOP)


class GivesUp(ScriptedPolicy):
    """A click, then a give-up (a STOP the thin harness reads as one)."""

    async def choose_action(self, *args, **kwargs):
        decision = await super().choose_action(*args, **kwargs)
        if decision.action.action_type is ActionType.STOP:
            return decision.model_copy(update={"rationale": f"Model gave up: {WHY}"})
        return decision


@pytest.fixture(autouse=True)
def scheduled(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    monkeypatch.setenv("OPERON_WAIT_BEFORE_GIVING_UP", "on")
    calls: list[str] = []
    monkeypatch.setattr(tasks, "schedule_auto_run", lambda loop, run_id, max_steps: calls.append(run_id))
    return calls


def _make(monkeypatch, tmp_path, actions=(CLICK_SAVE, STOP)):
    loop, executor = build_loop(monkeypatch, tmp_path, list(actions))
    loop.policy_service = GivesUp(list(actions))
    loop.recovery_manager = ThinRecovery()
    loop.verifier_service = OwnDoneVerifier(gave_up_prefix="Model gave up: ")
    _use(monkeypatch, loop)
    monkeypatch.setattr(browser, "get_agent_loop", lambda: loop)
    monkeypatch.setattr(desktop, "get_desktop_agent_loop", lambda: loop)
    monkeypatch.setattr(loops, "desktop_read_view", lambda: loop)
    return loop, executor


async def _step(loop, run_id: str, count: int = 1) -> None:
    for _ in range(count):
        await loop.step_run(StepRequest(run_id=run_id))


async def _waiting(client, run_id: str, path: str = "/app/api") -> dict:
    return (await client.get(f"{path}/runs/{run_id}")).json()


async def test_the_status_names_the_wait_and_end_is_bound_to_the_question(monkeypatch, tmp_path) -> None:
    async with _client() as client:
        loop, _ = _make(monkeypatch, tmp_path)
        run_id = (await _start(client))["run_id"]
        await _step(loop, run_id, 2)
        body = await _waiting(client, run_id)
        record = await loop.run_store.get_run(run_id)

        assert body["status"] == "waiting_for_user"
        waiting = body["waiting"]
        assert datetime.fromisoformat(waiting.pop("until")).timestamp() == pytest.approx(record.give_up_wait.until)
        assert waiting == {"kind": "gave_up", "gate": None, "reason": WHY, "question": record.question_id()}

        approve = await client.post(f"/app/api/runs/{run_id}/approve", json={})
        bare = await client.post(f"/app/api/runs/{run_id}/decline", json={})
        stale = await client.post(f"/app/api/runs/{run_id}/end", json={"question": "0" * 16})
        assert (approve.status_code, bare.status_code, stale.status_code) == (409, 409, 409)
        assert (await loop.run_store.get_run(run_id)).status is RunStatus.WAITING_FOR_USER

        ended = await client.post(f"/app/api/runs/{run_id}/end", json={"question": waiting["question"]})
        assert ended.status_code == 200, ended.text
        assert ended.json()["status"] == "failed" and ended.json()["waiting"] is None
        again = await client.post(f"/app/api/runs/{run_id}/end", json={})
        assert again.status_code == 409
        report = (await client.get(f"/app/api/runs/{run_id}/report")).json()

    assert "Operon gave up and waited for you 1 time." in report["summary"]
    assert "you took over" not in report["summary"]


async def test_typed_words_go_on_and_the_report_counts_takeovers(monkeypatch, tmp_path, scheduled) -> None:
    async with _client() as client:
        loop, _ = _make(monkeypatch, tmp_path, [CLICK_SAVE, STOP, CLICK_SAVE, STOP])
        run_id = (await _start(client))["run_id"]
        await _step(loop, run_id, 2)
        question = (await _waiting(client, run_id))["waiting"]["question"]
        ok = await client.post(f"/app/api/runs/{run_id}/answer", json={"text": "try Bing", "question": question})
        assert ok.status_code == 200, ok.text
        assert ok.json()["status"] == "running" and control.peek_person_note(run_id) == "try Bing"
        assert run_id == scheduled[-1]
        await _step(loop, run_id, 2)
        await client.post(f"/app/api/runs/{run_id}/takeover")
        taken = await client.post(f"/app/api/runs/{run_id}/end", json={})
        assert taken.status_code == 409
        await client.post(f"/app/api/runs/{run_id}/handback", json={})
        await client.post(f"/app/api/runs/{run_id}/stop")
        report = (await client.get(f"/app/api/runs/{run_id}/report")).json()

    assert "Operon gave up and waited for you 2 times; you took over 1 time." in report["summary"]


async def test_a_stop_while_waiting_stops_as_today_and_drops_the_timer(monkeypatch, tmp_path) -> None:
    async with _client() as client:
        loop, _ = _make(monkeypatch, tmp_path)
        run_id = (await _start(client))["run_id"]
        await _step(loop, run_id, 2)
        timer = current_runtime().run(run_id).give_up_timer
        stopped = await client.post(f"/app/api/runs/{run_id}/stop")

    assert stopped.json()["status"] == "cancelled" and stopped.json()["waiting"] is None
    assert current_runtime().run(run_id).give_up_timer is None
    with pytest.raises(ValueError):
        await loop.end_gave_up(run_id)
    assert timer.cancelling() or timer.cancelled()


async def test_a_restart_keeps_the_wait_and_starts_fifteen_minutes_again(monkeypatch, tmp_path) -> None:
    async with _client() as client:
        loop, _ = _make(monkeypatch, tmp_path)
        run_id = (await _start(client))["run_id"]
        await _step(loop, run_id, 2)
        old = (await loop.run_store.get_run(run_id)).give_up_wait
        current_runtime().run(run_id).give_up_timer.cancel()
        run_owner.release(tmp_path / run_id)
        reset_runtime()
        assert mark_interrupted_runs(tmp_path) == [run_id]
        loop, _ = _make(monkeypatch, tmp_path)

        cut_off = (await _waiting(client, run_id))["waiting"]
        assert cut_off["kind"] == "interrupted"
        await loop.resume_interrupted(run_id)
        waiting = (await _waiting(client, run_id))["waiting"]

    assert waiting["kind"] == "gave_up" and waiting["reason"] == WHY
    assert datetime.fromisoformat(waiting["until"]).timestamp() >= old.until
    assert current_runtime().run(run_id).give_up_timer is not None
    await loop.end_gave_up(run_id)
    assert (await loop.run_store.get_run(run_id)).status is RunStatus.FAILED


async def test_the_phone_sees_needs_you_and_may_end_or_send_words(monkeypatch, tmp_path) -> None:
    loop, _ = _make(monkeypatch, tmp_path, [CLICK_SAVE, STOP, CLICK_SAVE, STOP])
    set_up_remote(monkeypatch, tmp_path, loop)
    async with phone(pair_device()) as c:
        started = await c.post("/api/runs", json={"intent": "Save the form"})
        run_id = started.json()["run_id"]
        await _step(loop, run_id, 2)
        waiting = (await _waiting(c, run_id, "/api"))["waiting"]
        assert waiting["kind"] == "gave_up" and waiting["reason"] == WHY and waiting["until"]
        refused = await c.post(f"/api/runs/{run_id}/approve", json={"question": waiting["question"]})
        no_question = await c.post(f"/api/runs/{run_id}/end", json={})
        assert (refused.status_code, no_question.status_code) == (409, 422)
        assert (await c.post(f"/api/runs/{run_id}/takeover", json={})).status_code in {404, 405}
        ok = await c.post(f"/api/runs/{run_id}/answer", json={"text": "try Bing", "question": waiting["question"]})
        assert ok.status_code == 200, ok.text
        await _step(loop, run_id, 2)
        waiting = (await _waiting(c, run_id, "/api"))["waiting"]
        ended = await c.post(f"/api/runs/{run_id}/end", json={"question": waiting["question"]})

    assert ended.status_code == 200, ended.text
    assert (await loop.run_store.get_run(run_id)).status is RunStatus.FAILED


@pytest.mark.parametrize("replies, ends", [(("end",), "failed"), (("try Bing", "end"), "failed")])
async def test_the_cli_asks_what_to_do(monkeypatch, tmp_path, replies, ends) -> None:
    loop, _ = _make(monkeypatch, tmp_path, [CLICK_SAVE, STOP, CLICK_SAVE, STOP])
    given, asked = list(replies), []
    lines: list[str] = []

    def ask(prompt: str) -> str:
        asked.append(prompt)
        return given.pop(0)

    monkeypatch.setattr(tasks, "schedule_auto_run", _REAL_SCHEDULE)
    code, report = await cli.drive(
        cli.LocalClient(), {"intent": "Save the form", "max_steps": 8}, ask=ask, out=lines.append, poll_s=0.01
    )

    assert code == 1 and report["status"] == ends and not given
    assert asked[0] == "Type what to try / takeover / end: "
    assert f"Operon can't go on. {WHY}" in lines
    assert any(line.startswith("If nobody helps, this task ends at ") for line in lines)


async def test_auto_confirm_ends_it_and_never_answers(monkeypatch, tmp_path) -> None:
    loop, _ = _make(monkeypatch, tmp_path)
    monkeypatch.setenv("OPERON_AUTO_CONFIRM", "on")
    monkeypatch.setattr(tasks, "schedule_auto_run", _REAL_SCHEDULE)
    code, report = await cli.drive(
        cli.LocalClient(), {"intent": "Save the form", "max_steps": 8},
        ask=lambda _: pytest.fail("asked"), out=lambda _: None, interactive=False, poll_s=0.01,
    )

    assert code == 1 and report["status"] == "failed"
    assert (await loop.run_store.get_run(report["run_id"])).approval_count == 0


@pytest.mark.parametrize("path", ["/resume", "/desktop/resume"])
async def test_the_old_resume_routes_say_why_not(monkeypatch, tmp_path, path) -> None:
    async with _client() as client:
        loop, _ = _make(monkeypatch, tmp_path)
        run_id = (await _start(client))["run_id"]
        await _step(loop, run_id, 2)
        refused = await client.post(path, json={"run_id": run_id})
        missing = await client.post(path, json={"run_id": "0" * 32})

    assert refused.status_code == 409 and "nothing to approve" in refused.json()["detail"]
    assert missing.status_code == 404


async def test_a_message_goes_on_with_those_words(monkeypatch, tmp_path, scheduled) -> None:
    async with _client() as client:
        loop, _ = _make(monkeypatch, tmp_path, [CLICK_SAVE, STOP, CLICK_SAVE])
        run_id = (await _start(client))["run_id"]
        await _step(loop, run_id, 2)
        sent = await client.post(f"/app/api/runs/{run_id}/message", json={"note": "try Bing"})
        record = await loop.run_store.get_run(run_id)

    assert sent.status_code == 200 and sent.json() == {"ok": True}
    assert record.status is RunStatus.RUNNING and record.give_up_wait is None
    assert control.peek_person_note(run_id) == "try Bing" and scheduled[-1] == run_id


@pytest.mark.parametrize("how", ["answer", "hand_back"])
async def test_an_older_queued_message_does_not_make_a_yes(monkeypatch, tmp_path, how) -> None:
    async with _client() as client:
        loop, _ = _make(monkeypatch, tmp_path)
        run_id = (await _start(client))["run_id"]
        await _step(loop, run_id, 2)
        control.queue_note(run_id, "sent while it was giving up")

        approve = await client.post(f"/app/api/runs/{run_id}/approve", json={})
        resume = await client.post("/resume", json={"run_id": run_id})
        assert (approve.status_code, resume.status_code) == (409, 409)
        assert control.peek_person_note(run_id) == "sent while it was giving up"

        if how == "answer":
            await client.post(f"/app/api/runs/{run_id}/answer", json={"text": "try Bing"})
        else:
            await client.post(f"/app/api/runs/{run_id}/takeover")
            await client.post(f"/app/api/runs/{run_id}/handback", json={})

    assert (await loop.run_store.get_run(run_id)).status is RunStatus.RUNNING
    assert "sent while it was giving up" in control.peek_person_note(run_id)


@pytest.mark.parametrize("how", ["answer", "hand_back"])
async def test_a_correction_typed_before_the_give_up_is_no_reply_to_it(monkeypatch, tmp_path, how) -> None:
    async with _client() as client:
        loop, _ = _make(monkeypatch, tmp_path, [CLICK_SAVE, STOP, CLICK_SAVE])
        choose = loop.policy_service.choose_action

        async def typed_while_it_gives_up(*args, **kwargs):
            decision = await choose(*args, **kwargs)
            if decision.action.action_type is ActionType.STOP:
                control.set_override_hint(run_id, "use the blue one")  # the live view, while the step runs
            return decision

        loop.policy_service.choose_action = typed_while_it_gives_up
        run_id = (await _start(client))["run_id"]
        await _step(loop, run_id, 2)

        resume = await client.post("/resume", json={"run_id": run_id})
        approve = await client.post(f"/app/api/runs/{run_id}/approve", json={})
        assert (resume.status_code, approve.status_code) == (409, 409)
        assert (await loop.run_store.get_run(run_id)).status is RunStatus.WAITING_FOR_USER

        if how == "answer":
            await client.post(f"/app/api/runs/{run_id}/answer", json={"text": "try Bing"})
        else:
            await client.post(f"/app/api/runs/{run_id}/takeover")
            await client.post(f"/app/api/runs/{run_id}/handback", json={"note": "try Bing"})
        hints: list[str] = []
        loop.perception_service.add_advisory_hints = lambda said, **kwargs: hints.extend(said)
        await _step(loop, run_id)

    read = "\n".join(hints)
    assert "use the blue one" in read and "try Bing" in read
    assert control.consume_override_hint(run_id) is None


async def test_a_resume_that_brings_its_own_words_goes_on(monkeypatch, tmp_path) -> None:
    async with _client() as client:
        loop, _ = _make(monkeypatch, tmp_path)
        run_id = (await _start(client))["run_id"]
        await _step(loop, run_id, 2)
    control.set_override_hint(run_id, "try Bing")  # what the live view's override does, then resumes

    await loop.resume_run(run_id, approve_gated_action=False)

    record = await loop.run_store.get_run(run_id)
    assert record.status is RunStatus.RUNNING and record.approval_count == 0


async def test_shutdown_drops_the_timer_and_leaves_the_run_waiting(monkeypatch, tmp_path) -> None:
    async with _client() as client:
        loop, _ = _make(monkeypatch, tmp_path)
        run_id = (await _start(client))["run_id"]
        await _step(loop, run_id, 2)
    timer = current_runtime().run(run_id).give_up_timer

    await close_built_runtime()
    await asyncio.sleep(0)

    assert timer.cancelled() and current_runtime().run(run_id).give_up_timer is None
    assert (await loop.run_store.get_run(run_id)).status is RunStatus.WAITING_FOR_USER


async def test_no_terminal_ends_it_as_failed(monkeypatch, tmp_path) -> None:
    loop, _ = _make(monkeypatch, tmp_path)
    monkeypatch.setattr(tasks, "schedule_auto_run", _REAL_SCHEDULE)
    lines: list[str] = []
    code, report = await cli.drive(
        cli.LocalClient(), {"intent": "Save the form", "max_steps": 8},
        ask=lambda _: pytest.fail("asked"), out=lines.append, interactive=False, poll_s=0.01,
    )

    assert code == 1 and report["status"] == "failed"
    assert "Operon gave up and nobody is here to help (no terminal to ask): ending the task." in lines
    assert not any(line.startswith("Waiting for you") for line in lines)


_REAL_SCHEDULE = tasks.schedule_auto_run
