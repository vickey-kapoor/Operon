"""The front-door run API (KAN-89): start, follow, approve, decline, take over,
hand back, stop and report, over HTTP against a real loop with scripted model calls."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest

from evals.failure_cause import run_cause
from operon.agent import loop as agent_loop
from operon.api import frontdoor, ws_stream
from operon.api.runtime import loops, tasks
from operon.api.server import app
from operon.environments.remote import GuestUnavailableError
from operon.executor import desktop as desktop_executor
from operon.executor.live_view import LiveViewMixin
from operon.models.common import RunStatus, StepRequest, StopReason
from operon.models.policy import ActionType, AgentAction
from operon.models.verification import VerificationResult, VerificationStatus
from operon.store import background_writer
from operon.store.background_writer import bg_writer
from tests.fixtures.frontdoor import CLICK_SAVE, PURCHASE, build_loop
from tests.fixtures.links import link_dir_or_skip


@pytest.fixture
def scheduled(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    monkeypatch.setattr(tasks, "schedule_auto_run", lambda loop, run_id, max_steps: calls.append(run_id))
    return calls


def _use(monkeypatch: pytest.MonkeyPatch, loop) -> None:
    monkeypatch.setattr(loops, "get_agent_loop", lambda: loop)
    monkeypatch.setattr(loops, "desktop_loop_holds_run", lambda run_id: False)
    monkeypatch.setattr(ws_stream, "publish_event", lambda event: None)


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8080")


async def _start(client: httpx.AsyncClient, **body) -> dict:
    response = await client.post("/app/api/runs", json={"intent": "Save the form", **body})
    assert response.status_code == 202, response.text
    return response.json()


async def test_the_run_api_needs_the_key(monkeypatch) -> None:
    monkeypatch.setenv("API_KEYS", "s3cret")
    async with _client() as client:
        api = await client.get("/app/api/runs/abc")
    assert api.status_code == 401


async def test_the_old_task_page_stays_gone() -> None:
    # The root page stays gone. /app is the Run room now (KAN-389, tests/api/test_runroom_page.py).
    async with _client() as client:
        assert (await client.get("/")).status_code == 404


async def test_start_reports_the_run_and_its_mode(monkeypatch, tmp_path, scheduled) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    async with _client() as client:
        status = await _start(client, permission_mode="ask", max_steps=7)

    assert status["status"] == "pending" and not status["done"]
    assert status["permission_mode"] == "ask" and status["max_steps"] == 7
    assert status["environment"] == "browser"
    assert status["waiting"] is None


async def test_a_browser_run_from_the_page_streams_its_browser(monkeypatch, tmp_path, scheduled) -> None:
    """The page's live view needs the CDP screencast, which only observable mode has."""
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id = (await _start(client))["run_id"]

    assert (await loop.run_store.get_run(run_id)).mode == "observable"


async def test_a_run_from_the_page_closes_its_apps_when_it_ends(monkeypatch, tmp_path, scheduled) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    marked: list[str] = []
    executor.close_apps_when_done = marked.append
    _use(monkeypatch, loop)
    async with _client() as client:
        status = await _start(client)

    assert marked == [status["run_id"]]


async def test_start_refuses_a_bad_mode(monkeypatch, tmp_path) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    async with _client() as client:
        response = await client.post("/app/api/runs", json={"intent": "x", "permission_mode": "yolo"})
    assert response.status_code == 422


async def test_approval_flow_over_http(monkeypatch, tmp_path, scheduled) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id = (await _start(client, permission_mode="ask"))["run_id"]
        await loop.step_run(StepRequest(run_id=run_id))

        status = (await client.get(f"/app/api/runs/{run_id}")).json()
        assert status["waiting"]["kind"] == "approval"
        assert status["waiting"]["reason"].startswith("Approval needed (ask mode)")

        approved = await client.post(f"/app/api/runs/{run_id}/approve")
        assert approved.status_code == 200 and approved.json()["status"] == "running"
        assert scheduled == [run_id]  # the auto-run picks the run up again
        await loop.step_run(StepRequest(run_id=run_id))

        again = await client.post(f"/app/api/runs/{run_id}/approve")
        assert again.status_code == 409  # nothing waits for approval any more

    assert len(executor.executed) == 1


async def test_decline_sends_the_correction_and_does_not_run_the_action(monkeypatch, tmp_path, scheduled) -> None:
    from operon.agent import control

    loop, executor = build_loop(monkeypatch, tmp_path, [PURCHASE])
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id = (await _start(client))["run_id"]
        await loop.step_run(StepRequest(run_id=run_id))
        response = await client.post(f"/app/api/runs/{run_id}/decline", json={"note": "only add it to the cart"})

    assert response.json()["status"] == "running"
    hint = control.consume_override_hint(run_id)
    assert "declined" in hint and "only add it to the cart" in hint
    await loop.step_run(StepRequest(run_id=run_id))
    assert executor.executed == []


async def test_takeover_input_and_hand_back(monkeypatch, tmp_path, scheduled) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id = (await _start(client, permission_mode="auto"))["run_id"]

        refused = await client.post(f"/app/api/runs/{run_id}/input", json={"input_type": "click", "x_ratio": 0.5, "y_ratio": 0.5})
        assert refused.status_code == 409  # the agent is in control

        taken = (await client.post(f"/app/api/runs/{run_id}/takeover")).json()
        assert taken["in_takeover"] and taken["waiting"]["kind"] == "takeover"
        assert (await client.post(f"/app/api/runs/{run_id}/approve")).status_code == 409

        sent = await client.post(f"/app/api/runs/{run_id}/input", json={"input_type": "type", "text": "hello"})
        assert sent.json() == {"ok": True}

        back = (await client.post(f"/app/api/runs/{run_id}/handback", json={"note": "logged in"})).json()

    assert not back["in_takeover"] and back["status"] == "running"
    assert executor.user_inputs[0]["input_type"] == "type" and executor.user_inputs[0]["text"] == "hello"
    assert scheduled == [run_id]


@pytest.mark.parametrize("key", ["ctrl+", "ctrl++c"])
async def test_takeover_input_rejects_empty_chord_parts(monkeypatch, tmp_path, scheduled, key) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    gui = MagicMock()
    gui.KEYBOARD_KEYS = ["ctrl", "c", "+"]
    monkeypatch.setattr(desktop_executor, "pyautogui", gui)
    async with _client() as client:
        run_id = (await _start(client))["run_id"]
        assert (await client.post(f"/app/api/runs/{run_id}/takeover")).status_code == 200
        live = SimpleNamespace(
            _current_run_id=run_id,
            _screen=lambda: {"left": 0, "top": 0, "width": 1280, "height": 800},
        )
        monkeypatch.setattr(executor, "user_input", LiveViewMixin.user_input.__get__(live))
        response = await client.post(f"/app/api/runs/{run_id}/input", json={"input_type": "key", "key": key})

    assert response.status_code == 400
    assert response.json()["detail"] == f"Empty key name in '{key}'; nothing was pressed"
    gui.hotkey.assert_not_called()


async def test_input_rejects_an_unknown_kind(monkeypatch, tmp_path) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id = (await _start(client))["run_id"]
        response = await client.post(f"/app/api/runs/{run_id}/input", json={"input_type": "rm -rf"})
    assert response.status_code == 422


async def test_stop_and_report(monkeypatch, tmp_path, scheduled) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE, PURCHASE])
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id = (await _start(client))["run_id"]
        await loop.step_run(StepRequest(run_id=run_id))  # click runs
        await loop.step_run(StepRequest(run_id=run_id))  # purchase waits
        await client.post(f"/app/api/runs/{run_id}/approve")
        await loop.step_run(StepRequest(run_id=run_id))  # approved purchase runs
        await client.post(f"/app/api/runs/{run_id}/takeover")
        stopped = (await client.post(f"/app/api/runs/{run_id}/stop")).json()
        report = (await client.get(f"/app/api/runs/{run_id}/report")).json()

    assert stopped["done"] and stopped["status"] == "cancelled"
    assert report["outcome"] == "Stopped"
    assert report["approvals"] == 1 and report["takeovers"] == 1
    assert report["summary"] == "Stopped after 3 steps, 1 approval, 1 takeover."
    assert [step["action_type"] for step in report["timeline"]] == ["click", "wait_for_user", "type"]
    assert report["permission_mode"] == "risky"
    assert report["max_steps"] == 25 and report["start_url"] is None  # what Run again restores
    assert report["duration_s"] is not None


async def test_kan_515_stopping_a_waiting_run_saves_a_state_that_reads_as_needs_user(monkeypatch, tmp_path) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [PURCHASE])
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id = (await _start(client))["run_id"]
        await loop.step_run(StepRequest(run_id=run_id))  # purchase waits
        await client.post(f"/app/api/runs/{run_id}/stop")  # what ``operon run`` does with no terminal
    await bg_writer.flush()

    path = loop.run_store.run_log_path(run_id).parent / "state.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    assert state["status"] == "cancelled"
    assert run_cause(state["status"], state["stop_reason"], state.get("failure_cause")) == "needs_user"


async def test_report_duration_comes_from_the_saved_timestamps_after_a_restart(monkeypatch, tmp_path) -> None:
    from datetime import UTC, datetime, timedelta

    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id = (await _start(client))["run_id"]
        await client.post(f"/app/api/runs/{run_id}/stop")
        state = await loop.run_store.get_run(run_id)
        state.started_at = datetime(2026, 1, 1, tzinfo=UTC)
        state.ended_at = state.started_at + timedelta(seconds=42.5)
        from operon.core.runtime import current_runtime

        current_runtime().forget_run(run_id)  # a restart loses the in-memory start and finish times
        report = (await client.get(f"/app/api/runs/{run_id}/report")).json()

    assert report["duration_s"] == 42.5


async def test_unknown_run_is_404(monkeypatch, tmp_path) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    async with _client() as client:
        assert (await client.get("/app/api/runs/nope")).status_code == 404
        assert (await client.get("/app/api/runs/../etc")).status_code == 404


def test_format_report_reads_as_plain_text() -> None:
    text = frontdoor.format_report({
        "outcome": "Done", "intent": "Save the form", "summary": "Done after 2 steps.",
        "final_message": "Saved.", "permission_mode": "risky", "failed_steps": 0,
        "duration_s": 3.2, "cost_usd": 0.0123, "stop_reason": "task_completed", "run_dir": "/tmp/x",
    })
    assert text.splitlines()[0] == "Done: Save the form"
    assert "Last word: Saved." in text and "about $0.0123" in text and "Artifacts: /tmp/x" in text


def test_status_marks_terminal_states_done() -> None:
    assert RunStatus.SUCCEEDED in frontdoor.TERMINAL and RunStatus.WAITING_FOR_USER not in frontdoor.TERMINAL


async def test_a_paused_step_shows_its_before_screenshot(monkeypatch, tmp_path, scheduled) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id = (await _start(client, permission_mode="ask"))["run_id"]
        await loop.step_run(StepRequest(run_id=run_id))  # paused before acting: no after-image
        status = (await client.get(f"/app/api/runs/{run_id}")).json()

    assert status["latest_screenshot"].endswith("before.png")


async def test_the_report_gives_the_stop_answer(monkeypatch, tmp_path, scheduled) -> None:
    from operon.models.policy import ActionType, AgentAction

    answer = "The cheapest 1 TB SSD is the Crucial P3 at $49.99, listed on page 2. " * 3
    loop, _ = build_loop(monkeypatch, tmp_path, [AgentAction(action_type=ActionType.STOP, text=answer)])
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id = (await _start(client, permission_mode="auto"))["run_id"]
        await loop.step_run(StepRequest(run_id=run_id))
        report = (await client.get(f"/app/api/runs/{run_id}/report")).json()

    assert report["final_message"] == answer
    assert report["timeline"][-1]["text"] == answer


def _end_after_the_steps_are_read(monkeypatch, loop, run_id: str) -> None:
    """KAN-636: the run takes its last step right after a read took the step list."""
    event_loop = asyncio.get_running_loop()
    read = frontdoor._steps_and_feed
    reads = []

    def read_then_end(*args):
        result = read(*args)
        if not reads:
            last = loop.step_run(StepRequest(run_id=run_id))
            asyncio.run_coroutine_threadsafe(last, event_loop).result(timeout=30)
        reads.append(1)
        return result

    monkeypatch.setattr(frontdoor, "_steps_and_feed", read_then_end)


async def _one_step_then_done(monkeypatch, tmp_path):
    done = AgentAction(action_type=ActionType.STOP, text="Saved.")
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE, done])
    _use(monkeypatch, loop)

    async def verify(_state, decision, _executed) -> VerificationResult:
        stop = decision.action.action_type is ActionType.STOP
        return VerificationResult(
            status=VerificationStatus.SUCCESS if stop else VerificationStatus.UNCERTAIN, expected_outcome_met=stop,
            stop_condition_met=stop, stop_reason=StopReason.TASK_COMPLETED if stop else None, reason="c")

    monkeypatch.setattr(loop.verifier_service, "verify", verify)
    async with _client() as client:
        run_id = (await _start(client, permission_mode="auto"))["run_id"]
    await loop.step_run(StepRequest(run_id=run_id))
    return loop, run_id


async def test_kan_636_a_run_that_ends_while_its_status_is_read_shows_its_last_step(
    monkeypatch, tmp_path, scheduled
) -> None:
    loop, run_id = await _one_step_then_done(monkeypatch, tmp_path)
    _end_after_the_steps_are_read(monkeypatch, loop, run_id)

    status = await frontdoor.run_status(run_id)

    assert status["done"] and status["step_count"] == 2
    assert [step["step"] for step in status["recent_steps"]] == [1, 2]


async def test_kan_636_a_run_that_ends_while_its_report_is_read_shows_its_last_step(
    monkeypatch, tmp_path, scheduled
) -> None:
    loop, run_id = await _one_step_then_done(monkeypatch, tmp_path)
    _end_after_the_steps_are_read(monkeypatch, loop, run_id)

    report = await frontdoor.build_report(run_id)

    assert report["status"] == "succeeded" and report["steps"] == 2
    assert [step["step"] for step in report["timeline"]] == [1, 2]


async def test_kan_636_a_done_status_waits_for_the_last_step_to_be_written(
    monkeypatch, tmp_path, scheduled
) -> None:
    loop, run_id = await _one_step_then_done(monkeypatch, tmp_path)
    monkeypatch.setattr(bg_writer, "_sync", False)  # tests write inline by default; the app does not
    record = await loop.run_store.get_run(run_id)
    written = threading.Event()
    append = agent_loop.append_step_log

    def append_late(log_path, entry) -> None:
        background_writer._thread_pool.submit(written.wait, 30)  # the row stays queued until released
        append(log_path, entry)

    monkeypatch.setattr(agent_loop, "append_step_log", append_late)
    last = asyncio.ensure_future(loop.step_run(StepRequest(run_id=run_id)))
    try:
        async with asyncio.timeout(10):
            while record.status not in frontdoor.TERMINAL:
                await asyncio.sleep(0.01)
        asked = asyncio.ensure_future(frontdoor.run_status(run_id))
        await asyncio.wait({asked}, timeout=1)
    finally:
        written.set()
    status = await asked
    await last

    assert status["done"]
    assert [step["step"] for step in status["recent_steps"]] == [1, 2]


async def test_kan_636_a_stalled_writer_does_not_hold_up_a_finished_runs_status(
    monkeypatch, tmp_path, scheduled
) -> None:
    loop, run_id = await _one_step_then_done(monkeypatch, tmp_path)
    await loop.step_run(StepRequest(run_id=run_id))
    monkeypatch.setattr(frontdoor, "FLUSH_TIMEOUT_S", 0.1, raising=False)
    monkeypatch.setattr(bg_writer, "_sync", False)
    written = threading.Event()
    background_writer._thread_pool.submit(written.wait, 30)  # another run's write is stuck
    bg_writer.append(tmp_path / "other.log", "x")
    try:
        status = await asyncio.wait_for(frontdoor.run_status(run_id), 10)
    finally:
        written.set()
        await bg_writer.flush()

    assert status["done"]
    assert [step["step"] for step in status["recent_steps"]] == [1, 2]


def _row(why: str, action_type: str = "click", detail: str = "Clicked at (10, 20)") -> dict:
    return {"action_type": action_type, "why": why, "detail": detail, "text": None}


def _record(pause_reason: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(pause_reason=pause_reason, hitl_message=None)


def test_a_failed_gpt_run_gives_the_models_last_real_words_or_the_pause_reason() -> None:
    # KAN-328 / KAN-346: GPT steps carry no written reason (an empty rationale).
    steps = [_row("I'll open the Format menu."), _row(""), _row("")]
    assert frontdoor._final_message(steps, _record()) == "I'll open the Format menu."

    silent = [_row(""), _row("")]
    assert frontdoor._final_message(silent, _record("Step limit reached.")) == "Step limit reached."
    assert frontdoor._final_message(silent, _record()) == "Clicked at (10, 20)"
    assert frontdoor._final_message([], _record("Step limit reached.")) == "Step limit reached."


def test_a_real_last_reason_is_still_the_last_word() -> None:
    assert frontdoor._final_message([_row("Clicking Save.")], _record()) == "Clicking Save."
    assert frontdoor._final_message([_row("")], _record()) == "Clicked at (10, 20)"


async def test_pause_waits_for_you_and_continue_resumes(monkeypatch, tmp_path, scheduled) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id = (await _start(client, permission_mode="auto"))["run_id"]
        paused = (await client.post(f"/app/api/runs/{run_id}/pause")).json()
        assert paused["status"] == "waiting_for_user"
        question = (await loop.run_store.get_run(run_id)).question_id()
        assert paused["waiting"] == {
            "kind": "needs_you", "gate": None, "reason": "Paused by you. Continue when you are ready.",
            "question": question,
        }
        assert (await client.post(f"/app/api/runs/{run_id}/pause")).status_code == 409  # already paused

        resumed = (await client.post(f"/app/api/runs/{run_id}/approve")).json()
        assert resumed["status"] == "running" and resumed["waiting"] is None
        await loop.step_run(StepRequest(run_id=run_id))

    assert len(executor.executed) == 1


async def test_the_run_list_shows_the_newest_runs_first(monkeypatch, tmp_path, scheduled) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    async with _client() as client:
        older = (await _start(client, intent="Sort my Downloads folder"))["run_id"]
        newer = (await _start(client, intent="Archive promotions"))["run_id"]
        await client.post(f"/app/api/runs/{older}/stop")
        await bg_writer.flush()
        os.utime(tmp_path / older / "state.json", (time.time() + 60, time.time() + 60))
        (tmp_path / "not-a-run").mkdir()
        runs = (await client.get("/app/api/runs?limit=5")).json()["runs"]
        one = (await client.get("/app/api/runs?limit=1")).json()["runs"]
        too_many = await client.get("/app/api/runs?limit=500")

    assert [run["run_id"] for run in runs] == [older, newer]  # newest state first
    assert runs[0]["outcome"] == "Stopped" and runs[0]["done"]
    assert runs[1]["intent"] == "Archive promotions" and not runs[1]["done"]
    assert len(one) == 1
    assert too_many.status_code == 422


def test_a_step_the_critic_failed_on_is_not_shown_as_checked() -> None:
    from operon.models.verification import VerificationResult, VerificationStatus

    def result(**kw) -> VerificationResult:
        return VerificationResult(status=VerificationStatus.SUCCESS, expected_outcome_met=True,
                                  stop_condition_met=False, reason="r", **kw)

    assert frontdoor._checked_by(result(critic_model_used=True)) == "critic"
    assert frontdoor._checked_by(result(critic_fallback_reason="critic_unavailable_or_unusable")) == "unchecked"
    # The full harness is gone, so an unchecked step is not "rules" (KAN-194).
    assert frontdoor._checked_by(result()) == "none"


def test_a_step_the_thin_harness_took_on_trust_is_not_checked() -> None:
    from operon.models.verification import VerificationResult, VerificationStatus

    result = VerificationResult(
        status=VerificationStatus.SUCCESS, expected_outcome_met=True, stop_condition_met=False, reason="ran", unchecked=True
    )

    assert frontdoor._checked_by(result) == "none"


def test_format_report_says_a_thin_run_was_checked_by_the_models_own_done() -> None:
    base = {
        "outcome": "Done", "intent": "t", "summary": "Done after 1 step.", "permission_mode": "ask",
        "run_dir": "/x", "timeline": [{"checked_by": "none"}],
    }
    assert "checked by: the model's own done" in frontdoor.format_report(base)
    assert "checked by" not in frontdoor.format_report({**base, "timeline": [{"checked_by": "rules"}]})


async def _finished_run(monkeypatch, tmp_path, verifier) -> tuple[dict, dict, str, bool | None]:
    from operon.models.policy import ActionType, AgentAction

    loop, _ = build_loop(monkeypatch, tmp_path, [AgentAction(action_type=ActionType.STOP, text="Saved.")])
    loop.verifier_service = verifier
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id = (await _start(client, permission_mode="auto"))["run_id"]
        await loop.step_run(StepRequest(run_id=run_id))
        await bg_writer.flush()
        status = (await client.get(f"/app/api/runs/{run_id}")).json()
        report = (await client.get(f"/app/api/runs/{run_id}/report")).json()
        listed = (await client.get("/app/api/runs?limit=1")).json()["runs"][0]
    assert listed["run_id"] == run_id
    return status, report, listed["outcome"], listed["done_checked"]


async def test_a_done_nothing_checked_says_model_says_done(monkeypatch, tmp_path, scheduled) -> None:
    from operon.agent.policy.thin import OwnDoneVerifier

    status, report, listed, listed_checked = await _finished_run(monkeypatch, tmp_path, OwnDoneVerifier())

    assert report["status"] == "succeeded"  # the status (and the exit code) stays as it was
    assert report["outcome"] == "Model says done" and report["done_checked"] is False
    assert report["summary"].startswith("Model says done after 1 step")
    assert frontdoor.format_report(report).startswith("Model says done: Save the form")
    assert status["outcome"] == "Model says done" and status["done_checked"] is False
    assert listed == "Model says done" and listed_checked is False


async def test_a_checked_done_still_says_done(monkeypatch, tmp_path, scheduled) -> None:
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from operon.models.common import StopReason
    from operon.models.verification import VerificationResult, VerificationStatus

    checked = VerificationResult(
        status=VerificationStatus.SUCCESS, expected_outcome_met=True, stop_condition_met=True,
        reason="Model says done; independent check agrees", stop_reason=StopReason.TASK_COMPLETED,
        critic_model_used=True,
    )
    status, report, listed, listed_checked = await _finished_run(
        monkeypatch, tmp_path, SimpleNamespace(verify=AsyncMock(return_value=checked))
    )

    assert report["status"] == "succeeded"
    assert report["outcome"] == "Done" and report["done_checked"] is True
    assert status["outcome"] == "Done" and listed == "Done" and listed_checked is True


def test_only_a_succeeded_run_can_be_model_says_done() -> None:
    from types import SimpleNamespace

    from operon.models.verification import VerificationResult, VerificationStatus

    unchecked = VerificationResult(
        status=VerificationStatus.SUCCESS, expected_outcome_met=True, stop_condition_met=True, reason="r", unchecked=True
    )
    failed = SimpleNamespace(status=RunStatus.FAILED, verification_history=[unchecked])
    old = SimpleNamespace(status=RunStatus.SUCCEEDED, verification_history=[])  # a run that kept no verdict

    assert frontdoor.done_checked(failed) is None and frontdoor.outcome_label(failed) == "Failed"
    assert frontdoor.done_checked(old) is None and frontdoor.outcome_label(old) == "Done"


async def test_only_the_last_verdict_decides_the_label(monkeypatch, tmp_path, scheduled) -> None:
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from operon.models.common import StopReason
    from operon.models.policy import ActionType, AgentAction
    from operon.models.verification import VerificationResult, VerificationStatus

    ran = VerificationResult(status=VerificationStatus.SUCCESS, expected_outcome_met=True,
                             stop_condition_met=False, reason="ran", unchecked=True)
    checked = VerificationResult(status=VerificationStatus.SUCCESS, expected_outcome_met=True,
                                 stop_condition_met=True, reason="checked",
                                 stop_reason=StopReason.TASK_COMPLETED, critic_model_used=True)
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE, AgentAction(action_type=ActionType.STOP, text="Saved.")])
    loop.verifier_service = SimpleNamespace(verify=AsyncMock(side_effect=[ran, checked]))
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id = (await _start(client, permission_mode="auto"))["run_id"]
        await loop.step_run(StepRequest(run_id=run_id))
        await loop.step_run(StepRequest(run_id=run_id))
        report = (await client.get(f"/app/api/runs/{run_id}/report")).json()

    assert report["status"] == "succeeded" and report["steps"] == 2
    assert report["outcome"] == "Done" and report["done_checked"] is True


def _saved_step(index: int, rationale: str) -> SimpleNamespace:
    action = SimpleNamespace(action_type=SimpleNamespace(value="click"), text=None)
    return SimpleNamespace(
        step_index=index,
        earlier_attempts=[],
        executed_action=SimpleNamespace(action=action, success=True, detail="Clicked at (10, 20)"),
        verification_result=SimpleNamespace(status=SimpleNamespace(value="success")),
        policy_decision=SimpleNamespace(rationale=rationale),
        before_artifact_path=None,
    )


@pytest.mark.parametrize("stand_in", ["openai-computer-use", "computer_use", "Task complete."])
def test_a_run_saved_before_kan_346_reports_the_real_words_not_the_stand_in(monkeypatch, stand_in) -> None:
    saved = [_saved_step(1, "I'll open the Format menu."), _saved_step(2, stand_in)]

    class FakeStepLog(SimpleNamespace):
        pass

    entries = [FakeStepLog(**vars(item)) for item in saved]
    monkeypatch.setattr(frontdoor, "StepLog", FakeStepLog)
    monkeypatch.setattr(frontdoor, "load_run_replay", lambda run_id, root_dir=None: entries)
    monkeypatch.setattr(frontdoor, "_action_summary", lambda action: "click")
    monkeypatch.setattr(frontdoor, "_checked_by", lambda result: "none")
    monkeypatch.setattr(frontdoor, "_screenshot", lambda entry: None)
    loop = SimpleNamespace(run_store=SimpleNamespace(root_dir="."))

    steps = frontdoor._steps(loop, "run-1")

    assert [s["why"] for s in steps] == ["I'll open the Format menu.", ""]
    assert frontdoor._final_message(steps, _record()) == "I'll open the Format menu."


def test_an_unreadable_model_registry_still_gives_a_report(monkeypatch) -> None:
    from operon.agent.backends.model_adapter import registry

    def broken(*args, **kwargs):
        raise registry.ModelRegistryError("cannot read model registry")

    monkeypatch.setattr(registry, "load_registry", broken)
    from operon.api.legacy_rationale import LEGACY_RATIONALES

    assert frontdoor._legacy_rationales() == LEGACY_RATIONALES


def test_a_malformed_model_registry_still_gives_a_report(monkeypatch) -> None:
    from operon.agent.backends.model_adapter import registry
    from operon.api.legacy_rationale import LEGACY_RATIONALES

    def broken(*args, **kwargs):
        raise TypeError("got multiple values for keyword argument 'name'")

    monkeypatch.setattr(registry, "load_registry", broken)
    assert frontdoor._legacy_rationales() == LEGACY_RATIONALES


def test_the_stand_in_rationales_older_runs_saved_are_hidden() -> None:
    from operon.api.legacy_rationale import shown_rationale

    for text in ("No action proposed.", "The model asked for confirmation.", "Task complete."):
        assert shown_rationale(text, frozenset()) == text  # only the stand-in set hides them
        assert shown_rationale(text) == ""


def test_a_run_id_that_leaves_the_runs_folder_never_has_its_secret_steps_read(tmp_path) -> None:
    root = tmp_path / "runs"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()  # a folder next to the runs root that a "../outside" id would reach
    loop = SimpleNamespace(run_store=SimpleNamespace(root_dir=str(root)))
    step = {"step": 1, "screenshot": str(outside / "step_1" / "before.png")}

    assert frontdoor._public_screenshot(loop, "../outside", step) is None
    assert frontdoor._public_screenshot(loop, "run-1", step) == step["screenshot"]


def test_the_run_room_list_skips_a_run_folder_linked_out_of_the_root(monkeypatch, tmp_path) -> None:
    from operon.models.state import AgentState

    root, archive = tmp_path / "runs", tmp_path / "archive" / "run-old"
    for folder, run_id in ((root / "run-good", "run-good"), (archive, "run-old")):
        folder.mkdir(parents=True)
        (folder / "state.json").write_text(
            AgentState(run_id=run_id, intent="x", status=RunStatus.FAILED, step_count=0).model_dump_json(), encoding="utf-8"
        )
    link_dir_or_skip(root / "run-old", archive)
    loop = SimpleNamespace(run_store=SimpleNamespace(root_dir=str(root)))
    monkeypatch.setattr(frontdoor._loops, "get_agent_loop", lambda: loop)

    assert [run["run_id"] for run in frontdoor.recent_runs()] == ["run-good"]


def test_a_run_kept_only_in_memory_keeps_its_screenshot(tmp_path) -> None:
    loop = SimpleNamespace(run_store=SimpleNamespace())  # no root_dir: nothing on disk to judge by
    step = {"step": 1, "screenshot": str(tmp_path / "step_1" / "before.png")}

    assert frontdoor._public_screenshot(loop, "run-1", step) == step["screenshot"]


def test_the_run_room_list_skips_a_folder_whose_state_names_another_run(monkeypatch, tmp_path) -> None:
    from operon.models.state import AgentState

    root = tmp_path / "runs"
    for folder, run_id in (("run-good", "run-good"), ("run-copy", "run-good")):
        (root / folder).mkdir(parents=True)
        (root / folder / "state.json").write_text(
            AgentState(run_id=run_id, intent="x", status=RunStatus.FAILED, step_count=0).model_dump_json(), encoding="utf-8"
        )
    loop = SimpleNamespace(run_store=SimpleNamespace(root_dir=str(root)))
    monkeypatch.setattr(frontdoor._loops, "get_agent_loop", lambda: loop)

    assert [run["run_id"] for run in frontdoor.recent_runs()] == ["run-good"]


async def test_takeover_input_that_got_no_answer_is_a_502(monkeypatch, tmp_path, scheduled) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    said = "The run environment gave no good answer; your input may have run."

    async def lost(run_id, **kwargs):
        raise GuestUnavailableError(said)

    async with _client() as client:
        run_id = (await _start(client, permission_mode="auto"))["run_id"]
        assert (await client.post(f"/app/api/runs/{run_id}/takeover")).status_code == 200
        monkeypatch.setattr(executor, "user_input", lost)
        response = await client.post(f"/app/api/runs/{run_id}/input", json={"input_type": "type", "text": "hi"})

    assert response.status_code == 502 and response.json()["detail"] == said
