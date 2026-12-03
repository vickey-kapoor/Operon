"""Run lifecycle across the auto-run loop, /step, and the WebSocket resume paths."""

from __future__ import annotations

from collections import OrderedDict
from types import SimpleNamespace

import pytest

from operon.agent import control
from operon.api import ws_stream
from operon.api.runtime import tasks
from operon.core.runtime import current_runtime
from operon.models.common import RunResponse, RunStatus
from tests.fixtures.override_hint import queued_hint


class _FakeStore:
    def __init__(self, root_dir, status: RunStatus = RunStatus.RUNNING, max_steps: int = 7) -> None:
        self.root_dir = root_dir
        self.state = SimpleNamespace(
            run_id="run-1",
            intent="do a thing",
            status=status,
            step_count=0,
            max_steps=max_steps,
            hitl_message="Please solve the captcha",
            stop_reason=None,
        )
        self.statuses: list[RunStatus] = []

    async def get_run(self, run_id: str):
        return self.state if run_id == self.state.run_id else None

    async def set_status(self, run_id: str, status: RunStatus):
        self.state.status = status
        self.statuses.append(status)
        return self.state


class _FakeLoop:
    def __init__(self, store: _FakeStore, outcomes: list) -> None:
        self.run_store = store
        self._outcomes = outcomes
        self.resumed: list[str] = []
        self.approvals: list[bool] = []

    async def step_run(self, request) -> RunResponse:
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        self.run_store.state.step_count += 1
        self.run_store.state.status = outcome
        return RunResponse(run_id="run-1", status=outcome, intent="do a thing", step_count=self.run_store.state.step_count)

    async def resume_run(self, run_id: str, *, approve_gated_action: bool = True) -> RunResponse:
        self.resumed.append(run_id)
        self.approvals.append(approve_gated_action)
        await self.run_store.set_status(run_id, RunStatus.RUNNING)
        return RunResponse(run_id=run_id, status=RunStatus.RUNNING, intent="do a thing", step_count=0)

    async def _cleanup_completed_run(self, run_id: str) -> None:
        return None


@pytest.fixture
def events(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    published: list[dict] = []
    monkeypatch.setattr(ws_stream, "publish_event", published.append)
    return published


async def test_auto_run_publishes_step_and_completion_events(tmp_path, events) -> None:
    loop = _FakeLoop(_FakeStore(tmp_path), [RunStatus.RUNNING, RunStatus.SUCCEEDED])
    ws_stream.set_active_run("run-1")

    await tasks.auto_run_loop(loop, "run-1", max_steps=10)

    assert [e["type"] for e in events] == ["step", "step", "run_completed"]
    assert events[-1]["status"] == "succeeded"
    assert current_runtime().stream.active_run_id is None


async def test_auto_run_publishes_hitl_required_when_run_pauses(tmp_path, events) -> None:
    loop = _FakeLoop(_FakeStore(tmp_path), [RunStatus.WAITING_FOR_USER])

    await tasks.auto_run_loop(loop, "run-1", max_steps=10)

    hitl = [e for e in events if e["type"] == "hitl_required"]
    assert len(hitl) == 1
    assert hitl[0]["message"] == "Please solve the captcha"


async def test_auto_run_marks_run_failed_when_step_crashes(tmp_path, events) -> None:
    store = _FakeStore(tmp_path)
    loop = _FakeLoop(store, [RuntimeError("model exploded")])

    await tasks.auto_run_loop(loop, "run-1", max_steps=10)  # must not raise

    assert store.state.status is RunStatus.FAILED
    assert events[-1] == {"type": "run_completed", "run_id": "run-1", "status": "failed"}


@pytest.mark.parametrize("message", [{"type": "resume"}, {"type": "override", "hint": "click Next"}])
async def test_ws_resume_and_override_reschedule_auto_run(
    tmp_path, events, monkeypatch: pytest.MonkeyPatch, message: dict
) -> None:
    store = _FakeStore(tmp_path, status=RunStatus.WAITING_FOR_USER, max_steps=7)
    loop = _FakeLoop(store, [])
    scheduled: list[tuple[str, int]] = []
    monkeypatch.setattr(tasks, "schedule_auto_run", lambda _loop, run_id, max_steps: scheduled.append((run_id, max_steps)))
    monkeypatch.setattr(current_runtime(), "browser_loop", loop)
    monkeypatch.setattr(current_runtime().stream, "active_run_id", "run-1")
    monkeypatch.setattr(current_runtime(), "runs", OrderedDict())

    await ws_stream._handle_control(message)

    assert loop.resumed == ["run-1"]
    # Resume approves the paused action; an override is a correction, not an approval.
    assert loop.approvals == [message["type"] == "resume"]
    assert scheduled == [("run-1", 7)]  # the run's own limit, not a hardcoded 200
    assert "error" not in events[-1]


def test_http_resume_reschedules_with_run_max_steps(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient

    from operon.api.routes import browser
    from operon.api.server import app

    loop = _FakeLoop(_FakeStore(tmp_path, status=RunStatus.WAITING_FOR_USER, max_steps=12), [])
    scheduled: list[tuple[str, int]] = []
    monkeypatch.setattr(browser, "get_agent_loop", lambda: loop)
    monkeypatch.setattr(tasks, "schedule_auto_run", lambda _loop, run_id, max_steps: scheduled.append((run_id, max_steps)))

    resp = TestClient(app).post("/resume", json={"run_id": "run-1"})

    assert resp.status_code == 200
    assert scheduled == [("run-1", 12)]


async def test_override_hint_is_scoped_to_the_run_it_was_sent_for(monkeypatch: pytest.MonkeyPatch, events) -> None:
    monkeypatch.setattr(current_runtime(), "browser_loop", None)  # store the hint only; no resume
    monkeypatch.setattr(current_runtime().stream, "active_run_id", "run-a")
    monkeypatch.setattr(current_runtime(), "runs", OrderedDict())

    await ws_stream._handle_control({"type": "override", "hint": "click Next"})

    assert ws_stream.consume_override_hint("run-b") is None
    assert ws_stream.consume_override_hint("run-a") == "click Next"
    assert ws_stream.consume_override_hint("run-a") is None  # one-shot


async def test_empty_override_clears_a_pending_hint(monkeypatch: pytest.MonkeyPatch, events) -> None:
    monkeypatch.setattr(current_runtime(), "browser_loop", None)
    monkeypatch.setattr(current_runtime().stream, "active_run_id", "run-a")
    monkeypatch.setattr(current_runtime(), "runs", OrderedDict())
    control.set_override_hint("run-a", "old hint")

    await ws_stream._handle_control({"type": "override", "hint": "  "})

    assert ws_stream.consume_override_hint("run-a") is None


def test_action_intent_reports_the_executor_viewport(tmp_path, events) -> None:
    import json

    from operon.api.runtime.events import _build_step_event

    step_dir = tmp_path / "run-1" / "step_1"
    step_dir.mkdir(parents=True)
    (step_dir / "policy_decision.json").write_text(
        json.dumps({"action": {"action_type": "click", "x": 100, "y": 50}, "confidence": 0.9}), encoding="utf-8"
    )
    loop = SimpleNamespace(
        run_store=SimpleNamespace(root_dir=tmp_path),
        executor=SimpleNamespace(viewport_size=(1280, 720)),
    )

    _build_step_event(loop, RunResponse(run_id="run-1", status=RunStatus.RUNNING, intent="x", step_count=1))

    intent = next(e for e in events if e["type"] == "action_intent")
    assert (intent["viewport_w"], intent["viewport_h"]) == (1280, 720)


@pytest.mark.parametrize("message", [{"type": "resume"}, {"type": "override", "hint": "click Next"}])
async def test_ws_resume_and_override_during_takeover_return_an_error(
    tmp_path, events, monkeypatch: pytest.MonkeyPatch, message: dict
) -> None:
    from operon.agent.loop import TakeoverActiveError

    store = _FakeStore(tmp_path, status=RunStatus.WAITING_FOR_USER, max_steps=7)
    loop = _FakeLoop(store, [])

    async def refuse(run_id: str, *, approve_gated_action: bool = True):
        raise TakeoverActiveError("Run is under the user's control; hand it back instead")

    loop.resume_run = refuse
    scheduled: list[tuple[str, int]] = []
    monkeypatch.setattr(tasks, "schedule_auto_run", lambda _loop, run_id, max_steps: scheduled.append((run_id, max_steps)))
    monkeypatch.setattr(current_runtime(), "browser_loop", loop)
    monkeypatch.setattr(current_runtime().stream, "active_run_id", "run-1")
    monkeypatch.setattr(current_runtime(), "runs", OrderedDict())

    await ws_stream._handle_control(message)

    assert "hand it back" in events[-1]["error"]
    assert scheduled == []  # nothing was restarted
    assert queued_hint("run-1") is None  # a refused correction leaves no note


async def test_a_refused_empty_override_puts_back_the_earlier_note(
    tmp_path, events, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _FakeStore(tmp_path, status=RunStatus.WAITING_FOR_USER)
    loop = _FakeLoop(store, [])

    async def refuse(run_id: str, *, approve_gated_action: bool = True):
        raise ValueError("Run is not paused")

    loop.resume_run = refuse
    monkeypatch.setattr(current_runtime(), "browser_loop", loop)
    monkeypatch.setattr(current_runtime().stream, "active_run_id", "run-1")
    monkeypatch.setattr(current_runtime(), "runs", OrderedDict())
    control.set_override_hint("run-1", "earlier note")

    await ws_stream._handle_control({"type": "override", "hint": "  "})

    assert "error" in events[-1]
    assert queued_hint("run-1") == "earlier note"  # the empty message cleared it, the refusal put it back


async def test_a_failure_after_the_resume_was_accepted_keeps_the_correction(
    tmp_path, events, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _FakeStore(tmp_path, status=RunStatus.WAITING_FOR_USER)
    loop = _FakeLoop(store, [])

    def fail_to_schedule(_loop, run_id: str, max_steps: int) -> None:
        raise RuntimeError("could not schedule")

    monkeypatch.setattr(tasks, "schedule_auto_run", fail_to_schedule)
    monkeypatch.setattr(current_runtime(), "browser_loop", loop)
    monkeypatch.setattr(current_runtime().stream, "active_run_id", "run-1")
    monkeypatch.setattr(current_runtime(), "runs", OrderedDict())

    await ws_stream._handle_control({"type": "override", "hint": "click Next"})

    assert loop.resumed == ["run-1"]  # the resume itself was accepted
    assert "could not schedule" in events[-1]["error"]
    assert queued_hint("run-1") == "click Next"


async def test_any_error_before_the_resume_was_accepted_puts_back_the_earlier_note(
    tmp_path, events, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _FakeStore(tmp_path, status=RunStatus.WAITING_FOR_USER)
    loop = _FakeLoop(store, [])

    async def explode(run_id: str, *, approve_gated_action: bool = True):
        raise RuntimeError("failed before acceptance")  # the run is still waiting

    loop.resume_run = explode
    monkeypatch.setattr(current_runtime(), "browser_loop", loop)
    monkeypatch.setattr(current_runtime().stream, "active_run_id", "run-1")
    monkeypatch.setattr(current_runtime(), "runs", OrderedDict())
    control.set_override_hint("run-1", "earlier note")

    await ws_stream._handle_control({"type": "override", "hint": "click Next"})

    assert "failed before acceptance" in events[-1]["error"]
    assert queued_hint("run-1") == "earlier note"
    control.set_override_hint("run-1", None)


async def test_a_loop_gone_during_the_resume_still_puts_back_the_earlier_note(
    tmp_path, events, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _FakeStore(tmp_path, status=RunStatus.WAITING_FOR_USER)
    loop = _FakeLoop(store, [])

    async def explode(run_id: str, *, approve_gated_action: bool = True):
        current_runtime().browser_loop = None  # the control loop went away while resuming
        raise RuntimeError("failed before acceptance")

    loop.resume_run = explode
    monkeypatch.setattr(current_runtime(), "browser_loop", loop)
    monkeypatch.setattr(current_runtime().stream, "active_run_id", "run-1")
    monkeypatch.setattr(current_runtime(), "runs", OrderedDict())
    control.set_override_hint("run-1", "earlier note")

    await ws_stream._handle_control({"type": "override", "hint": "click Next"})

    assert "failed before acceptance" in events[-1]["error"]  # the real error, not an AttributeError
    assert queued_hint("run-1") == "earlier note"
    control.set_override_hint("run-1", None)


async def test_a_cancelled_override_before_acceptance_puts_back_the_earlier_note_and_sends_no_ack(
    tmp_path, events, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    store = _FakeStore(tmp_path, status=RunStatus.WAITING_FOR_USER)
    loop = _FakeLoop(store, [])

    async def cancelled(run_id: str, *, approve_gated_action: bool = True):
        raise asyncio.CancelledError  # the run is still waiting

    loop.resume_run = cancelled
    monkeypatch.setattr(current_runtime(), "browser_loop", loop)
    monkeypatch.setattr(current_runtime().stream, "active_run_id", "run-1")
    monkeypatch.setattr(current_runtime(), "runs", OrderedDict())
    control.set_override_hint("run-1", "earlier note")
    try:
        with pytest.raises(asyncio.CancelledError):
            await ws_stream._handle_control({"type": "override", "hint": "click Next"})
        assert queued_hint("run-1") == "earlier note"
        assert not any(e.get("action") == "override" for e in events)
    finally:
        control.set_override_hint("run-1", None)
