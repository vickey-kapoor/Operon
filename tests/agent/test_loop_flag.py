"""KAN-85 part c: OPERON_LOOP_FLAG records a loop the tracker finds and tells the model; no server, no screen."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock

from operon.agent.loop import AgentLoop
from operon.agent.loop_flag import loop_flag_text, loop_note, record_loop_flag
from operon.agent.policy.progress_tracker import ProgressTracker
from operon.api import frontdoor, observer
from operon.models.common import RunStatus
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction, PolicyDecision
from operon.models.progress import ProgressState
from operon.models.recovery import RecoveryDecision, RecoveryStrategy
from operon.models.state import AgentState
from operon.models.verification import VerificationResult, VerificationStatus

CLICK = AgentAction(action_type=ActionType.CLICK, x=200, y=150)


def _state() -> AgentState:
    return AgentState(
        run_id="r1", intent="x", status=RunStatus.RUNNING, current_subgoal="s",
        progress_state=ProgressState(latest_page_signature="page|none|a:b"),
    )


def _loop(hints) -> AgentLoop:
    return AgentLoop(
        capture_service=Mock(), perception_service=SimpleNamespace(add_advisory_hints=hints),
        run_store=Mock(), policy_service=Mock(), executor=Mock(), verifier_service=Mock(), recovery_manager=Mock(),
    )


def _repeat_until_loop(state: AgentState):
    """The same click, no screen change, until the tracker reports a loop; returns that step's trace."""
    tracker = ProgressTracker()
    decision = PolicyDecision(action=CLICK, rationale="r", confidence=0.9, active_subgoal="s")
    verification = VerificationResult(
        status=VerificationStatus.UNCERTAIN, expected_outcome_met=False, stop_condition_met=False, reason="x"
    )
    for step in range(1, 12):
        trace = tracker.update_progress_state(
            state=state, decision=decision, executed_action=ExecutedAction(action=CLICK, success=True, detail="ok"),
            verification=verification, recovery=RecoveryDecision(strategy=RecoveryStrategy.ADVANCE, message="go"),
            step_index=step, screen_change_ratio=0.0,
        )
        if trace.loop_pattern_detected:
            return step, trace
    raise AssertionError("the tracker never reported a loop")


def test_flag_off_records_nothing_and_says_nothing(monkeypatch) -> None:
    monkeypatch.setenv("OPERON_LOOP_FLAG", "off")
    state = _state()
    step, trace = _repeat_until_loop(state)
    hints = Mock()
    _loop(hints)._flag_loop(SimpleNamespace(state=state, step_index=step, run_id="r1"), trace)
    hints.assert_not_called()
    assert state.loop_flag is None


def test_flag_on_records_the_loop_and_gives_the_model_one_note(monkeypatch) -> None:
    monkeypatch.setenv("OPERON_LOOP_FLAG", "on")
    state = _state()
    step, trace = _repeat_until_loop(state)
    hints = Mock()
    ctx = SimpleNamespace(state=state, step_index=step, run_id="r1", decision="untouched")
    _loop(hints)._flag_loop(ctx, trace)
    assert state.loop_flag == {
        "count": 1, "first_step": step, "last_step": step, "pattern": trace.loop_pattern_detected,
    }
    assert hints.call_args.kwargs["source"] == "loop_flag"
    note = hints.call_args.args[0][0]
    assert "different approach" in note and "ask the user" in note
    assert ctx.decision == "untouched"  # advisory only: the model's action is never touched


def test_a_second_flagged_step_extends_the_record() -> None:
    state = _state()
    record_loop_flag(state, 4, "same_action_repeated_without_progress")
    record_loop_flag(state, 5, "same_action_repeated_without_progress")
    assert (state.loop_flag["count"], state.loop_flag["first_step"], state.loop_flag["last_step"]) == (2, 4, 5)
    assert loop_flag_text(state.loop_flag) == "Loop flagged at step 4 (same action repeated without progress), 2 times"
    assert "5 steps in a row" in loop_note(5, "same_action_repeated_without_progress")


def test_the_report_and_observer_show_it_and_old_runs_load(monkeypatch, tmp_path) -> None:
    state = _state()
    assert frontdoor._loop_flag_field(state) == {}
    record_loop_flag(state, 3, "alternating_action_pattern_without_progress")
    field = frontdoor._loop_flag_field(state)
    assert field == {"loop_flag": "Loop flagged at step 3 (alternating action pattern without progress)"}
    text = frontdoor.format_report({
        "outcome": "Failed", "intent": "x", "summary": "s", "permission_mode": "risky", "run_dir": "/tmp/x", **field,
    })
    assert "Loop flagged at step 3" in text
    old = json.loads(state.model_dump_json())
    old.pop("loop_flag")
    assert AgentState.model_validate(old).loop_flag is None
    run_dir = tmp_path / "runs" / "r1"
    run_dir.mkdir(parents=True)
    (run_dir / "state.json").write_text(state.model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(observer, "runs_root", lambda: tmp_path / "runs")
    assert "Loop flagged at step 3" in observer.load_run_snapshot("r1")["run"]["loop_flag"]


async def test_efficiency_json_carries_the_flag(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_LOOP_FLAG", "on")
    state = _state()
    record_loop_flag(state, 3, "same_action_repeated_without_progress")
    (tmp_path / "r1").mkdir()
    loop = _loop(Mock())
    saved = []

    async def save_state(s):
        saved.append(s)

    loop.run_store = SimpleNamespace(root_dir=str(tmp_path), save_state=save_state)
    await loop._save_efficiency(state)
    on_disk = json.loads((tmp_path / "r1" / "efficiency.json").read_text(encoding="utf-8"))
    assert on_disk["loop_flag"]["first_step"] == 3 and state.efficiency["loop_flag"]["count"] == 1

    clean = _state()
    await loop._save_efficiency(clean)
    assert "loop_flag" not in json.loads((tmp_path / "r1" / "efficiency.json").read_text(encoding="utf-8"))


def test_one_note_per_episode_but_every_flagged_step_is_counted(monkeypatch) -> None:
    monkeypatch.setenv("OPERON_LOOP_FLAG", "on")
    hints = Mock()
    loop = _loop(hints)
    state = _state()
    trace = SimpleNamespace(loop_pattern_detected="same_action_repeated_without_progress", no_progress_streak=4)
    for step in (4, 5, 6):  # three consecutive flagged steps: one episode
        loop._flag_loop(SimpleNamespace(state=state, step_index=step, run_id="r1"), trace)
    assert hints.call_count == 1 and state.loop_flag["count"] == 3
    for step in (11, 12):  # progress cleared it at step 7-10; a new loop starts at 11
        loop._flag_loop(SimpleNamespace(state=state, step_index=step, run_id="r1"), trace)
    assert hints.call_count == 2
    assert state.loop_flag["count"] == 5 and state.loop_flag["first_step"] == 4 and state.loop_flag["last_step"] == 12


async def test_efficiency_json_is_written_once_when_a_loop_is_flagged(tmp_path, monkeypatch) -> None:
    from pathlib import Path

    monkeypatch.setenv("OPERON_LOOP_FLAG", "on")
    state = _state()
    record_loop_flag(state, 3, "same_action_repeated_without_progress")
    (tmp_path / "r1").mkdir()
    loop = _loop(Mock())

    async def save_state(s):
        return None

    loop.run_store = SimpleNamespace(root_dir=str(tmp_path), save_state=save_state)
    writes: list[str] = []
    real = Path.write_text

    def counting(self, *args, **kwargs):
        if self.name == "efficiency.json":
            writes.append(self.name)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", counting)
    await loop._save_efficiency(state)
    assert writes == ["efficiency.json"]
