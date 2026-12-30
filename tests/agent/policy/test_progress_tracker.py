"""Loop-progress tracking, tested directly (operon.agent.policy.progress_tracker).

test_loop.py covers the common paths through AgentLoop's wrappers; these pin the
stall reset, the screen-change progress rule, no-progress merging and the
signature helpers that those paths rest on.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from pydantic import ValidationError

from operon.agent.perception.screen_diff import SCREEN_CHANGE_THRESHOLD
from operon.agent.policy import progress_tracker as pt
from operon.models.common import FailureCategory, RunStatus, StopReason
from operon.models.execution import (
    ExecutedAction,
    ExecutionAttemptTrace,
    ExecutionTrace,
)
from operon.models.policy import ActionType, AgentAction, PolicyDecision
from operon.models.progress import ProgressState, ProgressTrace
from operon.models.recovery import RecoveryDecision, RecoveryStrategy
from operon.models.state import AgentState
from operon.models.verification import VerificationResult, VerificationStatus
from tests.fixtures.batches import untyped

LOG = logging.getLogger("test_progress_tracker")
PAGE = "form_page|none|name-input:Name"


def _state(**progress) -> AgentState:
    progress.setdefault("latest_page_signature", PAGE)
    return AgentState(
        run_id="run-1",
        intent="Fill the form",
        status=RunStatus.RUNNING,
        current_subgoal="fill name",
        progress_state=ProgressState(**progress),
    )


def _click(element: str = "submit") -> AgentAction:
    return AgentAction(action_type=ActionType.CLICK, target_element_id=element)


def _executed(action: AgentAction, success: bool = True, *, no_progress: bool | None = None) -> ExecutedAction:
    trace = None
    if no_progress is not None:
        trace = ExecutionTrace(
            attempts=[ExecutionAttemptTrace(attempt_index=1, revalidation_result="ok", verification_result="ok", no_progress_detected=no_progress)],
            final_outcome="done",
        )
    return ExecutedAction(action=action, success=success, detail="ok" if success else "failed", execution_trace=trace)


def _verification(stop: bool = False) -> VerificationResult:
    return VerificationResult(
        status=VerificationStatus.SUCCESS if stop else VerificationStatus.UNCERTAIN,
        expected_outcome_met=stop,
        stop_condition_met=stop,
        reason="checked",
    )


def _recovery() -> RecoveryDecision:
    return RecoveryDecision(strategy=RecoveryStrategy.ADVANCE, message="go on")


# --- signatures ----------------------------------------------------------------


def test_nearby_clicks_share_a_50px_target_bucket() -> None:
    near = pt.target_signature(AgentAction(action_type=ActionType.CLICK, x=101, y=149))
    also_near = pt.target_signature(AgentAction(action_type=ActionType.CLICK, x=149, y=100))
    far = pt.target_signature(AgentAction(action_type=ActionType.CLICK, x=150, y=100))

    assert near == also_near == "xy:100:100"
    assert far == "xy:150:100"


def test_an_element_id_wins_over_coordinates() -> None:
    action = AgentAction(action_type=ActionType.CLICK, target_element_id="ok", x=10, y=10)
    assert pt.target_signature(action) == "id:ok"
    assert pt.target_signature(AgentAction(action_type=ActionType.WAIT, wait_ms=500)) is None


def test_action_signature_ignores_case_and_surrounding_space_in_text() -> None:
    a = AgentAction(action_type=ActionType.TYPE, target_element_id="name", text="  Ada ")
    b = AgentAction(action_type=ActionType.TYPE, target_element_id="name", text="ada")
    assert pt.action_signature(a) == pt.action_signature(b) == "type|id:name|ada"
    assert pt.action_signature(AgentAction(action_type=ActionType.WAIT, wait_ms=500)) == "wait|no_target|500"


@pytest.mark.parametrize(
    ("subgoal", "expected"),
    [("Fill the Name field!", "fill_the_name_field"), ("  ", "unknown_subgoal"), (None, "unknown_subgoal"), ("---", "unknown_subgoal")],
)
def test_subgoal_signature_normalizes(subgoal, expected) -> None:
    assert pt.subgoal_signature(subgoal) == expected


def test_the_recent_window_keeps_the_last_six() -> None:
    entries: list[str] = []
    for i in range(10):
        entries = pt.append_window(entries, str(i))
    assert entries == ["4", "5", "6", "7", "8", "9"]


@pytest.mark.parametrize(
    ("actions", "loop"),
    [
        (["a", "b", "c", "a", "b", "c"], True),  # period 3
        (["x", "a", "b", "a", "b"], True),  # period 2
        (["a", "a", "a", "a"], False),  # one action repeated is caught elsewhere, not here
        (["a", "b", "c", "a", "b", "d"], False),
        (["a", "b", "a"], False),
    ],
)
def test_alternating_loops_of_period_two_and_three(actions, loop) -> None:
    assert pt.alternating_action_loop(actions) is loop


# --- the progress rule -----------------------------------------------------------


@pytest.mark.parametrize(
    ("success", "stop", "subgoal_changed", "ratio", "novel", "progress"),
    [
        (False, True, True, 0.5, True, False),  # a failed action is never progress
        (True, True, False, 0.0, False, True),  # the task's stop condition always is
        (True, False, True, 0.0, False, True),  # so is the model moving to a new subgoal
        (True, False, False, 0.5, True, True),  # screen changed and the action is new
        (True, False, False, 0.5, False, False),  # screen changed but the action repeats
        (True, False, False, SCREEN_CHANGE_THRESHOLD / 2, True, False),  # screen did not change
        (True, False, False, None, True, False),  # no screenshots: not counted as progress
    ],
)
def test_progress_needs_a_screen_change_and_a_new_action(success, stop, subgoal_changed, ratio, novel, progress) -> None:
    result = pt.meaningful_progress(
        _executed(_click(), success),
        _verification(stop),
        subgoal_changed=subgoal_changed,
        screen_change_ratio=ratio,
        is_novel_action=novel,
    )
    assert result is progress


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Known gap: meaningful_progress's docstring says a repeated action that changes the screen (launch_app "
        "Notepad 5x) is not progress, but novelty is read from repeated_action_count, which every progress step "
        "clears, so each repeat looks new and counts. RFC 0003 describes a check for it, removed unused (KAN-568)."
    ),
)
def test_repeating_an_action_that_changes_the_screen_still_builds_a_no_progress_streak() -> None:
    tracker = pt.ProgressTracker()
    state = _state()
    action = AgentAction(action_type=ActionType.LAUNCH_APP, text="notepad")
    decision = PolicyDecision(action=action, rationale="open it", confidence=0.8, active_subgoal="open notepad")

    traces = [
        tracker.update_progress_state(
            state=state, decision=decision, executed_action=_executed(action), verification=_verification(),
            recovery=_recovery(), step_index=i, screen_change_ratio=0.3,
        )
        for i in (1, 2, 3)
    ]

    # Step 1 counts (first time this subgoal is seen); 2 and 3 repeat the same launch.
    assert [t.progress_made for t in traces] == [True, False, False]
    assert state.progress_state.no_progress_streak == 2
    assert state.progress_state.last_screen_change_ratio == 0.3


def test_a_step_with_no_after_screenshot_skips_the_screen_change_measure(tmp_path: Path) -> None:
    """KAN-219: no after screenshot (artifact_path None) means no measure, not a 0.0 against a missing file."""
    tracker = pt.ProgressTracker()
    state = _state(last_screen_change_ratio=0.4)
    before = tmp_path / "before.png"
    before.write_bytes(b"png")
    action = AgentAction(action_type=ActionType.STOP)
    decision = PolicyDecision(action=action, rationale="done", confidence=0.9, active_subgoal="fill name")

    trace = tracker.update_progress_state(
        state=state, decision=decision, executed_action=_executed(action), verification=_verification(stop=True),
        recovery=_recovery(), step_index=2, before_artifact_path=str(before),
    )

    assert trace.screen_change_ratio is None
    assert state.progress_state.last_screen_change_ratio == 0.4  # kept, not overwritten with 0.0


@pytest.mark.parametrize("finished", [False, True])
def test_a_type_stopped_before_typing_completes_nothing(finished: bool) -> None:
    """KAN-455: the text was never sent, so neither the target, the value nor the subgoal is done."""
    action = AgentAction(action_type=ActionType.TYPE, target_element_id="name", text="Ada")
    state = _state()

    trace = pt.ProgressTracker().update_progress_state(
        state=state, decision=PolicyDecision(action=action, rationale="r", confidence=0.8, active_subgoal="type name"),
        executed_action=_executed(action) if finished else untyped(action), verification=_verification(),
        recovery=_recovery(), step_index=1,
    )

    assert trace.progress_made  # a new subgoal, so only the completion memory differs
    progress = state.progress_state
    assert progress.completed_targets == (["id:name"] if finished else [])
    assert progress.target_value_history == ({"id:name": "Ada"} if finished else {})
    assert progress.completed_subgoals == (["type_name"] if finished else [])


# --- runs saved before the RFC 0003 check was removed (KAN-568) ---------------------


def test_a_saved_run_that_holds_the_removed_revisit_fields_still_loads() -> None:
    progress = ProgressState.model_validate({"no_progress_streak": 2, "action_outcomes": {"launch": ["a.png"]}})
    trace = ProgressTrace.model_validate({
        "step_index": 1, "page_signature": "p", "action_signature": "a", "subgoal_signature": "s",
        "revisited_screen": True, "progress_made": True,
    })
    state = AgentState.model_validate({
        "run_id": "r", "intent": "i", "status": "running", "progress_state": {"action_outcomes": {}},
    })

    assert progress.no_progress_streak == 2 and trace.progress_made
    assert "action_outcomes" not in state.model_dump(mode="json")["progress_state"]
    assert "revisited_screen" not in trace.model_dump()
    with pytest.raises(ValidationError):  # any other unknown key is still refused
        ProgressState.model_validate({"something_else": 1})


def test_the_no_progress_ceiling_stops_the_run() -> None:
    state = _state(no_progress_streak=pt.ProgressTracker.MAX_NO_PROGRESS_STEPS)

    category, pattern = pt.ProgressTracker().detect_loop_failure(
        progress_state=state.progress_state, action_signature="click|id:new|", target_signature="id:new", failure_signature=None
    )

    assert category is FailureCategory.NO_MEANINGFUL_PROGRESS_ACROSS_STEPS
    assert pattern == "no_meaningful_progress_threshold_reached"


def test_a_loop_is_recorded_on_the_progress_trace() -> None:
    state = _state(no_progress_streak=pt.ProgressTracker.MAX_NO_PROGRESS_STEPS - 1, latest_subgoal_signature="submit")
    trace = pt.ProgressTracker().update_progress_state(
        state=state, decision=PolicyDecision(action=_click(), rationale="r", confidence=0.9, active_subgoal="submit"),
        executed_action=_executed(_click(), success=False), verification=_verification(), recovery=_recovery(), step_index=4,
    )

    # The loop is recorded for the run's report; the loop never turns it into a stop.
    assert trace.final_failure_category is FailureCategory.NO_MEANINGFUL_PROGRESS_ACROSS_STEPS
    assert trace.final_stop_reason is None or trace.final_stop_reason is StopReason.NO_MEANINGFUL_PROGRESS_ACROSS_STEPS


# --- repeated no-progress on one target -----------------------------------------------


def test_two_no_progress_attempts_on_the_same_target_become_a_failure() -> None:
    state = _state()
    state.action_history.append(_executed(_click("submit"), no_progress=True))

    merged = pt.apply_no_progress_detection(state, _executed(_click("submit"), no_progress=True))

    assert merged.success is False
    assert merged.failure_category is FailureCategory.EXECUTION_NO_PROGRESS
    assert merged.execution_trace.final_failure_category is FailureCategory.EXECUTION_NO_PROGRESS


@pytest.mark.parametrize(
    ("previous", "current"),
    [
        (_executed(_click("submit"), no_progress=True), _executed(_click("cancel"), no_progress=True)),  # other target
        (_executed(_click("submit"), no_progress=False), _executed(_click("submit"), no_progress=True)),  # first time
        (_executed(_click("submit"), no_progress=True), _executed(_click("submit"), no_progress=False)),  # it moved
        (None, _executed(_click("submit"), no_progress=True)),  # nothing before it
        (_executed(_click("submit"), no_progress=True), _executed(_click("submit"))),  # no trace
    ],
    ids=["other-target", "first-time", "progressed", "no-history", "no-trace"],
)
def test_no_progress_is_left_alone_unless_it_repeats_on_the_same_target(previous, current) -> None:
    state = _state()
    if previous is not None:
        state.action_history.append(previous)

    assert pt.apply_no_progress_detection(state, current) is current


def test_the_loop_keeps_no_copies_of_the_tracker_thresholds() -> None:
    # KAN-347: ProgressTracker owns them; AgentLoop had "compatibility aliases" nothing read.
    from operon.agent.loop import AgentLoop

    for name in ("MAX_REPEAT_SAME_ACTION_WITHOUT_PROGRESS", "MAX_REPEAT_SAME_TARGET_WITHOUT_PROGRESS",
                 "MAX_NO_PROGRESS_STEPS", "MAX_REPEAT_SAME_FAILURE", "RECENT_WINDOW_SIZE"):
        assert not hasattr(AgentLoop, name), name


def test_the_perception_package_re_exports_no_private_names() -> None:
    import operon.agent.perception as perception

    assert not [name for name in vars(perception) if name.startswith("_") and not name.startswith("__")
                and name not in {"service"}]
