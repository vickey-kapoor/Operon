"""One AgentState.reopen() clears every end-of-run field, on every path that goes on (KAN-378)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from operon.models.common import (
    ModelErrorKind,
    RunFailureCause,
    RunStatus,
    RunTaskRequest,
    StopReason,
)
from operon.models.state import AgentState, GiveUpWait, PauseAction
from tests.fixtures.frontdoor import CLICK_SAVE, build_loop

# A value that is not the default, for each field marked ``ending``.
ENDED_VALUES: dict[str, object] = {
    "stop_reason": StopReason.MAX_STEP_LIMIT_REACHED,
    "failure_cause": RunFailureCause.OTHER,
    "failure_detail": "it broke",
    "model_error_kind": ModelErrorKind.NOT_REACHED,
    "ended_at": datetime(2026, 1, 1, tzinfo=UTC),
    "words_only_streak": 2,
    "cut_off_streak": 2,
    "pause_reason": "Approve to go on",
    "pause_action": PauseAction(do="press “Send”", yes="press it", named=True),
    "interrupted_from": RunStatus.RUNNING,
    "model_question": "Which account?",
    "model_choices": ["The work one", "The home one"],
    "stopped_by_person": True,
    "give_up_wait": GiveUpWait(
        reason="Model gave up: no", said="no", cause=RunFailureCause.MODEL_GAVE_UP,
        stop_reason=StopReason.COMPLETION_UNVERIFIED, until=1.0,
    ),
}



def _ending_fields() -> list[str]:
    return [
        name
        for name, info in AgentState.model_fields.items()
        if isinstance(info.json_schema_extra, dict) and info.json_schema_extra.get("ending")
    ]


def _ended(run_id: str = "r1") -> AgentState:
    state = AgentState(run_id=run_id, intent="x", status=RunStatus.FAILED)
    for name, value in ENDED_VALUES.items():
        setattr(state, name, value)
    return state


# The end-of-run fields, written out so these tests fail on their own if the marking is lost.
EXPECTED_ENDING_FIELDS = {
    "stop_reason",
    "failure_cause",
    "failure_detail",
    "model_error_kind",
    "ended_at",
    "words_only_streak",
    "cut_off_streak",
    "pause_reason",
    "pause_action",
    "interrupted_from",
    "model_question",
    "model_choices",
    "stopped_by_person",
    "give_up_wait",
}


def _assert_all_defaults(state: AgentState, how: str) -> None:
    assert set(_ending_fields()) == EXPECTED_ENDING_FIELDS, "the ending fields changed: update EXPECTED_ENDING_FIELDS"
    for name in EXPECTED_ENDING_FIELDS:
        default = AgentState.model_fields[name].get_default(call_default_factory=True)
        assert getattr(state, name) == default, (
            f"{name} is an end-of-run field and is still set after {how}: clear it in AgentState.reopen()"
        )


def test_every_ending_field_has_a_test_value() -> None:
    assert set(_ending_fields()) == set(ENDED_VALUES), (
        "an `ending` field has no value in ENDED_VALUES (or a value has no field): add it there, "
        "and make sure it is cleared in AgentState.reopen()"
    )


def test_reopen_clears_every_ending_field() -> None:
    state = _ended()
    assert all(getattr(state, n) != AgentState.model_fields[n].get_default(call_default_factory=True) for n in ENDED_VALUES)
    state.reopen()
    _assert_all_defaults(state, "reopen()")


def test_reopen_end_marker_only_clears_only_the_end_row_marker() -> None:
    state = _ended()
    state.reopen(end_marker_only=True)
    assert state.ended_at is None
    assert state.stop_reason is StopReason.MAX_STEP_LIMIT_REACHED and state.interrupted_from is RunStatus.RUNNING
    assert state.failure_cause is RunFailureCause.OTHER


async def test_resume_run_reopens_a_stopped_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    run_id = (await loop.start_run(RunTaskRequest(intent="Look", start_url="https://example.com"))).run_id
    record = await loop.run_store.get_run(run_id)
    assert record is not None
    for name, value in ENDED_VALUES.items():
        setattr(record, name, value)
    record.interrupted_from = None  # an ordinary stop, not a restart
    record.status = RunStatus.WAITING_FOR_USER
    await loop.run_store.save_state(record)

    await loop.resume_run(run_id, answer="go on")  # words answer a question or a give-up (KAN-634)

    resumed = await loop.run_store.get_run(run_id)
    assert resumed is not None
    _assert_all_defaults(resumed, "resume_run")


async def test_the_interrupted_path_reopens_the_run_too(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    run_id = (await loop.start_run(RunTaskRequest(intent="Look", start_url="https://example.com"))).run_id
    record = await loop.run_store.get_run(run_id)
    assert record is not None
    for name, value in ENDED_VALUES.items():
        setattr(record, name, value)
    record.stop_reason = StopReason.INTERRUPTED
    record.status = RunStatus.WAITING_FOR_USER

    origin = await loop._prepare_interrupted(run_id, record)

    assert origin is RunStatus.RUNNING  # read before reopen() cleared it
    _assert_all_defaults(record, "_prepare_interrupted")


async def test_set_status_ends_an_interrupted_run_again_with_its_own_row(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    run_id = loop.run_store.create_run("Look").run_id
    record = await loop.run_store.get_run(run_id)
    assert record is not None
    record.interrupted_from = RunStatus.RUNNING
    record.stop_reason = StopReason.INTERRUPTED
    record.ended_at = datetime(2026, 1, 1, tzinfo=UTC)

    after = await loop.run_store.set_status(run_id, RunStatus.CANCELLED)

    # reopen(end_marker_only=True) cleared the marker, then record_run_end wrote a fresh row.
    assert after.ended_at is not None and after.ended_at != datetime(2026, 1, 1, tzinfo=UTC)
    assert after.stop_reason is StopReason.INTERRUPTED and after.interrupted_from is RunStatus.RUNNING


# Every AgentState field that is NOT an end-of-run field, grouped by why. A new field must be marked
# `json_schema_extra={"ending": True}` (so AgentState.reopen() clears it) or be added here.
NOT_ENDING = {
    # What the run is and how it was started.
    "plan_review",
    "run_id", "intent", "start_url", "headless", "benchmark", "mode", "environment", "permission_mode",
    "max_steps", "started_at", "task_files", "work_folder", "task_file_digests", "compare_with",
    "from_phone",
    "model",
    "abilities", "abilities_changed",  # KAN-639
    "person_instructions", "person_instruction_ids",
    # Progress and history that a resumed run carries on from.
    "status", "current_subgoal", "step_count", "observation_history", "action_history",
    "verification_history", "retry_counts", "progress_state", "artifact_paths", "target_failure_counts",
    "force_fresh_perception", "last_rule_trace",
    # Run totals: they only grow, and a resume must keep them.
    "done_checks", "intent_checks", "recovered_errors", "action_channels", "structure_problems", "approval_count",
    "takeover_count", "gave_up_waits",
    # The person's control of the run, handled by hand-back and takeover, not by a resume.
    "in_takeover",
    # The pause question: cancel_ask() and the approval paths own it, and a resume may re-pause on it.
    "hitl_message", "pending_approval",
    # Saved when a run ends and overwritten by its next ending, never read while it runs.
    "efficiency", "loop_flag",
    # Which steps asked the stronger model (KAN-574): a log of the run, only ever added to.
    "stuck_model_steps",
    # The model's own last plan (KAN-388): kept across a resume, so the model sees it again.
    "running_plan",
    # The planner model's plan position, reports and call count (KAN-396): a resumed run goes on from them.
    "subtask_planner",
    # The run's dollar and time limits and the time it has used (KAN-550): a resume keeps counting.
    "max_cost_usd", "max_minutes", "max_step_seconds", "active_seconds",
    "unpriced_model",  # KAN-624
    # The earlier task a follow-up run was given (KAN-554): a resumed run keeps it.
    "follow_up_of", "earlier_task", "earlier_requests", "earlier_given_files",
}


def test_every_state_field_is_classified_as_ending_or_not() -> None:
    ending = set(_ending_fields())
    unclassified = set(AgentState.model_fields) - ending - NOT_ENDING
    assert not unclassified, (
        f"{sorted(unclassified)} are in neither group: mark it ending (cleared by AgentState.reopen()) "
        "or add it to NOT_ENDING"
    )
    assert not (ending & NOT_ENDING), f"{sorted(ending & NOT_ENDING)} are both ending and in NOT_ENDING"
    assert not (NOT_ENDING - set(AgentState.model_fields)), "NOT_ENDING names a field AgentState no longer has"
