"""Focused tests for local run replay loading and rendering."""

from __future__ import annotations

from pathlib import Path

import pytest

from operon.models.common import FailureCategory, LoopStage, StopReason
from operon.models.execution import ExecutedAction
from operon.models.logs import (
    FailureRecord,
    ModelDebugArtifacts,
    PreStepFailureLog,
    StepLog,
)
from operon.models.perception import ScreenPerception
from operon.models.policy import ActionType, AgentAction, PolicyDecision
from operon.models.progress import ProgressState
from operon.models.recovery import RecoveryDecision, RecoveryStrategy
from operon.models.verification import VerificationResult, VerificationStatus
from operon.store.replay import load_run_replay, render_run_replay
from operon.store.run_logger import append_step_log
from tests.fixtures.batches import batch, failed_batch, stopped_batch, untyped
from tests.fixtures.paths import unique_artifact_dir
from tests.fixtures.step_rows import step_row


def _local_test_dir(name: str) -> Path:
    return unique_artifact_dir(name)



def _debug(stage: str, step_dir: Path) -> ModelDebugArtifacts:
    parsed_name = "policy_decision.json" if stage == "policy" else "perception_parsed.json"
    return ModelDebugArtifacts(
        prompt_artifact_path=str(step_dir / f"{stage}_prompt.txt"),
        raw_response_artifact_path=str(step_dir / f"{stage}_raw.txt"),
        parsed_artifact_path=str(step_dir / parsed_name),
        selector_trace_artifact_path=str(step_dir / f"{stage}_selector_trace.json"),
    )



def test_replay_loader_reads_step_logs() -> None:
    root_dir = _local_test_dir("test-replay-loader") / "runs"
    run_id = "run-1"
    step_dir = root_dir / run_id / "step_1"
    step_dir.mkdir(parents=True, exist_ok=True)
    action = AgentAction(action_type=ActionType.WAIT, wait_ms=1000)
    decision = PolicyDecision(action=action, rationale="Wait for the UI.", confidence=0.3, active_subgoal="wait")
    executed = ExecutedAction(action=action, success=True, detail="waited", artifact_path=str(step_dir / "after.png"))
    verification = VerificationResult(
        status=VerificationStatus.UNCERTAIN,
        expected_outcome_met=False,
        stop_condition_met=False,
        reason="still loading",
    )
    recovery = RecoveryDecision(strategy=RecoveryStrategy.WAIT_AND_RETRY, message="retry", retry_after_ms=1000)
    perception = ScreenPerception(
        summary="Inbox visible",
        page_hint="unknown",
        capture_artifact_path=str(step_dir / "before.png"),
        visible_elements=[],
    )
    append_step_log(
        root_dir / run_id / "run.jsonl",
        StepLog(
            run_id=run_id,
            step_id="step_1",
            step_index=1,
            before_artifact_path=str(step_dir / "before.png"),
            after_artifact_path=str(step_dir / "after.png"),
            perception_debug=_debug("perception", step_dir),
            policy_debug=_debug("policy", step_dir),
            perception=perception,
            policy_decision=decision,
            executed_action=executed,
            verification_result=verification,
            recovery_decision=recovery,
            progress_state=ProgressState(no_progress_streak=0, loop_detected=False),
            progress_trace_artifact_path=str(step_dir / "progress_trace.json"),
        ),
    )

    entries = load_run_replay(run_id, root_dir=root_dir)

    assert len(entries) == 1
    assert entries[0].step_id == "step_1"
    assert entries[0].policy_decision.rationale == "Wait for the UI."



def test_replay_renderer_lists_artifact_refs_and_outcomes() -> None:
    root_dir = _local_test_dir("test-replay-renderer") / "runs"
    run_id = "run-2"
    step_dir = root_dir / run_id / "step_1"
    step_dir.mkdir(parents=True, exist_ok=True)
    action = AgentAction(action_type=ActionType.CLICK, target_element_id="compose")
    decision = PolicyDecision(action=action, rationale="Open compose.", confidence=0.9, active_subgoal="open compose")
    executed = ExecutedAction(action=action, success=True, detail="clicked", artifact_path=str(step_dir / "after.png"))
    executed = executed.model_copy(update={"execution_trace_artifact_path": str(step_dir / "execution_trace.json")})
    verification = VerificationResult(
        status=VerificationStatus.SUCCESS,
        expected_outcome_met=True,
        stop_condition_met=False,
        reason="compose opened",
    )
    recovery = RecoveryDecision(strategy=RecoveryStrategy.ADVANCE, message="continue")
    perception = ScreenPerception(
        summary="Compose button visible",
        page_hint="unknown",
        capture_artifact_path=str(step_dir / "before.png"),
        visible_elements=[],
    )
    append_step_log(
        root_dir / run_id / "run.jsonl",
        StepLog(
            run_id=run_id,
            step_id="step_1",
            step_index=1,
            before_artifact_path=str(step_dir / "before.png"),
            after_artifact_path=str(step_dir / "after.png"),
            perception_debug=_debug("perception", step_dir),
            policy_debug=_debug("policy", step_dir),
            perception=perception,
            policy_decision=decision,
            executed_action=executed,
            verification_result=verification,
            recovery_decision=recovery,
            progress_state=ProgressState(no_progress_streak=0, loop_detected=False),
            progress_trace_artifact_path=str(step_dir / "progress_trace.json"),
        ),
    )

    output = render_run_replay(run_id, root_dir=root_dir)

    assert "before.png" in output
    assert "after.png" in output
    assert "perception_prompt.txt" in output
    assert "policy_decision.json" in output
    assert "policy_selector_trace:" in output
    assert "execution_trace:" in output
    assert "progress_trace:" in output
    assert "progress_no_progress_streak: 0" in output
    assert "action: click" in output
    assert "verification: success | compose opened" in output
    assert "recovery: advance | continue" in output


def test_replay_renderer_shows_precondition_stop_reasons() -> None:
    root_dir = _local_test_dir("test-replay-renderer-stop-reasons") / "runs"
    run_id = "run-setup"
    step_dir = root_dir / run_id / "step_1"
    step_dir.mkdir(parents=True, exist_ok=True)
    action = AgentAction(action_type=ActionType.STOP)
    append_step_log(
        root_dir / run_id / "run.jsonl",
        StepLog(
            run_id=run_id,
            step_id="step_1",
            step_index=1,
            before_artifact_path=str(step_dir / "before.png"),
            after_artifact_path=str(step_dir / "after.png"),
            perception_debug=_debug("perception", step_dir),
            policy_debug=_debug("policy", step_dir),
            perception=ScreenPerception(
                summary="Login page visible",
                page_hint="unknown",
                capture_artifact_path=str(step_dir / "before.png"),
                visible_elements=[],
            ),
            policy_decision=PolicyDecision(
                action=action,
                rationale="Benchmark requires authenticated start.",
                confidence=1.0,
                active_subgoal="stop for benchmark setup",
            ),
            executed_action=ExecutedAction(action=action, success=True, detail="stopped"),
            verification_result=VerificationResult(
                status=VerificationStatus.FAILURE,
                expected_outcome_met=False,
                stop_condition_met=True,
                reason="Benchmark precondition failed.",
                stop_reason=StopReason.BENCHMARK_PRECONDITION_FAILED,
            ),
            recovery_decision=RecoveryDecision(
                strategy=RecoveryStrategy.STOP,
                message="Stop benchmark run.",
                terminal=True,
                recoverable=False,
                stop_reason=StopReason.BENCHMARK_PRECONDITION_FAILED,
            ),
        ),
    )

    output = render_run_replay(run_id, root_dir=root_dir)

    assert "verification_stop_reason: benchmark_precondition_failed" in output
    assert "recovery_stop_reason: benchmark_precondition_failed" in output


def test_replay_renderer_surfaces_pre_step_perception_failures() -> None:
    root_dir = _local_test_dir("test-replay-renderer-pre-step-failure") / "runs"
    run_id = "run-pre-step-failure"
    step_dir = root_dir / run_id / "step_1"
    step_dir.mkdir(parents=True, exist_ok=True)
    append_step_log(
        root_dir / run_id / "run.jsonl",
        PreStepFailureLog(
            run_id=run_id,
            step_id="step_1",
            step_index=1,
            before_artifact_path=str(step_dir / "before.png"),
            perception_debug=_debug("perception", step_dir),
            failure=FailureRecord(
                category=FailureCategory.PRE_STEP_PERCEPTION_FAILED,
                stage=LoopStage.PERCEIVE,
                retry_count=0,
                terminal=True,
                recoverable=False,
                reason="Gemini perception output did not match the strict schema.",
                stop_reason=StopReason.PRE_STEP_PERCEPTION_FAILED,
            ),
            error_message="Gemini perception output did not match the strict schema.",
        ),
    )

    output = render_run_replay(run_id, root_dir=root_dir)

    assert "Steps: 0" in output
    assert "Pre-step failures: 1" in output
    assert "failure_stage: perceive" in output
    assert "failure_category: pre_step_perception_failed" in output
    assert "failure_stop_reason: pre_step_perception_failed" in output


def test_a_run_id_that_leaves_the_root_is_never_read(tmp_path: Path) -> None:
    import pytest

    from operon.store.replay import load_run_replay
    from operon.store.run_store import stored_environment

    root = tmp_path / "runs"
    root.mkdir()
    outside = tmp_path / "x"
    step_dir = outside / "step_1"
    step_dir.mkdir(parents=True)
    # A valid row, so a reader with no folder check would load it rather than fail on the row.
    append_step_log(
        outside / "run.jsonl",
        PreStepFailureLog(
            run_id="x",
            step_id="step_1",
            step_index=1,
            before_artifact_path=str(step_dir / "before.png"),
            perception_debug=_debug("perception", step_dir),
            failure=FailureRecord(
                category=FailureCategory.PRE_STEP_PERCEPTION_FAILED,
                stage=LoopStage.PERCEIVE,
                retry_count=0,
                terminal=True,
                recoverable=False,
                reason="outside the runs root",
                stop_reason=StopReason.PRE_STEP_PERCEPTION_FAILED,
            ),
            error_message="outside the runs root",
        ),
    )
    (outside / "state.json").write_text('{"environment": "browser"}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_run_replay("../x", root)
    assert stored_environment("../x", root) is None


_TYPE = AgentAction(action_type=ActionType.TYPE, text="ada", x=1, y=2)
_CLICK = AgentAction(action_type=ActionType.CLICK, x=3, y=4)
_NESTED = batch(_CLICK, batch(_TYPE, _CLICK), _CLICK)


@pytest.mark.parametrize(
    ("executed", "line"),
    [
        (ExecutedAction(action=_CLICK, success=True, detail="ok"), "ok"),
        (ExecutedAction(action=_CLICK, success=False, detail="nope"), "failed"),
        (untyped(_TYPE), "ok | stopped before typing"),
        (stopped_batch(_NESTED, 1, stopped_batch(_NESTED.actions[1], 0)), "ok | ran 2 of 4"),
        (failed_batch(batch(_CLICK, _TYPE, _CLICK), 1), "failed | ran 1 of 3 | failed on type"),
        (
            ExecutedAction(action=_CLICK, success=True, detail="Paused for user: sign in", handed_over=True),
            "waiting for the person",
        ),
    ],
    ids=["ok", "failed", "stopped-type", "stopped-nested-batch", "failed-batch", "hand-over"],
)
def test_replay_renderer_says_how_far_each_step_got(tmp_path: Path, executed: ExecutedAction, line: str) -> None:
    append_step_log(tmp_path / "run-1" / "run.jsonl", step_row(executed))

    lines = render_run_replay("run-1", root_dir=tmp_path).splitlines()

    assert f"  action: {executed.action.action_type.value}" in lines
    assert [row for row in lines if row.startswith("  outcome: ")] == [f"  outcome: {line}"]


def test_replay_keeps_a_row_whose_text_holds_an_odd_line_mark(tmp_path: Path) -> None:
    mark = "one\u2028two\u2029three\x85four"  # KAN-503: str.splitlines() cuts here
    action = AgentAction(action_type=ActionType.TYPE, text=mark)
    append_step_log(tmp_path / "run-1" / "run.jsonl", step_row(ExecutedAction(action=action, success=True, detail=mark)))
    [entry] = load_run_replay("run-1", root_dir=tmp_path)
    assert entry.executed_action.detail == mark
