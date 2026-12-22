"""A ``run.jsonl`` step row built from the real models, for readers of the run log."""

from __future__ import annotations

from operon.models.execution import ExecutedAction
from operon.models.logs import ModelDebugArtifacts, StepLog
from operon.models.perception import ScreenPerception
from operon.models.policy import PolicyDecision
from operon.models.recovery import RecoveryDecision, RecoveryStrategy
from operon.models.verification import VerificationResult, VerificationStatus


def step_row(executed: ExecutedAction, *, run_id: str = "run-1", step_index: int = 1) -> StepLog:
    debug = ModelDebugArtifacts(
        prompt_artifact_path="prompt.txt", raw_response_artifact_path="raw.txt", parsed_artifact_path="parsed.json"
    )
    return StepLog(
        run_id=run_id,
        step_id=f"step_{step_index}",
        step_index=step_index,
        before_artifact_path="before.png",
        perception_debug=debug,
        policy_debug=debug,
        perception=ScreenPerception(
            summary="a form", page_hint="unknown", capture_artifact_path="before.png", visible_elements=[]
        ),
        policy_decision=PolicyDecision(action=executed.action, rationale="go", confidence=0.9, active_subgoal="go"),
        executed_action=executed,
        verification_result=VerificationResult(
            status=VerificationStatus.UNCERTAIN, expected_outcome_met=False, stop_condition_met=False, reason="not checked"
        ),
        recovery_decision=RecoveryDecision(strategy=RecoveryStrategy.ADVANCE, message="continue"),
    )
