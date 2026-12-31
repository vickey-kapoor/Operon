"""Focused tests for the local debug observer API and UI."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from operon.api.server import app
from operon.core.runtime import current_runtime
from operon.models.common import FailureCategory, LoopStage, RunStatus, StopReason
from operon.models.execution import (
    ExecutedAction,
    ExecutionAttemptTrace,
    ExecutionTrace,
)
from operon.models.logs import (
    FailureRecord,
    ModelDebugArtifacts,
    PreStepFailureLog,
    StepLog,
)
from operon.models.perception import (
    ScreenPerception,
    UIElement,
    UIElementNameSource,
    UIElementType,
)
from operon.models.policy import ActionType, AgentAction, PolicyDecision
from operon.models.progress import ProgressState
from operon.models.recovery import RecoveryDecision, RecoveryStrategy
from operon.models.state import AgentState
from operon.models.usage import ModelUsage
from operon.models.verification import VerificationResult, VerificationStatus
from operon.store.run_logger import append_step_log
from tests.fixtures.batches import batch, failed_batch, untyped
from tests.fixtures.links import link_dir_or_skip
from tests.fixtures.paths import unique_artifact_dir
from tests.fixtures.step_rows import step_row


def _local_test_dir(name: str) -> Path:
    return unique_artifact_dir(name)


def _write_state(run_dir: Path, state: AgentState) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "state.json").write_text(state.model_dump_json(indent=2), encoding="utf-8")


def _debug(stage: str, step_dir: Path) -> ModelDebugArtifacts:
    parsed_name = "policy_decision.json" if stage == "policy" else "perception_parsed.json"
    return ModelDebugArtifacts(
        prompt_artifact_path=str(step_dir / f"{stage}_prompt.txt"),
        raw_response_artifact_path=str(step_dir / f"{stage}_raw.txt"),
        parsed_artifact_path=str(step_dir / parsed_name),
        retry_log_artifact_path=str(step_dir / "perception_retry_log.txt") if stage == "perception" else None,
        selector_trace_artifact_path=str(step_dir / "selector_trace.json") if stage == "policy" else None,
        diagnostics_artifact_path=str(step_dir / "perception_diagnostics.json") if stage == "perception" else None,
    )


def _usage(provider: str, model: str, request_kind: str, *, total_tokens: int, estimated_cost_usd: float) -> ModelUsage:
    return ModelUsage(
        provider=provider,
        model=model,
        request_kind=request_kind,
        input_tokens=max(total_tokens - 100, 0),
        output_tokens=100,
        total_tokens=total_tokens,
        estimated_cost_usd=estimated_cost_usd,
    )


def test_observer_ui_and_run_snapshot(monkeypatch) -> None:
    root_dir = _local_test_dir("test-observer") / "runs"
    browser_root = _local_test_dir("test-observer-browser-artifacts")
    run_id = "run-observer"
    run_dir = root_dir / run_id
    step_dir = run_dir / "step_1"
    step_dir.mkdir(parents=True, exist_ok=True)
    video_path = browser_root / run_id / "session_video" / "session.webm"
    video_path.parent.mkdir(parents=True, exist_ok=True)
    video_path.write_bytes(b"fakewebm")
    (step_dir / "before.png").write_bytes(b"fakepng")
    (step_dir / "after.png").write_bytes(b"fakepng")
    (step_dir / "selector_trace.json").write_text(
        """
        [
          {
            "intent": {"action":"click","target_text":"submit","target_role":null,"expected_element_types":["button"],"value_to_type":null,"expected_section":"form"},
            "candidate_count": 1,
            "top_candidates": [{"element_id":"submit-button","element_type":"button","primary_name":"Submit","total_score":95.0,"matched_signals":["exact_primary_name"],"rejected_by":[],"action_compatible":true,"exact_semantic_match":true,"uses_unlabeled_fallback":false,"nearest_matched_text_candidate_id":null,"spatial_grounding_contributed":false,"confidence_band":"high"}],
            "selected_element_id": "submit-button",
            "decision_reason": "accepted",
            "rejection_reason": null,
            "score_margin": 14.0,
            "initial_failure_reason": null,
            "recovery_attempted": false,
            "recovery_strategy_used": null,
            "adjusted_acceptance_threshold": null,
            "adjusted_ambiguity_margin": null,
            "final_decision": "success",
            "final_stop_reason": null,
            "recovery_changed_selected_candidate": false
          }
        ]
        """,
        encoding="utf-8",
    )
    (step_dir / "execution_trace.json").write_text(
        ExecutionTrace(
            attempts=[
                ExecutionAttemptTrace(
                    attempt_index=1,
                    revalidation_result="ok",
                    focus_verification_result="focused",
                    verification_result="click_verified",
                )
            ],
            final_outcome="success",
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )
    (step_dir / "progress_trace.json").write_text(
        '{"step_index":1,"page_signature":"form_page|none|submit-button:Submit","action_signature":"click|id:submit-button|","target_signature":"id:submit-button","subgoal_signature":"submit_form","failure_signature":null,"blocked_as_redundant":false,"redundancy_reason":null,"loop_pattern_detected":null,"progress_made":true,"no_progress_streak":0,"final_failure_category":null,"final_stop_reason":null}',
        encoding="utf-8",
    )
    (step_dir / "perception_retry_log.txt").write_text("attempt=1 reason=test unlabeled_pct=25.0 usable_count=1 candidate_count=1 salvage_mode=false", encoding="utf-8")

    state = AgentState(
        run_id=run_id,
        intent="Complete the auth-free form and submit it successfully.",
        status=RunStatus.RUNNING,
        step_count=1,
        progress_state=ProgressState(
            completed_targets=["id:submit-button"],
            completed_subgoals=["submit_form"],
            recent_actions=["click|id:submit-button|"],
            recent_failures=[],
            no_progress_streak=0,
            loop_detected=False,
            latest_page_signature="form_page|none|submit-button:Submit",
        ),
        artifact_paths=[str(video_path)],
    )
    _write_state(run_dir, state)
    append_step_log(
        run_dir / "run.jsonl",
        StepLog(
            run_id=run_id,
            step_id="step_1",
            step_index=1,
            before_artifact_path=str(step_dir / "before.png"),
            after_artifact_path=str(step_dir / "after.png"),
            perception_debug=_debug("perception", step_dir),
            policy_debug=_debug("policy", step_dir),
            perception=ScreenPerception(
                summary="Form visible",
                page_hint="form_page",
                capture_artifact_path=str(step_dir / "before.png"),
                visible_elements=[
                    UIElement(
                        element_id="submit-button",
                        element_type=UIElementType.BUTTON,
                        label="Submit",
                        primary_name="Submit",
                        name_source=UIElementNameSource.LABEL,
                        is_unlabeled=False,
                        usable_for_targeting=True,
                        x=20,
                        y=20,
                        width=100,
                        height=30,
                        is_interactable=True,
                        confidence=0.9,
                    )
                ],
            ),
            policy_decision=PolicyDecision(
                action=AgentAction(action_type=ActionType.CLICK, target_element_id="submit-button"),
                rationale="Submit form.",
                confidence=0.9,
                active_subgoal="submit_form",
            ),
            executed_action=ExecutedAction(
                action=AgentAction(action_type=ActionType.CLICK, target_element_id="submit-button"),
                success=True,
                detail="clicked",
                execution_trace=ExecutionTrace(
                    attempts=[
                        ExecutionAttemptTrace(
                            attempt_index=1,
                            revalidation_result="ok",
                            focus_verification_result="focused",
                            verification_result="click_verified",
                        )
                    ],
                    final_outcome="success",
                ),
                execution_trace_artifact_path=str(step_dir / "execution_trace.json"),
            ),
            verification_result=VerificationResult(
                status=VerificationStatus.SUCCESS,
                expected_outcome_met=True,
                stop_condition_met=False,
                reason="ok",
            ),
            recovery_decision=RecoveryDecision(strategy=RecoveryStrategy.ADVANCE, message="continue"),
            progress_state=state.progress_state,
            progress_trace_artifact_path=str(step_dir / "progress_trace.json"),
        ),
    )

    monkeypatch.setenv("OPERON_RUNS_ROOT", str(root_dir))
    monkeypatch.setenv("OPERON_BROWSER_ARTIFACTS_ROOT", str(browser_root))
    client = TestClient(app)


    runs = client.get("/observer/api/runs")
    assert runs.status_code == 200
    assert runs.json()["runs"][0]["run_id"] == run_id

    snapshot = client.get(f"/observer/api/run/{run_id}")
    body = snapshot.json()
    assert snapshot.status_code == 200
    assert body["run"]["run_id"] == run_id
    assert body["run"]["current_phase"] == "recover"
    assert body["run"]["session_video_path"] == str(video_path)
    assert body["approval_audit"] == []
    from operon.store.approval_audit import append_event, request_event

    audit_event = request_event(run_id, 1, "trust")
    append_event(step_dir.parent / "approval_audit.jsonl", audit_event)
    [audit_row] = client.get(f"/observer/api/run/{run_id}").json()["approval_audit"]
    assert audit_row["request_id"] == audit_event["request_id"]
    assert audit_row["outcome"] == "requested"
    assert body["current_step"]["selector"]["trace"]["selected_candidate"] == "submit-button"
    assert body["current_step"]["execution"]["trace"]["final_outcome"] == "success"
    assert body["current_step"]["plan"]["rationale"] == "Submit form."
    assert body["current_step"]["plan"]["proposed_action"]["action_type"] == "click"
    assert body["progress_state"]["completed_targets"] == ["id:submit-button"]

    artifact = client.get(f"/observer/api/artifact?path={step_dir / 'before.png'}")
    assert artifact.status_code == 200
    video_artifact = client.get(f"/observer/api/artifact?path={video_path}")
    assert video_artifact.status_code == 200


def test_observer_export_run_bundle(monkeypatch) -> None:
    root_dir = _local_test_dir("test-observer-export") / "runs"
    browser_root = _local_test_dir("test-observer-export-browser")
    run_id = "run-export"
    run_dir = root_dir / run_id
    step_dir = run_dir / "step_1"
    step_dir.mkdir(parents=True, exist_ok=True)
    (step_dir / "before.png").write_bytes(b"fakepng")
    (run_dir / "state.json").write_text(
        AgentState(
            run_id=run_id,
            intent="Open Chrome and navigate to example.com",
            status=RunStatus.SUCCEEDED,
            step_count=1,
            artifact_paths=[str(browser_root / run_id / "session_video" / "session.webm")],
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )
    video_path = browser_root / run_id / "session_video" / "session.webm"
    video_path.parent.mkdir(parents=True, exist_ok=True)
    video_path.write_bytes(b"fakewebm")

    monkeypatch.setenv("OPERON_RUNS_ROOT", str(root_dir))
    monkeypatch.setenv("OPERON_BROWSER_ARTIFACTS_ROOT", str(browser_root))
    client = TestClient(app)

    resp = client.get(f"/observer/api/export/{run_id}")

    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/zip"
    assert "attachment" in resp.headers["content-disposition"]
    assert resp.content.startswith(b"PK")
    # KAN-103: the default download is the cleaned one.
    from io import BytesIO
    from zipfile import ZipFile

    names = ZipFile(BytesIO(resp.content)).namelist()
    assert "export_manifest.json" in names
    assert not any(n.endswith(".webm") for n in names)


def test_observer_live_browser_frame() -> None:
    """Observer live browser endpoint should return a PNG for active sessions."""
    class _Executor:
        async def live_frame_png(self, run_id: str) -> bytes | None:
            assert run_id == "live-run"
            return b"\x89PNG\r\n\x1a\nlive"

    from unittest.mock import patch

    client = TestClient(app)
    with patch("operon.api.routes.observer.get_agent_loop") as mock_loop:
        mock_loop.return_value.executor = _Executor()
        resp = client.get("/observer/api/live-browser/live-run")

    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/png"
    assert resp.content.startswith(b"\x89PNG")


def test_observer_live_browser_frame_missing_session() -> None:
    """Observer live browser endpoint should return 404 when no active session exists."""
    class _Executor:
        async def live_frame_png(self, run_id: str) -> bytes | None:
            return None

    from unittest.mock import patch

    client = TestClient(app)
    with patch("operon.api.routes.observer.get_agent_loop") as mock_loop:
        mock_loop.return_value.executor = _Executor()
        resp = client.get("/observer/api/live-browser/missing-run")

    assert resp.status_code == 404


def test_observer_run_includes_current_browser_url(monkeypatch) -> None:
    root_dir = _local_test_dir("test-observer-current-url") / "runs"
    run_id = "run-current-url"
    run_dir = root_dir / run_id
    _write_state(
        run_dir,
        AgentState(
            run_id=run_id,
            intent="Open Chrome and navigate to example.com",
            status=RunStatus.RUNNING,
            step_count=0,
        ),
    )

    class _Executor:
        async def current_url_for_run(self, requested_run_id: str) -> str | None:
            assert requested_run_id == run_id
            return "https://example.com/"

    from unittest.mock import patch

    monkeypatch.setenv("OPERON_RUNS_ROOT", str(root_dir))
    client = TestClient(app)
    with patch("operon.api.routes.observer.get_agent_loop") as mock_loop:
        mock_loop.return_value.executor = _Executor()
        resp = client.get(f"/observer/api/run/{run_id}")

    assert resp.status_code == 200
    assert resp.json()["run"]["current_url"] == "https://example.com/"


def test_observer_run_reconciles_orphaned_browser_run(monkeypatch) -> None:
    root_dir = _local_test_dir("test-observer-orphaned-run") / "runs"
    run_id = "run-orphaned-browser"
    run_dir = root_dir / run_id
    _write_state(
        run_dir,
        AgentState(
            run_id=run_id,
            intent="Open Chrome and navigate to example.com",
            status=RunStatus.RUNNING,
            step_count=1,
        ),
    )

    class _Executor:
        async def current_url_for_run(self, requested_run_id: str) -> str | None:
            assert requested_run_id == run_id
            return None

    from unittest.mock import patch

    monkeypatch.setenv("OPERON_RUNS_ROOT", str(root_dir))
    client = TestClient(app)
    with patch("operon.api.routes.observer.get_agent_loop") as mock_loop:
        mock_loop.return_value.executor = _Executor()
        resp = client.get(f"/observer/api/run/{run_id}")

    assert resp.status_code == 200
    body = resp.json()
    assert body["run"]["status"] == RunStatus.FAILED.value
    assert body["run"]["stop_reason"] == StopReason.EXECUTION_NO_PROGRESS.value


def test_observer_runs_reconciles_orphaned_browser_runs(monkeypatch) -> None:
    root_dir = _local_test_dir("test-observer-orphaned-list") / "runs"
    orphaned_run_id = "run-orphaned-list"
    active_run_id = "run-active-list"
    _write_state(
        root_dir / orphaned_run_id,
        AgentState(
            run_id=orphaned_run_id,
            intent="Open Chrome and navigate to example.com",
            status=RunStatus.RUNNING,
            step_count=1,
        ),
    )
    _write_state(
        root_dir / active_run_id,
        AgentState(
            run_id=active_run_id,
            intent="Open Chrome and navigate to example.com",
            status=RunStatus.RUNNING,
            step_count=2,
        ),
    )

    class _Executor:
        async def current_url_for_run(self, requested_run_id: str) -> str | None:
            if requested_run_id == orphaned_run_id:
                return None
            if requested_run_id == active_run_id:
                return "https://example.com/"
            return None

    from unittest.mock import patch

    monkeypatch.setenv("OPERON_RUNS_ROOT", str(root_dir))
    client = TestClient(app)
    with patch("operon.api.routes.observer.get_agent_loop") as mock_loop:
        mock_loop.return_value.executor = _Executor()
        resp = client.get("/observer/api/runs?limit=10")

    assert resp.status_code == 200
    runs = {run["run_id"]: run for run in resp.json()["runs"]}
    assert runs[orphaned_run_id]["status"] == RunStatus.FAILED.value
    assert runs[orphaned_run_id]["stop_reason"] == StopReason.EXECUTION_NO_PROGRESS.value
    assert runs[active_run_id]["status"] == RunStatus.RUNNING.value


def test_observer_handles_missing_artifacts_gracefully(monkeypatch) -> None:
    root_dir = _local_test_dir("test-observer-missing") / "runs"
    run_id = "run-missing"
    run_dir = root_dir / run_id
    step_dir = run_dir / "step_1"
    step_dir.mkdir(parents=True, exist_ok=True)
    (step_dir / "before.png").write_bytes(b"fakepng")
    _write_state(
        run_dir,
        AgentState(
            run_id=run_id,
            intent="Complete the auth-free form and submit it successfully.",
            status=RunStatus.FAILED,
            step_count=1,
        ),
    )
    append_step_log(
        run_dir / "run.jsonl",
        StepLog(
            run_id=run_id,
            step_id="step_1",
            step_index=1,
            before_artifact_path=str(step_dir / "before.png"),
            after_artifact_path=str(step_dir / "after.png"),
            perception_debug=_debug("perception", step_dir),
            policy_debug=_debug("policy", step_dir),
            perception=ScreenPerception(summary="Form visible", page_hint="form_page", capture_artifact_path=str(step_dir / "before.png"), visible_elements=[]),
            policy_decision=PolicyDecision(
                action=AgentAction(action_type=ActionType.WAIT, wait_ms=1000),
                rationale="Wait.",
                confidence=0.5,
                active_subgoal="wait",
            ),
            executed_action=ExecutedAction(action=AgentAction(action_type=ActionType.WAIT, wait_ms=1000), success=False, detail="waited"),
            verification_result=VerificationResult(
                status=VerificationStatus.FAILURE,
                expected_outcome_met=False,
                stop_condition_met=False,
                reason="failed",
            ),
            recovery_decision=RecoveryDecision(strategy=RecoveryStrategy.STOP, message="stop"),
            progress_state=ProgressState(no_progress_streak=1, loop_detected=False),
            progress_trace_artifact_path=str(step_dir / "missing_progress_trace.json"),
        ),
    )

    monkeypatch.setenv("OPERON_RUNS_ROOT", str(root_dir))
    client = TestClient(app)
    snapshot = client.get(f"/observer/api/run/{run_id}")
    body = snapshot.json()

    assert snapshot.status_code == 200
    assert body["current_step"]["selector"]["trace"] is None
    assert body["current_step"]["execution"]["trace"] is None
    assert body["current_step"]["progress"]["trace"] is None

    missing = client.get("/observer/api/artifact?path=C:\\not-under-runs\\x.png")
    assert missing.status_code == 400


def test_observer_snapshot_includes_failed_perception_diagnostics(monkeypatch) -> None:
    root_dir = _local_test_dir("test-observer-prestep") / "runs"
    run_id = "run-prestep"
    run_dir = root_dir / run_id
    step_dir = run_dir / "step_1"
    step_dir.mkdir(parents=True, exist_ok=True)
    (step_dir / "before.png").write_bytes(b"fakepng")
    (step_dir / "perception_raw.txt").write_text('{"summary":"Weak form page."}', encoding="utf-8")
    (step_dir / "perception_retry_log.txt").write_text(
        "attempt=1 reason=missing_critical_semantics interactive_count=3 text_count=2 usable_count=0 candidate_count=0 salvage_mode=false\n"
        "attempt=1 reason=zero usable candidates after salvage interactive_count=3 text_count=2 usable_count=3 candidate_count=0 salvage_mode=true",
        encoding="utf-8",
    )
    (step_dir / "perception_parsed.json").write_text(
        """
        {
          "summary":"Weak form page.",
          "page_hint":"form_page",
          "capture_artifact_path":"runs/run-prestep/step_1/before.png",
          "focused_element_id":null,
          "confidence":0.41,
          "visible_elements":[
            {"element_id":"name-label","element_type":"text","label":null,"text":"Name","placeholder":null,"name":null,"role":null,"primary_name":"Name","name_source":"text","is_unlabeled":false,"usable_for_targeting":false,"x":100,"y":100,"width":60,"height":20,"is_interactable":false,"confidence":0.9},
            {"element_id":"name-input","element_type":"input","label":null,"text":null,"placeholder":null,"name":null,"role":null,"primary_name":"unlabeled_input","name_source":"synthetic","is_unlabeled":true,"usable_for_targeting":true,"x":100,"y":130,"width":240,"height":28,"is_interactable":true,"confidence":0.49}
          ]
        }
        """,
        encoding="utf-8",
    )
    (step_dir / "perception_diagnostics.json").write_text(
        """
        {
          "summary":"Weak form page.",
          "page_hint":"form_page",
          "quality_gate_reason":"missing critical semantic fields for form targeting",
          "salvage_attempted":true,
          "salvage_reason":"zero usable candidates after salvage",
          "final_decision":"aborted_low_quality",
          "raw_response_artifact_path":"runs/run-prestep/step_1/perception_raw.txt",
          "parsed_artifact_path":"runs/run-prestep/step_1/perception_parsed.json",
          "retry_log_artifact_path":"runs/run-prestep/step_1/perception_retry_log.txt",
          "quality_metrics":{
            "total_elements":3,
            "labeled_elements":2,
            "unlabeled_elements":1,
            "usable_count":0,
            "candidate_count":0,
            "interactive_count":1,
            "text_count":2,
            "labeled_interactive_count":0,
            "unlabeled_interactive_count":1,
            "spatially_groundable_interactive_count":1,
            "salvage_mode":false
          },
          "normalized_raw_perception_summary":{
            "summary":"Weak form page.",
            "page_hint":"form_page",
            "focused_element_id":null,
            "element_count":3
          },
          "salvage_result":{
            "summary":"Weak form page.",
            "page_hint":"form_page",
            "focused_element_id":null,
            "element_count":3,
            "quality_metrics":{
              "total_elements":3,
              "labeled_elements":2,
              "unlabeled_elements":1,
              "usable_count":1,
              "candidate_count":1,
              "interactive_count":1,
              "text_count":2,
              "labeled_interactive_count":0,
              "unlabeled_interactive_count":1,
              "spatially_groundable_interactive_count":1,
              "salvage_mode":true
            }
          }
        }
        """,
        encoding="utf-8",
    )
    _write_state(
        run_dir,
        AgentState(
            run_id=run_id,
            intent="Complete the auth-free form and submit it successfully.",
            status=RunStatus.FAILED,
            step_count=0,
        ),
    )
    append_step_log(
        run_dir / "run.jsonl",
        PreStepFailureLog(
            run_id=run_id,
            step_id="step_1",
            step_index=1,
            before_artifact_path=str(step_dir / "before.png"),
            perception_debug=_debug("perception", step_dir),
            failure=FailureRecord(
                category=FailureCategory.PERCEPTION_LOW_QUALITY,
                stage=LoopStage.PERCEIVE,
                retry_count=0,
                terminal=True,
                recoverable=False,
                reason="Gemini perception output was low quality: zero usable candidates after salvage",
                stop_reason=StopReason.PERCEPTION_LOW_QUALITY,
            ),
            error_message="Gemini perception output was low quality: zero usable candidates after salvage",
        ),
    )

    monkeypatch.setenv("OPERON_RUNS_ROOT", str(root_dir))
    client = TestClient(app)
    snapshot = client.get(f"/observer/api/run/{run_id}")
    body = snapshot.json()

    assert snapshot.status_code == 200
    assert body["current_step"]["perception"]["metrics"]["interactive_count"] == 1
    assert body["current_step"]["perception"]["metrics"]["text_count"] == 2
    assert body["current_step"]["perception"]["metrics"]["salvage_mode_triggered"] is True
    assert body["current_step"]["perception"]["metrics"]["quality_gate_failure_reason"] == "zero usable candidates after salvage"
    assert body["current_step"]["perception"]["metrics"]["raw_response_artifact_path"].endswith("perception_raw.txt")
    assert body["current_step"]["perception"]["elements"][0]["element_id"] == "name-label"


def test_observer_shows_in_progress_perception_before_step_commit(monkeypatch) -> None:
    root_dir = _local_test_dir("test-observer-partial-perception") / "runs"
    run_id = "run-partial-perception"
    run_dir = root_dir / run_id
    step_dir = run_dir / "step_1"
    step_dir.mkdir(parents=True, exist_ok=True)
    (step_dir / "before.png").write_bytes(b"fakepng")
    (step_dir / "perception_parsed.json").write_text(
        """
        {
          "summary":"Form page visible.",
          "page_hint":"form_page",
          "capture_artifact_path":"runs/run-partial-perception/step_1/before.png",
          "focused_element_id":null,
          "confidence":0.88,
          "visible_elements":[
            {"element_id":"name-label","element_type":"text","label":"Name","text":null,"placeholder":null,"name":null,"role":null,"primary_name":"Name","name_source":"label","is_unlabeled":false,"usable_for_targeting":false,"x":24,"y":24,"width":60,"height":20,"is_interactable":false,"confidence":0.9},
            {"element_id":"name-input","element_type":"input","label":"Name","text":null,"placeholder":null,"name":null,"role":null,"primary_name":"Name","name_source":"label","is_unlabeled":false,"usable_for_targeting":true,"x":24,"y":52,"width":200,"height":28,"is_interactable":true,"confidence":0.9}
          ]
        }
        """,
        encoding="utf-8",
    )
    (step_dir / "perception_diagnostics.json").write_text(
        """
        {
          "summary":"Form page visible.",
          "page_hint":"form_page",
          "quality_gate_reason":null,
          "salvage_attempted":false,
          "salvage_reason":null,
          "final_decision":"accepted",
          "raw_response_artifact_path":"runs/run-partial-perception/step_1/perception_raw.txt",
          "quality_metrics":{"total_elements":2,"labeled_elements":2,"unlabeled_elements":0,"usable_count":1,"candidate_count":1,"interactive_count":1,"text_count":1,"labeled_interactive_count":1,"unlabeled_interactive_count":0,"salvage_mode":false}
        }
        """,
        encoding="utf-8",
    )
    _write_state(
        run_dir,
        AgentState(
            run_id=run_id,
            intent="Complete the auth-free form and submit it successfully.",
            status=RunStatus.RUNNING,
            step_count=1,
        ),
    )
    (run_dir / "run.jsonl").write_text("", encoding="utf-8")

    monkeypatch.setenv("OPERON_RUNS_ROOT", str(root_dir))
    client = TestClient(app)
    snapshot = client.get(f"/observer/api/run/{run_id}")
    body = snapshot.json()

    assert snapshot.status_code == 200
    assert body["current_step"]["is_partial"] is True
    assert body["run"]["current_phase"] == "choose"
    assert body["current_step"]["perception"]["summary"] == "Form page visible."
    assert body["current_step"]["perception"]["metrics"]["candidate_count"] == 1
    assert body["current_step"]["selector"]["trace"] is None


def test_observer_shows_partial_selector_and_execution_before_step_commit(monkeypatch) -> None:
    root_dir = _local_test_dir("test-observer-partial-selector") / "runs"
    run_id = "run-partial-selector"
    run_dir = root_dir / run_id
    step_dir = run_dir / "step_2"
    step_dir.mkdir(parents=True, exist_ok=True)
    (step_dir / "before.png").write_bytes(b"fakepng")
    (step_dir / "perception_parsed.json").write_text(
        """
        {
          "summary":"Form page visible.",
          "page_hint":"form_page",
          "capture_artifact_path":"runs/run-partial-selector/step_2/before.png",
          "focused_element_id":null,
          "confidence":0.88,
          "visible_elements":[
            {"element_id":"submit-button","element_type":"button","label":"Submit","text":null,"placeholder":null,"name":null,"role":null,"primary_name":"Submit","name_source":"label","is_unlabeled":false,"usable_for_targeting":true,"x":24,"y":52,"width":120,"height":28,"is_interactable":true,"confidence":0.9}
          ]
        }
        """,
        encoding="utf-8",
    )
    (step_dir / "selector_trace.json").write_text(
        """
        [{
          "intent":{"action":"click","target_text":"submit","target_role":null,"expected_element_types":["button"],"value_to_type":null,"expected_section":"form"},
          "candidate_count":1,
          "top_candidates":[{"element_id":"submit-button","total_score":95.0,"matched_signals":["exact_primary_name"]}],
          "selected_element_id":"submit-button",
          "score_margin":14.0,
          "recovery_attempted":false,
          "recovery_strategy_used":null,
          "final_decision":"success",
          "rejection_reason":null,
          "initial_failure_reason":null
        }]
        """,
        encoding="utf-8",
    )
    (step_dir / "execution_trace.json").write_text(
        """
        {
          "action":{"action_type":"click","target_element_id":"submit-button"},
          "retry_attempted":false,
          "final_outcome":"success"
        }
        """,
        encoding="utf-8",
    )
    _write_state(
        run_dir,
        AgentState(
            run_id=run_id,
            intent="Complete the auth-free form and submit it successfully.",
            status=RunStatus.RUNNING,
            step_count=2,
        ),
    )
    (run_dir / "run.jsonl").write_text("", encoding="utf-8")

    monkeypatch.setenv("OPERON_RUNS_ROOT", str(root_dir))
    client = TestClient(app)
    snapshot = client.get(f"/observer/api/run/{run_id}")
    body = snapshot.json()

    assert snapshot.status_code == 200
    assert body["current_step"]["is_partial"] is True
    assert body["run"]["current_phase"] == "verify"
    assert body["current_step"]["selector"]["trace"]["selected_candidate"] == "submit-button"
    assert body["current_step"]["execution"]["trace"]["final_outcome"] == "success"


def test_observer_leaves_a_live_desktop_run_running(monkeypatch) -> None:
    """A desktop run whose intent mentions Chrome has no browser page; that is not orphaned."""
    root_dir = _local_test_dir("test-observer-live-desktop") / "runs"
    run_id = "run-live-desktop"
    _write_state(
        root_dir / run_id,
        AgentState(run_id=run_id, intent="Open Chrome and check the weather", status=RunStatus.RUNNING, step_count=1),
    )

    class _Executor:
        async def current_url_for_run(self, requested_run_id: str) -> str | None:
            return None

    from unittest.mock import patch

    monkeypatch.setenv("OPERON_RUNS_ROOT", str(root_dir))
    client = TestClient(app)
    with (
        patch("operon.api.routes.observer.get_agent_loop") as mock_loop,
        patch("operon.api.routes.observer.desktop_loop_holds_run", side_effect=lambda rid: rid == run_id),
    ):
        mock_loop.return_value.executor = _Executor()
        one = client.get(f"/observer/api/run/{run_id}")
        listed = client.get("/observer/api/runs")

    assert one.json()["run"]["status"] == RunStatus.RUNNING.value
    runs = {run["run_id"]: run for run in listed.json()["runs"]}
    assert runs[run_id]["status"] == RunStatus.RUNNING.value


def test_desktop_loop_holds_run_never_builds_the_desktop_loop(monkeypatch) -> None:
    from operon.api.runtime import loops

    monkeypatch.setattr(current_runtime(), "desktop_loop", None)
    assert loops.desktop_loop_holds_run("anything") is False
    assert current_runtime().desktop_loop is None


def test_observer_settings_reports_the_trust_gate(monkeypatch) -> None:
    client = TestClient(app)
    monkeypatch.delenv("OPERON_TRUST_GATE", raising=False)
    monkeypatch.delenv("OPERON_TRUST_CATEGORIES", raising=False)
    monkeypatch.delenv("OPERON_BENCHMARK", raising=False)
    monkeypatch.delenv("OPERON_TOOLS", raising=False)
    monkeypatch.delenv("OPERON_BROWSER_PROFILE", raising=False)
    monkeypatch.delenv("OPERON_STUCK_MODEL", raising=False)
    monkeypatch.delenv("OPERON_FRESH_LOOK", raising=False)
    monkeypatch.delenv("OPERON_BROWSER_ALLOW_PRIVATE", raising=False)
    assert client.get("/observer/api/settings").json() == {
        "trust_gate": "on", "tools": "read_file,list_dir,write_file,http_get", "browser_profile": "on",
        "browser_allow_private": "off", "lessons": "off", "stuck_model": "off", "wait_before_giving_up": "off", "trust_categories": "on",
        "fresh_look": "off"}
    monkeypatch.setenv("OPERON_TRUST_CATEGORIES", "off")
    assert client.get("/observer/api/settings").json()["trust_categories"] == "off"
    monkeypatch.delenv("OPERON_TRUST_CATEGORIES")
    monkeypatch.setenv("OPERON_TRUST_GATE", "off")
    monkeypatch.setenv("OPERON_TOOLS", "read_file,list_dir")
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "off")
    monkeypatch.setenv("OPERON_BROWSER_ALLOW_PRIVATE", "true")
    assert client.get("/observer/api/settings").json() == {
        "trust_gate": "off", "tools": "read_file,list_dir", "browser_profile": "off", "browser_allow_private": "on", "lessons": "off", "stuck_model": "off", "wait_before_giving_up": "off", "trust_categories": "off",
        "fresh_look": "off"}
    monkeypatch.setenv("OPERON_STUCK_MODEL", "gemini-3.8-flash")
    assert client.get("/observer/api/settings").json()["stuck_model"] == "on"


def _finished_state(run_id: str, *, unchecked: bool) -> AgentState:
    return AgentState(
        run_id=run_id,
        intent="Say done",
        status=RunStatus.SUCCEEDED,
        step_count=1,
        stop_reason=StopReason.FORM_SUBMITTED_SUCCESS,
        verification_history=[
            VerificationResult(
                status=VerificationStatus.SUCCESS,
                expected_outcome_met=True,
                stop_condition_met=True,
                reason="done",
                unchecked=unchecked,
            )
        ],
    )


def test_observer_labels_an_unchecked_done_like_operon_run(monkeypatch) -> None:
    """KAN-237: the observer's run list, run view and "run succeeded" event say "Model says done"
    when nothing checked the model's done, the same label ``operon run`` shows."""
    root_dir = _local_test_dir("test-observer-unchecked-done") / "runs"
    _write_state(root_dir / "run-unchecked", _finished_state("run-unchecked", unchecked=True))
    _write_state(root_dir / "run-checked", _finished_state("run-checked", unchecked=False))
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(root_dir))
    client = TestClient(app)

    runs = {run["run_id"]: run for run in client.get("/observer/api/runs?limit=10").json()["runs"]}
    assert runs["run-unchecked"]["outcome"] == "Model says done"
    assert runs["run-unchecked"]["done_checked"] is False
    assert runs["run-checked"]["outcome"] == "Done"
    assert runs["run-checked"]["done_checked"] is True

    unchecked = client.get("/observer/api/run/run-unchecked").json()
    assert unchecked["run"]["outcome"] == "Model says done"
    assert unchecked["run"]["done_checked"] is False
    event = next(e for e in unchecked["event_log"] if e["event"] == "run_succeeded")
    assert event["outcome"] == "Model says done"
    assert event["detail"] == "Model says done (form_submitted_success)"

    checked = client.get("/observer/api/run/run-checked").json()
    assert checked["run"]["outcome"] == "Done"
    event = next(e for e in checked["event_log"] if e["event"] == "run_succeeded")
    assert event["outcome"] == "Done"
    assert event["detail"] == StopReason.FORM_SUBMITTED_SUCCESS.value

    failed = _finished_state("run-failed", unchecked=True).model_copy(
        update={"status": RunStatus.FAILED, "stop_reason": StopReason.EXECUTION_NO_PROGRESS}
    )
    _write_state(root_dir / "run-failed", failed)
    snapshot = client.get("/observer/api/run/run-failed").json()
    assert snapshot["run"]["outcome"] == "Failed"
    assert snapshot["run"]["done_checked"] is None
    event = next(e for e in snapshot["event_log"] if e["event"] == "run_aborted")
    assert event["outcome"] == "Failed"
    assert event["detail"] == StopReason.EXECUTION_NO_PROGRESS.value

    # A run saved with no verdict at all (older runs) keeps the plain success.
    _write_state(root_dir / "run-no-verdict", _finished_state("run-no-verdict", unchecked=True).model_copy(
        update={"verification_history": []}
    ))
    snapshot = client.get("/observer/api/run/run-no-verdict").json()
    assert snapshot["run"]["outcome"] == "Done"
    assert snapshot["run"]["done_checked"] is None
    event = next(e for e in snapshot["event_log"] if e["event"] == "run_succeeded")
    assert event["outcome"] == "Done"
    assert event["detail"] == StopReason.FORM_SUBMITTED_SUCCESS.value

    usage_runs = {run["run_id"]: run for run in client.get("/observer/api/usage").json()["runs"]}
    assert usage_runs["run-unchecked"]["outcome"] == "Model says done"
    assert usage_runs["run-unchecked"]["done_checked"] is False
    assert usage_runs["run-checked"]["outcome"] == "Done"
    assert usage_runs["run-checked"]["done_checked"] is True


def test_observer_run_summary_has_action_channels(monkeypatch) -> None:
    root_dir = _local_test_dir("test-observer-channels") / "runs"
    run_id = "run-channels"
    _write_state(
        root_dir / run_id,
        AgentState(
            run_id=run_id,
            intent="Count channels",
            status=RunStatus.RUNNING,
            step_count=0,
            action_channels={"pixels": 2, "structure": 1},
            structure_problems={"refused": 1},
        ),
    )
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(root_dir))

    from operon.api.observer import list_runs

    run = list_runs()[0]
    assert run["action_channels"] == {"pixels": 2, "structure": 1}
    assert run["structure_problems"] == {"refused": 1}


def test_saved_stand_in_summary_loses_its_leading_sentence() -> None:
    from operon.api.legacy_rationale import said_summary

    assert said_summary("Computer Use step evaluated. Tool call: click_at.") == "Tool call: click_at."
    assert said_summary("Computer Use step evaluated.") == ""
    assert said_summary(None) == ""
    for not_text in (7, 3.5, True, ["Tool call: x."], {"summary": "Tool call: x."}):
        assert said_summary(not_text) == ""
    assert said_summary("Login page. Tool call: x.") == "Login page. Tool call: x."


def test_observer_hides_a_stand_in_rationale_an_old_run_saved(monkeypatch) -> None:
    """KAN-346: an old run saved "computer_use" (a model profile name) as the rationale when the model
    gave none; the observer shows no words for it, like the front door's steps, and keeps real ones."""
    from operon.api.legacy_rationale import shown_rationale

    assert shown_rationale("computer_use") == ""
    assert shown_rationale("Task complete.") == ""
    assert shown_rationale("Computer Use step evaluated.") == ""
    assert shown_rationale("Submit form.") == "Submit form."
    assert shown_rationale("") == ""

    root_dir = _local_test_dir("test-observer-stand-in") / "runs"
    run_id = "run-stand-in"
    step_dir = root_dir / run_id / "step_1"
    step_dir.mkdir(parents=True, exist_ok=True)
    state = AgentState(run_id=run_id, intent="x", status=RunStatus.RUNNING, step_count=1)
    _write_state(root_dir / run_id, state)
    entry = StepLog(
        run_id=run_id,
        step_id="step_1",
        step_index=1,
        before_artifact_path=str(step_dir / "before.png"),
        after_artifact_path=str(step_dir / "after.png"),
        perception_debug=_debug("perception", step_dir),
        policy_debug=_debug("policy", step_dir),
        perception=ScreenPerception(summary="s", page_hint="p", capture_artifact_path=str(step_dir / "before.png")),
        policy_decision=PolicyDecision(
            action=AgentAction(action_type=ActionType.WAIT, wait_ms=10),
            rationale="computer_use",
            confidence=0.5,
            active_subgoal="wait",
        ),
        executed_action=ExecutedAction(
            action=AgentAction(action_type=ActionType.WAIT, wait_ms=10), success=True, detail="waited"
        ),
        verification_result=VerificationResult(
            status=VerificationStatus.SUCCESS, expected_outcome_met=True, stop_condition_met=False, reason="ok"
        ),
        recovery_decision=RecoveryDecision(strategy=RecoveryStrategy.ADVANCE, message="continue"),
        progress_state=state.progress_state,
    )
    append_step_log(root_dir / run_id / "run.jsonl", entry)
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(root_dir))

    body = TestClient(app).get(f"/observer/api/run/{run_id}").json()

    assert body["current_step"]["plan"]["rationale"] == ""


def test_observer_events_and_views_never_show_the_stand_in_summary_of_an_old_run(monkeypatch) -> None:
    """KAN-359: an old run saved "Computer Use step evaluated. Tool call: click." as the perception summary;
    the events list and every other view show only the words after the stand-in sentence."""
    root_dir = _local_test_dir("test-observer-stand-in-summary") / "runs"
    run_id = "run-stand-in-summary"
    step_dir = root_dir / run_id / "step_1"
    step_dir.mkdir(parents=True, exist_ok=True)
    state = AgentState(run_id=run_id, intent="x", status=RunStatus.RUNNING, step_count=1)
    _write_state(root_dir / run_id, state)
    entry = StepLog(
        run_id=run_id,
        step_id="step_1",
        step_index=1,
        before_artifact_path=str(step_dir / "before.png"),
        after_artifact_path=str(step_dir / "after.png"),
        perception_debug=_debug("perception", step_dir),
        policy_debug=_debug("policy", step_dir),
        perception=ScreenPerception(summary="Computer Use step evaluated. Tool call: click.", page_hint="p", capture_artifact_path=str(step_dir / "before.png")),
        policy_decision=PolicyDecision(
            action=AgentAction(action_type=ActionType.WAIT, wait_ms=10),
            rationale="computer_use",
            confidence=0.5,
            active_subgoal="wait",
        ),
        executed_action=ExecutedAction(
            action=AgentAction(action_type=ActionType.WAIT, wait_ms=10), success=True, detail="waited"
        ),
        verification_result=VerificationResult(
            status=VerificationStatus.SUCCESS, expected_outcome_met=True, stop_condition_met=False, reason="ok"
        ),
        recovery_decision=RecoveryDecision(strategy=RecoveryStrategy.ADVANCE, message="continue"),
        progress_state=state.progress_state,
    )
    append_step_log(root_dir / run_id / "run.jsonl", entry)
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(root_dir))

    body = TestClient(app).get(f"/observer/api/run/{run_id}").json()

    assert "Computer Use step evaluated" not in json.dumps(body)
    assert any(
        event["event"] == "perception_requested" and event["detail"] == "Tool call: click."
        for event in body["event_log"]
    )


def test_current_phase_is_never_none_for_a_step_without_a_phase() -> None:
    """KAN-256: at step 0 a current step with no phase gave None, not a phase name."""
    from types import SimpleNamespace

    from operon.api.observer import _current_phase

    state = SimpleNamespace(status=RunStatus.RUNNING, step_count=0)
    assert _current_phase(state, {}, None) == "capture"
    assert _current_phase(state, {"phase": "perceive"}, None) == "perceive"
    assert _current_phase(state, None, None) == "capture"


def test_observer_shows_the_running_plan_masked_in_the_list_and_the_run_view(monkeypatch) -> None:
    """KAN-388: every view of a run shows the model's plan the same way, as run-level ``running_plan``."""
    from operon.api.plan_view import plan_field
    from operon.core import secret_text
    from operon.models.plan import RunningPlan

    secret = "supersecretvalue1234567890"
    monkeypatch.setattr(secret_text, "_env_secret_values", lambda: [secret])
    root_dir = _local_test_dir("test-observer-running-plan") / "runs"
    planned = _finished_state("run-planned", unchecked=False)
    planned.running_plan = RunningPlan.model_validate(
        {"steps": [{"text": f"type {secret}", "status": "now"}, {"text": "check", "status": "todo"}], "answer": None}
    )
    _write_state(root_dir / "run-planned", planned)
    _write_state(root_dir / "run-plain", _finished_state("run-plain", unchecked=False))
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(root_dir))
    client = TestClient(app)

    expected = plan_field(planned)
    assert expected is not None and secret not in json.dumps(expected)
    runs = {run["run_id"]: run for run in client.get("/observer/api/runs?limit=10").json()["runs"]}
    assert runs["run-planned"]["running_plan"] == expected
    assert "running_plan" not in runs["run-plain"]
    snapshot = client.get("/observer/api/run/run-planned").json()
    assert snapshot["run"]["running_plan"] == expected
    assert "running_plan" not in client.get("/observer/api/run/run-plain").json()["run"]


def test_a_hand_edited_run_id_is_skipped_not_fatal_to_the_lists(monkeypatch) -> None:
    root_dir = _local_test_dir("test-observer-bad-id") / "runs"
    _write_state(root_dir / "run-good", AgentState(run_id="run-good", intent="ok", status=RunStatus.RUNNING, step_count=0))
    _write_state(root_dir / "run-edited", AgentState(run_id="../outside", intent="bad", status=RunStatus.RUNNING, step_count=0))
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(root_dir))

    from operon.api.observer import list_runs

    assert [run["run_id"] for run in list_runs()] == ["run-good"]
    with TestClient(app) as client:
        usage = client.get("/observer/api/usage")
    assert usage.status_code == 200
    assert [run["run_id"] for run in usage.json()["runs"]] == ["run-good"]


def test_an_artifact_request_for_a_root_itself_is_not_found(monkeypatch) -> None:
    root_dir = _local_test_dir("test-observer-root-artifact") / "runs"
    root_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(root_dir))

    with TestClient(app) as client:
        resp = client.get(f"/observer/api/artifact?path={root_dir}")
    assert resp.status_code == 404


_link_or_skip = link_dir_or_skip


def test_a_run_folder_linked_out_of_the_root_is_skipped_in_lists_and_not_found_alone(monkeypatch) -> None:
    base = _local_test_dir("test-observer-linked-run")
    root_dir, archive = base / "runs", base / "archive" / "run-old"
    _write_state(root_dir / "run-good", AgentState(run_id="run-good", intent="ok", status=RunStatus.RUNNING, step_count=0))
    _write_state(archive, AgentState(run_id="run-old", intent="archived", status=RunStatus.FAILED, step_count=0))
    _link_or_skip(root_dir / "run-old", archive)
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(root_dir))

    from operon.api.observer import list_runs

    assert [run["run_id"] for run in list_runs()] == ["run-good"]
    with TestClient(app) as client:
        usage = client.get("/observer/api/usage")
        one = client.get("/observer/api/run/run-old")
        export = client.get("/observer/api/export/run-old")
        status = client.get("/run/run-old")
    assert usage.status_code == 200 and [run["run_id"] for run in usage.json()["runs"]] == ["run-good"]
    assert (one.status_code, export.status_code, status.status_code) == (404, 404, 404)


def test_the_artifact_guard_refuses_a_look_alike_sibling_and_a_link_out(monkeypatch) -> None:
    base = _local_test_dir("test-observer-artifact-siblings")
    root_dir, sibling, outside = base / "runs", base / "runs2", base / "outside"
    for folder in (root_dir / "run-1", sibling, outside):
        folder.mkdir(parents=True, exist_ok=True)
    (sibling / "x.png").write_bytes(b"fakepng")
    (outside / "y.png").write_bytes(b"fakepng")
    (root_dir / "run-1" / "ok.png").write_bytes(b"fakepng")
    _link_or_skip(root_dir / "run-1" / "linked", outside)
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(root_dir))

    with TestClient(app) as client:
        assert client.get(f"/observer/api/artifact?path={root_dir / 'run-1' / 'ok.png'}").status_code == 200
        assert client.get(f"/observer/api/artifact?path={sibling / 'x.png'}").status_code == 400
        assert client.get(f"/observer/api/artifact?path={root_dir / 'run-1' / 'linked' / 'y.png'}").status_code == 400


def test_a_folder_whose_state_names_another_run_is_skipped_in_the_lists(monkeypatch) -> None:
    root_dir = _local_test_dir("test-observer-mismatched-state") / "runs"
    _write_state(root_dir / "run-good", AgentState(run_id="run-good", intent="ok", status=RunStatus.RUNNING, step_count=0))
    _write_state(root_dir / "run-copy", AgentState(run_id="run-good", intent="copy", status=RunStatus.RUNNING, step_count=0))
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(root_dir))

    from operon.api.observer import list_runs
    from operon.api.run_usage import usage_dashboard

    assert [run["run_id"] for run in list_runs()] == ["run-good"]
    assert [run["run_id"] for run in usage_dashboard()["runs"]] == ["run-good"]


def test_a_folder_whose_state_names_another_run_is_not_found_alone(monkeypatch) -> None:
    root_dir = _local_test_dir("test-observer-mismatched-state-alone") / "runs"
    _write_state(root_dir / "run-good", AgentState(run_id="run-good", intent="ok", status=RunStatus.RUNNING, step_count=0))
    _write_state(root_dir / "run-copy", AgentState(run_id="run-good", intent="copy", status=RunStatus.RUNNING, step_count=0))
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(root_dir))

    with TestClient(app) as client:
        copy_view = client.get("/observer/api/run/run-copy")
        copy_export = client.get("/observer/api/export/run-copy")
        good_view = client.get("/observer/api/run/run-good")
        good_export = client.get("/observer/api/export/run-good")
    assert (copy_view.status_code, copy_export.status_code) == (404, 404)
    assert (good_view.status_code, good_export.status_code) == (200, 200)


def test_a_404_for_a_copied_folder_never_rewrites_that_folder(monkeypatch) -> None:
    root_dir = _local_test_dir("test-observer-mismatched-state-untouched") / "runs"
    copy = AgentState(run_id="run-good", intent="copy", status=RunStatus.RUNNING, step_count=0, start_url="https://example.com")
    _write_state(root_dir / "run-copy", copy)
    before = (root_dir / "run-copy" / "state.json").read_bytes()
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(root_dir))

    with TestClient(app) as client:
        response = client.get("/observer/api/run/run-copy")
    assert response.status_code == 404
    assert (root_dir / "run-copy" / "state.json").read_bytes() == before
    assert sorted(path.name for path in (root_dir / "run-copy").iterdir()) == ["state.json"]


def test_a_file_the_run_log_names_outside_the_artifact_roots_is_never_read(monkeypatch, tmp_path: Path) -> None:
    """KAN-410: run.jsonl is data, so a path it names outside the roots the observer serves from reads as missing,
    while the same kind of file inside the run folder still shows."""
    from PIL import Image

    root_dir = _local_test_dir("test-observer-outside-paths") / "runs"
    run_id = "run-outside-paths"
    step_dir = root_dir / run_id / "step_1"
    step_dir.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    marker = "outside-file-contents-kan410"
    (outside / "retry.txt").write_text(marker, encoding="utf-8")
    (outside / "diagnostics.json").write_text(json.dumps({"note": marker}), encoding="utf-8")
    (outside / "trace.json").write_text(json.dumps({"final_outcome": marker}), encoding="utf-8")
    Image.new("RGB", (7, 5)).save(outside / "before.png")
    Image.new("RGB", (3, 2)).save(step_dir / "after.png")
    (step_dir / "progress_trace.json").write_text(json.dumps({"progress_made": True}), encoding="utf-8")

    state = AgentState(run_id=run_id, intent="x", status=RunStatus.RUNNING, step_count=1)
    _write_state(root_dir / run_id, state)
    perception_debug = _debug("perception", step_dir).model_copy(
        update={
            "retry_log_artifact_path": str(outside / "retry.txt"),
            "diagnostics_artifact_path": str(outside / "diagnostics.json"),
        }
    )
    entry = StepLog(
        run_id=run_id,
        step_id="step_1",
        step_index=1,
        before_artifact_path=str(outside / "before.png"),
        after_artifact_path=str(step_dir / "after.png"),
        perception_debug=perception_debug,
        policy_debug=_debug("policy", step_dir).model_copy(update={"selector_trace_artifact_path": str(outside / "trace.json")}),
        perception=ScreenPerception(summary="s", page_hint="p", capture_artifact_path=str(outside / "before.png")),
        policy_decision=PolicyDecision(
            action=AgentAction(action_type=ActionType.WAIT, wait_ms=10), rationale="r", confidence=0.5, active_subgoal="wait"
        ),
        executed_action=ExecutedAction(
            action=AgentAction(action_type=ActionType.WAIT, wait_ms=10),
            success=True,
            detail="waited",
            execution_trace_artifact_path=str(outside / "trace.json"),
        ),
        verification_result=VerificationResult(
            status=VerificationStatus.SUCCESS, expected_outcome_met=True, stop_condition_met=False, reason="ok"
        ),
        recovery_decision=RecoveryDecision(strategy=RecoveryStrategy.ADVANCE, message="continue"),
        progress_state=state.progress_state,
        progress_trace_artifact_path=str(step_dir / "progress_trace.json"),
    )
    append_step_log(root_dir / run_id / "run.jsonl", entry)
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(root_dir))

    response = TestClient(app).get(f"/observer/api/run/{run_id}")

    assert response.status_code == 200
    assert marker not in response.text
    step = response.json()["current_step"]
    assert step["before_dimensions"] is None
    assert step["execution"]["trace"] is None
    assert step["progress"]["trace"] == {"progress_made": True}


def test_the_observer_step_says_how_far_it_got(monkeypatch) -> None:
    """KAN-454: the saved action is what was asked for, so the step also says what ran."""
    root_dir = _local_test_dir("test-observer-step-outcome") / "runs"
    run_id = "run-outcome"
    typed = AgentAction(action_type=ActionType.TYPE, text="ada", x=1, y=2)
    click = AgentAction(action_type=ActionType.CLICK, x=3, y=4)
    _write_state(root_dir / run_id, AgentState(run_id=run_id, intent="x", status=RunStatus.RUNNING, step_count=2))
    log = root_dir / run_id / "run.jsonl"
    append_step_log(log, step_row(untyped(typed), run_id=run_id))
    append_step_log(log, step_row(failed_batch(batch(click, typed, click), 1), run_id=run_id, step_index=2))
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(root_dir))

    response = TestClient(app).get(f"/observer/api/run/{run_id}")

    assert response.status_code == 200
    stopped, failed = (step["execution"] for step in response.json()["steps"])
    assert (stopped["stopped_before_typing"], stopped["action_ok"]) == (True, True)
    assert (failed["failed_on"], failed["action_ok"], failed["actions_ran"], failed["actions_total"]) == ("type", False, 1, 3)
