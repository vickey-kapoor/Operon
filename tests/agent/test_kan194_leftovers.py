"""KAN-194: leftovers from the Nov 22 review that were still in the tree.

These tests fail on the code from before the cleanup.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from operon.agent.loop import AgentLoop
from operon.models.capture import CaptureFrame
from operon.models.common import RunStatus
from operon.models.execution import ExecutedAction
from operon.models.perception import ScreenPerception
from operon.models.policy import ActionType, AgentAction, PolicyDecision
from operon.models.state import AgentState
from operon.models.verification import VerificationResult, VerificationStatus

ROOT = Path(__file__).resolve().parents[2]


def _loop() -> AgentLoop:
    return AgentLoop(
        capture_service=Mock(),
        perception_service=Mock(),
        run_store=Mock(),
        policy_service=Mock(),
        executor=SimpleNamespace(),
        verifier_service=Mock(),
        recovery_manager=Mock(),
    )


def _skip_state(run_id: str) -> tuple[AgentState, CaptureFrame]:
    frame = CaptureFrame(
        artifact_path="current.png", width=100, height=100, mime_type="image/png", visual_velocity=0.0
    )
    prior = ScreenPerception(
        summary="prev", page_hint="unknown", capture_artifact_path="prev.png", visible_elements=[]
    )
    state = AgentState(
        run_id=run_id,
        intent="x",
        status=RunStatus.RUNNING,
        observation_history=[prior],
        action_history=[
            ExecutedAction(action=AgentAction(action_type=ActionType.WAIT, wait_ms=500), success=True, detail="waited")
        ],
        verification_history=[
            VerificationResult(
                status=VerificationStatus.UNCERTAIN,
                expected_outcome_met=False,
                stop_condition_met=False,
                reason="x",
            )
        ],
    )
    return state, frame


def test_coordinate_thrash_pause_counts_the_run() -> None:
    loop = _loop()
    action = AgentAction(action_type=ActionType.CLICK, x=10, y=20)
    decision = PolicyDecision(action=action, rationale="Click it.", confidence=0.9, active_subgoal="go")
    state = AgentState(
        run_id="kan194-thrash",
        intent="x",
        status=RunStatus.RUNNING,
        target_failure_counts={"click:10:20": 3},
    )
    paused = asyncio.run(loop._gate_pause_decision(SimpleNamespace(run_id="kan194-thrash"), state, decision))
    assert paused is not None
    text = paused.action.text or ""
    assert "consecutive" not in text
    assert "3 times this run" in text
    assert text.endswith("say yes when it is ready. A yes runs: click at (10, 20)")


def test_a_finished_run_forgets_that_it_skipped_perception() -> None:
    loop = _loop()
    loop.run_store.get_run = AsyncMock(return_value=None)
    state, frame = _skip_state("kan194-skip")
    assert loop._maybe_reuse_prior_perception(state, frame) is not None
    asyncio.run(loop._cleanup_completed_run("kan194-skip"))
    # The skip flag died with the run, so the next step may reuse again.
    assert loop._maybe_reuse_prior_perception(state, frame) is not None


def test_created_and_trust_flags_live_on_the_run_context() -> None:
    from operon.core.runtime import current_runtime

    loop = _loop()
    loop._created_runs.add("kan194-run")
    loop._trust_approved["kan194-run"] = True
    context = current_runtime().peek_run("kan194-run")
    assert context is not None
    assert context.created_here is True
    assert context.trust_approved is True
    loop._created_runs.discard("kan194-run")
    loop._trust_approved.pop("kan194-run", None)
    assert context.created_here is False
    assert context.trust_approved is False


def test_stream_tokens_and_the_api_key_cache_live_on_the_runtime(monkeypatch, tmp_path: Path) -> None:
    from operon.api import auth, stream_tokens
    from operon.core.runtime import current_runtime

    monkeypatch.setenv("OPERON_RUNTIME_ROOT", str(tmp_path))  # never read or create the real .var/api-key

    stream_tokens.revoke_all()
    token = stream_tokens.mint("view", now=1_000.0)
    assert token.token in current_runtime().stream_tokens
    stream_tokens.revoke_all()
    assert auth.local_api_key() in current_runtime().local_api_keys.values()


def test_the_thin_harness_has_no_unused_backend_constants() -> None:
    import operon.agent.policy.thin as thin

    for name in ("THIN", "GEMINI_COMPUTER_USE", "MODEL_BACKEND"):
        assert not hasattr(thin, name)
    assert thin.WORDS_ONLY_LIMIT == 3


def test_the_loop_does_not_keep_dead_harness_hooks() -> None:
    text = (ROOT / "src/operon/agent/loop.py").read_text(encoding="utf-8")
    assert "last_rule_trace" not in text
    assert not hasattr(AgentLoop, "_mark_completed_progress")


def test_tool_runner_windows_branches_use_sys_platform() -> None:
    text = (ROOT / "src/operon/agent/tools/runner.py").read_text(encoding="utf-8")
    assert "os.name ==" not in text
    assert text.count('sys.platform == "win32"') == 3
