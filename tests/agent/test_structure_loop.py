"""KAN-270: the structure tools through the real AgentLoop, with a fake backend and executor.

The gates judge every control by its label, ask mode asks once for the whole call, and each call is
saved with its tool output.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from operon.agent.actions.translation import (
    build_policy_decision,
    normalize_computer_use_function_call,
)
from operon.agent.loop import AgentLoop
from operon.agent.policy.trust_gate import TrustGate
from operon.agent.structure.backend import RawControl
from operon.agent.structure.fake import FakeStructureBackend
from operon.core.runtime import current_runtime
from operon.executor.tools import ToolExecutor
from operon.models.capture import CaptureFrame
from operon.models.common import RunStatus, StepRequest
from operon.models.execution import ExecutedAction
from operon.models.logs import ModelDebugArtifacts
from operon.models.perception import ScreenPerception
from operon.models.policy import AgentAction, PolicyDecision
from operon.models.recovery import RecoveryDecision, RecoveryStrategy
from operon.models.state import AgentState
from operon.models.verification import VerificationResult, VerificationStatus
from tests.fixtures.paths import unique_artifact_dir

SAVE = RawControl("h-save", "button", "Save")
DELETE = RawControl("h-del", "button", "Delete account")
NAME = RawControl("h-name", "textbox", "Name")


@pytest.fixture(autouse=True)
def _structure_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPERON_STRUCTURE", "on")


def _debug() -> ModelDebugArtifacts:
    return ModelDebugArtifacts(prompt_artifact_path="p", raw_response_artifact_path="r", parsed_artifact_path="d")


def _call(name: str, **args) -> AgentAction:
    payload = normalize_computer_use_function_call({"name": name, "args": args}, screen_width=1000, screen_height=1000)
    return build_policy_decision({"action": payload}).action


def _act(*items: dict) -> AgentAction:
    return _call("act_on_controls", actions=list(items))


class InnerExecutor:
    """What the ToolExecutor wraps: a screen with a structure backend and nothing else."""

    def __init__(self, backend: FakeStructureBackend) -> None:
        self.structure_backend = backend
        self.batch_child_check = None
        self.executed: list[AgentAction] = []

    async def execute(self, action: AgentAction) -> ExecutedAction:
        self.executed.append(action)
        return ExecutedAction(action=action, success=True, detail="ok")


def _loop(monkeypatch: pytest.MonkeyPatch, actions: list[AgentAction], backend: FakeStructureBackend, *, mode: str | None = None):
    from operon.agent import hitl

    monkeypatch.setenv("OPERON_STRUCTURE", "on")
    monkeypatch.setattr(hitl, "notify_desktop", lambda **_: None)
    monkeypatch.setattr(hitl, "post_hitl_webhook", AsyncMock())
    monkeypatch.setattr(hitl, "start_escalation_timer", AsyncMock())
    monkeypatch.setattr(current_runtime().control, "confidence_threshold", 0.0)

    run_root = unique_artifact_dir("test-structure-loop")
    state = AgentState(run_id="run-1", intent="Tidy my profile", status=RunStatus.RUNNING)
    state.permission_mode = mode

    async def set_status(_run_id: str, status: RunStatus) -> AgentState:
        state.status = status
        return state

    async def update_state(_run_id: str, _perception) -> AgentState:
        return state

    run_store = SimpleNamespace(
        root_dir=str(run_root),
        get_run=AsyncMock(return_value=state),
        update_state=update_state,
        save_state=AsyncMock(),
        set_status=set_status,
        before_artifact_path=lambda run_id, i: str(run_root / run_id / f"step_{i}" / "before.png"),
        after_artifact_path=lambda run_id, i: str(run_root / run_id / f"step_{i}" / "after.png"),
        run_log_path=lambda run_id: str(run_root / run_id / "run.jsonl"),
    )
    decisions = [PolicyDecision(action=a, rationale="r", confidence=0.9, active_subgoal="s") for a in actions]
    inner = InnerExecutor(backend)
    executor = ToolExecutor(inner, (), structure_tools=True)
    loop = AgentLoop(
        capture_service=SimpleNamespace(
            capture=AsyncMock(return_value=CaptureFrame(artifact_path="f.png", width=10, height=10, mime_type="image/png"))
        ),
        perception_service=SimpleNamespace(
            perceive=AsyncMock(
                return_value=ScreenPerception(summary="s", page_hint="unknown", capture_artifact_path="f.png", visible_elements=[])
            ),
            latest_debug_artifacts=_debug,
        ),
        run_store=run_store,
        policy_service=SimpleNamespace(
            choose_action=AsyncMock(side_effect=decisions), latest_debug_artifacts=_debug, note_not_executed=lambda *a, **k: None
        ),
        executor=executor,
        verifier_service=SimpleNamespace(
            verify=AsyncMock(
                return_value=VerificationResult(
                    status=VerificationStatus.UNCERTAIN, expected_outcome_met=False, stop_condition_met=False, reason="c"
                )
            )
        ),
        recovery_manager=SimpleNamespace(
            recover=AsyncMock(return_value=RecoveryDecision(strategy=RecoveryStrategy.WAIT_AND_RETRY, message="m", retry_after_ms=10))
        ),
    )
    loop._trust_gate = TrustGate(enabled=True, confirm=("delete",))
    return loop, state, run_root


def _outputs(state: AgentState) -> list[tuple[str, bool, str]]:
    return [(o.tool, o.ok, o.output) for e in state.action_history for o in e.tool_outputs or []]


async def test_the_model_reads_then_acts_and_both_calls_are_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([SAVE, NAME])
    loop, state, run_root = _loop(
        monkeypatch, [_call("read_controls"), _act({"id": "a1", "op": "click"}, {"id": "a2", "op": "type", "value": "Ada"})], backend
    )
    await loop.step_run(StepRequest(run_id="run-1"))
    await loop.step_run(StepRequest(run_id="run-1"))

    assert [(c.handle, op, value) for c, op, value in backend.acts] == [("h-save", "click", None), ("h-name", "type", "Ada")]
    outputs = _outputs(state)
    assert [(tool, ok) for tool, ok, _ in outputs] == [("read_controls", True), ("act_on_controls", True)]
    assert 'a1 button "Save"' in outputs[0][2] and "a1 click: ok" in outputs[1][2]
    log = (run_root / "run-1" / "run.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in log.splitlines() if line.strip()]
    tools = [o["tool"] for row in rows for o in (row.get("executed_action") or {}).get("tool_outputs") or []]
    assert tools == ["read_controls", "act_on_controls"]


async def test_a_control_labelled_delete_account_needs_approval_through_the_gate_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([SAVE, DELETE])
    act = _act({"id": "a2", "op": "click"})
    loop, state, _ = _loop(monkeypatch, [_call("read_controls"), act, act], backend)
    await loop.step_run(StepRequest(run_id="run-1"))

    paused = await loop.step_run(StepRequest(run_id="run-1"))
    assert paused.status is RunStatus.WAITING_FOR_USER
    assert "Delete account" in (state.pause_reason or "")
    assert backend.acts == []

    await loop.resume_run("run-1")
    await loop.step_run(StepRequest(run_id="run-1"))
    assert [c.handle for c, _o, _v in backend.acts] == ["h-del"]


async def test_a_control_whose_label_changed_after_the_model_looked_is_not_clicked(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([SAVE])
    loop, state, _ = _loop(monkeypatch, [_call("read_controls"), _act({"id": "a1", "op": "click"})], backend)
    await loop.step_run(StepRequest(run_id="run-1"))
    backend.controls = [RawControl("h-save", "button", "Delete account")]  # the gate stage saw "Save"

    await loop.step_run(StepRequest(run_id="run-1"))
    assert backend.acts == []
    last = state.action_history[-1]
    assert not last.success and "needs approval" in last.tool_outputs[0].output


async def test_a_deny_rule_blocks_a_control_by_its_label(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([SAVE])
    loop, state, _ = _loop(monkeypatch, [_call("read_controls"), _act({"id": "a1", "op": "click"})], backend)
    loop._trust_gate = TrustGate(enabled=True, deny=("save",))
    await loop.step_run(StepRequest(run_id="run-1"))
    paused = await loop.step_run(StepRequest(run_id="run-1"))
    assert paused.status is RunStatus.WAITING_FOR_USER and backend.acts == []


async def test_an_approved_deny_match_control_is_clicked(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([SAVE])
    act = _act({"id": "a1", "op": "click"})
    loop, state, _ = _loop(monkeypatch, [_call("read_controls"), act, act], backend)
    loop._trust_gate = TrustGate(enabled=True, deny=("save",))
    await loop.step_run(StepRequest(run_id="run-1"))
    paused = await loop.step_run(StepRequest(run_id="run-1"))
    assert paused.status is RunStatus.WAITING_FOR_USER and backend.acts == []

    await loop.resume_run("run-1")
    await loop.step_run(StepRequest(run_id="run-1"))
    assert [c.handle for c, _o, _v in backend.acts] == ["h-save"]


async def test_a_label_that_became_a_deny_match_after_approval_is_not_clicked(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([SAVE, DELETE])
    act = _act({"id": "a2", "op": "click"})
    loop, state, _ = _loop(monkeypatch, [_call("read_controls"), act, act], backend)
    await loop.step_run(StepRequest(run_id="run-1"))
    paused = await loop.step_run(StepRequest(run_id="run-1"))
    assert paused.status is RunStatus.WAITING_FOR_USER  # confirm on "Delete account"
    await loop.resume_run("run-1")
    loop._trust_gate = TrustGate(enabled=True, deny=("remove everything",))
    backend.controls = [SAVE, RawControl("h-del", "button", "Remove everything")]  # label changed after approval
    await loop.step_run(StepRequest(run_id="run-1"))
    assert backend.acts == []
    assert "blocked by policy" in state.action_history[-1].tool_outputs[0].output


async def test_auto_mode_runs_a_confirm_list_control(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([DELETE])
    loop, _, _ = _loop(monkeypatch, [_call("read_controls"), _act({"id": "a1", "op": "click"})], backend, mode="auto")
    await loop.step_run(StepRequest(run_id="run-1"))
    await loop.step_run(StepRequest(run_id="run-1"))
    assert [c.handle for c, _o, _v in backend.acts] == ["h-del"]


async def test_ask_mode_asks_once_for_the_whole_call(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([SAVE, NAME])
    act = _act({"id": "a1", "op": "click"}, {"id": "a2", "op": "type", "value": "Ada"})
    loop, _, _ = _loop(monkeypatch, [_call("read_controls")] * 2 + [act, act], backend, mode="ask")
    first = await loop.step_run(StepRequest(run_id="run-1"))
    assert first.status is RunStatus.WAITING_FOR_USER  # even reading asks, as read_file does in ask mode
    await loop.resume_run("run-1")
    await loop.step_run(StepRequest(run_id="run-1"))
    second = await loop.step_run(StepRequest(run_id="run-1"))
    assert second.status is RunStatus.WAITING_FOR_USER and backend.acts == []
    await loop.resume_run("run-1")
    await loop.step_run(StepRequest(run_id="run-1"))
    assert [c.handle for c, _o, _v in backend.acts] == ["h-save", "h-name"]  # no second ask per control


async def test_a_secret_placeholder_in_a_control_is_refused_and_nothing_is_typed(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([NAME])
    loop, state, _ = _loop(
        monkeypatch, [_call("read_controls"), _act({"id": "a1", "op": "type", "value": "{{secret:BANK}}"})], backend
    )
    await loop.step_run(StepRequest(run_id="run-1"))
    await loop.step_run(StepRequest(run_id="run-1"))
    assert backend.acts == []
    assert "secret placeholder" in _outputs(state)[-1][2]


async def test_the_pause_text_for_an_act_call_names_the_control_not_the_typed_value(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([DELETE, NAME])
    act = _act({"id": "a2", "op": "type", "value": "hunter2"}, {"id": "a1", "op": "click"})
    loop, state, _ = _loop(monkeypatch, [_call("read_controls"), act], backend)
    await loop.step_run(StepRequest(run_id="run-1"))
    await loop.step_run(StepRequest(run_id="run-1"))
    assert "hunter2" not in (state.pause_reason or "") and "Delete account" in (state.pause_reason or "")


async def test_a_pay_now_control_needs_approval_with_risk_categories_on(monkeypatch: pytest.MonkeyPatch) -> None:
    pay = RawControl("h-pay", "button", "Pay now")
    backend = FakeStructureBackend([SAVE, pay])
    loop, state, _ = _loop(monkeypatch, [_call("read_controls"), _act({"id": "a2", "op": "click"})], backend)
    loop._trust_gate = TrustGate(enabled=True, categories=("payment", "send", "delete", "account", "submit"))
    await loop.step_run(StepRequest(run_id="run-1"))
    paused = await loop.step_run(StepRequest(run_id="run-1"))
    assert paused.status is RunStatus.WAITING_FOR_USER and backend.acts == []
    assert "Pay now" in (state.pause_reason or "")


async def test_a_control_whose_label_became_pay_now_is_not_clicked_at_act_time(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([SAVE])
    loop, state, _ = _loop(monkeypatch, [_call("read_controls"), _act({"id": "a1", "op": "click"})], backend)
    loop._trust_gate = TrustGate(enabled=True, categories=("payment", "send", "delete", "account", "submit"))
    await loop.step_run(StepRequest(run_id="run-1"))
    backend.controls = [RawControl("h-save", "button", "Pay now")]
    await loop.step_run(StepRequest(run_id="run-1"))
    assert backend.acts == []
    assert "needs approval" in state.action_history[-1].tool_outputs[0].output


async def test_a_harmless_control_does_not_pause_with_risk_categories_on(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([SAVE])
    loop, _, _ = _loop(monkeypatch, [_call("read_controls"), _act({"id": "a1", "op": "click"})], backend)
    loop._trust_gate = TrustGate(enabled=True, categories=("payment", "send", "delete", "account", "submit"))
    await loop.step_run(StepRequest(run_id="run-1"))
    await loop.step_run(StepRequest(run_id="run-1"))
    assert [c.handle for c, _o, _v in backend.acts] == ["h-save"]


_LONG_PREFIX = "Account settings and preferences for the current user profile, please read all of this first. "


async def test_a_delete_phrase_past_the_display_length_still_pauses_at_the_gate_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    long_delete = RawControl("h-del", "button", _LONG_PREFIX + "Delete account")
    assert len(long_delete.name) >= 100
    backend = FakeStructureBackend([SAVE, long_delete])
    loop, state, _ = _loop(monkeypatch, [_call("read_controls"), _act({"id": "a2", "op": "click"})], backend)
    await loop.step_run(StepRequest(run_id="run-1"))
    paused = await loop.step_run(StepRequest(run_id="run-1"))
    assert paused.status is RunStatus.WAITING_FOR_USER and backend.acts == []
    assert len(state.pause_reason or "") < 400


async def test_a_delete_phrase_past_the_display_length_is_not_clicked_at_act_time(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([SAVE])
    loop, state, _ = _loop(monkeypatch, [_call("read_controls"), _act({"id": "a1", "op": "click"})], backend)
    await loop.step_run(StepRequest(run_id="run-1"))
    backend.controls = [RawControl("h-save", "button", _LONG_PREFIX + "Delete account")]
    await loop.step_run(StepRequest(run_id="run-1"))
    assert backend.acts == []
    assert "needs approval" in state.action_history[-1].tool_outputs[0].output


async def test_a_category_phrase_past_the_display_length_still_pauses(monkeypatch: pytest.MonkeyPatch) -> None:
    pay = RawControl("h-pay", "button", "x" * 90 + " Pay now")  # few words, so the category match still applies
    backend = FakeStructureBackend([SAVE, pay])
    loop, _, _ = _loop(monkeypatch, [_call("read_controls"), _act({"id": "a2", "op": "click"})], backend)
    loop._trust_gate = TrustGate(enabled=True, categories=("payment", "send", "delete", "account", "submit"))
    await loop.step_run(StepRequest(run_id="run-1"))
    paused = await loop.step_run(StepRequest(run_id="run-1"))
    assert paused.status is RunStatus.WAITING_FOR_USER and backend.acts == []


async def test_a_category_phrase_past_the_display_length_is_not_clicked_at_act_time(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([SAVE])
    loop, state, _ = _loop(monkeypatch, [_call("read_controls"), _act({"id": "a1", "op": "click"})], backend)
    loop._trust_gate = TrustGate(enabled=True, categories=("payment", "send", "delete", "account", "submit"))
    await loop.step_run(StepRequest(run_id="run-1"))
    backend.controls = [RawControl("h-save", "button", "x" * 90 + " Pay now")]
    await loop.step_run(StepRequest(run_id="run-1"))
    assert backend.acts == []
    assert "needs approval" in state.action_history[-1].tool_outputs[0].output
