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
from operon.agent.policy.trust_gate import TrustGate, make_trust_gate
from operon.agent.structure.backend import RawControl
from operon.agent.structure.fake import FakeStructureBackend
from operon.core.runtime import current_runtime
from operon.executor.tools import ToolExecutor
from operon.models.capture import CaptureFrame
from operon.models.common import RunStatus, StepRequest
from operon.models.execution import ExecutedAction
from operon.models.logs import ModelDebugArtifacts
from operon.models.perception import ScreenPerception
from operon.models.policy import ActionType, AgentAction, PolicyDecision
from operon.models.recovery import RecoveryDecision, RecoveryStrategy
from operon.models.state import AgentState
from operon.models.verification import VerificationResult, VerificationStatus
from tests.fixtures.paths import unique_artifact_dir
from tests.fixtures.screens import png, screen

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
    shot = run_root / "f.png"  # a real picture: an approved action is compared with it (KAN-538)
    shot.write_bytes(png(screen()))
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
            capture=AsyncMock(return_value=CaptureFrame(artifact_path=str(shot), width=10, height=10, mime_type="image/png"))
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
    assert not last.success and "changed since your last read_controls" in last.tool_outputs[0].output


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
    assert "changed since your last read_controls" in state.action_history[-1].tool_outputs[0].output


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


@pytest.mark.parametrize("label", ["Pay now", "Pay $20.00", "Complete order", "Proceed to pay", "Pay bill"])
async def test_a_payment_control_needs_approval_with_default_settings(monkeypatch: pytest.MonkeyPatch, label: str) -> None:
    for name in ("OPERON_TRUST_GATE", "OPERON_TRUST_CONFIRM", "OPERON_TRUST_CATEGORIES"):
        monkeypatch.delenv(name, raising=False)
    backend = FakeStructureBackend([SAVE, RawControl("h-pay", "button", label)])
    loop, state, _ = _loop(monkeypatch, [_call("read_controls"), _act({"id": "a2", "op": "click"})], backend)
    loop._trust_gate = make_trust_gate()
    await loop.step_run(StepRequest(run_id="run-1"))
    paused = await loop.step_run(StepRequest(run_id="run-1"))
    assert paused.status is RunStatus.WAITING_FOR_USER and backend.acts == []
    assert label in (state.pause_reason or "")


async def test_a_control_whose_label_became_pay_now_is_not_clicked_at_act_time(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([SAVE])
    loop, state, _ = _loop(monkeypatch, [_call("read_controls"), _act({"id": "a1", "op": "click"})], backend)
    loop._trust_gate = TrustGate(enabled=True, categories=("payment", "send", "delete", "account", "submit"))
    await loop.step_run(StepRequest(run_id="run-1"))
    backend.controls = [RawControl("h-save", "button", "Pay now")]
    await loop.step_run(StepRequest(run_id="run-1"))
    assert backend.acts == []
    assert "changed since your last read_controls" in state.action_history[-1].tool_outputs[0].output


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
    assert "changed since your last read_controls" in state.action_history[-1].tool_outputs[0].output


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
    assert "changed since your last read_controls" in state.action_history[-1].tool_outputs[0].output


# ── review fixes: approval text, typed values, select options, stops, allowlist ──


def _batch(*children: AgentAction) -> AgentAction:
    return AgentAction(action_type=ActionType.BATCH, actions=list(children))


def _last_output(state: AgentState) -> str:
    return state.action_history[-1].tool_outputs[-1].output


async def test_ask_mode_approval_names_the_control(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([SAVE, DELETE])
    act = _act({"id": "a2", "op": "click"})
    loop, state, _ = _loop(monkeypatch, [_call("read_controls")] * 2 + [act, act], backend, mode="ask")
    await loop.step_run(StepRequest(run_id="run-1"))
    await loop.resume_run("run-1")
    await loop.step_run(StepRequest(run_id="run-1"))
    paused = await loop.step_run(StepRequest(run_id="run-1"))
    assert paused.status is RunStatus.WAITING_FOR_USER and "ask mode" in (state.pause_reason or "")
    assert "Delete account" in (state.pause_reason or "") and "a2" in (state.pause_reason or "")
    assert backend.acts == []


async def test_ask_mode_blocks_a_control_the_approval_never_showed(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([SAVE])
    read_and_act = _batch(_call("read_controls"), _act({"id": "a1", "op": "click"}))
    loop, state, _ = _loop(monkeypatch, [read_and_act, read_and_act], backend, mode="ask")
    paused = await loop.step_run(StepRequest(run_id="run-1"))
    assert paused.status is RunStatus.WAITING_FOR_USER
    await loop.resume_run("run-1")
    await loop.step_run(StepRequest(run_id="run-1"))
    assert backend.acts == []  # the label was never part of what the person approved
    assert "needs approval" in _last_output(state)


async def test_ask_mode_label_changed_after_approval_is_not_clicked(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([SAVE])
    act = _act({"id": "a1", "op": "click"})
    loop, state, _ = _loop(monkeypatch, [_call("read_controls")] * 2 + [act, act], backend, mode="ask")
    await loop.step_run(StepRequest(run_id="run-1"))
    await loop.resume_run("run-1")
    await loop.step_run(StepRequest(run_id="run-1"))
    paused = await loop.step_run(StepRequest(run_id="run-1"))
    assert paused.status is RunStatus.WAITING_FOR_USER
    await loop.resume_run("run-1")
    backend.controls = [RawControl("h-save", "button", "Delete account")]
    await loop.step_run(StepRequest(run_id="run-1"))
    assert backend.acts == []


async def test_a_batch_of_read_then_act_judges_the_labels_at_act_time(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([SAVE, DELETE])
    read_and_act = _batch(_call("read_controls"), _act({"id": "a2", "op": "click"}))
    loop, state, _ = _loop(monkeypatch, [read_and_act], backend)
    await loop.step_run(StepRequest(run_id="run-1"))
    assert backend.acts == []  # confirm=("delete",) matched the label that only the batch's read revealed
    assert "needs approval" in _last_output(state)

    backend2 = FakeStructureBackend([SAVE, DELETE])
    harmless = _batch(_call("read_controls"), _act({"id": "a1", "op": "click"}))
    loop2, _, _ = _loop(monkeypatch, [harmless], backend2)
    await loop2.step_run(StepRequest(run_id="run-1"))
    assert [c.handle for c, _o, _v in backend2.acts] == ["h-save"]


_WIRE = ("wire all funds",)
_LONG_VALUE = "please wire all funds today"


async def test_a_deny_phrase_in_typed_text_pauses_at_the_gate_stage_without_showing_the_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = FakeStructureBackend([NAME])
    act = _act({"id": "a1", "op": "type", "value": _LONG_VALUE})
    loop, state, _ = _loop(monkeypatch, [_call("read_controls"), act], backend)
    loop._trust_gate = TrustGate(enabled=True, deny=_WIRE)
    await loop.step_run(StepRequest(run_id="run-1"))
    paused = await loop.step_run(StepRequest(run_id="run-1"))
    assert paused.status is RunStatus.WAITING_FOR_USER and backend.acts == []
    assert "Blocked by policy" in (state.pause_reason or "") and "wire all funds" in (state.pause_reason or "")
    assert _LONG_VALUE not in (state.pause_reason or "")


async def test_a_confirm_phrase_in_typed_text_pauses_at_the_gate_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([NAME])
    act = _act({"id": "a1", "op": "type", "value": _LONG_VALUE})
    loop, state, _ = _loop(monkeypatch, [_call("read_controls"), act, act], backend)
    loop._trust_gate = TrustGate(enabled=True, confirm=_WIRE)
    await loop.step_run(StepRequest(run_id="run-1"))
    paused = await loop.step_run(StepRequest(run_id="run-1"))
    assert paused.status is RunStatus.WAITING_FOR_USER and backend.acts == []
    assert _LONG_VALUE not in (state.pause_reason or "")
    await loop.resume_run("run-1")
    await loop.step_run(StepRequest(run_id="run-1"))
    assert [(op, v) for _c, op, v in backend.acts] == [("type", _LONG_VALUE)]  # approved: what was judged runs


async def test_typed_text_with_a_deny_or_confirm_phrase_is_stopped_at_act_time(monkeypatch: pytest.MonkeyPatch) -> None:
    for gate, word in ((TrustGate(enabled=True, deny=_WIRE), "blocked by policy"), (TrustGate(enabled=True, confirm=_WIRE), "needs approval")):
        backend = FakeStructureBackend([NAME])
        read_and_act = _batch(_call("read_controls"), _act({"id": "a1", "op": "type", "value": _LONG_VALUE}))
        loop, state, _ = _loop(monkeypatch, [read_and_act], backend)
        loop._trust_gate = gate
        await loop.step_run(StepRequest(run_id="run-1"))
        assert backend.acts == []
        output = _last_output(state)
        assert word in output and _LONG_VALUE not in output


async def test_a_risk_category_word_in_typed_text_does_not_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([NAME])
    act = _act({"id": "a1", "op": "type", "value": "delete everything"})
    loop, _, _ = _loop(monkeypatch, [_call("read_controls"), act], backend)
    loop._trust_gate = TrustGate(enabled=True, categories=("delete",))
    await loop.step_run(StepRequest(run_id="run-1"))
    await loop.step_run(StepRequest(run_id="run-1"))
    assert len(backend.acts) == 1


ACTION = RawControl("h-act", "combobox", "Action", options=("Save", "Delete account"))


async def test_a_select_is_judged_by_the_option_it_picks(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([ACTION])
    act = _act({"id": "a1", "op": "select", "value": "Delete account"})
    loop, state, _ = _loop(monkeypatch, [_call("read_controls"), act, act], backend)
    await loop.step_run(StepRequest(run_id="run-1"))
    paused = await loop.step_run(StepRequest(run_id="run-1"))
    assert paused.status is RunStatus.WAITING_FOR_USER and backend.acts == []
    assert "Delete account" in (state.pause_reason or "")
    await loop.resume_run("run-1")
    await loop.step_run(StepRequest(run_id="run-1"))
    assert [op for _c, op, _v in backend.acts] == ["select"]


async def test_a_select_option_is_judged_at_act_time_and_by_category(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([ACTION])
    read_and_act = _batch(_call("read_controls"), _act({"id": "a1", "op": "select", "value": "Delete account"}))
    loop, state, _ = _loop(monkeypatch, [read_and_act], backend)
    await loop.step_run(StepRequest(run_id="run-1"))
    assert backend.acts == [] and "needs approval" in _last_output(state)

    backend2 = FakeStructureBackend([ACTION])
    loop2, _, _ = _loop(monkeypatch, [_call("read_controls"), _act({"id": "a1", "op": "select", "value": "Remove"})], backend2)
    loop2._trust_gate = TrustGate(enabled=True, categories=("delete",))
    await loop2.step_run(StepRequest(run_id="run-1"))
    paused = await loop2.step_run(StepRequest(run_id="run-1"))
    assert paused.status is RunStatus.WAITING_FOR_USER and backend2.acts == []


async def test_a_stop_between_controls_sends_nothing_for_the_next_one(monkeypatch: pytest.MonkeyPatch) -> None:
    holder: dict = {}

    class StopsAfterFirst(FakeStructureBackend):
        async def act(self, control, op, value):
            result = await super().act(control, op, value)
            holder["state"].status = RunStatus.CANCELLED
            return result

    backend = StopsAfterFirst([SAVE, NAME])
    act = _act({"id": "a1", "op": "click"}, {"id": "a2", "op": "click"})
    loop, state, _ = _loop(monkeypatch, [_call("read_controls"), act], backend)
    holder["state"] = state
    await loop.step_run(StepRequest(run_id="run-1"))
    await loop.step_run(StepRequest(run_id="run-1"))
    assert [c.handle for c, _o, _v in backend.acts] == ["h-save"]


async def test_a_stop_during_the_url_read_sends_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([SAVE])
    loop, state, _ = _loop(monkeypatch, [_call("read_controls"), _act({"id": "a1", "op": "click"})], backend)

    async def url_that_is_read_while_the_person_stops(run_id: str, **_kw) -> str | None:
        if backend.reads >= 2:  # the act-time check: the screen was just read again
            state.status = RunStatus.CANCELLED
        return None

    monkeypatch.setattr(loop, "_current_url_for_trust_gate", url_that_is_read_while_the_person_stops)
    await loop.step_run(StepRequest(run_id="run-1"))
    await loop.step_run(StepRequest(run_id="run-1"))
    assert backend.acts == []


async def test_a_page_off_the_allowlist_pauses_at_the_gate_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([SAVE])
    loop, state, _ = _loop(monkeypatch, [_call("read_controls"), _act({"id": "a1", "op": "click"})], backend)
    loop._trust_gate = TrustGate(enabled=True, allow_domains=("example.com",))

    async def off_list(run_id: str, **_kw) -> str | None:
        return "https://elsewhere.test/page"

    monkeypatch.setattr(loop, "_current_url_for_trust_gate", off_list)
    await loop.step_run(StepRequest(run_id="run-1"))
    paused = await loop.step_run(StepRequest(run_id="run-1"))
    assert paused.status is RunStatus.WAITING_FOR_USER and backend.acts == []
    assert "Blocked by policy" in (state.pause_reason or "") and "elsewhere.test" in (state.pause_reason or "")


async def test_a_page_off_the_allowlist_stops_a_control_at_act_time(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([SAVE])
    read_and_act = _batch(_call("read_controls"), _act({"id": "a1", "op": "click"}))
    loop, state, _ = _loop(monkeypatch, [read_and_act], backend)
    loop._trust_gate = TrustGate(enabled=True, allow_domains=("example.com",))

    async def off_list(run_id: str, **_kw) -> str | None:
        return "https://elsewhere.test/page"

    monkeypatch.setattr(loop, "_current_url_for_trust_gate", off_list)
    await loop.step_run(StepRequest(run_id="run-1"))
    assert backend.acts == [] and "current page not in allowlist" in _last_output(state)


# ── the approval fingerprint holds the typed values and options (as a digest) ──


async def test_an_approval_for_one_typed_value_does_not_cover_a_re_decided_other_value(monkeypatch: pytest.MonkeyPatch) -> None:
    field = RawControl("h-del", "textbox", "Delete note")  # its label makes the call pause for approval
    backend = FakeStructureBackend([field])
    harmless = _act({"id": "a1", "op": "type", "value": "harmless"})
    wire = _act({"id": "a1", "op": "type", "value": _LONG_VALUE})
    loop, state, _ = _loop(monkeypatch, [_call("read_controls"), harmless, wire], backend)
    loop._trust_gate = TrustGate(enabled=True, confirm=("delete", *_WIRE))
    await loop.step_run(StepRequest(run_id="run-1"))
    paused = await loop.step_run(StepRequest(run_id="run-1"))
    assert paused.status is RunStatus.WAITING_FOR_USER and backend.acts == []
    await loop.resume_run("run-1")  # approved the harmless value
    paused = await loop.step_run(StepRequest(run_id="run-1"))  # the policy re-decided with another value
    assert paused.status is RunStatus.WAITING_FOR_USER
    assert backend.acts == []


async def test_a_batch_child_with_another_typed_value_is_another_approval(monkeypatch: pytest.MonkeyPatch) -> None:
    loop, _, _ = _loop(monkeypatch, [], FakeStructureBackend([NAME]))
    one = _batch(_call("read_controls"), _act({"id": "a1", "op": "type", "value": "harmless"}))
    other = _batch(_call("read_controls"), _act({"id": "a1", "op": "type", "value": _LONG_VALUE}))
    assert loop._gate_fingerprint(one) != loop._gate_fingerprint(other)
    assert _LONG_VALUE not in loop._gate_fingerprint(other) and "harmless" not in loop._gate_fingerprint(one)
    assert loop._gate_fingerprint(one) == loop._gate_fingerprint(one.model_copy(deep=True))


async def test_a_select_option_is_part_of_the_fingerprint(monkeypatch: pytest.MonkeyPatch) -> None:
    loop, _, _ = _loop(monkeypatch, [], FakeStructureBackend([NAME]))
    a = _act({"id": "a1", "op": "select", "value": "Small"})
    b = _act({"id": "a1", "op": "select", "value": "Delete everything"})
    assert loop._gate_fingerprint(a) != loop._gate_fingerprint(b)


PLACE = RawControl("h-place", "button", "Place order now")


async def _approve_text(loop, state, steps: int = 1) -> str:
    for _ in range(steps):
        await loop.step_run(StepRequest(run_id="run-1"))
    paused = await loop.step_run(StepRequest(run_id="run-1"))
    assert paused.status is RunStatus.WAITING_FOR_USER
    return state.pause_reason or ""


async def _read_in_ask_mode(loop) -> None:
    await loop.step_run(StepRequest(run_id="run-1"))  # pauses for the read itself
    await loop.resume_run("run-1")
    await loop.step_run(StepRequest(run_id="run-1"))  # the read runs


async def test_every_control_of_a_call_is_named_in_the_approval_and_with_its_phrase(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([SAVE, DELETE, PLACE])
    act = _act({"id": "a1", "op": "click"}, {"id": "a2", "op": "click"}, {"id": "a3", "op": "click"})
    loop, state, _ = _loop(monkeypatch, [_call("read_controls"), act, act], backend)
    loop._trust_gate = TrustGate(enabled=True, confirm=("delete", "place order"))
    text = await _approve_text(loop, state)
    assert "Delete account" in text and "Place order now" in text
    assert "matched 'delete'" in text and "matched 'place order'" in text
    assert text.count("matched 'delete'") == 1 and text.count("matched 'place order'") == 1
    # Each phrase sits on its own control, and no overall note follows the last one.
    assert 'Delete account" (matched \'delete\')' in text and 'Place order now" (matched \'place order\')' in text
    assert "(matched 'place order'). Resume" in text and ") (matched" not in text
    await loop.resume_run("run-1")
    await loop.step_run(StepRequest(run_id="run-1"))
    assert [c.handle for c, _o, _v in backend.acts] == ["h-save", "h-del", "h-place"]


async def test_a_single_flagged_control_shows_its_phrase_once(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([SAVE, DELETE])
    act = _act({"id": "a2", "op": "click"})
    loop, state, _ = _loop(monkeypatch, [_call("read_controls"), act, act], backend)
    loop._trust_gate = TrustGate(enabled=True, confirm=("delete",))
    text = await _approve_text(loop, state)
    assert text.count("(matched 'delete')") == 1


async def test_ask_mode_names_a_control_in_an_act_leaf_that_is_not_the_first_leaf(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([SAVE, DELETE])
    batch = _batch(
        AgentAction(action_type=ActionType.CLICK, x=5, y=5), _act({"id": "a2", "op": "click"})
    )
    loop, state, _ = _loop(monkeypatch, [_call("read_controls")] * 2 + [batch, batch], backend, mode="ask")
    await _read_in_ask_mode(loop)
    text = await _approve_text(loop, state, steps=0)
    assert "Delete account" in text and "a2" in text


async def test_ask_mode_names_the_control_of_a_batch_that_reads_first(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([SAVE, DELETE])
    batch = _batch(_call("read_controls"), _act({"id": "a2", "op": "click"}))
    loop, state, _ = _loop(monkeypatch, [_call("read_controls")] * 2 + [batch, batch], backend, mode="ask")
    await _read_in_ask_mode(loop)
    text = await _approve_text(loop, state, steps=0)
    assert "Delete account" in text and "a2" in text


async def test_a_non_ask_batch_names_the_controls_of_every_act_leaf(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([SAVE, DELETE])
    batch = _batch(
        AgentAction(action_type=ActionType.TYPE, x=5, y=5, text="delete this"), _act({"id": "a1", "op": "click"})
    )
    loop, state, _ = _loop(monkeypatch, [_call("read_controls"), batch], backend)
    text = await _approve_text(loop, state)
    assert "delete this" in text and 'button "Save"' in text  # the shown leaf is the TYPE; the control is listed too


async def test_a_label_that_looks_like_the_typed_marker_cannot_fake_the_display(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = RawControl("h-x", "button", 'Delete [typed text matches "x"]')
    backend = FakeStructureBackend([fake])
    act = _act({"id": "a1", "op": "click"})
    loop, state, _ = _loop(monkeypatch, [_call("read_controls"), act], backend)
    text = await _approve_text(loop, state)
    assert text.count("[typed text matches") == 1  # the label's own, shown as the label, not a second marker


def test_typing_is_matched_after_whitespace_and_case_are_squeezed() -> None:
    gate = TrustGate(enabled=True, deny=("wire all funds",))
    assert gate.typed_text_phrase("please WIRE  all\nfunds now") == "wire all funds"
    assert gate.typed_text_phrase("wire some funds") is None


async def test_a_typed_text_deny_names_the_phrase_once_not_after_the_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([NAME, SAVE])
    act = _act({"id": "a1", "op": "type", "value": _LONG_VALUE}, {"id": "a2", "op": "click"})
    loop, state, _ = _loop(monkeypatch, [_call("read_controls"), act], backend)
    loop._trust_gate = TrustGate(enabled=True, deny=_WIRE)
    text = await _approve_text(loop, state)
    assert "(matched deny rule)" in text and "'wire all funds')" not in text.split("(matched deny rule)")[1] and "matched deny rule:" not in text


async def test_a_long_label_or_option_shows_a_mark_where_it_is_cut() -> None:
    from operon.agent.loop import _control_summary

    long = "x" * 100
    ref = AgentAction(action_type=ActionType.TOOL, tool="act_on_controls", tool_args={"op": "select", "control": "a1", "role": "combobox", "name": long, "option": long})
    text = _control_summary(ref)
    assert text.count("…") == 2 and "x" * 100 not in text


def test_a_typing_question_says_the_typed_text_is_left_out() -> None:
    """KAN-501: the person is told something is typed that the question does not show."""
    from operon.agent.loop import _control_summary

    args = {"op": "type", "control": "a1", "role": "textbox", "name": "Email", "value": "secret words"}
    ref = AgentAction(action_type=ActionType.TOOL, tool="act_on_controls", tool_args=args)
    assert _control_summary(ref) == 'type a1 textbox "Email" (typed text not shown)'
    assert "not shown" not in _control_summary(ref, full=True) and "secret words" not in _control_summary(ref, full=True)


def test_a_control_question_shows_invisible_characters_in_the_name_and_option() -> None:
    """KAN-501: a zero-width or bidi character in the page's words cannot hide or reorder them."""
    from operon.agent.loop import _control_summary

    args = {"op": "select", "control": "a1", "role": "combobox", "name": "Pay\u200b now", "option": "\u202eon"}
    ref = AgentAction(action_type=ActionType.TOOL, tool="act_on_controls", tool_args=args)
    assert _control_summary(ref) == 'select a1 combobox "Pay\\u200b now" option "\\u202eon"'
    assert "\u200b" in _control_summary(ref, full=True) and "\u202e" in _control_summary(ref, full=True)


async def test_a_typed_leafs_phrase_is_kept_when_only_another_control_carries_one(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([SAVE, DELETE])
    batch = _batch(
        AgentAction(action_type=ActionType.TYPE, x=5, y=5, text="delete this"), _act({"id": "a2", "op": "click"})
    )
    loop, state, _ = _loop(monkeypatch, [_call("read_controls"), batch], backend)
    loop._trust_gate = TrustGate(enabled=True, confirm=("delete",))
    text = await _approve_text(loop, state)
    assert ") (matched 'delete')." in text  # the shown TYPE leaf has no phrase of its own, so the overall note stays
    assert "delete this" in text


async def test_a_confidence_pause_on_a_batch_names_the_control_and_not_the_typed_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = FakeStructureBackend([DELETE, NAME])
    act = _act({"id": "a2", "op": "type", "value": "hunter2"})
    batch = AgentAction(action_type=ActionType.BATCH, actions=[AgentAction(action_type=ActionType.CLICK, x=1, y=2), act])
    loop, state, _ = _loop(monkeypatch, [_call("read_controls"), batch], backend)
    await loop.step_run(StepRequest(run_id="run-1"))
    monkeypatch.setattr(current_runtime().control, "confidence_threshold", 0.95)

    await loop.step_run(StepRequest(run_id="run-1"))

    reason = state.pause_reason or ""
    assert "batch: click at (1, 2); tool" in reason and f'"{NAME.name}"' in reason and "hunter2" not in reason, reason
