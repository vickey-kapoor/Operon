"""Resuming a gate pause approves the paused action once, instead of re-pausing on it."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from operon.agent.loop import AgentLoop
from operon.agent.policy.trust_gate import TrustGate
from operon.agent.tools import summary as tool_summary
from operon.core.runtime import current_runtime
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

PURCHASE = AgentAction(action_type=ActionType.TYPE, text="purchase now", target_element_id="buy")


def _debug() -> ModelDebugArtifacts:
    return ModelDebugArtifacts(prompt_artifact_path="p", raw_response_artifact_path="r", parsed_artifact_path="d")


def _loop(monkeypatch: pytest.MonkeyPatch, actions: list[AgentAction]) -> tuple[AgentLoop, AsyncMock, AgentState]:
    from operon.agent import hitl

    monkeypatch.setattr(hitl, "notify_desktop", lambda **_: None)
    monkeypatch.setattr(hitl, "post_hitl_webhook", AsyncMock())
    monkeypatch.setattr(hitl, "start_escalation_timer", AsyncMock())
    monkeypatch.setattr(current_runtime().control, "confidence_threshold", 0.0)

    run_root = unique_artifact_dir("test-gate-resume")
    shot = run_root / "f.png"  # a real picture: an approved action is compared with it (KAN-538)
    shot.write_bytes(png(screen()))
    state = AgentState(run_id="run-1", intent="Buy the item", status=RunStatus.RUNNING)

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
    execute = AsyncMock(side_effect=lambda action: ExecutedAction(action=action, success=True, detail="ok"))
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
        policy_service=SimpleNamespace(choose_action=AsyncMock(side_effect=decisions), latest_debug_artifacts=_debug),
        executor=SimpleNamespace(execute=execute),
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
    loop._trust_gate = TrustGate(enabled=True, confirm=("purchase",))
    return loop, execute, state


def _executed_types(execute: AsyncMock) -> list[str]:
    return [c.args[0].text for c in execute.call_args_list if c.args[0].action_type is ActionType.TYPE]


async def test_resume_approves_the_paused_action_once(monkeypatch: pytest.MonkeyPatch) -> None:
    loop, execute, state = _loop(monkeypatch, [PURCHASE, PURCHASE])

    first = await loop.step_run(StepRequest(run_id="run-1"))
    assert first.status is RunStatus.WAITING_FOR_USER
    assert _executed_types(execute) == []

    await loop.resume_run("run-1")
    await loop.step_run(StepRequest(run_id="run-1"))

    assert _executed_types(execute) == ["purchase now"]
    assert state.status is not RunStatus.WAITING_FOR_USER


async def test_a_gate_pause_tells_the_policy_its_action_did_not_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without this the Claude backend answered the blocked call 'OK' on resume, so
    Claude never proposed it again and the approved action never ran."""
    loop, _, _ = _loop(monkeypatch, [PURCHASE])
    notes: list[tuple[str, str]] = []
    loop.policy_service.note_not_executed = lambda run_id, reason: notes.append((run_id, reason))

    await loop.step_run(StepRequest(run_id="run-1"))

    assert len(notes) == 1 and notes[0][0] == "run-1" and notes[0][1]


async def test_approval_is_single_use(monkeypatch: pytest.MonkeyPatch) -> None:
    loop, execute, state = _loop(monkeypatch, [PURCHASE, PURCHASE, PURCHASE])

    await loop.step_run(StepRequest(run_id="run-1"))
    await loop.resume_run("run-1")
    await loop.step_run(StepRequest(run_id="run-1"))  # approved: runs
    third = await loop.step_run(StepRequest(run_id="run-1"))  # a fresh repeat is gated again

    assert _executed_types(execute) == ["purchase now"]
    assert third.status is RunStatus.WAITING_FOR_USER


async def test_resuming_with_a_correction_does_not_approve(monkeypatch: pytest.MonkeyPatch) -> None:
    loop, execute, _ = _loop(monkeypatch, [PURCHASE, PURCHASE])

    await loop.step_run(StepRequest(run_id="run-1"))
    await loop.resume_run("run-1", approve_gated_action=False)
    second = await loop.step_run(StepRequest(run_id="run-1"))

    assert _executed_types(execute) == []
    assert second.status is RunStatus.WAITING_FOR_USER


async def test_approval_does_not_carry_to_a_different_action(monkeypatch: pytest.MonkeyPatch) -> None:
    other = AgentAction(action_type=ActionType.TYPE, text="purchase the upgrade too", target_element_id="buy")
    loop, execute, _ = _loop(monkeypatch, [PURCHASE, other])

    await loop.step_run(StepRequest(run_id="run-1"))
    await loop.resume_run("run-1")
    second = await loop.step_run(StepRequest(run_id="run-1"))

    assert _executed_types(execute) == []
    assert second.status is RunStatus.WAITING_FOR_USER


async def test_each_gate_needs_its_own_approval(monkeypatch: pytest.MonkeyPatch) -> None:

    loop, execute, _ = _loop(monkeypatch, [PURCHASE, PURCHASE, PURCHASE])
    monkeypatch.setattr(current_runtime().control, "confidence_threshold", 0.95)  # decisions carry 0.9

    first = await loop.step_run(StepRequest(run_id="run-1"))  # confidence gate
    await loop.resume_run("run-1")
    second = await loop.step_run(StepRequest(run_id="run-1"))  # confidence approved; trust gate still asks
    await loop.resume_run("run-1")
    await loop.step_run(StepRequest(run_id="run-1"))  # both approved: runs

    assert first.status is RunStatus.WAITING_FOR_USER
    assert second.status is RunStatus.WAITING_FOR_USER
    assert _executed_types(execute) == ["purchase now"]


async def test_file_guard_cannot_be_approved_by_resuming(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPERON_ALLOWED_FILE_ROOTS", raising=False)
    read = AgentAction(action_type=ActionType.READ_TEXT, selector="main", text="/etc/hosts")
    loop, execute, _ = _loop(monkeypatch, [read, read])

    await loop.step_run(StepRequest(run_id="run-1"))
    await loop.resume_run("run-1")
    second = await loop.step_run(StepRequest(run_id="run-1"))

    assert second.status is RunStatus.WAITING_FOR_USER
    assert not [c for c in execute.call_args_list if c.args[0].action_type is ActionType.READ_TEXT]


async def test_resume_after_coordinate_thrash_runs_the_click(monkeypatch: pytest.MonkeyPatch) -> None:
    click = AgentAction(action_type=ActionType.CLICK, x=50, y=60)
    loop, execute, state = _loop(monkeypatch, [click, click, click])
    state.target_failure_counts["click:50:60"] = 3

    first = await loop.step_run(StepRequest(run_id="run-1"))
    await loop.resume_run("run-1")
    await loop.step_run(StepRequest(run_id="run-1"))  # approved: the click runs

    def clicks() -> int:
        return sum(1 for c in execute.call_args_list if c.args[0].action_type is ActionType.CLICK)

    assert first.status is RunStatus.WAITING_FOR_USER
    assert clicks() >= 1
    ran = clicks()
    third = await loop.step_run(StepRequest(run_id="run-1"))  # still thrashing: asks again
    assert third.status is RunStatus.WAITING_FOR_USER
    assert clicks() == ran


def _batch(*children: AgentAction) -> AgentAction:
    return AgentAction(action_type=ActionType.BATCH, actions=list(children))


CLICK = AgentAction(action_type=ActionType.CLICK, x=10, y=10)


async def test_a_risky_action_inside_a_batch_is_gated(monkeypatch: pytest.MonkeyPatch) -> None:
    loop, execute, _ = _loop(monkeypatch, [_batch(CLICK, _batch(PURCHASE))])

    first = await loop.step_run(StepRequest(run_id="run-1"))

    assert first.status is RunStatus.WAITING_FOR_USER
    execute.assert_not_called()


async def test_resume_approves_the_paused_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    batch = _batch(CLICK, PURCHASE)
    loop, execute, _ = _loop(monkeypatch, [batch, batch])

    await loop.step_run(StepRequest(run_id="run-1"))
    await loop.resume_run("run-1")
    await loop.step_run(StepRequest(run_id="run-1"))

    assert [c.args[0] for c in execute.call_args_list] == [batch]


async def test_approving_one_batch_does_not_approve_another(monkeypatch: pytest.MonkeyPatch) -> None:
    other = _batch(CLICK, AgentAction(action_type=ActionType.TYPE, text="purchase the upgrade too", target_element_id="buy"))
    loop, execute, _ = _loop(monkeypatch, [_batch(CLICK, PURCHASE), other])

    await loop.step_run(StepRequest(run_id="run-1"))
    await loop.resume_run("run-1")
    second = await loop.step_run(StepRequest(run_id="run-1"))

    execute.assert_not_called()
    assert second.status is RunStatus.WAITING_FOR_USER


def test_batch_fingerprints_keep_child_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    loop, _, _ = _loop(monkeypatch, [])
    one = _batch(AgentAction(action_type=ActionType.TYPE, text="complete purchase;type|send money"))
    two = _batch(
        AgentAction(action_type=ActionType.TYPE, text="complete purchase"),
        AgentAction(action_type=ActionType.TYPE, text="send money"),
    )

    assert loop._gate_fingerprint(one) != loop._gate_fingerprint(two)


def test_held_keys_are_part_of_the_gate_fingerprint(monkeypatch: pytest.MonkeyPatch) -> None:
    loop, _, _ = _loop(monkeypatch, [])
    plain = AgentAction(action_type=ActionType.CLICK, x=10, y=10, target_element_id="buy")
    shift = plain.model_copy(update={"modifiers": [" Shift "]})
    both = plain.model_copy(update={"modifiers": ["shift", "ctrl"]})

    assert loop._gate_fingerprint(plain) == f"click|{loop._trust_gate.describe(plain)}"
    assert loop._gate_fingerprint(shift) != loop._gate_fingerprint(plain)
    assert loop._gate_fingerprint(shift).endswith("|held:shift")
    assert loop._gate_fingerprint(both).endswith("|held:shift+ctrl")
    assert loop._gate_fingerprint(_batch(plain, shift)) != loop._gate_fingerprint(_batch(plain, plain))


@pytest.mark.parametrize("spelling", ["Control", "ctrl", "Control_L", " CONTROL_right "])
def test_the_gate_fingerprint_holds_canonical_key_names(monkeypatch: pytest.MonkeyPatch, spelling: str) -> None:
    loop, _, _ = _loop(monkeypatch, [])
    plain = AgentAction(action_type=ActionType.CLICK, x=10, y=10, target_element_id="buy")

    assert loop._gate_fingerprint(plain.model_copy(update={"modifiers": [spelling]})).endswith("|held:ctrl")


def test_a_refused_held_key_does_not_count_toward_coordinate_thrash() -> None:
    from operon.agent.loop import AgentLoop
    from operon.models.common import FailureCategory
    from operon.models.execution import ExecutedAction
    from operon.models.verification import VerificationResult, VerificationStatus

    state = SimpleNamespace(target_failure_counts={})

    def failed(modifiers):
        action = AgentAction(action_type=ActionType.CLICK, x=5, y=6, modifiers=modifiers)
        return ExecutedAction(
            action=action, success=False, detail="refused", failure_category=FailureCategory.EXECUTION_ERROR
        )

    verification = VerificationResult(
        status=VerificationStatus.FAILURE, expected_outcome_met=False, stop_condition_met=False, reason="x"
    )
    for _ in range(4):
        AgentLoop._update_target_failure_signal(state, failed(["alt", "F4"]), verification)
    assert state.target_failure_counts == {}

    # A real failure of a shift-click still counts, like a plain click's.
    AgentLoop._update_target_failure_signal(state, failed(["shift"]), verification)
    assert state.target_failure_counts == {"click:5:6": 1}


async def test_batch_children_are_checked_against_the_live_page(monkeypatch: pytest.MonkeyPatch) -> None:
    """With a domain allowlist, a child that runs after an earlier one left the
    allowed site is stopped, even though the batch passed on the starting page."""
    loop, _, _ = _loop(monkeypatch, [])
    loop._trust_gate = TrustGate(enabled=True, allow_domains=("example.com",))
    urls = iter(["https://example.com/", "https://evil.test/"])
    loop.executor = SimpleNamespace(batch_child_check=None, current_url_for_run=AsyncMock(side_effect=lambda _run: next(urls)))
    batch = _batch(CLICK, AgentAction(action_type=ActionType.TYPE, text="hello"))

    loop._install_batch_child_check("run-1", batch)
    check = loop.executor.batch_child_check

    assert await check(batch.actions[1]) is None
    assert "not in allowlist" in await check(batch.actions[1])


async def test_the_live_check_judges_a_nested_batch_by_its_next_action(monkeypatch: pytest.MonkeyPatch) -> None:
    """Navigating back to an allowed site from a nested batch is not blocked just
    because the container has no URL."""
    loop, _, _ = _loop(monkeypatch, [])
    loop._trust_gate = TrustGate(enabled=True, allow_domains=("example.com",))
    loop.executor = SimpleNamespace(batch_child_check=None, current_url_for_run=AsyncMock(return_value="https://evil.test/"))
    back = _batch(AgentAction(action_type=ActionType.NAVIGATE, url="https://example.com/"), CLICK)
    batch = _batch(CLICK, back)

    loop._install_batch_child_check("run-1", batch)

    assert await loop.executor.batch_child_check(back) is None


async def test_resume_does_not_rearm_an_approval_kept_after_a_skip(monkeypatch: pytest.MonkeyPatch) -> None:
    loop, execute, _ = _loop(monkeypatch, [PURCHASE])
    loop.executor.arm_accept_next_dialog = lambda *a, **k: None

    # The real path: a fresh-look skip in the execute stage keeps the person's dialog approval.
    loop._scratch("run-1").dialog_approved = ("accept", "Delete?")
    loop._drop_stale_dialog = lambda ctx: None
    loop._set_dialog_policy = lambda ctx: None
    loop._execute_attempt = AsyncMock()
    for name in ("_absorb_dialog_message", "_note_cancelled_dialog", "_pass_on_change_note"):
        setattr(loop, name, lambda ctx: None)
    loop._verify_attempt = AsyncMock()
    loop._check_done_claim = AsyncMock()
    loop._check_expected_change = lambda ctx: None
    click = AgentAction(action_type=ActionType.CLICK, x=5, y=5)
    ctx = SimpleNamespace(
        run_id="run-1",
        decision=PolicyDecision(action=click, rationale="r", confidence=0.9, active_subgoal="s"),
        fresh_look_stale=ExecutedAction(action=click, success=False, detail="screen_changed: x"),
    )
    await loop._execute_and_verify_stage(ctx)
    assert loop._peek("run-1").dialog_approved == ("accept", "Delete?")

    await loop.step_run(StepRequest(run_id="run-1"))  # gate pause
    await loop.resume_run("run-1")

    assert loop._peek("run-1").dialog_approved is None
    assert loop._peek("run-1").dialog_skipped_fp is None


def _tool_call(name: str, **args: str) -> AgentAction:
    return AgentAction(action_type=ActionType.TOOL, tool=name, tool_args=args, text=tool_summary(name, args))


_FILES = Path.cwd() / "lookalike-files"  # never created: the executor is a mock

_LOOKALIKE_CALLS = {
    "newline": (
        _tool_call("run_shell", command="echo purchase # b\nrm x"),
        _tool_call("run_shell", command="echo purchase # b rm x"),
    ),
    "spacing": (
        _tool_call("run_shell", command="rm 'purchase  a'"),
        _tool_call("run_shell", command="rm 'purchase a'"),
    ),
    "content": (
        _tool_call("write_file", path=f"{_FILES}/purchase.txt", content="keep"),
        _tool_call("write_file", path=f"{_FILES}/purchase.txt", content="erase"),
    ),
    "case": (
        _tool_call("write_file", path=f"{_FILES}/purchase/Notes.txt", content="x"),
        _tool_call("write_file", path=f"{_FILES}/purchase/notes.txt", content="x"),
    ),
}


@pytest.mark.parametrize("restart", [False, True], ids=["same_process", "after_restart"])
@pytest.mark.parametrize("case", list(_LOOKALIKE_CALLS))
async def test_a_yes_to_a_tool_call_does_not_cover_a_lookalike_call(
    monkeypatch: pytest.MonkeyPatch, case: str, restart: bool
) -> None:
    """KAN-501: the one-line summary reads the same for both calls, but each needs its own yes."""
    asked, other = _LOOKALIKE_CALLS[case]
    monkeypatch.setenv("OPERON_ALLOWED_FILE_ROOTS", str(_FILES))  # so only the trust gate asks
    loop, execute, _ = _loop(monkeypatch, [asked, other])

    first = await loop.step_run(StepRequest(run_id="run-1"))
    if restart:
        loop._runs.clear()  # only state.json's saved question is left
    await loop.resume_run("run-1")
    second = await loop.step_run(StepRequest(run_id="run-1"))

    assert first.status is RunStatus.WAITING_FOR_USER
    execute.assert_not_called()
    assert second.status is RunStatus.WAITING_FOR_USER


@pytest.mark.parametrize("restart", [False, True], ids=["same_process", "after_restart"])
@pytest.mark.parametrize("case", list(_LOOKALIKE_CALLS))
async def test_a_yes_to_a_tool_call_covers_the_identical_call(
    monkeypatch: pytest.MonkeyPatch, case: str, restart: bool
) -> None:
    asked, _ = _LOOKALIKE_CALLS[case]
    monkeypatch.setenv("OPERON_ALLOWED_FILE_ROOTS", str(_FILES))  # so only the trust gate asks
    loop, execute, _ = _loop(monkeypatch, [asked, asked.model_copy(deep=True)])

    await loop.step_run(StepRequest(run_id="run-1"))
    if restart:
        loop._runs.clear()
    await loop.resume_run("run-1")
    await loop.step_run(StepRequest(run_id="run-1"))

    assert [c.args[0] for c in execute.call_args_list] == [asked]
