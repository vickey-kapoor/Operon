"""All per-run loop state lives in one RunScratch and goes with one pop (KAN-366)."""

from __future__ import annotations

import asyncio
import weakref
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from operon.agent.loop import AgentLoop
from operon.agent.policy.trust_gate import TrustGate
from operon.models.common import RunStatus, RunTaskRequest, StepRequest, StopReason
from operon.models.policy import ActionType, AgentAction
from operon.models.verification import VerificationResult, VerificationStatus
from operon.store.background_writer import bg_writer
from tests.fixtures.frontdoor import PURCHASE, build_loop

URL = "https://shop.example.com/checkout"
STOP = AgentAction(action_type=ActionType.STOP)

# State that stays after a run ends on purpose. Anything else keyed by a run id on the loop is a leak:
# put it on RunScratch (src/operon/agent/loop.py) so one pop in _cleanup_completed_run clears it.
DELIBERATE_SURVIVORS = {
    # Counts of recovered errors, drained into the run's saved state by _flush_recovered_errors,
    # which runs after cleanup (a recovery inside cleanup is counted after the scratch is gone).
    "_recovered_errors",
    # Per loop, not per run (one screen): peeks that timed out and may still finish.
    "_late_peeks",
    "_stuck_reported",
    # Weak values: a lock lives only while a step holds or awaits it.
    "_run_locks",
    # `runs` is the scratch map itself; the test checks it separately.
    "_runs",
}


def _run_id_state(loop: AgentLoop, run_id: str) -> list[str]:
    """Names of loop attributes that still hold something for ``run_id``."""
    found = []
    for name, value in vars(loop).items():
        if name in DELIBERATE_SURVIVORS:
            continue
        if isinstance(value, dict | weakref.WeakValueDictionary) and run_id in value:
            found.append(name)
        elif isinstance(value, set | frozenset) and run_id in value:
            found.append(name)
    return found


async def test_a_finished_run_leaves_no_run_state_on_the_loop(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    gate = TrustGate(enabled=True, confirm=("checkout", "purchase"))
    loop, _ = build_loop(monkeypatch, tmp_path, [PURCHASE, PURCHASE, STOP], gate=gate)
    started = await loop.start_run(RunTaskRequest(intent="Buy it", start_url=URL))
    run_id = started.run_id
    assert started.status is RunStatus.WAITING_FOR_USER
    assert run_id in loop._runs  # the start page waits for a yes: pending gate, start URL and audit

    await loop.resume_run(run_id)  # yes: the start page opens
    paused = await loop.step_run(StepRequest(run_id=run_id))  # the purchase waits for a yes too
    assert paused.status is RunStatus.WAITING_FOR_USER
    await loop.resume_run(run_id)
    # Fields the other pause kinds fill (page dialog, secret site, proof rows) are set directly.
    scratch = loop._scratch(run_id)
    scratch.secret_site_approved = "shop.example.com"
    scratch.dialog_approved = ("accept", "Delete?")
    scratch.dialog_skipped_fp = "kept"
    scratch.pause_requested = True
    scratch.expect_reminded = 2
    scratch.pending_restored = True
    scratch.structure_controls_judged = {"Save"}
    loop._trust_approved[run_id] = True

    # From here the verifier calls the task complete, so the next executed step ends the run for real.
    loop.verifier_service.verify = AsyncMock(
        return_value=VerificationResult(
            status=VerificationStatus.SUCCESS,
            expected_outcome_met=True,
            stop_condition_met=True,
            reason="done",
            stop_reason=StopReason.TASK_COMPLETED,
        )
    )
    ended = False
    for _ in range(4):
        final = await loop.step_run(StepRequest(run_id=run_id))
        if final.status not in {RunStatus.RUNNING, RunStatus.WAITING_FOR_USER}:
            ended = True
            break
        if final.status is RunStatus.WAITING_FOR_USER:
            await loop.resume_run(run_id)
    assert ended, "the scripted run should reach its stop"
    await bg_writer.flush()
    await asyncio.sleep(0)

    state = await loop.run_store.get_run(run_id)
    assert state is not None and state.status not in {RunStatus.RUNNING, RunStatus.WAITING_FOR_USER}
    assert run_id not in loop._runs, "run scratch must be gone when the run ends"
    leftovers = _run_id_state(loop, run_id)
    assert not leftovers, (
        f"{leftovers} still hold state for a finished run. Per-run loop state belongs in RunScratch "
        "(src/operon/agent/loop.py), which _cleanup_completed_run pops once; add a field there, or, if it "
        "must outlive the run, add the attribute to DELIBERATE_SURVIVORS with the reason."
    )


def test_a_read_never_creates_scratch() -> None:
    loop = AgentLoop.__new__(AgentLoop)
    loop._runs = {}
    assert loop._peek("r").pending_gate is None and loop._runs == {}
    loop._scratch("r").pause_requested = True
    assert loop._peek("r").pause_requested and list(loop._runs) == ["r"]


def test_releasing_backend_state_keeps_the_gate_approvals() -> None:
    from operon.agent.loop import RunScratch

    scratch = RunScratch(pending_gate=("f", "trust", "", ""), approved_gate_action=("f", frozenset({"trust"})))
    scratch.pending_start_url = "https://x.test"
    scratch.dialog_approved = ("accept", "m")
    scratch.expect_reminded = 3
    scratch.release_backend_state()
    assert scratch.pending_start_url is None and scratch.dialog_approved is None and scratch.expect_reminded == 0
    assert scratch.pending_gate is not None and scratch.approved_gate_action is not None


def test_a_loose_run_dict_on_the_loop_is_found() -> None:
    loop = AgentLoop.__new__(AgentLoop)
    loop._runs = {}
    loop.__dict__["_new_loose_dict"] = {"r": 1}
    loop._recovered_errors = {"r": {"x": 1}}
    assert _run_id_state(loop, "r") == ["_new_loose_dict"]
