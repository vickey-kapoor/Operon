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


def test_releasing_backend_state_resets_and_keeps_exactly_these_fields() -> None:
    import dataclasses

    from operon.agent.loop import RunScratch

    reset = {
        "pending_start_url", "secret_site_approved",
        "dialog_pause", "dialog_approved", "dialog_skipped_fp", "planner_given", "planner_fail_asked",
        "small_frames", "last_screen", "failed_checks", "was_looping", "stuck_reason", "strong_step", "file_guard_blocked",
        "answered_model", "unchanged_before",
    }  # fmt: skip
    kept = {
        "structure_controls_judged", "pending_gate", "approved_gate_action", "pending_audit",
        "pause_requested", "opening_start_url", "pending_restored", "proof_rows",
        "planner_reason", "writing_question", "typed_scrubbed", "shown_screen", "approved_screen",
        "risk_words",
    }  # fmt: skip
    names = {f.name for f in dataclasses.fields(RunScratch)}
    assert names == reset | kept and not reset & kept, (
        f"classify {sorted(names ^ (reset | kept))}: a RunScratch field is either reset by "
        "release_backend_state() or kept (add it to `reset` or `kept` here)"
    )
    filled = {
        "structure_controls_judged": {"Save"}, "pending_gate": ("f", "trust", "", ""),
        "approved_gate_action": ("f", frozenset({"trust"})), "pending_audit": {"a": 1},
        "secret_site_approved": "x.test", "pause_requested": True, "pending_start_url": "https://x.test",
        "opening_start_url": True, "pending_restored": True, "dialog_pause": ("alert", "m", False, None, 1),
        "dialog_approved": ("accept", "m"), "dialog_skipped_fp": "k", "proof_rows": [{"r": 1}],
        "planner_reason": "why", "planner_given": True,
        "planner_fail_asked": True, "writing_question": True, "typed_scrubbed": 2,
        "small_frames": [b"f"], "last_screen": "screen", "failed_checks": 1, "was_looping": True,
        "stuck_reason": "loop", "strong_step": True, "file_guard_blocked": True, "answered_model": "gemini-3.8-flash",
        "unchanged_before": "step_1/before.png", "shown_screen": (None, "shown"),
        "approved_screen": (None, "shown", ("trust", "", "")), "risk_words": frozenset({"w"}),
    }  # fmt: skip
    assert set(filled) == names
    scratch = RunScratch()
    for name, value in filled.items():
        setattr(scratch, name, value)
    scratch.release_backend_state()
    fresh = RunScratch()
    for name in reset:
        assert getattr(scratch, name) == getattr(fresh, name), f"{name} should be reset"
    for name in kept:
        assert getattr(scratch, name) == filled[name], f"{name} should be kept"


def test_the_loop_init_assigns_no_loose_run_container() -> None:
    """Static: AgentLoop.__init__ may not add a dict or set attribute that is not allowlisted."""
    import ast
    import inspect
    import textwrap

    containers = {"dict", "set", "defaultdict", "WeakValueDictionary", "WeakSet", "OrderedDict"}
    allowed = {
        "_runs",  # the RunScratch map itself
        "_recovered_errors",  # drained by _flush_recovered_errors after cleanup, so it outlives the scratch pop
        "_late_peeks",  # per loop, not per run: one screen
        "_stuck_reported",  # per loop, weak
        "_run_locks",  # weak values: a lock lives only while a step holds it
    }

    def is_container(node: ast.AST | None) -> bool:
        if isinstance(node, ast.Dict | ast.Set | ast.DictComp | ast.SetComp):
            return True
        if isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
            return name in containers
        return False

    def annotated_container(node: ast.AST) -> bool:
        base = node.value if isinstance(node, ast.Subscript) else node
        name = base.id if isinstance(base, ast.Name) else base.attr if isinstance(base, ast.Attribute) else ""
        return name in containers or name in {"MutableMapping", "MutableSet"}

    tree = ast.parse(textwrap.dedent(inspect.getsource(AgentLoop.__init__)))
    loose = []
    for node in ast.walk(tree):
        target = value = annotation = None
        if isinstance(node, ast.AnnAssign):
            target, value, annotation = node.target, node.value, node.annotation
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        if not (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "self"
        ):
            continue
        if (is_container(value) or (annotation is not None and annotated_container(annotation))) and (
            target.attr not in allowed
        ):
            loose.append(target.attr)
    assert not loose, (
        f"AgentLoop.__init__ assigns {loose}: per-run loop state belongs in RunScratch "
        "(src/operon/agent/loop.py), cleared by one pop. If it must not be per run, add it to `allowed` "
        "here with the reason."
    )
