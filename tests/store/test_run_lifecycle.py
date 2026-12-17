"""KAN-257: every run writes one start row and one end row to run.jsonl."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from operon.agent.done_proof import load_rows, merge_rows, read_rows
from operon.agent.efficiency import compute_efficiency
from operon.models.common import RunStatus, StepRequest, StopReason
from operon.models.logs import RunEndLog, RunStartLog
from operon.models.policy import ActionType, AgentAction
from operon.models.verification import VerificationResult, VerificationStatus
from operon.store.background_writer import bg_writer
from operon.store.checkpoints import mark_interrupted_runs
from operon.store.replay import load_run_replay, render_run_replay
from operon.store.run_store import FileBackedRunStore
from tests.fixtures.frontdoor import CLICK_SAVE, build_loop

STOP = AgentAction(action_type=ActionType.STOP, text="all done")


def _rows(root: Path, run_id: str) -> list[dict]:
    text = (root / run_id / "run.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _kinds(root: Path, run_id: str, kind: str) -> list[dict]:
    return [row for row in _rows(root, run_id) if row.get("record_type") == kind]


async def _done_verdict(loop) -> None:
    loop.verifier_service.verify = AsyncMock(
        return_value=VerificationResult(
            status=VerificationStatus.SUCCESS, expected_outcome_met=True, stop_condition_met=True,
            stop_reason=StopReason.TASK_COMPLETED, reason="done",
        )
    )


async def test_creating_a_run_writes_one_start_row(tmp_path: Path) -> None:
    store = FileBackedRunStore(tmp_path)
    state = store.create_run("task", max_steps=7)
    await bg_writer.flush()

    (start,) = _kinds(tmp_path, state.run_id, "run_start")
    assert start["run_id"] == state.run_id and start["max_steps"] == 7
    assert state.started_at is not None
    assert isinstance(load_run_replay(state.run_id, tmp_path)[0], RunStartLog)


@pytest.mark.parametrize(
    ("status", "outcome"),
    [(RunStatus.SUCCEEDED, "finished"), (RunStatus.FAILED, "failed"), (RunStatus.CANCELLED, "cancelled")],
)
async def test_each_way_a_run_ends_writes_exactly_one_end_row(tmp_path: Path, status: RunStatus, outcome: str) -> None:
    store = FileBackedRunStore(tmp_path)
    state = store.create_run("task")
    await store.set_status(state.run_id, status)
    await store.set_status(state.run_id, status)  # a second call is not a second ending
    await store.set_status(state.run_id, RunStatus.FAILED)  # nor is a late status after a stop
    await bg_writer.flush()

    (end,) = _kinds(tmp_path, state.run_id, "run_end")
    assert end["outcome"] == outcome and end["status"] == status.value
    assert end["duration_s"] >= 0 and end["message"]
    assert isinstance(load_run_replay(state.run_id, tmp_path)[-1], RunEndLog)


async def test_a_running_status_writes_no_end_row(tmp_path: Path) -> None:
    store = FileBackedRunStore(tmp_path)
    state = store.create_run("task")
    await store.set_status(state.run_id, RunStatus.RUNNING)
    await store.set_status(state.run_id, RunStatus.WAITING_FOR_USER)
    await bg_writer.flush()

    assert _kinds(tmp_path, state.run_id, "run_end") == []


async def test_a_step_budget_end_keeps_one_row_with_the_outcome(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    state = loop.run_store.create_run("task", max_steps=1)
    state.step_count = 1
    await loop.fail_for_max_steps(state)
    await bg_writer.flush()

    (end,) = _kinds(tmp_path, state.run_id, "run_end")
    assert end["outcome"] == "failed" and end["stop_reason"] == "max_step_limit_reached"
    assert not end.get("in_step")  # ended outside a step


async def test_a_crashed_step_keeps_one_row(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from operon.api.runtime.events import mark_run_failed

    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    state = loop.run_store.create_run("task")
    await mark_run_failed(loop, state.run_id, RuntimeError("boom"))
    await bg_writer.flush()

    (end,) = _kinds(tmp_path, state.run_id, "run_end")
    assert end["outcome"] == "failed" and "boom" in end["message"]
    assert not end.get("in_step")


async def test_a_finished_run_writes_start_steps_then_end(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [STOP])
    await _done_verdict(loop)
    state = loop.run_store.create_run("task")
    await loop.step_run(StepRequest(run_id=state.run_id))
    await bg_writer.flush()

    kinds = [row.get("record_type", "step") for row in _rows(tmp_path, state.run_id)]
    assert kinds[0] == "run_start" and kinds[-1] == "run_end" and kinds.count("run_end") == 1
    end = _kinds(tmp_path, state.run_id, "run_end")[0]
    assert end["outcome"] == "finished" and end["step_index"] == 1
    assert end["in_step"] is True  # a step's own ending: an earlier done in it must stand


async def test_a_restart_writes_an_interrupted_end_and_a_resume_no_second_start(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = FileBackedRunStore(tmp_path)
    state = store.create_run("task")
    state.status = RunStatus.RUNNING
    store._write_state_sync(state)
    await bg_writer.flush()
    (tmp_path / state.run_id / "owner.json").unlink(missing_ok=True)

    assert mark_interrupted_runs(tmp_path) == [state.run_id]
    assert mark_interrupted_runs(tmp_path) == []  # a second scan adds nothing
    (end,) = _kinds(tmp_path, state.run_id, "run_end")
    assert end["outcome"] == "interrupted" and end["reason"] == "interrupted"

    monkeypatch.setenv("OPERON_CHECKPOINTS", "on")
    loop, _ = build_loop(monkeypatch, tmp_path, [STOP])  # the restarted process
    await _done_verdict(loop)
    await loop.resume_interrupted(state.run_id)
    await loop.step_run(StepRequest(run_id=state.run_id))
    await bg_writer.flush()

    assert len(_kinds(tmp_path, state.run_id, "run_start")) == 1
    assert [row["outcome"] for row in _kinds(tmp_path, state.run_id, "run_end")] == ["interrupted", "finished"]


async def test_a_stop_of_an_interrupted_run_writes_its_own_cancelled_row(tmp_path: Path) -> None:
    store = FileBackedRunStore(tmp_path)
    state = store.create_run("task")
    state.status = RunStatus.RUNNING
    store._write_state_sync(state)
    await bg_writer.flush()
    (tmp_path / state.run_id / "owner.json").unlink(missing_ok=True)
    assert mark_interrupted_runs(tmp_path) == [state.run_id]

    restarted = FileBackedRunStore(tmp_path)  # the restarted process loads the flagged run
    assert (await restarted.get_run(state.run_id)).interrupted_from is not None
    await restarted.set_status(state.run_id, RunStatus.CANCELLED)
    await bg_writer.flush()

    assert [row["outcome"] for row in _kinds(tmp_path, state.run_id, "run_end")] == ["interrupted", "cancelled"]


def test_readers_skip_the_new_rows_and_old_files_still_load(tmp_path: Path) -> None:
    start = {"record_type": "run_start", "run_id": "r", "started_at": "2026-01-01T00:00:00Z"}
    end = {"record_type": "run_end", "run_id": "r", "step_index": 0, "status": "succeeded", "outcome": "finished"}
    step = {"step_index": 1, "executed_action": {"success": True, "action": {"action_type": "wait"}}}

    actions, steps = read_rows([start, step, end])
    assert merge_rows([], [start, step, end]) == [step]
    assert compute_efficiency([start, end]) == compute_efficiency([])  # the new rows are not steps
    assert read_rows([step]) == (actions, steps)  # a file with neither row reads the same

    log = tmp_path / "run.jsonl"
    log.write_text("\n".join(json.dumps(r) for r in (start, end)) + "\n", encoding="utf-8")
    assert load_rows(log) == [start, end]


async def test_replay_renders_a_run_with_the_new_rows(tmp_path: Path) -> None:
    store = FileBackedRunStore(tmp_path)
    state = store.create_run("task")
    await store.set_status(state.run_id, RunStatus.CANCELLED)
    await bg_writer.flush()

    text = render_run_replay(state.run_id, tmp_path)
    assert "Run ended: cancelled | cause=none" in text


def test_an_old_state_and_end_row_without_the_new_fields_still_load() -> None:
    from operon.models.state import AgentState

    assert AgentState.model_validate({"run_id": "r", "intent": "x", "status": "running"}).ended_at is None
    row = {"record_type": "run_end", "run_id": "r", "step_index": 2, "status": "failed", "message": "m"}
    assert RunEndLog.model_validate(row).outcome is None




async def test_a_steps_own_ending_marks_its_end_row_and_other_endings_do_not(tmp_path: Path) -> None:
    from operon.store.run_lifecycle import ending_in_step

    store = FileBackedRunStore(tmp_path)
    inside = store.create_run("task")
    with ending_in_step():
        await store.set_status(inside.run_id, RunStatus.FAILED)
    outside = store.create_run("task")
    await store.set_status(outside.run_id, RunStatus.CANCELLED)
    await bg_writer.flush()

    assert _kinds(tmp_path, inside.run_id, "run_end")[0]["in_step"] is True
    assert _kinds(tmp_path, outside.run_id, "run_end")[0]["in_step"] is False
