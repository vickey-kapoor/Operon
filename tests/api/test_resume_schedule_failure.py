"""KAN-358 for resume: a crash between the status flip and the schedule fails the run with its cause."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from operon.api.runtime import tasks
from operon.models.common import RunFailureCause, RunResponse, RunStatus
from operon.store.run_store import FileBackedRunStore


class _Loop:
    def __init__(self, store: FileBackedRunStore) -> None:
        self.run_store = store
        self._cleanup_completed_run = AsyncMock()

    def _run_log_path(self, run_id: str) -> Path:
        return store_path(self.run_store, run_id)

    async def resume_run(
        self, run_id: str, *, approve_gated_action: bool = True, question: str | None = None
    ) -> RunResponse:
        return await self._resumed(run_id)

    async def resume_interrupted(self, run_id: str) -> RunResponse:
        return await self._resumed(run_id)

    async def _resumed(self, run_id: str) -> RunResponse:
        state = await self.run_store.set_status(run_id, RunStatus.RUNNING)
        return RunResponse(run_id=run_id, status=state.status, intent=state.intent, step_count=0)


def store_path(store: FileBackedRunStore, run_id: str) -> Path:
    return store.run_log_path(run_id)


@pytest.mark.parametrize("entry", [tasks.resume_and_schedule, tasks.resume_interrupted_and_schedule])
async def test_a_resume_whose_schedule_crashes_fails_the_run_with_its_cause(tmp_path, monkeypatch, entry) -> None:
    store = FileBackedRunStore(tmp_path)
    run_id = store.create_run("task").run_id
    loop = _Loop(store)

    def boom(*_args, **_kwargs):
        raise RuntimeError("no event loop to schedule on")

    monkeypatch.setattr(tasks, "schedule_auto_run", boom)

    with pytest.raises(RuntimeError, match="no event loop"):
        await entry(loop, run_id)

    state = await store.get_run(run_id)
    assert state is not None and state.status is RunStatus.FAILED
    assert state.failure_cause is RunFailureCause.RUN_CRASHED
    assert state.failure_detail and "no event loop" in state.failure_detail
    loop._cleanup_completed_run.assert_awaited_once_with(run_id)


async def test_a_resume_that_schedules_cleanly_stays_running(tmp_path, monkeypatch) -> None:
    store = FileBackedRunStore(tmp_path)
    run_id = store.create_run("task").run_id
    scheduled = []
    monkeypatch.setattr(tasks, "schedule_auto_run", lambda loop, rid, steps: scheduled.append((rid, steps)))

    await tasks.resume_and_schedule(_Loop(store), run_id)

    state = await store.get_run(run_id)
    assert state is not None and state.status is RunStatus.RUNNING
    assert scheduled == [(run_id, state.max_steps)]
