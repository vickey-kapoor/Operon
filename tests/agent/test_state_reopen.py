"""One AgentState.reopen() clears every end-of-run field, on every path that goes on (KAN-378)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from operon.models.common import RunFailureCause, RunStatus, RunTaskRequest, StopReason
from operon.models.state import AgentState
from tests.fixtures.frontdoor import CLICK_SAVE, build_loop

# A value that is not the default, for each field marked ``ending``.
ENDED_VALUES: dict[str, object] = {
    "stop_reason": StopReason.MAX_STEP_LIMIT_REACHED,
    "failure_cause": RunFailureCause.OTHER,
    "failure_detail": "it broke",
    "ended_at": datetime(2026, 1, 1, tzinfo=UTC),
    "words_only_streak": 2,
    "pause_reason": "Approve to go on",
    "interrupted_from": RunStatus.RUNNING,
}



def _ending_fields() -> list[str]:
    return [
        name
        for name, info in AgentState.model_fields.items()
        if isinstance(info.json_schema_extra, dict) and info.json_schema_extra.get("ending")
    ]


def _ended(run_id: str = "r1") -> AgentState:
    state = AgentState(run_id=run_id, intent="x", status=RunStatus.FAILED)
    for name, value in ENDED_VALUES.items():
        setattr(state, name, value)
    return state


def _assert_all_defaults(state: AgentState, how: str) -> None:
    for name in _ending_fields():
        default = AgentState.model_fields[name].get_default(call_default_factory=True)
        assert getattr(state, name) == default, (
            f"{name} is an end-of-run field and is still set after {how}: clear it in AgentState.reopen()"
        )


def test_every_ending_field_has_a_test_value() -> None:
    assert set(_ending_fields()) == set(ENDED_VALUES), (
        "an `ending` field has no value in ENDED_VALUES (or a value has no field): add it there, "
        "and make sure it is cleared in AgentState.reopen()"
    )


def test_reopen_clears_every_ending_field() -> None:
    state = _ended()
    assert all(getattr(state, n) != AgentState.model_fields[n].get_default(call_default_factory=True) for n in ENDED_VALUES)
    state.reopen()
    _assert_all_defaults(state, "reopen()")


def test_reopen_keep_reason_clears_only_the_end_row_marker() -> None:
    state = _ended()
    state.reopen(keep_reason=True)
    assert state.ended_at is None
    assert state.stop_reason is StopReason.MAX_STEP_LIMIT_REACHED and state.interrupted_from is RunStatus.RUNNING
    assert state.failure_cause is RunFailureCause.OTHER


async def test_resume_run_reopens_a_stopped_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    run_id = (await loop.start_run(RunTaskRequest(intent="Look", start_url="https://example.com"))).run_id
    record = await loop.run_store.get_run(run_id)
    assert record is not None
    for name, value in ENDED_VALUES.items():
        setattr(record, name, value)
    record.interrupted_from = None  # an ordinary stop, not a restart
    record.status = RunStatus.WAITING_FOR_USER
    await loop.run_store.save_state(record)

    await loop.resume_run(run_id)

    resumed = await loop.run_store.get_run(run_id)
    assert resumed is not None
    _assert_all_defaults(resumed, "resume_run")


async def test_the_interrupted_path_reopens_the_run_too(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    run_id = (await loop.start_run(RunTaskRequest(intent="Look", start_url="https://example.com"))).run_id
    record = await loop.run_store.get_run(run_id)
    assert record is not None
    for name, value in ENDED_VALUES.items():
        setattr(record, name, value)
    record.stop_reason = StopReason.INTERRUPTED
    record.status = RunStatus.WAITING_FOR_USER

    origin = await loop._prepare_interrupted(run_id, record)

    assert origin is RunStatus.RUNNING  # read before reopen() cleared it
    _assert_all_defaults(record, "_prepare_interrupted")


async def test_set_status_ends_an_interrupted_run_again_with_its_own_row(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    run_id = loop.run_store.create_run("Look").run_id
    record = await loop.run_store.get_run(run_id)
    assert record is not None
    record.interrupted_from = RunStatus.RUNNING
    record.stop_reason = StopReason.INTERRUPTED
    record.ended_at = datetime(2026, 1, 1, tzinfo=UTC)

    after = await loop.run_store.set_status(run_id, RunStatus.CANCELLED)

    # reopen(keep_reason=True) cleared the marker, then record_run_end wrote a fresh row.
    assert after.ended_at is not None and after.ended_at != datetime(2026, 1, 1, tzinfo=UTC)
    assert after.stop_reason is StopReason.INTERRUPTED and after.interrupted_from is RunStatus.RUNNING
