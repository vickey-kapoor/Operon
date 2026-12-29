"""KAN-627: "took no action" is said only of a run that took none."""

from __future__ import annotations

from pathlib import Path

import pytest

from operon.api import run_state
from operon.models.common import RunFailureCause, RunStatus, StopReason
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction
from operon.models.state import AgentState
from operon.store.run_store import FileBackedRunStore

NO_ACTION = "Operon answered in words and took no action"
STOPPED_ACTING = "Operon stopped acting before the task was done"

CLICK = AgentAction(action_type=ActionType.CLICK, x=1, y=1)
WAIT = AgentAction(action_type=ActionType.WAIT, wait_ms=500)


def _batch(*children: AgentAction) -> AgentAction:
    return AgentAction(action_type=ActionType.BATCH, actions=list(children))


def _talked(*actions: AgentAction, step_count: int | None = None) -> AgentState:
    return AgentState(
        run_id="r1", intent="x", status=RunStatus.FAILED, stop_reason=StopReason.MODEL_ONLY_TALKED,
        failure_cause=RunFailureCause.MODEL_ONLY_TALKED,
        step_count=len(actions) if step_count is None else step_count,
        action_history=[ExecutedAction(action=a, success=True, detail="ok") for a in actions],
    )


def _note(record: AgentState) -> dict:
    return run_state.state_fields(record, run_state.Evidence())["state_note"]


@pytest.mark.parametrize(("record", "title"), [
    (_talked(CLICK, WAIT, WAIT, WAIT), STOPPED_ACTING),
    (_talked(_batch(WAIT, CLICK), WAIT), STOPPED_ACTING),
    (_talked(WAIT, WAIT, WAIT), NO_ACTION),
    (_talked(_batch(WAIT, WAIT), WAIT), NO_ACTION),
    (_talked(), NO_ACTION),
    # A step that failed before acting counts in step_count and saves no action.
    (_talked(WAIT, WAIT, WAIT, step_count=5), NO_ACTION),
    # state.json keeps the last 20 actions: an earlier one may be gone.
    (_talked(*[WAIT] * 20, step_count=40), STOPPED_ACTING),
    (_talked(*[WAIT] * 20), NO_ACTION),
], ids=["acted", "batch-acted", "waits", "batch-of-waits", "nothing", "pre-step-failures", "trimmed", "exactly-full"])
def test_the_title_says_no_action_only_when_the_record_shows_none(record: AgentState, title: str) -> None:
    note = _note(record)
    assert note["title"] == title
    if title == STOPPED_ACTING:
        assert note["text"].startswith("Its last replies were only words.")


@pytest.mark.parametrize(("first", "title"), [(CLICK, STOPPED_ACTING), (WAIT, NO_ACTION)], ids=["acted", "waits"])
async def test_an_old_saved_run_gets_the_true_title_and_is_not_rewritten(
    tmp_path: Path, first: AgentAction, title: str
) -> None:
    path = tmp_path / "r1" / "state.json"
    path.parent.mkdir()
    path.write_text(_talked(first, WAIT, WAIT, WAIT).model_dump_json(), encoding="utf-8")
    before = path.read_bytes()

    record = await FileBackedRunStore(root_dir=tmp_path).get_run("r1")

    assert _note(record)["title"] == title
    assert path.read_bytes() == before
