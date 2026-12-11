"""KAN-274: channel counts for the structure tools (KAN-270) through the real AgentLoop."""

from __future__ import annotations

import pytest

from operon.agent.structure.backend import RawControl
from operon.agent.structure.fake import FakeStructureBackend
from operon.models.common import StepRequest
from tests.agent.test_structure_loop import SAVE, _act, _call, _loop


@pytest.fixture(autouse=True)
def _structure_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPERON_STRUCTURE", "on")


async def test_structure_calls_are_counted_with_their_refusals_and_empty_screens(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeStructureBackend([SAVE])
    actions = [_call("read_controls"), _act({"id": "a1", "op": "click"}), _call("read_controls"), _act({"id": "a1", "op": "click"})]
    loop, state, _ = _loop(monkeypatch, actions, backend)

    await loop.step_run(StepRequest(run_id="run-1"))
    await loop.step_run(StepRequest(run_id="run-1"))
    backend.controls = []  # the screen shows no controls on the next read
    await loop.step_run(StepRequest(run_id="run-1"))
    backend.controls = [RawControl("h-save", "button", "Other")]  # the label changed after the model looked
    await loop.step_run(StepRequest(run_id="run-1"))

    assert state.action_channels == {"structure": 4}
    assert state.structure_problems == {"no_tree": 1, "refused": 1}
