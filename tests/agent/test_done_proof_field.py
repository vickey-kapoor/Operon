"""KAN-364: the done call's typed ``proof_steps`` is read before the prose parser, which is a logged fallback."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from operon.agent.backends.model_adapter.formats import neutral_tools
from operon.agent.done_proof import (
    MAX_PROOF_STEPS,
    check_steps,
    clean_proof_steps,
    steps_cited,
)
from operon.agent.task_suffix import task_suffix
from operon.core.settings import get_settings
from operon.models.policy import ActionType, AgentAction

from .test_done_proof_loop import CITED, UNCITED, _proof_files, _run, _scenario

STEPS = {1: True, 2: True, 3: False}


def test_the_typed_field_is_read_before_the_prose() -> None:
    assert steps_cited("I did it (step 2)", [1]) == ([1], "field")
    assert steps_cited("I did it (step 2)", None) == ([2], "prose")
    assert steps_cited("I did it (step 2)", []) == ([2], "prose")  # an empty field falls back


def test_check_steps_judges_the_field_when_the_message_cites_nothing() -> None:
    assert check_steps("All done.", STEPS, 4, [1, 2]) == ()
    (finding,) = check_steps("All done (step 1).", STEPS, 4, [3])  # the field wins over the prose
    assert finding.kind == "step_failed"
    (finding,) = check_steps("All done.", STEPS, 4, [9])
    assert finding.kind == "step_not_in_run"
    assert check_steps("All done.", STEPS, 4)[0].kind == "no_step_cited"


def test_proof_steps_are_cleaned() -> None:
    assert clean_proof_steps([3, "4", True, 2.0, -1, 0, None, 3, 5]) == [3, 5]
    assert clean_proof_steps("1, 2") is None
    assert clean_proof_steps(None) is None
    assert clean_proof_steps(list(range(1, 200))) == list(range(1, MAX_PROOF_STEPS + 1))


def test_proof_steps_are_only_valid_on_stop() -> None:
    assert AgentAction(action_type=ActionType.STOP, proof_steps=[1]).proof_steps == [1]
    with pytest.raises(ValidationError):
        AgentAction(action_type=ActionType.WAIT, wait_ms=10, proof_steps=[1])


def test_the_done_tool_has_the_field_only_when_the_flag_is_on(monkeypatch) -> None:
    def done_properties() -> dict:
        (tool,) = [t for t in neutral_tools.neutral_tools("browser") if t["function"]["name"] == "done"]
        return tool["function"]["parameters"]["properties"]

    monkeypatch.setenv("OPERON_DONE_PROOF", "off")
    assert set(done_properties()) == {"answer"}
    monkeypatch.setenv("OPERON_DONE_PROOF", "on")
    assert done_properties()["proof_steps"]["type"] == "array"
    assert "proof_steps" in task_suffix(get_settings(), proof_steps_field=True)


def test_the_fallback_is_recorded_in_the_proof_row(monkeypatch, tmp_path) -> None:
    _run(monkeypatch, tmp_path, _scenario([UNCITED, CITED]))
    assert {row["cited_by"] for row in _proof_files(tmp_path)} == {"prose"}
