"""KAN-103: one walk decides whether an action types a secret, for a model and for a run.jsonl dict."""

from __future__ import annotations

import inspect

import pytest

from operon.api import run_export
from operon.core import vault
from operon.models.policy import ActionType, AgentAction

TYPE = ActionType.TYPE


def _actions() -> list[AgentAction]:
    plain = AgentAction(action_type=TYPE, text="hello")
    secret = AgentAction(action_type=TYPE, text="pw {{secret:bank}}")
    return [
        plain,
        secret,
        AgentAction(action_type=ActionType.CLICK, x=1, y=2),
        AgentAction(action_type=ActionType.BATCH, actions=[plain, secret]),
        AgentAction(action_type=ActionType.BATCH, actions=[plain, AgentAction(action_type=ActionType.BATCH, actions=[secret])]),
        AgentAction(action_type=ActionType.BATCH, actions=[plain]),
    ]


@pytest.mark.parametrize("action", _actions())
def test_a_model_and_its_saved_dict_agree(action: AgentAction) -> None:
    assert vault.action_uses_secret(action) == vault.action_uses_secret(action.model_dump(mode="json"))


def test_dict_walk_finds_a_secret_in_a_batch_and_ignores_junk() -> None:
    assert vault.action_uses_secret({"action_type": "batch", "actions": [{"action_type": "type", "text": "{{secret:a}}"}]})
    assert not vault.action_uses_secret({"action_type": "click", "text": "{{secret:a}}"})
    assert not vault.action_uses_secret({"action_type": "type", "text": 5, "actions": "x"})
    assert not vault.action_uses_secret(None)


def test_run_export_has_no_second_copy_of_the_walk() -> None:
    assert not hasattr(run_export, "_dict_uses_secret")
    assert "vault.action_uses_secret" in inspect.getsource(run_export.secret_step_indexes)
