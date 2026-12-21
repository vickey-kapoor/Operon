"""KAN-388: the model's PLAN block is a note, never read by a gate or a check as its words about this step."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import evals.harness as harness
from operon.agent.backends.browser_computer_use import BrowserComputerUseBackend
from operon.agent.policy.trust_gate import TrustGate
from operon.agent.running_plan import strip_plan_block
from operon.models.common import RunStatus, StepRequest
from tests.agent.test_done_proof_loop import _run, _scenario
from tests.fixtures.frontdoor import CLICK_SAVE, build_loop

PLAN_TAIL = "PLAN:\n[x] I saved the file\n[ ] check the result\n[ ] place order\nANSWER: not yet"


def test_strip_plan_block_removes_the_block_and_keeps_the_words() -> None:
    text = f"I click Submit now.\n{PLAN_TAIL}"
    assert strip_plan_block(text) == "I click Submit now."
    assert strip_plan_block("PLAN: [x] a [>] b ANSWER: c") == ""
    assert strip_plan_block("Done.\nPLAN:\n[ ] a\n\nThen I stop.") == "Done.\n\nThen I stop."
    assert strip_plan_block("no block here") == "no block here"
    assert strip_plan_block(None) == ""


def _with_rationale(loop, text: str) -> None:
    choose = loop.policy_service.choose_action

    async def choose_action(*args, **kwargs):
        decision = await choose(*args, **kwargs)
        return decision.model_copy(update={"rationale": text})

    loop.policy_service.choose_action = choose_action


@pytest.mark.parametrize(("flag", "asks"), [("on", False), ("off", True)])
async def test_a_plan_line_naming_a_risky_category_does_not_make_the_gate_ask(
    monkeypatch, tmp_path: Path, flag: str, asks: bool
) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", flag)
    gate = TrustGate(enabled=True, categories=("payment",))
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE], gate=gate)
    _with_rationale(loop, "I click Save.\nPLAN:\n[x] fill the form\n[>] click Save\n[ ] place order")
    run_id = loop.run_store.create_run("Save the form").run_id
    response = await loop.step_run(StepRequest(run_id=run_id))
    if asks:  # flag off: the text is read as before, byte for byte
        assert response.status is RunStatus.WAITING_FOR_USER and executor.executed == []
    else:
        assert response.status is not RunStatus.WAITING_FOR_USER and executor.executed == [CLICK_SAVE]


DONE = "I clicked Submit (step 1). The task is complete.\n" + PLAN_TAIL


def test_a_done_message_is_judged_without_its_plan_block(monkeypatch, tmp_path: Path) -> None:
    scenario = _scenario([DONE])
    scenario.env["OPERON_RUNNING_PLAN"] = "on"
    result, _, hints = _run(monkeypatch, tmp_path, scenario)
    # The plan's "[x] I saved the file" is not a claim of the done message, so the proof check has no note.
    assert not [h for h, source in hints if source == "done_proof"]
    assert (result.status, result.steps) == ("succeeded", 2)


def test_a_done_message_with_the_flag_off_is_judged_as_written(monkeypatch, tmp_path: Path) -> None:
    result, _, hints = _run(monkeypatch, tmp_path, _scenario([DONE]))
    assert [h for h, source in hints if source == "done_proof"]


class _Checker:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def generate_perception(self, prompt: str, screenshot_path: str) -> str:
        self.prompts.append(prompt)
        return json.dumps({"done": True, "reason": "ok"})

    def latest_usage(self):
        return None


def test_the_done_check_model_never_sees_the_plan_block(monkeypatch, tmp_path: Path) -> None:
    checker = _Checker()
    original = harness._build_loop

    def build(scn, world, root):
        loop, executor, client = original(scn, world, root)
        loop.done_check_client = checker
        return loop, executor, client

    monkeypatch.setattr(harness, "_build_loop", build)
    scenario = _scenario(["I clicked Submit (step 1). The task is complete.\n" + PLAN_TAIL], proof=False)
    scenario.env.update({"OPERON_RUNNING_PLAN": "on", "OPERON_DONE_CHECK": "on"})
    _run(monkeypatch, tmp_path, scenario)
    assert checker.prompts and "The task is complete." in checker.prompts[0]
    assert "place order" not in checker.prompts[0] and "check the result" not in checker.prompts[0]


def _payload(text: str) -> dict:
    return {
        "action": {"action_type": "wait"},
        "raw_candidate": {"finish_reason": "STOP", "text_parts": [text]},
        "rationale": text,
    }


def _acted_state():
    from operon.models.policy import ActionType, AgentAction

    executed = SimpleNamespace(success=True, action=AgentAction(action_type=ActionType.CLICK, x=1, y=1))
    return SimpleNamespace(action_history=[executed])


def test_a_reply_that_is_only_a_plan_block_is_not_done(monkeypatch) -> None:
    check = BrowserComputerUseBackend._is_completion_text
    only_plan = _payload("PLAN:\n[x] a\n[>] b")
    with_words = _payload("All finished.\nPLAN:\n[x] a")
    monkeypatch.setenv("OPERON_RUNNING_PLAN", "on")
    assert check(only_plan, _acted_state()) is False
    assert check(with_words, _acted_state()) is True
    monkeypatch.setenv("OPERON_RUNNING_PLAN", "off")
    assert check(only_plan, _acted_state()) is True  # unchanged with the flag off
