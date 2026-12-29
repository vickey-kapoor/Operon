"""KAN-622: how a run that ended reads on the phone and in the terminal: a marked answer, a give-up, a
silent ending, a model that writes the executor's words, a hand-over. The real loop, thin verifier and
front door over a scripted policy: no model, no browser."""

from __future__ import annotations

import pytest

from operon.agent.policy.thin import OwnDoneVerifier, ThinRecovery
from operon.api import frontdoor
from operon.models.common import FailureCategory, StepRequest
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction, PolicyDecision
from operon.models.verification import VerificationResult, VerificationStatus
from tests.fixtures.frontdoor import CLICK_SAVE, build_loop
from tests.fixtures.remote import client, pair_device, set_up_remote

MARKED = "The title is **Example Domain**"
PLAIN = "The title is Example Domain"
GAVE_UP = "Model gave up: the site needs a **login** I do not have"
OWN = "Acknowledged stop"  # what the executors report for every stop


async def _end(monkeypatch, tmp_path, *, rationale="", text=None, category=None, detail=OWN, handed_over=False):
    """One phone run that ends on a stop; its saved status, report, phone status and phone report."""
    stop = AgentAction(action_type=ActionType.STOP, text=text)
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    set_up_remote(monkeypatch, tmp_path, loop)

    async def choose(*_args, **_kwargs) -> PolicyDecision:
        return PolicyDecision(action=stop, rationale=rationale, confidence=0.9, active_subgoal="s")

    async def execute(action: AgentAction) -> ExecutedAction:
        return ExecutedAction(action=action, success=True, detail=detail, handed_over=handed_over or None)

    monkeypatch.setattr(loop.policy_service, "choose_action", choose)
    monkeypatch.setattr(executor, "execute", execute)
    loop.verifier_service = OwnDoneVerifier()
    loop.recovery_manager = ThinRecovery()
    if category is not None:
        verdict = VerificationResult(
            status=VerificationStatus.FAILURE, expected_outcome_met=False, stop_condition_met=True, reason="r",
            failure_category=category[0], stop_reason="completion_unverified",
        )

        async def verify(*_args) -> VerificationResult:
            return verdict

        monkeypatch.setattr(loop.verifier_service, "verify", verify)
    async with client(pair_device()) as c:
        run_id = (await c.post("/api/runs", json={"intent": "Read the title"})).json()["run_id"]
        await loop.step_run(StepRequest(run_id=run_id))
        phone = (await c.get(f"/api/runs/{run_id}")).json()["steps"][-1]
        phone_report = (await c.get(f"/api/runs/{run_id}/report")).json()
    step = (await frontdoor.run_status(run_id))["recent_steps"][-1]
    report = await frontdoor.build_report(run_id)
    return step, report, phone, phone_report


async def test_a_marked_answer_loses_its_marks_only_where_it_is_shown(monkeypatch, tmp_path) -> None:
    step, report, phone, phone_report = await _end(monkeypatch, tmp_path, rationale=MARKED)
    assert phone["answer"] == PLAIN and phone_report["final_message"] == PLAIN
    assert f"Last word: {PLAIN}" in frontdoor.format_report(report)
    assert report["final_message"] == MARKED and step["answer"] == MARKED


async def test_the_terminal_shows_the_plan_answer_without_marks_and_why_word_for_word(monkeypatch, tmp_path) -> None:
    _, report, _, _ = await _end(monkeypatch, tmp_path, rationale=MARKED)
    plan = {"steps": [{"status": "done", "text": "Look"}], "answer": "**330** metres"}
    given = {**report, "plan": plan, "failure_detail": "Failed: **x**"}
    text = frontdoor.format_report(given)
    assert "  Answer: 330 metres" in text and "Why: Failed: **x**" in text
    assert given["plan"]["answer"] == "**330** metres" and given["final_message"] == MARKED


@pytest.mark.parametrize("reason", [GAVE_UP, "it needs a **login**"], ids=["prefixed", "no prefix"])
async def test_a_give_up_is_named_by_its_saved_cause(monkeypatch, tmp_path, reason) -> None:
    step, report, phone, phone_report = await _end(
        monkeypatch, tmp_path, rationale=reason, category=[FailureCategory.MODEL_GAVE_UP])
    shown = reason.replace("**", "")
    assert (step["label"], step["gave_up"], step["answer"]) == ("Gave up", True, reason)
    assert (phone["label"], phone["answer"]) == ("Gave up", shown)
    assert phone_report["final_message"] == shown and report["final_message"] == reason
    text = frontdoor.format_report(report)
    assert f"Last word: {shown}" in text and "Final answer" not in text


async def test_the_words_alone_do_not_make_a_give_up(monkeypatch, tmp_path) -> None:
    step, _, phone, _ = await _end(
        monkeypatch, tmp_path, rationale=GAVE_UP, category=[FailureCategory.EXPECTED_OUTCOME_NOT_MET])
    assert (step["gave_up"], step["label"], phone["label"]) == (False, "Gave the answer", "Gave the answer")


@pytest.mark.parametrize("rationale", ["", "  \n "], ids=["no words", "blank words"])
async def test_a_silent_stop_shows_no_words(monkeypatch, tmp_path, rationale) -> None:
    step, report, phone, phone_report = await _end(monkeypatch, tmp_path, rationale=rationale)
    assert (step["label"], step["answer"], phone["answer"]) == ("Ended the task", "", "")
    assert report["final_message"] is None and report["summary_card"]["final_answer"] == ""
    assert phone_report["final_message"] is None
    text = frontdoor.format_report(report)
    assert "Last word" not in text and OWN not in text


async def test_a_model_that_writes_the_executors_words_is_shown(monkeypatch, tmp_path) -> None:
    step, report, phone, phone_report = await _end(monkeypatch, tmp_path, text=OWN)
    assert (step["label"], step["answer"], phone["answer"]) == ("Gave the answer", OWN, OWN)
    assert report["final_message"] == report["summary_card"]["final_answer"] == OWN
    assert phone_report["final_message"] == OWN
    assert f"Last word: {OWN}" in frontdoor.format_report(report)


async def test_a_handed_over_stop_reads_as_before(monkeypatch, tmp_path) -> None:
    detail = "Paused for user: type the code"
    step, report, phone, phone_report = await _end(monkeypatch, tmp_path, detail=detail, handed_over=True)
    assert (step["label"], step["answer"], phone["answer"]) == ("Waiting for you", detail, detail)
    assert report["final_message"] == detail
    assert phone_report["final_message"] is None  # an executor's detail stays off the phone
