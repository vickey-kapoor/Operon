"""KAN-413: the plan's [>] step reaches the trust gate; the plan views withhold on an unreadable secret."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from operon.agent.policy.trust_gate import TrustGate, make_trust_gate
from operon.agent.running_plan import parse_plan_block, strip_plan_block
from operon.api import frontdoor
from operon.api.plan_view import plan_field
from operon.core.secret_text import default_masker
from operon.core.vault import SecretError
from operon.models.common import RunStatus, StepRequest
from tests.fixtures.frontdoor import CLICK_SAVE, build_loop

NOW = "I click.\nPLAN:\n[x] Add the mug to the cart\n[>] Click Place order\n[ ] Check the receipt"
LATER = "I click.\nPLAN:\n[x] Add the mug to the cart\n[>] Click Save\n[ ] Place order later"


def _with_text(loop, text: str) -> None:
    choose = loop.policy_service.choose_action

    async def choose_action(*args, **kwargs):
        decision = await choose(*args, **kwargs)
        return decision.model_copy(update={"rationale": text})

    loop.policy_service.choose_action = choose_action


async def _first_step(monkeypatch, tmp_path, flag: str, text: str):
    monkeypatch.setenv("OPERON_RUNNING_PLAN", flag)
    gate = TrustGate(enabled=True, confirm=("place order",))
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE] * 2, gate=gate)
    _with_text(loop, text)
    run_id = loop.run_store.create_run("Buy the mug").run_id
    response = await loop.step_run(StepRequest(run_id=run_id))
    return response, executor


async def test_a_doing_now_line_naming_a_risky_action_pauses_a_bare_click(monkeypatch, tmp_path) -> None:
    response, executor = await _first_step(monkeypatch, tmp_path, "on", NOW)
    assert response.status is RunStatus.WAITING_FOR_USER and executor.executed == []


async def test_the_same_text_with_the_flag_off_is_unchanged(monkeypatch, tmp_path) -> None:
    # Flag off: the whole text is the rationale, so the gate already sees "place order" (the old behaviour).
    response, executor = await _first_step(monkeypatch, tmp_path, "off", NOW)
    assert response.status is RunStatus.WAITING_FOR_USER and executor.executed == []


async def test_a_future_plan_line_alone_does_not_pause(monkeypatch, tmp_path) -> None:
    response, executor = await _first_step(monkeypatch, tmp_path, "on", LATER)
    assert executor.executed == [CLICK_SAVE]
    assert response.status is not RunStatus.WAITING_FOR_USER


async def test_the_plan_line_does_not_hide_the_payment_button_before_it(monkeypatch, tmp_path) -> None:
    for name in ("OPERON_TRUST_GATE", "OPERON_TRUST_CONFIRM", "OPERON_TRUST_CATEGORIES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPERON_RUNNING_PLAN", "on")
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE] * 2, gate=make_trust_gate())
    _with_text(loop, "I'll click Pay $20.00\nPLAN:\n[>] Check the receipt")
    run_id = loop.run_store.create_run("Buy the mug").run_id
    response = await loop.step_run(StepRequest(run_id=run_id))
    assert response.status is RunStatus.WAITING_FOR_USER and executor.executed == []


def test_the_stripped_words_still_hold_no_plan_line() -> None:
    assert "Place order" not in strip_plan_block(NOW)  # the rationale is not given the plan back
    plan = parse_plan_block(NOW)
    assert plan is not None and [s.text for s in plan.steps if s.status == "now"] == ["Click Place order"]


def _unreadable(monkeypatch) -> None:
    def boom(*args, **kwargs):
        raise SecretError("unreadable")

    monkeypatch.setattr(default_masker(), "needles", boom)


def test_plan_field_withholds_every_text_when_a_secret_is_unreadable(monkeypatch) -> None:
    plan = parse_plan_block("PLAN:\n[x] type hunter2\n[>] go\nANSWER: hunter2")
    _unreadable(monkeypatch)
    field = plan_field(SimpleNamespace(running_plan=plan))
    assert field == {"steps": [{"text": "", "status": "done"}, {"text": "", "status": "now"}], "answer": None}


def test_the_own_plan_answer_is_withheld_when_a_secret_is_unreadable(monkeypatch) -> None:
    entry = SimpleNamespace(plan_answer="the code is hunter2")
    assert frontdoor._own_plan_answer(entry) == "the code is hunter2"
    _unreadable(monkeypatch)
    assert frontdoor._own_plan_answer(entry) is None


@pytest.mark.parametrize("text", ["Plan:\nI will click Next", "PLAN:\njust words", "Click.\nPLAN:\n"])
def test_a_header_with_no_step_after_it_is_kept(text: str) -> None:
    assert strip_plan_block(text) == text.strip()


def test_a_header_with_steps_after_it_is_still_cut() -> None:
    assert strip_plan_block("Go.\nPLAN:\n[>] a\nANSWER: b") == "Go."


TRAILING = "I will finish now.\nPLAN:\n[>] click Place order\n[ ] check receipt\n\nPlan:\nThe rest is easy."


def test_a_trailing_header_with_no_step_does_not_hide_the_real_plan() -> None:
    plan = parse_plan_block(TRAILING)
    assert plan is not None and [(s.text, s.status) for s in plan.steps] == [
        ("click Place order", "now"),
        ("check receipt", "todo"),
    ]
    assert strip_plan_block(TRAILING) == "I will finish now.\n\nPlan:\nThe rest is easy."


async def test_a_trailing_bare_header_does_not_hide_the_doing_now_line_from_the_gate(monkeypatch, tmp_path) -> None:
    response, executor = await _first_step(monkeypatch, tmp_path, "on", TRAILING)
    assert response.status is RunStatus.WAITING_FOR_USER and executor.executed == []
