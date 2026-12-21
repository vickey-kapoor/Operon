"""KAN-388: the model's running plan (OPERON_RUNNING_PLAN), parsed, prompted, saved and reported."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from operon.agent.backends.browser_computer_use import BrowserComputerUseBackend
from operon.agent.running_plan import (
    RunningPlan,
    parse_plan_block,
    plan_prompt_note,
    plan_prompt_text,
    plan_reminder,
)
from operon.api.frontdoor import format_report
from operon.api.plan_view import plan_field as _plan_field
from operon.core.paths import prompts_dir
from operon.models.common import StepRequest
from tests.fixtures.frontdoor import CLICK_SAVE, build_loop

PLAN = "Next I click.\nPLAN:\n[x] Search for the clinic\n[>] Fill in the form\n[ ] Check the success page\nANSWER: not yet"


def test_a_normal_block_is_read_with_its_statuses_and_answer() -> None:
    plan = parse_plan_block(PLAN)
    assert plan is not None
    assert [(s.text, s.status) for s in plan.steps] == [
        ("Search for the clinic", "done"),
        ("Fill in the form", "now"),
        ("Check the success page", "todo"),
    ]
    assert plan.answer == "not yet"


def test_the_last_block_wins() -> None:
    text = "PLAN:\n[>] old step\n\nlater\nPLAN:\n[x] new one\n[>] new two\n"
    plan = parse_plan_block(text)
    assert plan is not None and [s.text for s in plan.steps] == ["new one", "new two"]
    assert plan.answer is None


def test_bullet_case_and_spacing_forms_are_read() -> None:
    plan = parse_plan_block("plan:\n- [X] a\n* [ ] b\n  [ x ]   c\n- [] d\n")
    assert plan is not None
    assert [(s.text, s.status) for s in plan.steps] == [("a", "done"), ("b", "todo"), ("c", "done"), ("d", "todo")]


def test_a_plan_with_no_now_marker_still_parses() -> None:
    plan = parse_plan_block("PLAN:\n[x] a\n[ ] b")
    assert plan is not None and not any(s.status == "now" for s in plan.steps)


def test_steps_are_capped_at_eight_and_long_lines_are_cut() -> None:
    lines = "\n".join(f"[ ] step {i}" for i in range(12))
    plan = parse_plan_block("PLAN:\n" + lines + "\n[ ] " + "x" * 500)
    assert plan is not None and len(plan.steps) == 8
    long = parse_plan_block("PLAN:\n[ ] " + "x" * 500)
    assert long is not None and long.steps[0].text == "x" * 500
    field = _plan_field(SimpleNamespace(running_plan=long))
    assert field is not None and len(field["steps"][0]["text"]) <= 200


@pytest.mark.parametrize("text", [None, "", "no plan here", "PLAN:", "PLAN:\njust words", "[x] no header"])
def test_no_block_or_garbage_is_none(text) -> None:
    assert parse_plan_block(text) is None


def test_the_block_ends_at_the_first_line_that_is_not_a_step() -> None:
    plan = parse_plan_block("PLAN:\n[x] a\nThen I will click.\n[ ] not part of it")
    assert plan is not None and [s.text for s in plan.steps] == ["a"]


def test_the_reminder_shows_the_saved_plan() -> None:
    plan = parse_plan_block(PLAN)
    text = plan_reminder(plan)
    assert "[>] Fill in the form" in text and plan_reminder(None) == ""


def test_the_prompt_text_is_empty_with_the_flag_off() -> None:
    state = SimpleNamespace(running_plan=parse_plan_block(PLAN))
    assert plan_prompt_text(False, object()) == ""  # off: the state is not even read
    assert plan_prompt_text(True, SimpleNamespace(running_plan=None)) == plan_prompt_note()
    assert plan_prompt_text(True, state).startswith(plan_prompt_note())


def _backend() -> BrowserComputerUseBackend:
    return BrowserComputerUseBackend(
        client=SimpleNamespace(function_declarations=[]),
        prompt_path=prompts_dir() / "browser_computer_use_prompt.txt",
        browser_runtime=None,
    )


def test_the_gemini_prompt_carries_the_note_only_with_the_flag_on(monkeypatch) -> None:
    from operon.models.common import RunStatus
    from operon.models.state import AgentState

    state = AgentState(run_id="r", intent="do it", status=RunStatus.RUNNING)
    monkeypatch.delenv("OPERON_RUNNING_PLAN", raising=False)
    off = _backend()._render_prompt(state)
    assert "PLAN:" not in off
    monkeypatch.setenv("OPERON_RUNNING_PLAN", "off")
    assert _backend()._render_prompt(state) == off  # byte for byte
    monkeypatch.setenv("OPERON_RUNNING_PLAN", "on")
    state.running_plan = parse_plan_block(PLAN)
    on = _backend()._render_prompt(state)
    assert on.startswith(off) and plan_prompt_note() in on and "[>] Fill in the form" in on


def _with_plan_text(loop, text: str) -> None:
    policy = loop.policy_service
    choose = policy.choose_action

    async def choose_action(*args, **kwargs):
        decision = await choose(*args, **kwargs)
        return decision.model_copy(update={"rationale": text})

    policy.choose_action = choose_action


@pytest.mark.parametrize("flag", ["on", "off"])
async def test_the_plan_is_saved_in_state_log_and_report_and_never_changes_the_action(
    monkeypatch, tmp_path, flag
) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", flag)
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE] * 2)
    _with_plan_text(loop, PLAN)
    run_id = loop.run_store.create_run("Save the form").run_id
    await loop.step_run(StepRequest(run_id=run_id))
    state = await loop.run_store.get_run(run_id)
    assert executor.executed == [CLICK_SAVE]  # the action ran exactly as the model returned it
    rows = [json.loads(line) for line in (tmp_path / run_id / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    step_rows = [r for r in rows if r.get("record_type") not in ("run_start", "run_end")]
    if flag == "off":
        assert state.running_plan is None and step_rows[0]["running_plan"] is None
        assert _plan_field(state) is None
        return
    assert isinstance(state.running_plan, RunningPlan) and state.running_plan.answer == "not yet"
    assert step_rows[0]["running_plan"]["steps"][1] == {"text": "Fill in the form", "status": "now"}
    field = _plan_field(state)
    assert field is not None and field["steps"][0] == {"text": "Search for the clinic", "status": "done"}
    report = {
        "outcome": "Done", "intent": "x", "summary": "s", "permission_mode": "ask", "run_dir": "d", "plan": field,
    }
    text = format_report(report)
    assert "Plan:\n  [x] Search for the clinic\n  [>] Fill in the form" in text and "Answer: not yet" in text
    assert "Plan:" not in format_report({**report, "plan": None})


def test_a_secret_in_the_plan_is_masked_in_the_report(monkeypatch) -> None:
    secret = "supersecretvalue1234567890"
    monkeypatch.setenv("OPERON_API_KEY", secret)
    from operon.core import secret_text

    monkeypatch.setattr(secret_text, "_env_secret_values", lambda: [secret])
    state = SimpleNamespace(running_plan=RunningPlan.model_validate({
        "steps": [{"text": f"type {secret} into the box", "status": "now"}], "answer": f"used {secret}",
    }))
    field = _plan_field(state)
    assert field is not None and secret not in json.dumps(field)


def test_a_secret_across_the_plan_cut_is_masked_before_the_view_clips(monkeypatch) -> None:
    """A stored secret that crosses the 200-character step cut must still be masked (Codex on #540)."""
    from operon.agent.running_plan import MAX_ANSWER_CHARS, MAX_LINE_CHARS
    from operon.core import secret_text
    from operon.core.secret_text import clean_jsonl_text, secret_needles

    secret = "supersecretvalue1234567890"
    monkeypatch.setattr(secret_text, "_env_secret_values", lambda: [secret])
    step = "x" * (MAX_LINE_CHARS - 8) + secret
    answer = "y" * (MAX_ANSWER_CHARS - 8) + secret
    plan = parse_plan_block(f"PLAN:\n[>] {step}\nANSWER: {answer}")
    assert plan is not None and secret in plan.steps[0].text and secret in (plan.answer or "")
    field = _plan_field(SimpleNamespace(running_plan=plan))
    shown = json.dumps(field)
    assert field is not None and secret not in shown and secret[:8] not in shown
    cleaned = clean_jsonl_text(json.dumps({"running_plan": plan.model_dump()}), secret_needles([secret]))
    assert secret not in cleaned and secret[:8] not in cleaned


def test_a_block_joined_onto_one_line_is_read() -> None:
    # Clients join text parts with a space (KAN-388), so a PLAN: after words followed by a checkbox is a block;
    # a mid-sentence "plan:" with no checkbox after it is prose.
    assert parse_plan_block("Clicking now. PLAN: [x] a [>] b [ ] c ANSWER: d") is not None
    assert parse_plan_block("Clicking now. My plan: go to the shop") is None
    plan = parse_plan_block("Clicking now.\nPLAN: [x] a [>] b b2 [ ] c ANSWER: d")
    assert plan is not None
    assert [(s.text, s.status) for s in plan.steps] == [("a", "done"), ("b b2", "now"), ("c", "todo")]
    assert plan.answer == "d"


def test_the_inline_and_line_forms_read_the_same() -> None:
    lines = parse_plan_block("PLAN:\n[x] a\n[>] b\n[ ] c\nANSWER: d")
    assert parse_plan_block("PLAN: [x] a [>] b [ ] c ANSWER: d") == lines


async def test_the_hand_over_row_keeps_the_plan(monkeypatch, tmp_path) -> None:
    from operon.models.policy import ActionType, AgentAction

    monkeypatch.setenv("OPERON_RUNNING_PLAN", "on")
    handover = AgentAction(action_type=ActionType.WAIT_FOR_USER, text="need you")
    loop, _ = build_loop(monkeypatch, tmp_path, [handover])
    _with_plan_text(loop, PLAN)
    run_id = loop.run_store.create_run("Save the form").run_id
    await loop.step_run(StepRequest(run_id=run_id))
    rows = [json.loads(x) for x in (tmp_path / run_id / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    step_rows = [r for r in rows if r.get("record_type") not in ("run_start", "run_end")]
    assert step_rows and step_rows[-1]["running_plan"]["steps"][1]["status"] == "now"
