"""Running task note (KAN-102): building it, and sending it with the next step."""

from __future__ import annotations

import asyncio
import dataclasses

import pytest

from evals.harness import run_scenario
from evals.scenarios import cu_click_then_done
from operon.agent.resume_hint import build_resume_hint
from operon.agent.structure.backend import ActResult, RawControl
from operon.agent.structure.fake import FakeStructureBackend
from operon.agent.structure.runner import StructureRunner
from operon.agent.task_note import MAX_NOTE_CHARS, build_task_note, describe_action
from operon.core import vault
from operon.core.secret_text import REDACTED
from operon.environments.osworld import _typed_failed, _typed_phrase
from operon.models.common import FailureCategory, RunStatus
from operon.models.execution import ExecutedAction, ToolOutput
from operon.models.policy import ActionType, AgentAction
from operon.models.state import AgentState
from operon.models.verification import (
    VerificationResult,
    VerificationStatus,
)
from tests.fixtures.batches import batch, failed_batch, stopped_batch, untyped
from tests.fixtures.part_done import asked_controls_call


def _executed(action: AgentAction, success: bool = True) -> ExecutedAction:
    return ExecutedAction(action=action, success=success, detail="ok")


def _verdict(status: VerificationStatus, met: bool = True) -> VerificationResult:
    return VerificationResult(status=status, expected_outcome_met=met, stop_condition_met=False, reason="r")


def _click(x: int, y: int) -> AgentAction:
    return AgentAction(action_type=ActionType.CLICK, x=x, y=y)


def test_no_note_before_the_first_action() -> None:
    assert build_task_note("do it", 0, [], []) == ""


def test_lines_describe_action_and_outcome() -> None:
    actions = [
        _executed(AgentAction(action_type=ActionType.TYPE, text="hello", x=412, y=220)),
        _executed(_click(900, 40)),
    ]
    verdicts = [_verdict(VerificationStatus.SUCCESS), _verdict(VerificationStatus.FAILURE, met=False)]

    note = build_task_note("fill the form", 2, actions, verdicts)

    assert "Task so far (step 2): fill the form" in note
    assert "1. typed 5 chars into field at (412,220) -> success" in note
    assert "2. clicked (900,40) -> no visible change" in note
    assert "Plan:" not in note
    assert "hello" not in note


def test_failed_execution_and_unchecked_outcomes() -> None:
    actions = [_executed(_click(1, 2), success=False), _executed(_click(3, 4))]
    unchecked = VerificationResult(
        status=VerificationStatus.SUCCESS, expected_outcome_met=True, stop_condition_met=False, reason="r", unchecked=True
    )
    note = build_task_note("t", 2, actions, [_verdict(VerificationStatus.SUCCESS), unchecked])

    assert "1. tried to click (1,2) -> failed" in note
    assert "2. clicked (3,4) -> done" in note


def test_lines_are_numbered_by_action_not_by_step_count() -> None:
    # Two pause steps counted without an action.
    note = build_task_note("t", 5, [_executed(_click(1, 1)), _executed(_click(2, 2))], [_verdict(VerificationStatus.SUCCESS)] * 2)

    assert "(step 5)" in note
    assert "1. clicked (1,1)" in note and "2. clicked (2,2)" in note


def test_only_the_last_max_items_actions_are_listed_with_true_step_numbers() -> None:
    actions = [_executed(_click(i, i)) for i in range(1, 13)]
    verdicts = [_verdict(VerificationStatus.SUCCESS)] * 12

    note = build_task_note("t", 12, actions, verdicts, max_items=3)

    assert "10. clicked (10,10)" in note and "12. clicked (12,12)" in note
    assert "9. clicked" not in note


def test_plan_steps_are_included_when_present() -> None:
    note = build_task_note(
        "t", 1, [_executed(_click(1, 1))], [_verdict(VerificationStatus.SUCCESS)], plan_steps=["open the page", "search"]
    )

    assert "Plan: 1. open the page; 2. search" in note


def test_long_notes_drop_the_oldest_lines_first_and_stay_capped() -> None:
    actions = [
        _executed(AgentAction(action_type=ActionType.TYPE, text="x" * 200, x=i, y=i)) for i in range(1, 51)
    ]
    verdicts = [_verdict(VerificationStatus.SUCCESS)] * 50

    note = build_task_note("t", 50, actions, verdicts, plan_steps=["step " * 20] * 8, max_items=50)

    assert len(note) <= MAX_NOTE_CHARS
    assert "50. typed" in note
    assert "1. typed" not in note


def test_a_type_stopped_before_typing_is_not_called_typed() -> None:
    placed = AgentAction(action_type=ActionType.TYPE, text="hello", x=412, y=220)
    bare = AgentAction(action_type=ActionType.TYPE, text="hello")

    note = build_task_note("t", 2, [untyped(placed), untyped(bare)], [])

    assert "1. clicked (412,220); the page asked a question before anything was typed -> done" in note
    assert "2. typed nothing: the page asked a question first -> done" in note
    assert "5 chars" not in note and "hello" not in note


def test_a_batch_says_how_many_of_its_actions_ran() -> None:
    typing = AgentAction(action_type=ActionType.TYPE, text="hello", x=4, y=5)
    inner = batch(_click(1, 1), typing, _click(2, 2))
    outer = batch(inner, _click(3, 3))
    actions = [
        stopped_batch(outer, 0, stopped_batch(inner, 1, untyped(typing))),
        failed_batch(outer, 0, failed_batch(inner, 1)),
        stopped_batch(outer, 1),
    ]

    note = build_task_note("t", 3, actions, [])

    assert "1. ran 2 of 4 actions in a row; the page asked a question before anything was typed in the last one" in note
    assert "2. ran 1 of 4 actions in a row; the next one (type) did not finish -> failed" in note
    assert "3. ran 4 actions in a row -> done" in note
    assert "hello" not in note


def test_a_failed_batch_names_the_action_that_did_not_finish() -> None:
    typing = AgentAction(action_type=ActionType.TYPE, text="hello", x=4, y=5, press_enter=True)
    outer = batch(_click(1, 1), typing, _click(2, 2))
    enter_failed = ExecutedAction(action=typing, success=False, detail="type ran but Enter failed: boom")
    blocked = batch(_click(1, 1), AgentAction(action_type=ActionType.DOUBLE_CLICK, x=2, y=2))

    note = build_task_note("t", 2, [failed_batch(outer, 1, enter_failed), failed_batch(blocked, 1)], [])

    assert "1. ran 1 of 3 actions in a row; the next one (type) typed its text but Enter failed -> failed" in note
    assert "2. ran 1 of 2 actions in a row; the next one (double click) did not finish -> failed" in note
    assert "hello" not in note


@pytest.mark.parametrize(("action", "phrase"), [
    (_click(1, 2), "tried to click (1,2)"),
    (AgentAction(action_type=ActionType.CLICK, x=1, y=2, modifiers=["ctrl"]), "tried to click (1,2) holding ctrl"),
    (AgentAction(action_type=ActionType.HOVER, x=1, y=2), "tried to hover (1,2)"),
    (AgentAction(action_type=ActionType.TYPE, text="hello", x=4, y=5), "tried to type 5 chars into field at (4,5)"),
    (AgentAction(action_type=ActionType.TYPE, text="hello", press_enter=True), "tried to type 5 chars and press Enter"),
    (AgentAction(action_type=ActionType.NAVIGATE, url="https://evil.example"), "tried to open https://evil.example"),
    (AgentAction(action_type=ActionType.PRESS_KEY, key="Enter"), "tried to press Enter"),
    (AgentAction(action_type=ActionType.SCROLL, x=1, y=2, scroll_amount=-3), "tried to scroll down"),
    (AgentAction(action_type=ActionType.DRAG, x=1, y=2, x_end=3, y_end=4), "tried to drag from (1,2)"),
    (AgentAction(action_type=ActionType.TOOL, tool="run_shell", tool_args={}), "tried to use tool run_shell"),
    (AgentAction(action_type=ActionType.LAUNCH_APP, text="Notepad"), "tried to launch Notepad"),
    (AgentAction(action_type=ActionType.WAIT, wait_ms=10), "tried to wait"),
    (AgentAction(action_type=ActionType.STOP), "stop"),
    (AgentAction(action_type=ActionType.WAIT_FOR_USER, text="ok?"), "wait for user"),
])
def test_a_failed_action_is_noted_as_tried(action: AgentAction, phrase: str) -> None:
    assert describe_action(_executed(action, success=False)) == phrase


def test_a_failed_type_whose_enter_failed_says_the_text_went_in() -> None:
    typing = AgentAction(action_type=ActionType.TYPE, text="hello", x=4, y=5, press_enter=True)
    alone = ExecutedAction(action=typing, success=False, detail="type ran but Enter failed: boom")
    inner = batch(_click(1, 1), typing)
    outer = batch(inner, _click(2, 2))

    assert describe_action(alone) == "typed 5 chars into field at (4,5), then tried to press Enter"
    assert describe_action(failed_batch(outer, 0, failed_batch(inner, 1, alone))) == (
        "ran 1 of 3 actions in a row; the next one (type) typed its text but Enter failed"
    )


@pytest.mark.parametrize(("fields", "said"), [
    ({"typed_prefix_chars": 400}, "400 of {its}600"),
    # A row from before the typed field has the count only in its detail.
    ({"detail": "VM did not answer after typing at least 200 of 600 characters"}, "200 of {its}600"),
])
def test_a_part_typed_failure_says_how_far_it_got(fields: dict, said: str) -> None:
    typing = AgentAction(action_type=ActionType.TYPE, text="q" * 600, x=4, y=5, press_enter=True)
    alone = ExecutedAction(action=typing, success=False, **{"detail": "boom", **fields})
    pair = batch(_click(1, 1), typing)

    assert describe_action(alone) == f"typed at least {said.format(its='')} chars into field at (4,5), then failed"
    assert describe_action(failed_batch(pair, 1, alone)) == (
        f"ran 1 of 2 actions in a row; the next one (type) typed at least {said.format(its='its ')} chars, then failed"
    )


def test_a_part_typed_failure_with_no_true_total_leaves_it_out() -> None:
    for text in (None, f"{REDACTED} and more"):
        typing = AgentAction.model_construct(action_type=ActionType.TYPE, text=text)
        executed = ExecutedAction.model_construct(action=typing, success=False, detail="boom", typed_prefix_chars=7)
        assert describe_action(executed) == "typed at least 7 chars, then failed"


def test_a_resumed_runs_hint_counts_steps_without_calling_them_done() -> None:
    state = AgentState(run_id="r", intent="Save the form", status=RunStatus.RUNNING, step_count=3)
    state.action_history = [_executed(_click(1, 2), success=False)]

    assert "Steps so far (3); do not repeat what already worked. Last actions:" in build_resume_hint(state)


def test_a_skipped_or_unreadable_failure_is_noted_as_tried() -> None:
    stale = dict(success=False, detail="stale", failure_category=FailureCategory.STALE_TARGET_BEFORE_ACTION)
    pair = batch(_click(1, 1), _click(2, 2))

    assert describe_action(ExecutedAction(action=_click(1, 2), **stale)) == "tried to click (1,2); nothing was done"
    assert describe_action(ExecutedAction(action=pair, **stale)) == "tried to run 2 actions in a row; nothing was done"
    assert describe_action(ExecutedAction(action=pair, success=False, detail="boom")) == "tried to run 2 actions in a row"


@pytest.mark.parametrize("gap", ["  ", "\t", "\n"])
def test_a_stored_secret_with_odd_spacing_is_masked_before_the_spaces_are_joined(monkeypatch, tmp_path, gap: str) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path))
    value = f"correct{gap}horse"
    vault.set_secret("pw", value)
    actions = [
        _executed(AgentAction(action_type=ActionType.LAUNCH_APP, text=value)),
        _executed(AgentAction(action_type=ActionType.NAVIGATE, url=value)),
    ]

    note = build_task_note(f"log in with {value}", 2, actions, [], plan_steps=[f"enter {value}"])

    assert "horse" not in note
    assert note.count(REDACTED) == 4


def _prompt_text(request) -> str:
    return str(request)


async def test_flag_on_sends_the_first_action_with_the_second_step() -> None:
    scenario = dataclasses.replace(cu_click_then_done(), env={"OPERON_TASK_NOTE": "on"})

    result = await run_scenario(scenario)

    assert result.outcome == "success", result.summary()
    assert "Task so far" not in _prompt_text(result.model_requests[0])
    assert "1. clicked" in _prompt_text(result.model_requests[1])


async def test_flag_off_prompts_are_unchanged() -> None:
    off = await run_scenario(cu_click_then_done())
    explicit_off = await run_scenario(dataclasses.replace(cu_click_then_done(), env={"OPERON_TASK_NOTE": "off"}))
    on = await run_scenario(dataclasses.replace(cu_click_then_done(), env={"OPERON_TASK_NOTE": "on"}))

    assert [_prompt_text(r) for r in off.model_requests] == [_prompt_text(r) for r in explicit_off.model_requests]
    assert all("Task so far" not in _prompt_text(r) for r in off.model_requests)
    # The same first prompt either way; only later steps differ.
    assert _prompt_text(off.model_requests[0]) == _prompt_text(on.model_requests[0])
    assert _prompt_text(off.model_requests[1]) != _prompt_text(on.model_requests[1])


async def test_task_note_file_is_saved_and_plan_json_is_read(tmp_path) -> None:
    import json
    from types import SimpleNamespace

    from operon.agent.loop import AgentLoop

    (tmp_path / "r1").mkdir()
    (tmp_path / "r1" / "plan.json").write_text(json.dumps({"steps": ["open the page", 7, "search"]}), encoding="utf-8")
    hints: list[tuple] = []
    perception = SimpleNamespace(add_advisory_hints=lambda h, source="", run_id="": hints.append((h, source, run_id)))
    loop = AgentLoop.__new__(AgentLoop)
    loop.run_store = SimpleNamespace(root_dir=tmp_path)
    loop.perception_service = perception
    loop._runs = {}
    assert loop._saved_plan_steps("r1") == ["open the page", "search"]
    assert loop._saved_plan_steps("missing") == []

    from unittest.mock import patch

    from operon.core.settings import Settings

    record = SimpleNamespace(
        intent="do it", step_count=1, action_history=[_executed(_click(5, 6))],
        verification_history=[_verdict(VerificationStatus.SUCCESS)],
    )
    ctx = SimpleNamespace(record=record, run_id="r1", step_index=2)
    with patch("operon.agent.loop.get_settings", return_value=Settings.from_env({"OPERON_TASK_NOTE": "on"})):
        loop._add_task_note(ctx)

    saved = (tmp_path / "r1" / "step_2" / "task_note.txt").read_text(encoding="utf-8")
    assert "Plan: 1. open the page; 2. search" in saved and "1. clicked (5,6)" in saved
    assert hints == [([saved], "task_note", "r1")]


def test_a_new_task_note_replaces_the_queued_one_in_every_hint_store() -> None:
    from operon.agent.backends.browser_claude_computer_use import (
        BrowserClaudeComputerUseBackend,
    )
    from operon.agent.backends.browser_computer_use import BrowserComputerUseBackend
    from operon.agent.backends.model_adapter.backend import ModelAdapterBackend
    from operon.agent.backends.model_adapter.openai_native import (
        OpenAIComputerUseBackend,
    )

    for cls in (
        BrowserComputerUseBackend,
        BrowserClaudeComputerUseBackend,
        ModelAdapterBackend,
        OpenAIComputerUseBackend,
    ):
        backend = cls.__new__(cls)
        attr = "_hints" if cls in (ModelAdapterBackend, OpenAIComputerUseBackend) else "_advisory_hints"
        setattr(backend, attr, {})
        backend._corrected = set()
        backend.add_advisory_hints(["old note"], source="task_note", run_id="r")
        backend.add_advisory_hints(["plan"], source="planner", run_id="r")
        backend.add_advisory_hints(["new note"], source="task_note", run_id="r")
        texts = [h for h, _ in getattr(backend, attr)["r"]]
        assert texts == ["plan", "new note"], cls.__name__


def _controls_call(backend: FakeStructureBackend, count: int = 3) -> ExecutedAction:
    """A failed ``act_on_controls`` call, its output written by the real runner."""
    runner = StructureRunner(lambda: backend)

    async def allow(_ref: object) -> None:
        return None

    async def go() -> tuple[dict, ToolOutput]:
        await runner.run("read_controls", {}, "r")
        args = {"actions": [{"id": f"a{i}", "op": "click"} for i in range(1, count + 1)]}
        return args, await runner.run("act_on_controls", args, "r", allow)

    args, out = asyncio.run(go())
    action = AgentAction(action_type=ActionType.TOOL, tool="act_on_controls", tool_args=args)
    return ExecutedAction(action=action, success=out.ok, detail=out.output[:500], tool_outputs=[out])


def _three_buttons(fail: str | None) -> FakeStructureBackend:
    backend = FakeStructureBackend([RawControl(f"h{i}", "button", f"B{i}") for i in range(1, 4)])
    if fail:
        backend.fail(fail)
    return backend


@pytest.mark.parametrize(("fail", "done"), [("h2", "1 of 3"), ("h3", "2 of 3")])
def test_a_part_done_controls_call_says_how_many_worked(fail: str, done: str) -> None:
    executed = _controls_call(_three_buttons(fail))
    said = f"used tool act_on_controls: {done} controls done, then failed"

    assert describe_action(executed) == said
    pair = batch(_click(1, 1), executed.action)
    in_batch = failed_batch(pair, 1, executed).model_copy(update={"tool_outputs": executed.tool_outputs})
    assert describe_action(in_batch) == f"ran 1 of 2 actions in a row; the next one (tool) {said}"


def test_a_controls_call_with_nothing_done_is_still_only_tried() -> None:
    assert describe_action(_controls_call(_three_buttons("h1"))) == "tried to use tool act_on_controls"
    refused = _controls_call(_three_buttons(None), count=4)  # a4 was never listed: nothing ran
    assert describe_action(refused) == "tried to use tool act_on_controls"


def test_an_uncertain_control_after_a_done_one_gives_only_a_floor() -> None:
    class Unsure(FakeStructureBackend):
        async def act(self, control: RawControl, op: str, value: str | None) -> ActResult:
            return ActResult(control.handle == "h1", "no answer", uncertain=control.handle != "h1")

    executed = _controls_call(Unsure(_three_buttons(None).controls))

    assert describe_action(executed) == "used tool act_on_controls: at least 1 of 3 controls done, then failed"


def test_a_part_typed_secret_says_so_with_no_count() -> None:
    typing = AgentAction(action_type=ActionType.TYPE, text="{{secret:NAME}} and more", x=4, y=5)
    # As environments/osworld.py builds it: a count of 0 and the phrase with no numbers.
    alone = _typed_failed(typing, f"Stopped {_typed_phrase(9, 30, True)}: the run was stopped", 9, True)
    pair = batch(_click(1, 1), typing)

    assert describe_action(alone) == "typed part of the text into field at (4,5), then failed"
    assert describe_action(failed_batch(pair, 1, alone)) == (
        "ran 1 of 2 actions in a row; the next one (type) typed part of the text, then failed"
    )


@pytest.mark.parametrize(("count", "asks_at"), [(3, 1), (3, 2), (1, 1)])
def test_a_control_the_page_asked_after_counts_as_done(count: int, asks_at: int) -> None:
    executed = asked_controls_call(count, asks_at)
    said = f"used tool act_on_controls: {asks_at} of {count} controls done, then the page asked a question"

    assert describe_action(executed) == said
    pair = batch(_click(1, 1), executed.action)
    in_batch = failed_batch(pair, 1, executed).model_copy(update={"tool_outputs": executed.tool_outputs})
    assert describe_action(in_batch) == f"ran 1 of 2 actions in a row; the next one (tool) {said}"


def test_a_short_typed_value_does_not_hide_that_the_page_asked_after_it() -> None:
    # A value this short is not scrubbed out of a note: the whole note is replaced, so the runner words it.
    executed = asked_controls_call(2, 1, op="type", value="ab")

    assert describe_action(executed) == (
        "used tool act_on_controls: 1 of 2 controls done, then the page asked a question"
    )
    assert "a1 type: FAILED - typed, then the page asked a question" in executed.tool_outputs[0].output
