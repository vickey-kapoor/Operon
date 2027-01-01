"""KAN-663: a yes covers the click or key press the person was asked about, not another one that reads alike."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from operon.agent.loop import AgentLoop
from operon.agent.policy.trust_gate import TrustGate, make_trust_gate
from operon.core.runtime import current_runtime
from operon.models.common import RunStatus, StepRequest
from operon.models.policy import ActionType, AgentAction, PolicyDecision
from operon.models.selector import OriginalTargetSignature, TargetSelectionContext
from operon.models.state import AgentState
from tests.agent.test_trust_gate_resume import _loop

RUN = StepRequest(run_id="run-1")
WAITING = RunStatus.WAITING_FOR_USER
ENTER = AgentAction(action_type=ActionType.PRESS_KEY, key="Enter")


def _click(x: int, y: int) -> AgentAction:
    return AgentAction(action_type=ActionType.CLICK, x=x, y=y)


def _type(**fields) -> AgentAction:
    return AgentAction(action_type=ActionType.TYPE, **{"text": "4", "press_enter": True, **fields})


def _drag_named(name: str, x_end: int) -> AgentAction:
    signature = {"element_id": "card", "element_type": "button", "x": 190, "y": 190, "width": 20, "height": 20}
    target = OriginalTargetSignature.model_validate({**signature, "primary_name": name})
    context = TargetSelectionContext.model_construct(original_target=target)
    drag = AgentAction(action_type=ActionType.DRAG, x=200, y=200, x_end=x_end, y_end=300)
    return drag.model_copy(update={"target_context": context})


def _batch(*children: AgentAction) -> AgentAction:
    return AgentAction(action_type=ActionType.BATCH, actions=list(children))


def _says(action: AgentAction, why: str, confidence: float = 0.9) -> PolicyDecision:
    return PolicyDecision(action=action, rationale=why, confidence=confidence, active_subgoal="s")


def _build(monkeypatch: pytest.MonkeyPatch, *decisions: PolicyDecision) -> tuple[AgentLoop, AsyncMock, AgentState]:
    loop, execute, state = _loop(monkeypatch, [])
    loop.policy_service.choose_action = AsyncMock(side_effect=list(decisions))
    loop._trust_gate = TrustGate(enabled=True, confirm=("pay $20", "transfer", "buy"))
    return loop, execute, state


def _ran(execute: AsyncMock) -> list[AgentAction]:
    return [c.args[0] for c in execute.call_args_list if c.args[0].action_type is not ActionType.WAIT_FOR_USER]


async def _ask_yes_step(loop: AgentLoop, state: AgentState, execute: AsyncMock) -> None:
    """The first decision is asked about, the person says yes, and the model answers again."""
    await loop.step_run(RUN)
    assert state.status is WAITING
    assert _ran(execute) == []
    await loop.resume_run("run-1")
    await loop.step_run(RUN)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        pytest.param(_says(_click(200, 200), "Click Pay $20"), _says(_click(700, 500), "Click Transfer"), id="other-button"),
        pytest.param(_says(_click(200, 200), "Click Buy"), _says(_click(200, 240), "Click Buy"), id="same-word-next-row"),
        pytest.param(_says(_click(200, 200), "Click Pay $20"), _says(_click(200, 200), "Click Transfer"), id="same-place-other-word"),
        pytest.param(_says(ENTER, "Press Enter to pay $20"), _says(ENTER, "Press Enter to transfer"), id="enter-other-word"),
        pytest.param(_says(_type(), "Press Enter to pay $20"), _says(_type(), "Press Enter to transfer"), id="type-enter-other-word"),
        pytest.param(
            _says(_click(200, 200), "Press it to pay $20"),
            _says(_click(200, 200), "The yes to pay $20 is in. Press it to transfer"),
            id="click-word-added",
        ),
        pytest.param(
            _says(ENTER, "Press Enter to pay $20"),
            _says(ENTER, "The yes to pay $20 is in. Press Enter to transfer"),
            id="enter-word-added",
        ),
        pytest.param(
            _says(_type(), "Press Enter to pay $20"),
            _says(_type(), "The yes to pay $20 is in. Press Enter to transfer"),
            id="type-enter-word-added",
        ),
        pytest.param(
            _says(_type(text="buy", press_enter=False), "Fill it in"), _says(_type(text="buy"), "Fill it in"), id="enter-added"
        ),
        pytest.param(
            _says(_type(text="buy"), "Press Enter to pay $20"),
            _says(_type(text="buy"), "Press Enter to transfer"),
            id="flagged-text-enter-other-word",
        ),
        pytest.param(
            _says(AgentAction(action_type=ActionType.DRAG, x=200, y=200, x_end=300, y_end=300), "Drag to buy"),
            _says(AgentAction(action_type=ActionType.DRAG, x=200, y=200, x_end=600, y_end=300), "Drag to buy"),
            id="drag-other-end",
        ),
        pytest.param(
            _says(_drag_named("Buy card", 300), "Drag to buy"), _says(_drag_named("Buy card", 600), "Drag to buy"), id="named-drag-other-end"
        ),
        pytest.param(
            _says(_drag_named("Buy card", 300), "Drag it"), _says(_drag_named("BUY card", 300), "Drag it"), id="target-name-case"
        ),
        pytest.param(
            _says(_batch(_click(10, 10), _click(200, 200)), "Click Buy"),
            _says(_batch(_click(10, 10), _click(600, 200)), "Click Buy"),
            id="batch-other-child",
        ),
    ],
)
async def test_a_yes_does_not_cover_another_press(monkeypatch, first, second) -> None:
    loop, execute, state = _build(monkeypatch, first, second)

    await _ask_yes_step(loop, state, execute)

    assert _ran(execute) == [] and state.status is WAITING


@pytest.mark.parametrize(
    ("first", "second"),
    [
        pytest.param(_says(_click(200, 200), "Click Pay $20"), _says(_click(200, 200), "Click Pay $20"), id="same"),
        pytest.param(_says(_click(200, 200), "Click Pay $20"), _says(_click(206, 195), "Click Pay $20"), id="a-few-pixels-off"),
        pytest.param(_says(_click(200, 200), "Click Pay $20"), _says(_click(200, 200), "As approved"), id="no-risk-word-now"),
        pytest.param(_says(ENTER, "Press Enter to pay $20"), _says(ENTER, "Enter, to pay $20"), id="enter"),
        pytest.param(
            _says(_click(200, 200), "Pay $20, then transfer"),
            _says(_click(200, 200), "Transfer it: pay $20"),
            id="same-words-other-order",
        ),
        pytest.param(_says(_type(), "Press Enter to pay $20"), _says(_type(), "Press Enter to pay $20"), id="type-enter"),
    ],
)
async def test_one_yes_still_runs_the_same_press_once(monkeypatch, first, second) -> None:
    loop, execute, state = _build(monkeypatch, first, second, second)

    await _ask_yes_step(loop, state, execute)

    assert len(_ran(execute)) == 1 and state.status is not WAITING


@pytest.mark.parametrize(
    "again, runs",
    [("Click the Pay now button to pay $20", 1), ("Click the Buy now button to pay $20", 0)],
    ids=["same-words", "new-word"],
)
async def test_a_yes_to_the_screens_words_also_covers_the_reasons(monkeypatch, again, runs) -> None:
    """With click text on, the screen is read for the question but not after the yes: one yes must be enough."""
    first = _says(_click(200, 200), "Click the Pay now button to pay $20")
    second = _says(_click(200, 200), again)
    loop, execute, state = _build(monkeypatch, first, second, second)
    loop._trust_gate = make_trust_gate()
    loop._click_reader = object()
    reads: list[str] = []
    monkeypatch.setattr("operon.agent.loop.read_click_text", lambda *a, **k: reads.append("read") or "pay $20.00")

    await _ask_yes_step(loop, state, execute)

    assert reads == ["read"]
    assert len(_ran(execute)) == runs and (state.status is WAITING) is (runs == 0)


def _visit(url: str) -> AgentAction:
    return AgentAction(action_type=ActionType.NAVIGATE, url=url)


def _key(key: str) -> AgentAction:
    return AgentAction(action_type=ActionType.PRESS_KEY, key=key)


def _scroll(**fields) -> AgentAction:
    return AgentAction(action_type=ActionType.SCROLL, **{"x": 5, "y": 5, "scroll_amount": 1, **fields})


@pytest.mark.parametrize(
    ("asked", "then", "runs"),
    [
        pytest.param(_type(text="Abc"), _type(text="abc"), 0, id="text-case"),
        pytest.param(_type(press_enter=False), _type(press_enter=True), 0, id="enter-added"),
        pytest.param(_type(), _type(clear_before_typing=True), 0, id="clears-first"),
        pytest.param(_visit("https://a.test/Pay"), _visit("https://a.test/pay"), 0, id="url-case"),
        pytest.param(_key("A"), _key("a"), 0, id="key-case"),
        pytest.param(_scroll(), _scroll(scroll_amount=-9), 0, id="scroll-amount"),
        pytest.param(_scroll(), _scroll(horizontal=True), 0, id="scroll-sideways"),
        pytest.param(_batch(_type(text="Abc"), ENTER), _batch(_type(text="abc"), ENTER), 0, id="batch-child-text-case"),
        pytest.param(_type(text="Abc"), _type(text="Abc", clear_before_typing=False), 1, id="unset-flag-is-off"),
        pytest.param(_visit("https://a.test/Pay"), _visit("https://a.test/Pay"), 1, id="same-url"),
        pytest.param(_scroll(), _scroll(x=9), 1, id="same-scroll-a-few-pixels-off"),
    ],
)
async def test_a_yes_covers_only_the_exact_action(monkeypatch, asked, then, runs) -> None:
    """KAN-647: what was typed, visited or pressed counts as it was shown, letter case included."""
    loop, execute, state = _build(monkeypatch, _says(asked, "Next"), _says(then, "Next"))
    state.permission_mode = "ask"

    await _ask_yes_step(loop, state, execute)

    assert len(_ran(execute)) == runs and (state.status is WAITING) is (runs == 0)


async def test_in_ask_mode_a_yes_covers_one_place(monkeypatch) -> None:
    """Ask mode asks about every action, so there may be no risk word to tell two clicks apart."""
    loop, execute, state = _build(monkeypatch, _says(_click(200, 200), "Open it"), _says(_click(700, 500), "Close it"))
    state.permission_mode = "ask"

    await _ask_yes_step(loop, state, execute)

    assert _ran(execute) == [] and state.status is WAITING


async def test_a_yes_to_low_confidence_covers_one_place(monkeypatch) -> None:
    loop, execute, state = _build(monkeypatch, _says(_click(200, 200), "a", 0.4), _says(_click(700, 500), "b", 0.4))
    monkeypatch.setattr(current_runtime().control, "confidence_threshold", 0.8)

    await _ask_yes_step(loop, state, execute)

    assert _ran(execute) == [] and state.status is WAITING


async def test_a_low_confidence_yes_does_not_bring_back_a_yes_for_other_words(monkeypatch) -> None:
    """Trust yes for "pay $20", then the same spot is flagged for "transfer" below the confidence threshold:
    the yes to that second question is for confidence alone."""
    loop, execute, state = _build(
        monkeypatch,
        _says(_click(200, 200), "Click Pay $20", 0.9),
        _says(_click(200, 200), "Click Transfer", 0.4),
        _says(_click(200, 200), "Click Transfer", 0.4),
    )
    monkeypatch.setattr(current_runtime().control, "confidence_threshold", 0.8)

    await _ask_yes_step(loop, state, execute)
    assert loop.pending_gate("run-1") == "confidence"
    await loop.resume_run("run-1")
    await loop.step_run(RUN)

    assert _ran(execute) == [] and loop.pending_gate("run-1") == "trust"


@pytest.mark.parametrize("place, runs", [((200, 200), 1), ((700, 500), 0)])
async def test_the_place_and_words_survive_a_restart(monkeypatch, place, runs) -> None:
    again = _says(_click(*place), "Click Pay $20")
    loop, execute, state = _build(monkeypatch, _says(_click(200, 200), "Click Pay $20"), again)
    await loop.step_run(RUN)
    saved = state.pending_approval.fingerprint
    assert saved.startswith("sha256:") and "pay" not in saved

    loop._runs.clear()  # a new process knows only state.json
    await loop.resume_run("run-1")
    await loop.step_run(RUN)

    assert len(_ran(execute)) == runs


@pytest.mark.parametrize("action", [_type(), _type(press_enter=False, text="4\n")], ids=["flag", "line-break"])
async def test_enter_pressed_while_typing_is_judged_by_the_stated_reason(monkeypatch, action) -> None:
    loop, execute, state = _build(monkeypatch, _says(action, "Type 4 and press Enter to transfer"))

    await loop.step_run(RUN)

    assert _ran(execute) == [] and state.status is WAITING


async def test_typing_without_enter_is_not_judged_by_the_reason(monkeypatch) -> None:
    loop, execute, state = _build(monkeypatch, _says(_type(press_enter=False), "Type 4, then transfer later"))

    await loop.step_run(RUN)

    assert len(_ran(execute)) == 1 and state.status is not WAITING
