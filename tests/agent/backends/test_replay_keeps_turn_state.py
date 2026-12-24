"""KAN-459: what the actions of a turn that already ran left behind (keys held down, a call the person confirmed)
survives a page question in the middle of the turn, whatever the person answers."""

from __future__ import annotations

from pathlib import Path

from operon.models.policy import ActionType
from tests.agent.backends.test_browser_computer_use_key_hold import (
    ScriptedClient,
    _backend,
    _decide,
    _frame,
    _key_down,
    _press,
    _reply,
    _state,
)

QUESTION = "the page's confirm dialog was cancelled and the person was asked"


def _key_up(key: str) -> dict:
    return {"name": "key_up", "args": {"key": key}}


def _click(x: int, *, confirm: bool = False) -> dict:
    decision = {"safety_decision": {"decision": "require_confirmation", "explanation": "Buys it"}} if confirm else {}
    return {"name": "click_at", "args": {"x": x, "y": 500, **decision}}


def _responses(client: ScriptedClient) -> list[dict]:
    return [part["function_response"]["response"] for part in client.turns[-1][-1]["parts"] if "function_response" in part]


def _page_asked(backend, *, ran: int) -> None:
    """The loop's pause for a page dialog raised by the turn's action number ``ran`` (from 0)."""
    backend.note_not_executed("run-1", QUESTION, ran=ran)


async def _turn(tmp_path: Path, *calls: dict, then: dict | None = None):
    client = ScriptedClient([_reply(*calls), _reply(then or _press("a"))])
    backend = _backend(client)
    first = await _decide(backend, _frame(tmp_path, "a.png"), _state())
    return client, backend, first


async def test_a_replayed_click_keeps_the_key_the_turn_held(tmp_path: Path) -> None:
    client, backend, first = await _turn(tmp_path, _key_down("Shift"), _click(100), _click(200))
    assert first.action.actions[2].modifiers == ["Shift"]
    _page_asked(backend, ran=2)
    assert backend.drop_held_calls_before("run-1", 2, 3) is True

    replay = await _decide(backend, _frame(tmp_path, "b.png"), _state())
    assert replay.action.action_type is ActionType.CLICK
    assert replay.action.modifiers == ["Shift"]

    # Shift is still down for the model's next turn too.
    after = await _decide(backend, _frame(tmp_path, "c.png"), _state(True, True))
    assert after.action.key == "Shift+a"


async def test_a_replayed_click_does_not_hold_a_key_the_turn_had_let_go(tmp_path: Path) -> None:
    client = ScriptedClient([_reply(_key_down("Shift")), _reply(_click(100), _key_up("Shift"), _click(200)), _reply(_press("a"))])
    backend = _backend(client)
    await _decide(backend, _frame(tmp_path, "a.png"), _state())
    turn = await _decide(backend, _frame(tmp_path, "b.png"), _state(True))
    assert [child.modifiers for child in turn.action.actions] == [["Shift"], None, None]
    _page_asked(backend, ran=2)
    assert backend.drop_held_calls_before("run-1", 2, 3) is True

    replay = await _decide(backend, _frame(tmp_path, "c.png"), _state(True))
    assert not replay.action.modifiers


async def test_the_held_key_survives_two_questions_and_a_gate_in_one_turn(tmp_path: Path) -> None:
    client, backend, _ = await _turn(tmp_path, _key_down("Shift"), _click(100), _click(200), _click(300))
    _page_asked(backend, ran=1)
    assert backend.drop_held_calls_before("run-1", 1, 4) is True
    await _decide(backend, _frame(tmp_path, "b.png"), _state())
    _page_asked(backend, ran=1)
    assert backend.drop_held_calls_before("run-1", 1, 3) is True
    await _decide(backend, _frame(tmp_path, "c.png"), _state(True))
    backend.note_not_executed("run-1", "high-risk action needs approval")

    replay = await _decide(backend, _frame(tmp_path, "d.png"), _state(True))
    assert [child.modifiers for child in replay.action.actions] == [["Shift"], ["Shift"]]


async def test_a_no_keeps_the_key_the_part_that_ran_left_held(tmp_path: Path) -> None:
    client, backend, _ = await _turn(tmp_path, _key_down("Shift"), _click(100), _click(200), _key_up("Shift"))
    _page_asked(backend, ran=2)
    backend.discard_held_actions("run-1", "Not executed: the person declined the page's confirm dialog")

    after = await _decide(backend, _frame(tmp_path, "b.png"), _state(False))
    # The model is told the first two actions did run, so Shift is still down until its key_up.
    assert after.action.key == "Shift+a"


async def test_a_no_before_anything_ran_leaves_no_key_held(tmp_path: Path) -> None:
    client, backend, _ = await _turn(tmp_path, _click(100), _key_down("Shift"))
    _page_asked(backend, ran=0)
    backend.discard_held_actions("run-1", "Not executed: the person declined the page's confirm dialog")

    after = await _decide(backend, _frame(tmp_path, "b.png"), _state(False))
    assert after.action.key == "a"


async def test_a_click_merged_with_its_type_does_not_shift_what_ran(tmp_path: Path) -> None:
    """click + type run as one action, so three calls ran as two actions."""
    typed = {"name": "type", "args": {"text": "hello"}}
    client, backend, first = await _turn(tmp_path, _click(100), typed, _key_down("Shift"), _click(200))
    assert len(first.action.actions) == 3
    _page_asked(backend, ran=2)
    assert backend.drop_held_calls_before("run-1", 2, 3) is False  # calls and actions do not line up
    backend.discard_held_actions("run-1", "Not executed again: part of the turn already ran")

    after = await _decide(backend, _frame(tmp_path, "b.png"), _state(False))
    assert after.action.key == "Shift+a"


async def test_a_replay_that_fails_part_way_keeps_the_key_it_had_pressed(tmp_path: Path) -> None:
    client, backend, _ = await _turn(tmp_path, _click(100), _click(200), _key_down("Shift"), _click(300))
    _page_asked(backend, ran=1)
    assert backend.drop_held_calls_before("run-1", 1, 4) is True
    await _decide(backend, _frame(tmp_path, "b.png"), _state())
    state = _state(False)
    state.action_history[-1].batch_failed_index = 2  # click(200) and key_down ran, click(300) did not

    after = await _decide(backend, _frame(tmp_path, "c.png"), state)
    assert "the first 3 action(s) of the turn DID run" in _responses(client)[0]["error"]
    assert after.action.key == "Shift+a"


async def _confirmed_turn_stopped_by_a_question(tmp_path: Path):
    client, backend, first = await _turn(tmp_path, _click(100, confirm=True), _click(200))
    assert first.action.action_type is ActionType.WAIT_FOR_USER
    await _decide(backend, _frame(tmp_path, "b.png"), _state())  # the person confirmed: both calls run
    _page_asked(backend, ran=1)
    return client, backend


async def test_a_replay_still_says_the_person_confirmed_the_call_that_ran(tmp_path: Path) -> None:
    client, backend = await _confirmed_turn_stopped_by_a_question(tmp_path)
    assert backend.drop_held_calls_before("run-1", 1, 2) is True
    await _decide(backend, _frame(tmp_path, "c.png"), _state())
    await _decide(backend, _frame(tmp_path, "d.png"), _state(True, True))
    assert all(response.get("safety_acknowledgement") == "true" for response in _responses(client))

    # It belongs to that turn only.
    await _decide(backend, _frame(tmp_path, "e.png"), _state(True, True, True))
    assert all("safety_acknowledgement" not in response for response in _responses(client))


async def test_a_no_to_a_later_question_still_says_the_first_call_was_confirmed(tmp_path: Path) -> None:
    client, backend = await _confirmed_turn_stopped_by_a_question(tmp_path)
    backend.discard_held_actions("run-1", "Not executed: the person declined the page's confirm dialog")
    await _decide(backend, _frame(tmp_path, "c.png"), _state())
    assert "declined" in _responses(client)[0]["error"]
    assert all(response.get("safety_acknowledgement") == "true" for response in _responses(client))


async def test_a_confirmation_the_person_declined_is_never_acknowledged(tmp_path: Path) -> None:
    client, backend, _ = await _turn(tmp_path, _click(100, confirm=True), _click(200))
    backend.discard_held_actions("run-1", "Not executed: the user declined this action")
    await _decide(backend, _frame(tmp_path, "c.png"), _state())
    assert all("safety_acknowledgement" not in response for response in _responses(client))


async def test_a_confirmed_call_that_raised_the_declined_question_is_still_acknowledged(tmp_path: Path) -> None:
    client, backend, _ = await _turn(tmp_path, _click(100, confirm=True))
    await _decide(backend, _frame(tmp_path, "b.png"), _state())  # the person confirmed the click; it raised a dialog
    _page_asked(backend, ran=0)
    backend.discard_held_actions("run-1", "Not executed: the person declined the page's confirm dialog")
    await _decide(backend, _frame(tmp_path, "c.png"), _state())
    assert _responses(client)[0]["safety_acknowledgement"] == "true"


async def test_a_turn_that_fails_part_way_keeps_the_keys_as_its_first_actions_left_them(tmp_path: Path) -> None:
    """With no page question at all: the key_up ran, then the click failed."""
    client = ScriptedClient([_reply(_key_down("Shift")), _reply(_key_up("Shift"), _click(100)), _reply(_click(200))])
    backend = _backend(client)
    await _decide(backend, _frame(tmp_path, "a.png"), _state())
    await _decide(backend, _frame(tmp_path, "b.png"), _state(True))
    state = _state(True, False)
    state.action_history[-1].batch_failed_index = 1

    after = await _decide(backend, _frame(tmp_path, "c.png"), state)
    assert not after.action.modifiers
    assert "the first 1 action(s) of the turn DID run" in _responses(client)[0]["error"]


async def test_a_failed_turn_counts_the_models_own_calls_not_merged_actions(tmp_path: Path) -> None:
    """click + type ran as one action: two of the model's calls ran before the click that failed."""
    typed = {"name": "type", "args": {"text": "hello"}}
    client, backend, first = await _turn(tmp_path, _click(100), typed, _click(200))
    assert len(first.action.actions) == 2
    state = _state(False)
    state.action_history[-1].batch_failed_index = 1
    await _decide(backend, _frame(tmp_path, "b.png"), state)
    assert "the first 2 action(s) of the turn DID run" in _responses(client)[0]["error"]
