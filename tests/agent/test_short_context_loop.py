"""KAN-395: what the person said or decided reaches a condensed request through the real loop methods."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from operon.agent import control
from operon.agent.backends.base import BackendCompatibilityError
from operon.agent.loop import AgentLoop, _DialogPause
from operon.agent.short_context import NOTES_HEADING, PersonNote
from operon.models.common import RunStatus, StepRequest
from operon.models.policy import ActionType, AgentAction
from operon.store.background_writer import bg_writer

from .test_loop_page_dialogs import ASKED, CLICK, _loop
from .test_pending_approval_restart import (
    PURCHASE,
    _paused_on_start_url,
    _restart,
    build_loop,
)
from .test_short_context import _backend, _drive, _frame, _Gemini, _state


def _consume(backend, step: int = 3) -> None:
    ctx = SimpleNamespace(
        run_id="run-1", step_index=step, record=SimpleNamespace(words_only_streak=0), override_text=None, override_sent=False
    )
    AgentLoop._consume_override_hint(SimpleNamespace(perception_service=backend), ctx)


async def _condensed_summary(backend, client, tmp_path: Path) -> str:
    await _drive(backend, _frame(tmp_path), _state(), 8)
    return client.sent[-1][0]["parts"][-1]["text"]


@pytest.fixture
def backend_and_client(monkeypatch):
    monkeypatch.setenv("OPERON_SHORT_CONTEXT", "on")
    client = _Gemini()
    return _backend("gemini", client), client


async def test_the_persons_own_words_reach_a_condensed_request(backend_and_client, tmp_path: Path) -> None:
    backend, client = backend_and_client
    control.set_override_hint("run-1", "press the GREEN one")
    control.queue_note("run-1", "then close the tab")
    _consume(backend, step=3)

    summary = await _condensed_summary(backend, client, tmp_path)
    notes = summary.split(NOTES_HEADING + "\n")[1].split("\nEarlier turns:")[0]
    # Their words and the step, never the wording Operon wraps a hint in.
    assert notes == '- around step 3: "press the GREEN one"\n- around step 3: "then close the tab"'


DECLINED = "The person declined the action you proposed just before this step; it did not run."


@pytest.mark.parametrize("words", ["", "use the other one"])
async def test_a_decline_is_remembered_before_the_persons_words(
    backend_and_client, tmp_path: Path, words: str
) -> None:
    backend, client = backend_and_client
    hint = control.DECLINE_HINT + (control.DECLINE_INSTEAD + words if words else "")
    control.set_override_hint("run-1", hint)
    control.queue_decision("run-1", DECLINED)  # what resume_run queues for a no at a gate
    _consume(backend)

    summary = await _condensed_summary(backend, client, tmp_path)
    notes = summary.split(NOTES_HEADING + "\n")[1].split("\nEarlier turns:")[0]
    assert notes == f"- around step 3: {DECLINED}" + (f'\n- around step 3: "{words}"' if words else "")


@pytest.mark.parametrize("bare", [control.HAND_BACK_HINT, control.PLAN_DECLINE_HINT])
async def test_a_bare_hand_back_or_plan_decline_adds_nothing(backend_and_client, tmp_path: Path, bare: str) -> None:
    backend, client = backend_and_client
    control.set_override_hint("run-1", bare)
    _consume(backend)

    assert backend.person_notes_for("run-1") == []
    assert NOTES_HEADING not in await _condensed_summary(backend, client, tmp_path)


async def test_a_failed_model_call_neither_loses_nor_repeats_the_words(backend_and_client, tmp_path: Path) -> None:
    backend, client = backend_and_client
    answer = client.generate_turn

    async def down(*, contents):
        raise BackendCompatibilityError("down")

    client.generate_turn = down
    control.queue_note("run-1", "only once")
    _consume(backend)
    with pytest.raises(BackendCompatibilityError):
        await backend.perceive(_frame(tmp_path), _state())
    client.generate_turn = answer
    _consume(backend, step=4)  # the retried step: nothing new arrived

    assert backend.person_notes_for("run-1") == [PersonNote("only once", 3)]


def test_a_perception_service_without_the_hook_is_fine() -> None:
    control.queue_note("run-1", "hello")
    _consume(SimpleNamespace(add_advisory_hints=lambda hints, source="", run_id="": None))


@pytest.mark.parametrize("approved", [False, True])
async def test_a_declined_page_dialog_is_kept_without_the_pages_words(
    backend_and_client, monkeypatch, tmp_path: Path, approved: bool
) -> None:
    backend, client = backend_and_client
    loop, _executor, _run, _hints, _policy = _loop(monkeypatch, [CLICK])
    loop.perception_service.note_person_decision = backend.note_person_decision
    await loop.step_run(StepRequest(run_id="run-1"))
    if not approved:
        control.set_override_hint("run-1", control.DECLINE_HINT)  # what the front door's decline queues
    await loop.resume_run("run-1", approve_gated_action=approved)
    _consume(backend)

    summary = await _condensed_summary(backend, client, tmp_path)
    sentence = "The person declined a page's confirm dialog; do not repeat the action that opened it unless they ask."
    assert (f"- around step 3: {sentence}" in summary.splitlines()) is (not approved)
    assert ASKED not in json.dumps(client.sent)
    assert DECLINED not in summary  # one note for one decline
    control.queue_decision("run-1", DECLINED)  # a later decline is its own
    _consume(backend, step=9)
    assert backend.person_notes_for("run-1")[-1] == PersonNote(DECLINED, 9, decision=True)


@pytest.mark.parametrize("approved", [False, True])
async def test_the_answer_to_a_lost_confirmation(
    backend_and_client, monkeypatch, tmp_path: Path, approved: bool
) -> None:
    backend, _client = backend_and_client
    ask = AgentAction(action_type=ActionType.WAIT_FOR_USER, text="Saves the file.")
    loop, _ = build_loop(monkeypatch, tmp_path, [ask])
    loop.policy_service.has_held_actions = lambda run_id: True
    run_id = loop.run_store.create_run("Save").run_id
    await loop.step_run(StepRequest(run_id=run_id))
    await bg_writer.flush()

    restarted, _, _ = _restart(monkeypatch, tmp_path, [ask])
    restarted.perception_service.note_person_decision = backend.note_person_decision
    if not approved:
        control.set_override_hint(run_id, control.DECLINE_HINT)
    await restarted.resume_run(run_id, approve_gated_action=approved)
    ctx = SimpleNamespace(
        run_id=run_id, step_index=2, record=SimpleNamespace(words_only_streak=0), override_text=None, override_sent=False
    )
    AgentLoop._consume_override_hint(SimpleNamespace(perception_service=backend), ctx)

    said = "The person declined the action you asked to confirm; do not repeat it unless they ask."
    assert backend.person_notes_for(run_id) == ([] if approved else [PersonNote(said, 2, decision=True)])


async def test_declining_the_start_page_is_not_called_the_models_action(
    backend_and_client, monkeypatch, tmp_path: Path
) -> None:
    backend, _client = backend_and_client
    run_id = await _paused_on_start_url(monkeypatch, tmp_path)
    loop, _, _ = _restart(monkeypatch, tmp_path)
    control.set_override_hint(run_id, control.DECLINE_HINT)
    await loop.resume_run(run_id, approve_gated_action=False)
    ctx = SimpleNamespace(
        run_id=run_id, step_index=1, record=SimpleNamespace(words_only_streak=0), override_text=None, override_sent=False
    )
    AgentLoop._consume_override_hint(SimpleNamespace(perception_service=backend), ctx)

    assert backend.person_notes_for(run_id) == []


SAID_NO = "The run was waiting for the person, and they said no."


@pytest.mark.parametrize("words", ["use the blue account", ""])
@pytest.mark.parametrize("waiting_on", ["question", "gate", "held"])
async def test_only_a_no_to_a_waiting_action_is_kept_as_a_decline(
    backend_and_client, monkeypatch, tmp_path: Path, waiting_on: str, words: str
) -> None:
    # The front door sends the answer to a question the same way as a no, so the wording alone does not tell them apart.
    backend, _client = backend_and_client
    ask = AgentAction(action_type=ActionType.WAIT_FOR_USER, text="Which account?")
    loop, _ = build_loop(monkeypatch, tmp_path, [PURCHASE if waiting_on == "gate" else ask])
    if waiting_on == "held":  # Gemini's own confirmation: held calls, no gate
        loop.policy_service.has_held_actions = lambda run_id: True
    run_id = loop.run_store.create_run("Pay the bill").run_id
    assert (await loop.step_run(StepRequest(run_id=run_id))).status is RunStatus.WAITING_FOR_USER
    hint = control.DECLINE_HINT + (control.DECLINE_INSTEAD + words if words else "")
    control.set_override_hint(run_id, hint)
    await loop.resume_run(run_id, approve_gated_action=False)
    ctx = SimpleNamespace(
        run_id=run_id, step_index=2, record=SimpleNamespace(words_only_streak=0), override_text=None, override_sent=False
    )
    AgentLoop._consume_override_hint(SimpleNamespace(perception_service=backend), ctx)

    if waiting_on == "question":  # a bare no to a question is still remembered
        declined = [] if words else [PersonNote(SAID_NO, 2, decision=True)]
    else:
        declined = [PersonNote(DECLINED, 2, decision=True)]
    theirs = [PersonNote(words, 2)] if words else []
    assert backend.person_notes_for(run_id) == [*declined, *theirs]


async def test_an_answer_at_a_second_pause_keeps_the_unread_decline(
    backend_and_client, monkeypatch, tmp_path: Path
) -> None:
    backend, _client = backend_and_client
    loop, _ = build_loop(monkeypatch, tmp_path, [PURCHASE])
    run_id = loop.run_store.create_run("Pay the bill").run_id
    assert (await loop.step_run(StepRequest(run_id=run_id))).status is RunStatus.WAITING_FOR_USER
    control.set_override_hint(run_id, control.DECLINE_HINT)
    await loop.resume_run(run_id, approve_gated_action=False)
    # Paused again before any step read the no, then answered in words.
    assert (await loop.pause_run(run_id)).status is RunStatus.WAITING_FOR_USER
    words = "use the blue account"
    control.set_override_hint(run_id, control.DECLINE_HINT + control.DECLINE_INSTEAD + words)
    await loop.resume_run(run_id, approve_gated_action=False)
    ctx = SimpleNamespace(
        run_id=run_id, step_index=2, record=SimpleNamespace(words_only_streak=0), override_text=None, override_sent=False
    )
    AgentLoop._consume_override_hint(SimpleNamespace(perception_service=backend), ctx)

    assert backend.person_notes_for(run_id) == [PersonNote(DECLINED, 2, decision=True), PersonNote(words, 2)]


async def test_a_hand_back_at_a_gate_is_not_kept_as_a_decline(backend_and_client, monkeypatch, tmp_path: Path) -> None:
    backend, _client = backend_and_client
    loop, _ = build_loop(monkeypatch, tmp_path, [PURCHASE])
    run_id = loop.run_store.create_run("Pay the bill").run_id
    assert (await loop.step_run(StepRequest(run_id=run_id))).status is RunStatus.WAITING_FOR_USER
    await loop.take_over(run_id)
    await loop.hand_back(run_id)
    # Paused again before any step ran, then answered in words: nobody said no to the waiting action.
    assert (await loop.pause_run(run_id)).status is RunStatus.WAITING_FOR_USER
    words = "use the blue account"
    control.set_override_hint(run_id, control.DECLINE_HINT + control.DECLINE_INSTEAD + words)
    await loop.resume_run(run_id, approve_gated_action=False)
    ctx = SimpleNamespace(
        run_id=run_id, step_index=2, record=SimpleNamespace(words_only_streak=0), override_text=None, override_sent=False
    )
    AgentLoop._consume_override_hint(SimpleNamespace(perception_service=backend), ctx)

    assert backend.person_notes_for(run_id) == [PersonNote(words, 2)]


@pytest.mark.parametrize("paused_on", ["dialog", "lost confirmation"])
async def test_a_hand_back_at_a_dialog_or_lost_confirmation_is_not_a_decline(
    backend_and_client, monkeypatch, tmp_path: Path, paused_on: str
) -> None:
    backend, _client = backend_and_client
    if paused_on == "dialog":
        loop, _executor, _run, _hints, _policy = _loop(monkeypatch, [CLICK])
        run_id = "run-1"
        await loop.step_run(StepRequest(run_id=run_id))
    else:
        ask = AgentAction(action_type=ActionType.WAIT_FOR_USER, text="Saves the file.")
        first, _ = build_loop(monkeypatch, tmp_path, [ask])
        first.policy_service.has_held_actions = lambda run_id: True
        run_id = first.run_store.create_run("Save").run_id
        await first.step_run(StepRequest(run_id=run_id))
        await bg_writer.flush()
        loop, _, _ = _restart(monkeypatch, tmp_path, [ask])
        # Read back before the takeover, which drops the saved copy, so the hand back sees the lost confirmation.
        loop.restore_pending_approval(await loop.run_store.get_run(run_id))
    loop.perception_service.note_person_decision = backend.note_person_decision

    await loop.take_over(run_id)
    await loop.hand_back(run_id)
    _consume_run(backend, run_id, 2)

    assert backend.person_notes_for(run_id) == []


async def test_a_retry_after_a_failed_resume_lists_the_no_once(
    backend_and_client, monkeypatch, tmp_path: Path
) -> None:
    backend, _client = backend_and_client
    loop, _ = build_loop(monkeypatch, tmp_path, [PURCHASE])
    run_id = loop.run_store.create_run("Pay the bill").run_id
    assert (await loop.step_run(StepRequest(run_id=run_id))).status is RunStatus.WAITING_FOR_USER
    control.queue_decision(run_id, "an earlier decision")
    record = await loop.run_store.get_run(run_id)
    set_status = loop.run_store.set_status

    async def broken(*args, **kwargs):
        raise OSError("disk full")

    loop.run_store.set_status = broken
    with pytest.raises(OSError):
        async with control.attempt_while_waiting(loop.run_store, run_id, record, control.DECLINE_HINT):
            await loop.resume_run(run_id, approve_gated_action=False)
    loop.run_store.set_status = set_status
    async with control.attempt_while_waiting(loop.run_store, run_id, record, control.DECLINE_HINT):
        await loop.resume_run(run_id, approve_gated_action=False)
    _consume_run(backend, run_id, 2)

    # The failed attempt used up the pause, so the retry words its no as an answer to a waiting run.
    assert [note.text for note in backend.person_notes_for(run_id)] == ["an earlier decision", SAID_NO]


def test_reset_clears_unread_decisions() -> None:
    control.queue_decision("run-1", SAID_NO)
    control.reset()

    assert control.take_decisions("run-1") == []


def test_an_unknown_dialog_kind_is_not_named() -> None:
    loop = SimpleNamespace(
        perception_service=SimpleNamespace(),
        _discard_held_actions=lambda run_id, reason: None,
        _ran_before_text=AgentLoop._ran_before_text,
        _ran_before_held_calls=lambda run_id, actions_ran=0: actions_ran,
    )
    pause = _DialogPause("PAGE-KIND", "PAGE-MESSAGE", False, None, 1)
    AgentLoop._answer_dialog_pause(loop, "run-1", pause, approved=False)

    assert [said for _seq, said in control.take_decisions("run-1")] == [
        "The person declined a page's dialog; do not repeat the action that opened it unless they ask."
    ]


def _consume_run(backend, run_id: str, step: int) -> None:
    ctx = SimpleNamespace(
        run_id=run_id, step_index=step, record=SimpleNamespace(words_only_streak=0), override_text=None, override_sent=False
    )
    AgentLoop._consume_override_hint(SimpleNamespace(perception_service=backend), ctx)


@pytest.mark.parametrize("paused_on", ["dialog", "lost confirmation"])
async def test_a_message_sent_before_a_decline_is_listed_before_it(
    backend_and_client, monkeypatch, tmp_path: Path, paused_on: str
) -> None:
    backend, _client = backend_and_client
    if paused_on == "dialog":
        loop, _executor, _run, _hints, _policy = _loop(monkeypatch, [CLICK])
        loop.perception_service.note_person_decision = backend.note_person_decision
        run_id = "run-1"
        await loop.step_run(StepRequest(run_id=run_id))
        said = "The person declined a page's confirm dialog; do not repeat the action that opened it unless they ask."
    else:
        ask = AgentAction(action_type=ActionType.WAIT_FOR_USER, text="Saves the file.")
        first, _ = build_loop(monkeypatch, tmp_path, [ask])
        first.policy_service.has_held_actions = lambda run_id: True
        run_id = first.run_store.create_run("Save").run_id
        await first.step_run(StepRequest(run_id=run_id))
        await bg_writer.flush()
        loop, _, _ = _restart(monkeypatch, tmp_path, [ask])
        loop.perception_service.note_person_decision = backend.note_person_decision
        said = "The person declined the action you asked to confirm; do not repeat it unless they ask."

    control.queue_note(run_id, "look at the second tab")
    control.set_override_hint(run_id, control.DECLINE_HINT)
    await loop.resume_run(run_id, approve_gated_action=False)
    _consume_run(backend, run_id, 2)

    assert backend.person_notes_for(run_id) == [
        PersonNote("look at the second tab", 2),
        PersonNote(said, 2, decision=True),
    ]


async def test_a_decline_survives_a_hand_back_before_the_next_step(
    backend_and_client, monkeypatch, tmp_path: Path
) -> None:
    backend, _client = backend_and_client
    loop, _ = build_loop(monkeypatch, tmp_path, [PURCHASE])
    run_id = loop.run_store.create_run("Pay the bill").run_id
    assert (await loop.step_run(StepRequest(run_id=run_id))).status is RunStatus.WAITING_FOR_USER
    control.set_override_hint(run_id, control.DECLINE_HINT)
    await loop.resume_run(run_id, approve_gated_action=False)
    assert (await loop.pause_run(run_id)).status is RunStatus.WAITING_FOR_USER
    await loop.take_over(run_id)
    await loop.hand_back(run_id)
    _consume_run(backend, run_id, 2)

    assert backend.person_notes_for(run_id) == [PersonNote(DECLINED, 2, decision=True)]


@pytest.mark.parametrize("has_hook", [True, False])
def test_a_decision_is_read_by_one_step_only(backend_and_client, has_hook: bool) -> None:
    backend, _client = backend_and_client
    control.queue_decision("run-1", SAID_NO)
    _consume(backend if has_hook else SimpleNamespace(), step=2)
    _consume(backend, step=3)

    assert backend.person_notes_for("run-1") == ([PersonNote(SAID_NO, 2, decision=True)] if has_hook else [])
    assert control.take_decisions("run-1") == []
