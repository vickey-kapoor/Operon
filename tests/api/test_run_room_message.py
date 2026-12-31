"""Steering a live run from the Run room (KAN-391): the message route, and the login and
irreversible-submit risk categories that the Approve card names."""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

from operon.agent import control
from operon.agent.policy.trust_gate import (
    RISK_CATEGORIES,
    TrustGate,
    TrustVerdict,
    make_trust_gate,
)
from operon.api import ws_stream
from operon.api.runtime import loops, tasks
from operon.api.server import app
from operon.models.common import RunStatus, RunTaskRequest, StepRequest
from tests.fixtures.frontdoor import CLICK_SAVE, PURCHASE, build_loop


@pytest.fixture
def scheduled(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    monkeypatch.setattr(tasks, "schedule_auto_run", lambda loop, run_id, max_steps: calls.append(run_id))
    return calls


def _use(monkeypatch: pytest.MonkeyPatch, loop) -> None:
    monkeypatch.setattr(loops, "get_agent_loop", lambda: loop)
    monkeypatch.setattr(loops, "desktop_loop_holds_run", lambda run_id: False)
    monkeypatch.setattr(ws_stream, "publish_event", lambda event: None)


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8080")


async def _start(client: httpx.AsyncClient, **body) -> str:
    response = await client.post("/app/api/runs", json={"intent": "Save the form", **body})
    assert response.status_code == 202, response.text
    return response.json()["run_id"]


async def test_the_message_route_needs_the_key(monkeypatch) -> None:
    monkeypatch.setenv("API_KEYS", "s3cret")
    async with _client() as client:
        response = await client.post("/app/api/runs/abc/message", json={"note": "hi"})
    assert response.status_code == 401


async def test_a_message_is_queued_for_the_next_step_and_changes_no_action(monkeypatch, tmp_path, scheduled) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id = await _start(client, permission_mode="auto")
        response = await client.post(f"/app/api/runs/{run_id}/message", json={"note": "  use the blue one  "})
        assert response.status_code == 200
        assert control.peek_person_note(run_id) == "use the blue one"
        await client.post(f"/app/api/runs/{run_id}/message", json={"note": "and be quick"})
        assert control.consume_person_note(run_id) == "use the blue one\nand be quick"  # in order, one-shot
        assert control.peek_person_note(run_id) is None
        assert control.peek_override_hint(run_id) is None  # a message is not a correction
        record = await loop.run_store.get_run(run_id)
        assert record.status is RunStatus.PENDING  # nothing was paused or taken over
        assert not record.in_takeover
    assert executor.executed == []


async def test_a_message_to_a_finished_run_is_a_409_and_a_bad_one_a_422(monkeypatch, tmp_path, scheduled) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id = await _start(client)
        too_long = await client.post(f"/app/api/runs/{run_id}/message", json={"note": "x" * 1001})
        blank = await client.post(f"/app/api/runs/{run_id}/message", json={"note": "   "})
        await client.post(f"/app/api/runs/{run_id}/stop")
        finished = await client.post(f"/app/api/runs/{run_id}/message", json={"note": "too late"})
    assert too_long.status_code == 422 and blank.status_code == 422
    assert finished.status_code == 409
    assert control.peek_person_note(run_id) is None


async def test_a_message_sent_while_waiting_survives_a_decline_and_a_refused_resume(monkeypatch, tmp_path, scheduled) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [PURCHASE])
    _use(monkeypatch, loop)
    async with _client() as client:
        run_id = await _start(client)
        await loop.step_run(StepRequest(run_id=run_id))
        assert (await loop.run_store.get_run(run_id)).status is RunStatus.WAITING_FOR_USER
        assert (await client.post(f"/app/api/runs/{run_id}/message", json={"note": "keep it cheap"})).status_code == 200

        async def refuse(*_args, **_kwargs):
            raise ValueError("still opening")

        monkeypatch.setattr(loop, "resume_run", refuse)
        refused = await client.post(f"/app/api/runs/{run_id}/decline", json={"note": "not that one"})
        assert refused.status_code == 409
        assert control.peek_person_note(run_id) == "keep it cheap"  # kept (KAN-308)
        assert control.peek_override_hint(run_id) is None  # the refused decline left no note of its own
        monkeypatch.undo()
        _use(monkeypatch, loop)
        monkeypatch.setattr(tasks, "schedule_auto_run", lambda *_a, **_k: None)
        accepted = await client.post(f"/app/api/runs/{run_id}/decline", json={"note": "not that one"})
        assert accepted.status_code == 200
    assert "not that one" in control.consume_override_hint(run_id)
    assert control.consume_person_note(run_id) == "keep it cheap"  # the decline did not replace it
    assert executor.executed == []


def _click(name: str):
    ctx = SimpleNamespace(original_target=SimpleNamespace(primary_name=name))
    return SimpleNamespace(action_type=SimpleNamespace(value="click"), text=None, url=None, key=None, target_context=ctx)


@pytest.mark.parametrize(
    ("label", "category"),
    [
        ("Sign in", "login"),
        ("Log in", "login"),
        ("Login", "login"),
        ("Enter password", "login"),
        ("Confirm booking", "irreversible_submit"),
        ("Confirm", "irreversible_submit"),
        ("Book now", "irreversible_submit"),
        ("Finalize", "irreversible_submit"),
        ("Place order", "payment"),  # the older categories keep their matches
        ("Submit", "send"),
    ],
)
def test_the_new_categories_pause_a_matching_click_with_the_switch_on(label: str, category: str) -> None:
    result = TrustGate(enabled=True, categories=tuple(RISK_CATEGORIES)).evaluate(_click(label))
    assert (result.verdict, result.category) == (TrustVerdict.CONFIRM, category)


@pytest.mark.parametrize("label", ["Sign out", "Signing", "Blog in", "Confirmed", "Booking history", "Don't confirm"])
def test_the_new_categories_leave_other_labels_alone(label: str) -> None:
    assert TrustGate(enabled=True, categories=tuple(RISK_CATEGORIES)).evaluate(_click(label)).verdict is TrustVerdict.ALLOW


def test_the_new_categories_do_nothing_with_the_switch_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPERON_TRUST_CATEGORIES", "off")
    gate = make_trust_gate()
    assert gate.categories == ()
    for label in ("Sign in", "Confirm booking"):
        assert gate.evaluate(_click(label)).verdict is TrustVerdict.ALLOW
    monkeypatch.setenv("OPERON_TRUST_CATEGORIES", "on")
    assert {"login", "irreversible_submit"} <= set(make_trust_gate().categories)
    monkeypatch.setenv("OPERON_TRUST_CATEGORY_LIST", "login")
    assert make_trust_gate().categories == ("login",)


def _ctx(run_id: str):
    return SimpleNamespace(run_id=run_id, step_index=3, record=SimpleNamespace(words_only_streak=2), override_text=None, override_sent=False)


def _loop_with_hint_recorder():
    from operon.agent.loop import AgentLoop

    given: list[tuple[list[str], str]] = []
    loop = SimpleNamespace(
        perception_service=SimpleNamespace(add_advisory_hints=lambda hints, source="", run_id="": given.append((hints, source)))
    )
    return loop, given, AgentLoop._consume_override_hint


def test_a_message_reaches_the_model_as_its_own_source_never_as_a_correction() -> None:
    loop, given, consume = _loop_with_hint_recorder()
    control.queue_note("r1", "use the blue one")
    ctx = _ctx("r1")
    consume(loop, ctx)
    assert [source for _hints, source in given] == ["user_note"]  # not "user_override": no run is marked corrected
    assert "use the blue one" in given[0][0][0] and "USER MESSAGE" in given[0][0][0]
    assert ctx.record.words_only_streak == 0 and not ctx.override_sent
    assert control.peek_person_note("r1") is None


def test_a_message_and_a_correction_both_reach_the_model_and_the_log_holds_no_words(caplog) -> None:
    import logging

    loop, given, consume = _loop_with_hint_recorder()
    control.set_override_hint("r2", "the hand back words")
    control.queue_note("r2", "my private message")
    with caplog.at_level(logging.INFO):
        consume(loop, _ctx("r2"))
    assert sorted(source for _hints, source in given) == ["user_note", "user_override"]
    assert "my private message" not in caplog.text and "the hand back words" not in caplog.text
    assert "characters" in caplog.text


@pytest.mark.parametrize(
    ("sent", "expected"),
    [
        (
            [("message", "first"), ("correction", "second"), ("message", "third")],
            [("user_note", "first"), ("user_override", "second"), ("user_note", "third")],
        ),
        (
            [("correction", "first"), ("message", "second"), ("message", "third")],
            [("user_override", "first"), ("user_note", "second\nthird")],
        ),
        (
            [("message", "first"), ("correction", "second")],
            [("user_note", "first"), ("user_override", "second")],
        ),
    ],
)
def test_the_model_gets_messages_and_corrections_in_arrival_order(sent, expected) -> None:
    loop, given, consume = _loop_with_hint_recorder()
    say = {"message": control.queue_note, "correction": control.set_override_hint}
    for kind, words in sent:
        say[kind]("r4", words)
    consume(loop, _ctx("r4"))
    assert [source for _hints, source in given] == [source for source, _words in expected]
    for (hints, _source), (_expected_source, words) in zip(given, expected, strict=True):
        assert f"'{words}'" in hints[0]
    assert control.peek_person_note("r4") is None and control.peek_override_hint("r4") is None


def test_the_text_the_gemini_backend_sends_keeps_arrival_order() -> None:
    from operon.agent.backends.browser_computer_use import BrowserComputerUseBackend
    from operon.agent.loop import AgentLoop

    backend = BrowserComputerUseBackend.__new__(BrowserComputerUseBackend)
    backend._advisory_hints = {}
    control.queue_note("r5", "open the red one")
    control.set_override_hint("r5", "not red, green")
    control.queue_note("r5", "green is gone, take blue")
    AgentLoop._consume_override_hint(SimpleNamespace(perception_service=backend), _ctx("r5"))
    text = backend._hint_text(backend._take_hints(SimpleNamespace(run_id="r5")))
    assert text.index("open the red one") < text.index("not red, green") < text.index("green is gone, take blue")


async def test_the_openai_native_backend_keeps_the_held_action_when_only_a_message_arrives() -> None:
    from operon.agent.backends.model_adapter.openai_native import (
        OpenAIComputerUseBackend,
    )

    backend = OpenAIComputerUseBackend.__new__(OpenAIComputerUseBackend)
    backend._hints, backend._corrected = {}, set()
    backend.add_advisory_hints(["[USER MESSAGE] x"], source="user_note", run_id="run-1")
    assert "run-1" not in backend._corrected  # an approval after a message stays an approval
    backend.add_advisory_hints(["[USER OVERRIDE HINT] x"], source="user_override", run_id="run-1")
    assert "run-1" in backend._corrected


async def test_a_message_survives_a_takeover_and_hand_back(monkeypatch, tmp_path) -> None:
    loop, _ = build_loop(monkeypatch, tmp_path, [CLICK_SAVE])
    run_id = (await loop.start_run(RunTaskRequest(intent="Do the task", permission_mode="auto", max_steps=5))).run_id
    await loop.take_over(run_id)
    control.queue_note(run_id, "after you log in, pick the cheapest")
    await loop.hand_back(run_id, "I logged in")
    assert "handed it back" in (control.consume_override_hint(run_id) or "")
    assert control.consume_person_note(run_id) == "after you log in, pick the cheapest"


async def test_a_live_view_correction_keeps_a_queued_message(monkeypatch, tmp_path) -> None:
    run_id = "r3"
    control.queue_note(run_id, "keep it short")
    monkeypatch.setattr(ws_stream, "_control_loop", lambda: None)
    monkeypatch.setattr(ws_stream, "publish_event", lambda event: None)
    monkeypatch.setattr(ws_stream, "_stream", lambda: SimpleNamespace(active_run_id=run_id))
    await ws_stream._handle_control({"type": "override", "run_id": run_id, "hint": ""})  # an empty hint clears the correction only
    assert control.peek_person_note(run_id) == "keep it short"
    await ws_stream._handle_control({"type": "override", "run_id": run_id, "hint": "go left"})
    assert control.peek_override_hint(run_id) == "go left"
    assert control.peek_person_note(run_id) == "keep it short"


@pytest.mark.parametrize(
    ("label", "heading"),
    [("Sign in", "Login: approve"), ("Confirm booking", "Irreversible submit: approve"), ("Pay now", "Payment: approve")],
)
async def test_the_pause_names_a_category_in_words(monkeypatch, tmp_path, label: str, heading: str) -> None:
    click = CLICK_SAVE.model_copy(
        update={"target_context": SimpleNamespace(original_target=SimpleNamespace(primary_name=label))}
    )
    gate = TrustGate(enabled=True, categories=tuple(RISK_CATEGORIES))
    loop, _ = build_loop(monkeypatch, tmp_path, [click], gate=gate)
    run_id = (await loop.start_run(RunTaskRequest(intent="Do the task", max_steps=5))).run_id
    await loop.step_run(StepRequest(run_id=run_id))
    assert (await loop.run_store.get_run(run_id)).pause_reason.startswith(heading)
