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
from operon.models.common import RunStatus, StepRequest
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
        assert control.peek_override_hint(run_id) == "use the blue one"
        await client.post(f"/app/api/runs/{run_id}/message", json={"note": "and be quick"})
        assert control.consume_override_hint(run_id) == "use the blue one\nand be quick"  # in order, one-shot
        assert control.peek_override_hint(run_id) is None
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
    assert control.peek_override_hint(run_id) is None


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
        assert control.peek_override_hint(run_id) == "keep it cheap"  # put back (KAN-308)
        monkeypatch.undo()
        _use(monkeypatch, loop)
        monkeypatch.setattr(tasks, "schedule_auto_run", lambda *_a, **_k: None)
        accepted = await client.post(f"/app/api/runs/{run_id}/decline", json={"note": "not that one"})
        assert accepted.status_code == 200
    hint = control.consume_override_hint(run_id)
    assert "not that one" in hint and "keep it cheap" in hint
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
