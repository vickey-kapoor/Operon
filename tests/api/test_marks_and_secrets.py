"""KAN-634: taking the markdown marks off the model's words must not put a stored secret back together."""

from __future__ import annotations

import json

import pytest

from operon import cli
from operon.api import frontdoor
from operon.api.answer_text import plain_answer, safe_to_unmark, shown_answer
from operon.api.plan_view import plan_field
from operon.core import vault
from operon.models.common import RunStatus
from operon.models.policy import ActionType, AgentAction
from operon.models.state import AgentState, RunningPlan
from tests.api.test_frontdoor import _client, _start
from tests.api.test_give_up_wait_api import STOP, _make, _step
from tests.fixtures.frontdoor import CLICK_SAVE, ScriptedPolicy
from tests.fixtures.remote import client as phone
from tests.fixtures.remote import pair_device, set_up_remote

SECRET = "correct horse battery"
SHAPES = [
    "correct *horse* battery", "correct **horse** battery", "correct `horse` battery",
    "correct _horse battery_", "## correct *horse* battery", "[correct](u) *horse* battery",
    "correct horse battery",
]


@pytest.fixture(autouse=True)
def stored(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))  # not the folder all tests share
    vault.set_secret("bank", SECRET)


@pytest.mark.parametrize("words", SHAPES)
def test_neither_helper_lets_the_marks_come_off_a_secret(words) -> None:
    said = f"the box rejects {words} now"

    assert SECRET not in plain_answer(said)
    assert SECRET not in shown_answer(safe_to_unmark(said)) or safe_to_unmark(said) == said == f"the box rejects {SECRET} now"


@pytest.mark.parametrize("said", ["The **shop** is shut.", "# A title\n- `x = 1`", "no marks", ""])
def test_words_with_no_secret_stay_byte_for_byte(said) -> None:
    assert safe_to_unmark(said) == said and plain_answer(said) == shown_answer(said)


def test_the_plan_answer_is_masked_before_a_page_takes_its_marks_off() -> None:
    record = AgentState(run_id="r", intent="i", status=RunStatus.RUNNING, running_plan=RunningPlan(steps=[], answer=f"it is {SHAPES[0]}"))

    assert SECRET not in shown_answer(plan_field(record)["answer"])


def _taken_off(value) -> list[str]:
    """Every field of a reply that a page or the terminal shows without its marks."""
    found: list[str] = []
    if isinstance(value, dict):
        for key, inner in value.items():
            if key in ("answer", "final_answer", "final_message", "reason", "text", "detail") and isinstance(inner, str):
                found.append(shown_answer(inner))
            found += _taken_off(inner)
    elif isinstance(value, list):
        for inner in value:
            found += _taken_off(inner)
    return found


@pytest.mark.parametrize("gives_up", [True, False], ids=["gave-up", "answered"])
@pytest.mark.parametrize("words", SHAPES[:5])
async def test_no_view_of_a_run_shows_the_secret(monkeypatch, tmp_path, words, gives_up) -> None:
    monkeypatch.setenv("OPERON_WAIT_BEFORE_GIVING_UP", "on")
    said = f"the box rejects {words} now"
    monkeypatch.setattr("tests.api.test_give_up_wait_api.WHY", said)
    set_up_remote(monkeypatch, tmp_path)
    actions = [CLICK_SAVE, STOP if gives_up else AgentAction(action_type=ActionType.STOP, text=said)]
    async with _client() as client:
        loop, _ = _make(monkeypatch, tmp_path, actions)
        if not gives_up:
            loop.policy_service = ScriptedPolicy(actions)
        run_id = (await _start(client))["run_id"]
        await _step(loop, run_id, 2)
        status = (await client.get(f"/app/api/runs/{run_id}")).json()
        if gives_up:
            assert status["waiting"]["kind"] == "gave_up"
            await client.post(f"/app/api/runs/{run_id}/end", json={})
        ended = (await client.get(f"/app/api/runs/{run_id}")).json()
        report = (await client.get(f"/app/api/runs/{run_id}/report")).json()
    async with phone(pair_device()) as c:
        on_phone = [(await c.get(f"/remote/api/runs/{run_id}{tail}")).json() for tail in ("", "/report")]

    for reply in (status, ended, report, *on_phone):
        assert SECRET not in json.dumps(_taken_off(reply)), reply
    assert SECRET not in frontdoor.format_report(report)
    lines: list[str] = []

    class Client:
        async def start(self, payload):
            return {**ended, "done": True}

        async def status(self, run_id):
            return ended

        async def report(self, run_id):
            return report

        def format_report(self, report):
            return frontdoor.format_report(report)

    await cli.drive(Client(), {"intent": "x"}, ask=lambda _: "end", out=lines.append, interactive=False, poll_s=0.01)
    assert lines and SECRET not in "\n".join(lines)
