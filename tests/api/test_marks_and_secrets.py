"""KAN-634: taking the markdown marks off the model's words must not put a stored secret back together."""

from __future__ import annotations

import json
import random

import pytest

from operon import cli
from operon.agent.backends.browser_computer_use import BrowserComputerUseBackend
from operon.agent.backends.model_adapter.backend import _stop
from operon.agent.failure_cause import note_failure
from operon.agent.running_plan import cut_keeping_plan
from operon.agent.subtask_planner import _clean as _planner_clean
from operon.api import frontdoor
from operon.api.plan_view import plan_field
from operon.core import vault
from operon.core.answer_text import plain_answer, safe_cut, safe_to_unmark, shown_answer
from operon.core.secret_text import (
    cut_without_fragment,
    mask_for_api,
    mask_then_cut,
    register_typed_secret,
    saved_text,
)
from operon.models.common import RunFailureCause, RunStatus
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


NESTED = [
    "it rejects correct *horse* battery and correct `*horse*` battery",
    "correct `*horse*` battery", "correct ``**horse**`` battery", "correct *`_horse battery_`*",
]
_MARK_PAIRS = ["", "", "*", "**", "_", "`", "``", "***"]


def _wrapped(rng: random.Random, word: str) -> str:
    for _ in range(rng.choice([0, 1, 1, 2, 3])):
        mark = rng.choice(_MARK_PAIRS)
        word = f"{mark}{word}{mark}"
    return word


def _generated(seed: int = 634, count: int = 1500):
    rng = random.Random(seed)
    for _ in range(count):
        copies = [" ".join(_wrapped(rng, word) for word in SECRET.split()) for _ in range(rng.choice([1, 2, 3]))]
        start = rng.choice(["", "# ", "- ", "```\n"])
        yield start + rng.choice([" and ", "\n", ", ", " * "]).join(copies) + rng.choice(["", " now", " *x*", "\n```"])


def test_every_result_is_clean_and_stays_clean_however_often_the_marks_come_off() -> None:
    for text in [*NESTED, *_generated()]:
        # safe_to_unmark leaves a text alone when the marks change nothing, so its caller masks it as before.
        for result in (plain_answer(text), mask_for_api(safe_to_unmark(text)), safe_to_unmark(mask_for_api(text))):
            once = shown_answer(result)
            assert mask_for_api(once) == once, (text, result)  # the property the page relies on
            for _ in range(4):
                assert SECRET not in once, (text, result)
                once = shown_answer(once)


@pytest.mark.parametrize("marked", ["correct *horse* battery", "correct `*horse*` battery", "**correct** horse battery"])
@pytest.mark.parametrize("cut", [mask_then_cut, cut_without_fragment])
def test_no_cut_leaves_part_of_a_marked_secret(marked, cut) -> None:
    limit = 120
    for offset in range(limit - len(marked) - 2, limit + 3):
        text = f"{'a' * max(offset - 1, 0)} {marked} is wrong {'and more ' * 30}"
        shown = safe_cut(text, limit, cut)
        for _ in range(3):
            shown = shown_answer(shown)
            assert "correct horse" not in shown, (offset, shown)


def test_a_cut_of_words_with_no_secret_is_todays() -> None:
    text = "the **shop** is `shut` " * 40

    assert safe_cut(text, 100) == mask_then_cut(text, 100) and safe_cut("**x**", 100) == "**x**"


@pytest.mark.parametrize("marked", [
    "correct *horse* battery", "correct `*horse*` battery", "purple *monkey* dishwasher"])
async def test_a_reason_cut_across_the_secret_shows_no_part_of_it(monkeypatch, tmp_path, marked) -> None:
    """The run saves 500 characters of a give-up's reason: the secret at every place across that cut."""
    monkeypatch.setenv("OPERON_WAIT_BEFORE_GIVING_UP", "on")
    set_up_remote(monkeypatch, tmp_path)
    register_typed_secret(TYPED)
    part = marked.split()[0] + " " + marked.split()[1].strip("*`")[:4]
    async with _client() as client, phone(pair_device()) as c:
        for before in range(500 - len(marked) - 1, 501):
            monkeypatch.setattr("tests.api.test_give_up_wait_api.WHY", f"{'a' * (before - 17)} {marked} is wrong and more")
            loop, _ = _make(monkeypatch, tmp_path / str(before))
            run_id = (await _start(client))["run_id"]
            await _step(loop, run_id, 2)
            waiting = (await client.get(f"/app/api/runs/{run_id}")).json()
            on_phone = (await c.get(f"/remote/api/runs/{run_id}")).json()
            assert waiting["waiting"]["kind"] == "gave_up"
            await client.post(f"/app/api/runs/{run_id}/end", json={})
            report = (await client.get(f"/app/api/runs/{run_id}/report")).json()
            for reply in (waiting, on_phone, report):
                assert part not in json.dumps([_taken_off(reply), reply.get("state_note")]), (before, reply)
            assert part not in shown_answer(frontdoor.format_report(report)), before


def _across(limit: int) -> str:
    """Words whose marked secret lies across a cut at ``limit``."""
    return f"{'a' * (limit - 20)} correct *horse* battery is wrong {'and more ' * 9}"


SAVED_CUTS = {
    "a stop's rationale": (lambda text: _stop(text, None).rationale, 2000),
    "a words-only reply": (lambda text: BrowserComputerUseBackend._words_of(
        {"raw_candidate": {"text_parts": [text]}}), 2000),
    "the planner's words": (lambda text: _planner_clean(text, 500), 500),
    "a text-format reply": (lambda text: cut_keeping_plan(text, 500), 500),
    "the run's saved error": (lambda text: _saved_failure(text), 500),
}


def _saved_failure(text: str) -> str:
    state = AgentState(run_id="r", intent="i", status=RunStatus.FAILED)
    note_failure(state, cause=RunFailureCause.MODEL_GAVE_UP, detail=text)
    return state.failure_detail


@pytest.mark.parametrize("site", SAVED_CUTS)
def test_every_saved_cut_of_the_models_words_is_made_safe_first(site) -> None:
    saved, limit = SAVED_CUTS[site]

    assert "correct horse" not in shown_answer(saved(_across(limit)))


@pytest.mark.parametrize("depth", [6, 40])
def test_marks_nested_past_every_pass_are_all_taken_off(depth) -> None:
    opened, closed = " ".join("*_"[i % 2] for i in range(depth)).replace(" ", ""), ""
    closed = opened[::-1]
    said = f"it is correct {opened}horse{closed} battery"

    result = mask_for_api(safe_to_unmark(said))
    for _ in range(depth + 2):
        assert SECRET not in result
        result = shown_answer(result)


def test_a_huge_reply_with_a_secret_past_the_cut_is_cut_as_today() -> None:
    text = "word " * 2000 + "correct *horse* battery " + "word " * 2000

    assert safe_cut(text, 500) == mask_then_cut(text, 500)


TYPED = "purple monkey dishwasher"
FROM_A_SETTING = "violet otter lampshade"
KINDS = {"stored": SECRET, "typed": TYPED, "setting": FROM_A_SETTING}
PEOPLE_ONLY = {
    "what Operon said": lambda text: safe_cut(saved_text(text), 500, mask=saved_text),
    "the run's saved error": lambda text: _saved_failure(text),
    "a words-only stop": lambda text: safe_cut(text, 200, mask=saved_text),
}
_LIMITS = {"what Operon said": 500, "the run's saved error": 500, "a words-only stop": 200}


@pytest.fixture
def known(monkeypatch: pytest.MonkeyPatch) -> None:
    register_typed_secret(TYPED)
    monkeypatch.setenv("ANTHROPIC_API_KEY", FROM_A_SETTING)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("site", PEOPLE_ONLY)
def test_no_cut_shown_only_to_people_leaves_part_of_any_kind_of_secret(known, kind, site) -> None:
    first, middle, last = KINDS[kind].split()
    limit = _LIMITS[site]
    for marked in (f"{first} *{middle}* {last}", f"{first} `*{middle}*` {last}"):
        for offset in range(limit - len(marked) - 2, limit + 3):
            text = f"{'a' * (offset - 1)} {marked} is wrong {'and more ' * 30}"
            shown = mask_for_api(PEOPLE_ONLY[site](text))
            for _ in range(3):
                shown = shown_answer(shown)
                assert f"{first} {middle[:4]}" not in shown, (offset, shown)


def test_a_cut_keeps_its_words_when_the_rest_is_mostly_marks() -> None:
    text = "correct *horse* battery " + "***a*** _b_ " * 400 + "tail " * 400

    shown = shown_answer(safe_cut(text, 200))
    assert shown.startswith("[secret] a ") and len(shown) >= 100


_STOP_CUTS = {
    "the reply's words": (2000, lambda text: BrowserComputerUseBackend._words_of({"raw_candidate": {"text_parts": [text]}})),
    "a stop's rationale": (2000, lambda text: _stop(text, None).rationale),
    "the planner's words": (500, lambda text: _planner_clean(text, 500)),
    "a cut beside the plan": (500, lambda text: cut_keeping_plan(text, 500)),
}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("site", _STOP_CUTS)
def test_no_cut_the_model_also_reads_leaves_half_of_any_kind_of_secret(known, kind, site) -> None:
    """A view masks a whole secret again; half of one it cannot know, so no cut may leave a half."""
    first, middle, last = KINDS[kind].split()
    limit, cut = _STOP_CUTS[site]
    for marked in (f"{first} *{middle}* {last}", f"{first} `*{middle}*` {last}"):
        for offset in range(limit - len(marked) - 2, limit + 3):
            text = f"{'a' * (offset - 1)} {marked} is wrong {'and more ' * 30}"
            shown = safe_to_unmark(mask_for_api(cut(text)))
            for _ in range(3):
                shown = shown_answer(shown)
                assert f"{first} {middle[:4]}" not in shown, (offset, shown)
