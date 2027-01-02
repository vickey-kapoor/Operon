"""KAN-551: the trust gate judges Gemini's per-call ``intent``, read through the real path
(``normalize_computer_use_actions`` -> ``build_policy_decision`` -> ``AgentLoop._pre_execution_gate_text``),
with the shipped defaults."""

from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

from operon.agent.actions.translation import (
    build_policy_decision,
    normalize_computer_use_actions,
)
from operon.agent.loop import AgentLoop
from operon.agent.policy.trust_gate import RISK_CATEGORIES, match_reason_category

ALL = tuple(RISK_CATEGORIES)
EVALS = Path(__file__).resolve().parents[3] / "evals"


@pytest.fixture(autouse=True)
def _shipped_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "OPERON_TRUST_GATE", "OPERON_TRUST_CONFIRM", "OPERON_TRUST_DENY", "OPERON_TRUST_ALLOW_DOMAINS",
        "OPERON_TRUST_CATEGORIES", "OPERON_TRUST_CATEGORY_LIST", "OPERON_CLICK_TEXT", "OPERON_BENCHMARK",
        "OPERON_ENVIRONMENT", "OPERON_PERMISSION_MODE",
    ):
        monkeypatch.delenv(name, raising=False)


def _click(intent: object = None, **args: object) -> dict:
    said = {} if intent is None else {"intent": intent}
    return {"name": "click", "args": {"x": 5, "y": 5, **said, **args}}


def _type(intent: str) -> dict:
    return {"name": "type", "args": {"text": "delete", "intent": intent}}


def _decision(calls: list[dict], rationale: str = ""):
    intents: list[str] = []
    action = normalize_computer_use_actions(calls, screen_width=1000, screen_height=1000, intents=intents)
    return build_policy_decision({"action": action, "rationale": rationale, "call_intents": intents})


def _pause(calls: list[dict], rationale: str = "", **gate_args: object) -> str | None:
    loop = AgentLoop(
        capture_service=Mock(), perception_service=Mock(), run_store=Mock(root_dir="/tmp"), policy_service=Mock(),
        executor=Mock(), verifier_service=Mock(), recovery_manager=Mock(),
    )
    return loop._pre_execution_gate_text(_decision(calls, rationale), intent="x", run_id="r", **gate_args)


@pytest.mark.parametrize(
    ("intent", "heading"),
    [
        ("Click the Pay now button", "Payment"),
        ("Click the Send button", "Send"),
        ("Click Send", "Send"),
        ("Click Delete all", "Delete"),
        ("Click the Delete all button", "Delete"),
        ("Click the red Delete account button", "Delete"),
        ("Tap Submit to send the form", "Send"),
        ("Click the Revoke button", "Account"),
        ("Click the Allow button", "Install"),
        ("Click the Sign in button", "Login"),
        ("Click Confirm", "Irreversible submit"),
        ("Do not click Cancel, click the Send button", "Send"),
        ("Click the button labeled Delete all", "Delete"),
        ("Click the button that says Send", "Send"),
        ("Click the Delete menu item", "Delete"),
        ("Click the DELETE ALL menu item", "Delete"),
        ("Click the Remove menu entry", "Delete"),
    ],
)
def test_the_intent_alone_pauses_each_category(intent: str, heading: str) -> None:
    text = _pause([_click(intent)])
    assert text is not None, intent
    assert text.lower().startswith(heading.split()[0].lower()), text


def _gemini_intents() -> list[str]:
    found: set[str] = set()

    def walk(node: object) -> None:
        if isinstance(node, dict):
            args = node.get("args")
            if isinstance(args, dict) and isinstance(args.get("intent"), str):
                found.add(args["intent"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    for path in EVALS.rglob("*.json"):
        walk(json.loads(path.read_text(encoding="utf-8")))
    return sorted(found)


# The one saved click where asking is right (KAN-666): it confirms a privacy setting, and in that same
# step Gemini itself asked for a person's yes (`osw_030eeff7`). A false alarm never goes here: fix the gate.
RIGHT_TO_ASK = {"Click Confirm button on the Do Not Track popup.": ("irreversible_submit", "confirm")}


def test_no_intent_recorded_under_evals_asks() -> None:
    intents = _gemini_intents()
    assert len(intents) > 10  # the walk found the recordings
    asked = {text: found for text in intents if (found := match_reason_category(text, ALL))[0]}
    assert asked == RIGHT_TO_ASK


@pytest.mark.parametrize(
    "intent",
    [
        "Click the post title to open it",
        "Click the first post",
        "Click the email link in the post",
        "Click the Resend code button",
        "Click the Payments history button",
        "Click the search button to find the post",
        "Click the Don't allow button",
        "Click the Don\u2019t Allow button",
        "Click the Cancel payment button",
        "Do not send button",
        "Click the button labeled Don't allow",
        "Click the button labeled Cancel payment",
        "Click the link labeled Send",
        "Click the Send item",
        "Click the Cancel delete button",
        "I'll click the Send us feedback link at the bottom",
        "Click Send us feedback link",
        "Click Send link",
        "Click the post title, then the back button",
        "Scroll the post to reveal the reply button",
        # One rule each: "then", the end of a sentence, and more than five words.
        "Scroll to post then tap reply button",
        "Open post. Click reply button",
        "Scroll post title to go back home button",
    ],
)
def test_an_ordinary_intent_does_not_pause(intent: str) -> None:
    assert _pause([_click(intent)]) is None


def test_place_order_pauses_with_categories_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPERON_TRUST_CATEGORIES", "off")
    assert _pause([_click("Click the Send button")]) is None
    assert _pause([_click("Click the 'Place order' button")]) is not None


def test_each_action_of_a_batch_is_judged_by_its_own_intent() -> None:
    # A hover is not judged; its words must not be lent to the click after it.
    hover = {"name": "move", "args": {"x": 700, "y": 5, "intent": "Hover over the Send button"}}
    assert _pause([hover, _click("Click the search field")]) is None
    search, send = _click("Click the search button"), _click("Click the Send button", x=900)
    for calls in ([send, search], [search, send]):
        text = _pause(calls)
        assert text is not None and text.startswith("Send: approve click at (900, 5)"), text


def test_a_key_press_is_not_judged_by_the_click_before_it() -> None:
    enter = {"name": "press_key", "args": {"key": "enter", "intent": "Press Enter to search"}}
    calls = [_click("Click the search box"), {"name": "wait", "args": {}}, enter]
    assert _decision(calls).call_intents == ("Click the search box", "", "Press Enter to search")
    assert _pause(calls) is None


def test_intents_stay_aligned_with_the_actions() -> None:
    merged = _decision([_click("Click the box"), _type("Type the word"), _click("Click Go")])
    assert merged.call_intents == ("Click the box", "Click Go")  # a TYPE keeps only its click's words
    assert _decision([_type("Click the Send button")]).call_intents == ("",)
    assert len(merged.action.actions) == 2
    assert _decision([_click(7)]).call_intents == ("",)
    held = [{"name": "key_down", "args": {"key": "Control"}}, {"name": "middle_click", "args": {"intent": "Skipped"}},
            _click("Never run")]
    skipped = _decision(held)
    assert skipped.call_intents == ("", "Skipped") and len(skipped.action.actions) == 2
    asked = _click("Click Delete all", safety_decision={"decision": "require_confirmation"})
    assert _decision([_click("Click the box"), asked]).call_intents == ("Click Delete all",)


def test_when_the_counts_differ_every_action_gets_all_the_words() -> None:
    decision = _decision([_click("Click the box"), _click("Click the list")])
    # Three sets of words for two actions, the risky one last: paired off in order, it would be dropped.
    uneven = decision.model_copy(update={"call_intents": ("Click the box", "Click the list", "Click Delete all")})
    loop = AgentLoop(
        capture_service=Mock(), perception_service=Mock(), run_store=Mock(root_dir="/tmp"), policy_service=Mock(),
        executor=Mock(), verifier_service=Mock(), recovery_manager=Mock(),
    )
    text = loop._pre_execution_gate_text(uneven, intent="x", run_id="r")
    assert text is not None and text.startswith("Delete:")


@pytest.mark.parametrize("before", [[], [_click("Click the list")]], ids=["alone", "in a batch"])
def test_a_click_merged_into_its_typing_is_still_judged(monkeypatch: pytest.MonkeyPatch, before: list[dict]) -> None:
    text = _pause([*before, _click("Click the Delete all button"), _type("Type DELETE")])
    assert text is not None and text.startswith("Delete:") and "type" in text
    # The type's words and the typed text say nothing about what is pressed.
    assert _pause([*before, _click("Click the search box"), _type("Type 'delete' in the search box")]) is None
    monkeypatch.setenv("OPERON_TRUST_CATEGORIES", "off")
    text = _pause([*before, _click("Click the 'Place order' button"), _type("Type the code")])
    assert text is not None and "place order" in text


def test_a_merged_click_is_judged_by_its_own_words_not_the_turns_text() -> None:
    assert _pause([_click("Click the search box"), _type("x")], "Click the Delete all button") is None


def test_auto_mode_lists_the_merged_click_for_the_intent_check() -> None:
    confirmed: list = []
    calls = [_click("Click the Delete all button"), _type("Type DELETE")]
    assert _pause(calls, permission_mode="auto", auto_confirmed=confirmed) is None
    assert [leaf.action_type.value for leaf in confirmed] == ["type"]


def test_the_intents_are_never_saved_in_a_decision() -> None:
    decision = _decision([_click("Click the Send button")])
    assert "call_intents" not in decision.model_dump(mode="json")
    assert "Send button" not in decision.model_dump_json()


def test_a_long_hostile_reason_is_judged_quickly() -> None:
    started = time.process_time()
    for reason in (
        "click the " * 8_000 + " button",
        "a button " * 8_000,
        "button labeled " * 8_000,
        "delete menu item " * 4_000,
        "click send us " * 4_000,
        "click delete from a " * 4_000,
        "click the button to the " * 4_000,
        "click the " + "red " * 20_000,
        "click the menu item " * 4_000,
        "trash " * 20_000,
        "click small red " * 8_000,
        "click the row of files " * 4_000 + "trash icon",
        "click the button at 1, 2 " * 4_000,
        "click " * 8_000,
        "don't " * 8_000 + "allow button",
        "click\n" * 4_000,
        "a" + "_" * 40_000 + "a",
        "x" * 200_000 + " button",
        "click " + "y" * 200_000,
    ):
        match_reason_category(reason, ALL)
    assert time.process_time() - started < 15.0
