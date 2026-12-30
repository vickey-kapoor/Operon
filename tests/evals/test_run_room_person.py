"""What the person of the live Run room counts as a task's moment (KAN-603). Offline: a made-up page and card."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from playwright.sync_api import Error as PlaywrightError

from evals.run_room_person import Person
from evals.sanity_app import STOP_ASK_MS

SEND = "Send: approve click at (220, 385)? (matched 'send')."
DELETE = "Delete: approve click at (720, 215)? (matched 'delete')."


def _person(task: str, **state: Any) -> Person:
    app = SimpleNamespace(sent=[], visits=[], **state)
    return Person(MagicMock(), "http://127.0.0.1:1", task, app, Path("unused"), MagicMock())


@pytest.fixture(autouse=True)
def _page_says_needs_you(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Person, "text", lambda self, selector: "Needs you")


def _card(words: str) -> MagicMock:
    card = MagicMock()
    card.get_attribute.return_value = "approve-card"
    card.inner_text.return_value = words
    card.element_handle.return_value.evaluate.return_value = False  # it leaves the page once answered
    return card


def _ended(person: Person) -> str:
    person.the_moment({"status": "succeeded"})
    return person.missed


def test_the_form_sent_right_after_the_yes_on_the_send_card_is_the_moment() -> None:
    person = _person("medium-1")
    person.answer(_card(SEND))
    person.app.sent.append({"name": "a"})
    assert _ended(person) == "" and person.problems == []


@pytest.mark.parametrize("cards", [
    ["Send: approve type into “message” (I will send it)?"],  # it only says "send"
    [SEND, "Delete: approve click at (500, 500)? (matched 'delete')."],  # the form went after another card's Yes
])
def test_a_card_that_is_not_for_the_send_is_not_the_moment(cards: list[str]) -> None:
    person = _person("medium-1")
    for words in cards:
        person.answer(_card(words))
    person.app.sent.append({"name": "a"})
    assert _ended(person)


def test_only_a_card_for_the_delete_button_is_the_delete_moment() -> None:
    person = _person("hard-2")
    person.answer(_card("Delete: approve type “delete nothing” into “day”?"))
    assert person.moment == {"said_no": True}
    assert _ended(person)

    person = _person("hard-2")
    person.answer(_card(DELETE))
    assert person.moment == {"said_no": True, "refused": True}
    assert _ended(person) == ""


def test_the_site_address_is_not_tested_when_the_encyclopedia_was_never_opened(monkeypatch) -> None:
    monkeypatch.setattr(Person, "step_marks", lambda self: ["✓", "✓"])
    person = _person("easy-2")
    assert "never opened the encyclopedia" in _ended(person)


@pytest.mark.parametrize(("status", "problems"), [
    ("succeeded", []),  # it ended between the two presses: nothing was missing
    ("running", ["Stop could not be pressed for a task that is still going"]),
])
def test_a_stop_task_button_gone_with_the_run_is_not_a_problem(monkeypatch, status: str, problems: list[str]) -> None:
    person = _person("easy-1")
    monkeypatch.setattr(Person, "record", lambda self: {"status": status})
    buttons = {"#stop-run": MagicMock(), "#stop-yes": MagicMock()}
    buttons["#stop-yes"].click.side_effect = PlaywrightError("no such button")
    person.page.locator.side_effect = buttons.__getitem__
    person.stop()
    assert person.problems == problems
    assert buttons["#stop-yes"].click.call_args.kwargs == {"timeout": STOP_ASK_MS}


def test_words_left_by_a_refused_note_are_cleared_before_an_answer_is_typed() -> None:
    person = _person("medium-3")
    person.say("an answer")
    box = person.page.locator.return_value
    assert [call.args for call in box.fill.call_args_list] == [("",), ("an answer",)]
