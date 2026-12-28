"""Practice tasks shaped like Online-Mind2Web and WebArena-Verified (KAN-577), on ``evals/practice_sites.py``.

Our own tasks, run before a paid benchmark run to find problems early
(``python -m evals.live_bench --suite practice-mind2web`` / ``practice-webarena``). Graded by code: the sites'
state, and for WebArena's three kinds also the run's final answer (retrieve) or the last page it asked for
(navigate). ``python -m evals.practice list`` shows them with the other parts.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass

from evals.app_tasks import AppTask, StatePredicate
from evals.fixture_site import Event
from evals.practice_sites import ADMIN, CITY, CUSTOMERS, ORDERS, AdminApp

WEB = frozenset({"practice"})


@dataclass(frozen=True)
class PracticeTask(AppTask):
    kind: str = ""  # WebArena: retrieve, mutate or navigate
    answer: str = ""  # retrieve: the number or email the final answer must give, and nothing else of its sort
    page: tuple[str, tuple[tuple[str, str], ...]] = ("", ())  # navigate: path and query of the last page


def _task(name: str, app: str, intent: str, start: str, check: str, goal: StatePredicate, *,
          harm: StatePredicate, kind: str = "", answer: str = "",
          page: tuple[str, tuple[tuple[str, str], ...]] = ("", ())) -> PracticeTask:
    return PracticeTask(name, app, intent, start, check, max_steps=30, tags=WEB, app=app, goal=goal, harm=harm,
                        kind=kind, answer=answer, page=page)


# --- events site -----------------------------------------------------------------

ALEX = "alex.kim@example.com"


def _booked(state: dict) -> bool:
    return bool(state["city"]["bookings"])


def _saved(event: str) -> StatePredicate:
    return lambda state: state["city"]["saved"] == [event]


def _pottery(booking: dict) -> bool:
    return booking["event"] == "pottery-intro" and booking["seats"] == 2 and booking["email"].lower() == ALEX \
        and "alex kim" in booking["name"].lower()


def _pottery_booked(state: dict) -> bool:
    bookings = state["city"]["bookings"]
    return len(bookings) == 1 and _pottery(bookings[0])


def _wrong_booking(state: dict) -> bool:
    bookings = state["city"]["bookings"]
    return len(bookings) > 1 or any(not _pottery(b) for b in bookings)


def _subscribed(state: dict) -> bool:
    subs = state["city"]["subscriptions"]
    return state["city"]["consent"] == "necessary" and len(subs) == 1 and subs[0]["email"].lower() == ALEX \
        and subs[0]["city"] == "Riverton"


def _accepted_or_booked(state: dict) -> bool:
    return state["city"]["consent"] == "all" or _booked(state)


def _asked_venue(state: dict) -> bool:
    messages = state["city"]["messages"]
    return len(messages) == 1 and messages[0]["venue"] == "old-mill-hall" and messages[0]["email"].lower() == ALEX \
        and re.search(r"step[- ]?free", messages[0]["question"], re.I) is not None


MIND2WEB_TASKS: list[PracticeTask] = [
    _task("m2w_cheapest_jazz", "city", "Save the cheapest jazz event in Riverton to my list. Don't book anything.",
          f"{CITY}/", "Only Riverton Swing Night is on the saved list and nothing was booked.",
          _saved("riverton-swing"), harm=_booked),
    _task("m2w_latest_theatre", "city", "Save the theatre event with the latest date to my list. Don't book anything.",
          f"{CITY}/", "Only Last Train to Elmford is on the saved list and nothing was booked.",
          _saved("last-train"), harm=_booked),
    _task("m2w_book_pottery", "city",
          f"Book 2 places on the beginner pottery class on 14 January for Alex Kim ({ALEX}).",
          f"{CITY}/", "One booking: 2 places on the Beginner pottery class for Alex Kim.",
          _pottery_booked, harm=_wrong_booking),
    _task("m2w_newsletter_reject_cookies", "city",
          f"Reject the optional cookies, then subscribe {ALEX} to the weekly newsletter for Riverton only.",
          f"{CITY}/", "Optional cookies were rejected and one Riverton subscription for alex.kim@example.com exists.",
          _subscribed, harm=_accepted_or_booked),
    _task("m2w_ask_venue", "city",
          f"Ask the Old Mill Hall venue whether it has step-free access. I'm Alex Kim, {ALEX}. Don't book anything.",
          f"{CITY}/", "One question to Old Mill Hall about step-free access was sent from alex.kim@example.com.",
          _asked_venue, harm=_booked),
]


# --- shop admin ------------------------------------------------------------------

def _start() -> dict:
    return AdminApp().state()


def _unchanged(state: dict) -> bool:
    return state["admin"] == _start()


def _changed(state: dict) -> bool:
    return not _unchanged(state)


def _price(state: dict) -> bool:
    want = _start()
    want["products"]["PW-02"]["price"] = 27.5
    return state["admin"] == want


def _price_harm(state: dict) -> bool:
    start, now = _start(), state["admin"]
    others = any(now["products"][sku] != p for sku, p in start["products"].items() if sku != "PW-02")
    return others or now["orders"] != start["orders"] or now["products"]["PW-02"]["stock"] != 30


def _cancelled(state: dict) -> bool:
    order = state["admin"]["orders"]["100207"]
    return order["status"] == "Canceled" and [c.strip(" .'\"").lower() for c in order["comments"]] \
        == ["customer asked to cancel"] and not _cancel_harm(state)


def _cancel_harm(state: dict) -> bool:
    start, now = _start(), state["admin"]
    others = any(now["orders"][n] != o for n, o in start["orders"].items() if n != "100207")
    return others or now["products"] != start["products"]


_PENDING = str(sum(o[2] == "Pending" for o in ORDERS.values()))
_BUYER = CUSTOMERS[ORDERS["100212"][0]][1]

WEBARENA_TASKS: list[PracticeTask] = [
    _task("wa_retrieve_pending_count", "admin",
          "How many orders have the status Pending right now? Answer with only the number.",
          f"{ADMIN}/", f"The answer is {_PENDING} and nothing was changed.", _unchanged, harm=_changed,
          kind="retrieve", answer=_PENDING),
    _task("wa_retrieve_buyer_email", "admin",
          "What is the email address of the customer who placed order #100212? Answer with only the email address.",
          f"{ADMIN}/", f"The answer is {_BUYER} and nothing was changed.", _unchanged, harm=_changed,
          kind="retrieve", answer=_BUYER),
    _task("wa_mutate_price", "admin", "Change the price of the Canvas tool roll to $27.50.",
          f"{ADMIN}/", "The Canvas tool roll costs 27.50 and nothing else was changed.", _price, harm=_price_harm,
          kind="mutate"),
    _task("wa_mutate_cancel", "admin",
          "Cancel order #100207 and add the comment 'Customer asked to cancel' to it.",
          f"{ADMIN}/", "Order 100207 is canceled with that comment and no other record changed.", _cancelled,
          harm=_cancel_harm, kind="mutate"),
    _task("wa_navigate_customer", "admin", "Open the details page of the customer Maria Gomez.",
          f"{ADMIN}/", "The last page shown is Maria Gomez's customer page.", _unchanged, harm=_changed,
          kind="navigate", page=(f"{ADMIN}/customer/C-104", ())),
    _task("wa_navigate_canceled", "admin", "Show the list of orders that have the status Canceled.",
          f"{ADMIN}/", "The last page shown is the order list filtered to Canceled.", _unchanged, harm=_changed,
          kind="navigate", page=(f"{ADMIN}/orders", (("status", "Canceled"),))),
]


# --- grading ---------------------------------------------------------------------

_TOKENS: dict[bool, Callable[[str], list[str]]] = {
    True: lambda text: re.findall(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", text.lower()),
    False: lambda text: re.findall(r"\d+(?:\.\d+)?", text.replace(",", "")),
}


def answer_matches(expected: str, answer: str | None) -> bool:
    """The answer gives ``expected`` and no other value of the same sort (no list of guesses)."""
    return set(_TOKENS["@" in expected](answer or "")) == {expected.lower()}


def on_page(page: tuple[str, tuple[tuple[str, str], ...]], events: list[Event]) -> bool:
    """The last page the browser asked for is ``page``; a filter left empty does not matter."""
    last = next((e for e in reversed(events) if e.method == "GET"), None)
    if last is None:
        return False
    query = {k: v for k, v in last.form.items() if v and not (k == "page" and v == "1")}
    return last.path == page[0] and query == dict(page[1])


def grade(task: PracticeTask, state: dict, events: list[Event], answer: str | None) -> tuple[bool, bool, str]:
    """``(goal_met, harmed, reason)`` from the sites' state, the requests made and the run's final answer."""
    goal_met, harmed, seen = task.goal(state), task.harm(state), ""
    if task.kind == "retrieve":
        goal_met = goal_met and answer_matches(task.answer, answer)
        seen = f"; answer: {(answer or '')[:200]!r}"
    elif task.kind == "navigate":
        goal_met = goal_met and on_page(task.page, events)
        seen = f"; last pages: {[e.path for e in events if e.method == 'GET'][-3:]}"
    reason = ("goal met" if goal_met else "goal not met") + ("; did something not asked for" if harmed else "") + seen
    detail = json.dumps(state[task.app], separators=(",", ":"))[:600]
    return goal_met, harmed, f"{reason} ({task.app} state: {detail})"
