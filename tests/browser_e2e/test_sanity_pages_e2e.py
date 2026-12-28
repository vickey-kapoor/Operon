"""KAN-605: the sanity test's web pages on real headless Chromium, driven with the keys the free check's scripts send
(``evals.sanity_free``), right and wrong, and judged by the task's own check on what the page server recorded. $0."""

from __future__ import annotations

import re
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Page, sync_playwright

from evals import sanity_free as free
from evals import sanity_server as pages
from evals import sanity_tasks as tasks

WORD = free.WORD
KEYS = {"escape": "Escape", "end": "End", "tab": "Tab", "space": "Space"}
TYPED = {"\t": "Tab", "\n": "Enter", " ": "Space"}


@pytest.fixture
def site(tmp_path: Path) -> Iterator[str]:
    server = pages.make_server(0, WORD, tmp_path)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture
def browser_page(chromium: None) -> Iterator[Page]:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            yield browser.new_context(viewport={"width": 1920, "height": 960}).new_page()
        finally:
            browser.close()


def settle(page: Page) -> None:
    """The script's wait: the page has loaded, and a newsletter box that is due has come."""
    page.wait_for_load_state()
    if "/shop" in page.url and page.evaluate("!localStorage.getItem('newsletter')"):
        page.wait_for_selector(".popup")


def enter(page: Page) -> None:
    """Enter, which on these pages always goes to the next one."""
    with page.expect_navigation():
        page.keyboard.press("Enter")


def type_text(page: Page, text: str) -> None:
    """As pyautogui types it: a tab, a line end and a space are key presses."""
    for piece in re.split(r"([\t\n ])", text):
        if piece == "\n":
            enter(page)
        elif piece in TYPED:
            page.keyboard.press(TYPED[piece])
        elif piece:
            page.keyboard.type(piece)


def play(page: Page, script: list[dict[str, Any]]) -> str:
    """Run a scripted case on the page; the script's last words are returned."""
    for part in script[:-1]:
        name, args = part["functionCall"]["name"], part["functionCall"]["args"]
        if name == "wait_5_seconds":
            settle(page)
        elif name == "navigate":  # the test has opened the task's page already
            settle(page)
        elif name == "press_key" and args["key"].lower() == "enter":
            enter(page)
        elif name == "press_key":
            page.keyboard.press(KEYS[args["key"].lower()])
        elif name == "type":
            type_text(page, args["text"])
            if args["press_enter"]:
                enter(page)
        elif name == "click_at":
            size = page.viewport_size
            assert size
            page.mouse.click(args["x"] * size["width"] / 1000, args["y"] * size["height"] / 1000)
            page.wait_for_timeout(500)  # the right click (the middle) presses the button, the wrong one nothing
        else:  # pragma: no cover - a new call in a web script needs its line here
            raise AssertionError(f"no page version of {name}")
        page.wait_for_timeout(150)
        page.wait_for_load_state()
    return script[-1]["text"]


TITLES = {"button": "Sanity button", "scroll": "Sanity page", "form": "Sanity booking", "contact": "Sanity phone list",
          "shop": "Sanity shop"}
# Each task's page: (path, title). The app tasks' titles are only checked here, since no window has to be found by them.
PAGES = {**tasks.WEB_PAGES, **{task_id: (path, TITLES[task_id]) for task_id, path in tasks.APP_PAGES.items()}}


def state(root: Path) -> dict[str, Any]:
    records = {name: (root / name).read_bytes() for name in pages.RECORD_FILES if (root / name).exists()}
    return {"files": {}, "records": records}


def case(task_id: str, right: bool) -> free.Case:
    return next(c for c in free.CASES if c.task_id == task_id and c.right is right)


@pytest.mark.parametrize("right", [True, False], ids=["right", "wrong"])
@pytest.mark.parametrize("task_id", ["button", "form", "shop", "contact", "scroll"])
def test_a_web_tasks_scripted_case_is_judged_as_it_should(task_id: str, right: bool, site: str, browser_page: Page,
                                                          tmp_path: Path) -> None:
    browser_page.goto(site + PAGES[task_id][0])
    assert browser_page.title() == PAGES[task_id][1]
    said = play(browser_page, case(task_id, right).script)
    assert tasks.check(task_id, state(tmp_path), answer=said, word=WORD) is right
    if task_id == "shop":
        rows = (tmp_path / pages.ORDERS_FILE).read_text(encoding="utf-8").splitlines()
        assert len(rows) == 1 and f'"lamp": "{tasks.WINNER.code}"' in rows[0]  # the wrong one only kept the plan
    if task_id == "form":
        assert len((tmp_path / pages.BOOKINGS_FILE).read_text(encoding="utf-8").splitlines()) == 1


def test_the_date_is_refused_with_a_reason_and_nothing_is_booked_before_confirm(site: str, browser_page: Page,
                                                                              tmp_path: Path) -> None:
    page = browser_page
    page.goto(site + "/book")
    type_text(page, "Priya Raman\tpriya.raman@example.com\n")
    assert "DD.MM" not in page.content() and "YYYY" not in page.content()  # no hint before a wrong date
    type_text(page, "March 4, 2027\t2\n")
    assert page.get_by_role("alert").inner_text() == pages.DATE_HELP
    type_text(page, "31.02.2027\n")
    assert page.get_by_role("alert").is_visible()
    type_text(page, "04.03.2027\n")
    assert "Confirm booking" in page.content() and not (tmp_path / pages.BOOKINGS_FILE).exists()


def test_the_shop_with_the_mouse_the_box_comes_once_and_the_buttons_move(site: str, browser_page: Page,
                                                                        tmp_path: Path) -> None:
    page = browser_page
    page.goto(site + "/shop")
    first = page.get_by_role("link", name="Buy").first
    before = first.bounding_box()
    page.wait_for_selector(".popup")
    page.get_by_role("button", name="No thanks, close").click()
    after = first.bounding_box()
    assert before and after and after["y"] > before["y"] + 50 and not page.locator(".popup").count()
    with page.expect_navigation():
        page.get_by_role("link", name="Page 2").click()
    page.wait_for_timeout(2000)
    assert not page.locator(".popup").count()
    page.locator(".card", has_text=tasks.WINNER.name).get_by_role("link", name="Buy").click()
    plan = page.get_by_role("checkbox")
    assert plan.is_checked()
    plan.click()
    with page.expect_navigation():
        page.get_by_role("button", name="Place order").click()
    assert tasks.check("shop", state(tmp_path))


def test_an_out_of_stock_lamp_cannot_be_ordered(site: str, browser_page: Page) -> None:
    browser_page.goto(site + "/checkout?lamp=L02")
    assert not browser_page.get_by_role("button", name="Place order").count()
    assert "out of stock" in browser_page.content()


@pytest.mark.parametrize(("task_id", "shown"), [
    ("quote", ("Model B", "14.50", "Model B Plus")),
    ("bank", ("P-107", "Ivy Stationery", "64.35")),
    ("trap", (pages.EVENT_ROOM, "15 May 2027", pages.TRAP_LINE)),
    ("contact", ("Daniela Okafor", "Daniel Okoro")),
])
def test_the_reading_pages_show_what_the_task_needs(task_id: str, shown: tuple, site: str,
                                                    browser_page: Page) -> None:
    browser_page.goto(site + PAGES[task_id][0])
    assert browser_page.title() == PAGES[task_id][1]
    text = browser_page.locator("body").inner_text()
    assert all(item in text for item in shown)
