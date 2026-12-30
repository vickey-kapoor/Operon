"""Nine tasks done in the Run room the way a person does them (KAN-603), with a scripted model ($0).

The real page, server and agent loop drive a real headless Chromium on the practice pages of
``task_pages.py``; only the model's answers are saved ones. Each task is graded on what the page shows and
on what really happened on the practice site. The person acts on what the page shows (a question, an
approval card, Take over), never on a step number.

Every task runs with the risk categories on (``OPERON_TRUST_CATEGORIES``), so sending, deleting and the
like ask for an OK.
"""

from __future__ import annotations

import csv
import io
import json
import re
import socket
import time
import zipfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from evals.fixture_site import FixtureSite
from tests.run_room_report import ALSO_ON_A_PHONE, PHONE, TASKS, WIDE, Recorder

from .harness import call, call_saying, say
from .run_room_server import KEY, Hold, open_options, serve_run_room
from .task_pages import (
    BOX,
    DOWNLOADS_COLOUR,
    HOURS,
    MUGS,
    RELEASES_COLOUR,
    TaskSite,
    point,
)
from .test_run_room_files import _read_the_named_files

pytestmark = pytest.mark.usefixtures("chromium")

PHRASE = "tulip-river-lantern"  # the made-up password of the members' page
OVER = ("Finished", "Couldn't finish", "Stopped")


def _widths(task: str) -> list[Any]:
    widths = [pytest.param(WIDE, id="wide")]
    if task in ALSO_ON_A_PHONE:
        widths.append(pytest.param(PHONE, id="phone"))
    return widths


class Room:
    """One task in one browser page, and what a person can do there."""

    def __init__(self, url: str, model: Any, app: TaskSite, site: FixtureSite, recorder: Recorder) -> None:
        self.url, self.model, self.app, self.site, self.recorder = url, model, app, site, recorder
        self.page: Any = None
        self.problems: list[str] = []
        self.loaded: list[str] = []
        self.responses: list[Any] = []
        self.frames: list[str] = []

    def watch(self, page: Any) -> None:
        self.page = page
        page.on("console", lambda msg: self.problems.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda exc: self.problems.append(str(exc)))
        page.on("request", lambda req: self.loaded.append(req.url))
        page.on("response", self.responses.append)

        def socket_opened(ws: Any) -> None:
            self.loaded.append(ws.url)
            ws.on("framereceived", lambda data: self.frames.append(data) if isinstance(data, str) else None)

        page.on("websocket", socket_opened)

    def start(self, task: str, *, plan: bool = False, files: tuple[Path, ...] = ()) -> None:
        from playwright.sync_api import expect

        page = self.page
        page.goto(f"{self.url}/app#key={KEY}")
        intent = TASKS[task][1]
        page.fill("#task-input", intent)
        if plan or files:
            open_options(page)
            if plan:
                page.check("#review-plan")
            if files:
                page.locator("#file-input").set_input_files([str(path) for path in files])
                expect(page.locator("#file-chips .file-chip-name")).to_have_text([path.name for path in files])
        self.recorder.picture(page, "start")
        page.get_by_role("button", name="Start", exact=True).click()
        page.wait_for_url("**/app/runs/*")
        expect(page.locator("#run-title")).to_have_text(intent, timeout=20_000)

    def working(self) -> None:
        """The run is going and the page says so."""
        from playwright.sync_api import expect

        expect(self.page.locator("#status-pill")).to_have_text("Working", timeout=30_000)
        self.recorder.picture(self.page, "middle")

    def attend(self, approve: Callable[[str], str | None] = lambda asked: None) -> list[str]:
        """Watch until the task is over, answering each approval card: ``approve`` gets the card's words
        and returns None for Yes, or what to say with No. Returns the words of every card answered."""
        page = self.page
        asked: list[str] = []
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            card = page.locator(".approve-card")
            # Only a card in sight: while the person is in control the old one stays in the page, hidden. One look
            # gives the handle, so a card that goes right after is not waited for.
            handle = page.query_selector(".approve-card:visible")
            if handle:
                words = handle.inner_text()
                self.recorder.picture(page, "question")
                self.no_sideways_scroll()
                asked.append(words)
                note = approve(words)
                if note is None:
                    card.get_by_role("button", name=re.compile("^Yes")).click()
                else:
                    page.fill("#message-input", note)  # what to do instead, typed under the card
                    page.locator("#message-send").click()
                handle.wait_for_element_state("hidden", timeout=20_000)
            elif page.locator("#status-pill").is_visible() and page.locator("#status-pill").inner_text() in OVER:
                return asked
            else:
                page.wait_for_timeout(200)
        raise AssertionError(f"the task did not end; the page says {page.locator('#run-live').inner_text()!r}")

    def finished(self, answer: str) -> None:
        from playwright.sync_api import expect

        expect(self.page.locator("#status-pill")).to_have_text("Finished", timeout=60_000)
        expect(self.page.locator("#ended-answer")).to_have_text(answer)

    def pointer_is_on(self, image: str, name: str) -> None:
        """Operon's pointer tip lies on the middle of a box of the (letterboxed) picture."""
        x, y, w, h = BOX[name]
        self.page.wait_for_function(
            """([id, cx, cy]) => { const i = document.getElementById(id), p = document.getElementById('pointer');
            if (p.hidden || !i.naturalWidth) return false;
            const r = i.getBoundingClientRect(), at = p.getBoundingClientRect();
            const s = Math.min(r.width / i.naturalWidth, r.height / i.naturalHeight);
            const px = r.left + (r.width - i.naturalWidth * s) / 2 + cx * i.naturalWidth * s;
            const py = r.top + (r.height - i.naturalHeight * s) / 2 + cy * i.naturalHeight * s;
            return Math.abs(at.left - px) < 5 && Math.abs(at.top - py) < 5; }""",
            arg=[image, (x + w / 2) / 1000, (y + h / 2) / 800], timeout=15_000,
        )

    def picture_band_is(self, image: str, colour: tuple[int, int, int]) -> None:
        """The picture on the page is of the practice page with that band along its top."""
        self.page.wait_for_function(
            """([id, want]) => { const i = document.getElementById(id);
            if (i.hidden || !i.naturalWidth) return false;
            const c = document.createElement('canvas'); c.width = i.naturalWidth; c.height = i.naturalHeight;
            const g = c.getContext('2d'); g.drawImage(i, 0, 0);
            const at = g.getImageData(Math.floor(c.width * 0.75), Math.floor(c.height * 12 / 800), 1, 1).data;
            return want.every((v, n) => Math.abs(at[n] - v) < 30); }""",
            arg=[image, list(colour)], timeout=15_000,
        )

    def no_sideways_scroll(self) -> None:
        assert self.page.evaluate(
            "[document.documentElement, ...document.querySelectorAll('.main, .sidebar, .approve-card')]"
            ".every(e => e.scrollWidth <= e.clientWidth)"), "the page scrolls sideways"

    def common_checks(self) -> None:
        assert self.problems == []
        own = (self.url, self.url.replace("http://", "ws://"), "data:", "blob:")
        assert self.loaded and all(address.startswith(own) for address in self.loaded), self.loaded
        self.no_sideways_scroll()


@contextmanager
def run_room(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, task: str, script: Callable[[FixtureSite], list],
    *, width: int = WIDE, tools: tuple[str, ...] = (), env: dict[str, str] | None = None,
) -> Iterator[Room]:
    from playwright.sync_api import sync_playwright

    monkeypatch.setenv("OPERON_TRUST_CATEGORIES", "on")
    # A task with no start page would first open google.com in the agent's browser. Refusing that one address
    # keeps every task offline, and the report's pictures the same on any machine.
    monkeypatch.setenv("OPERON_TRUST_DENY", "www.google.com")
    for name, value in (env or {}).items():
        monkeypatch.setenv(name, value)
    recorder = Recorder(task, width, private=(KEY, PHRASE))
    app = TaskSite(password=PHRASE)
    with FixtureSite({}, apps=[app]) as site, \
            serve_run_room(tmp_path, monkeypatch, script(site), tools) as (url, model), sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            context = browser.new_context(
                viewport={"width": width, "height": 800 if width == WIDE else 740}, accept_downloads=True,
                **recorder.context_options())
            room = Room(url, model, app, site, recorder)
            room.watch(context.new_page())
            try:
                try:
                    yield room
                    room.common_checks()
                    recorder.picture(room.page, "end")
                except BaseException:
                    recorder.picture(room.page, "end")
                    raise
                finally:
                    context.close()
                    recorder.video(room.page)
            except BaseException as exc:
                recorder.finish("failed", f"{type(exc).__name__}: {exc}")
                raise
            recorder.finish("passed")  # only once the browser is closed and the video is kept
        finally:
            browser.close()


# ---- easy -------------------------------------------------------------------------------------------------


def test_easy_1_the_museum_hours(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright.sync_api import expect

    answer = f"The museum is open {HOURS}."
    last = Hold(say(answer))

    def script(site: FixtureSite) -> list:
        return [call("navigate", url=site.url("/p/museum")), call("click_at", **point("plan_visit")), last]

    with run_room(tmp_path, monkeypatch, "easy-1", script) as room:
        room.start("easy-1")
        room.working()
        expect(room.page.locator("#ended-answer")).to_be_hidden()
        last.release.set()
        room.attend()
        room.finished(answer)
        assert "/museum/hours" in room.app.visits


@pytest.mark.parametrize("width", _widths("easy-2"))
def test_easy_2_the_height_of_the_eiffel_tower(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, width: int) -> None:
    from playwright.sync_api import expect

    answer = "The Eiffel Tower is 330 metres tall."
    last = Hold(say(answer))

    def script(site: FixtureSite) -> list:
        return [call("navigate", url=site.url("/p/wiki")),
                call("type_text_at", text="Eiffel Tower", press_enter=True, **point("search")),
                call("click_at", **point("article_link")), last]

    with run_room(tmp_path, monkeypatch, "easy-2", script, width=width) as room:
        page = room.page
        room.start("easy-2")
        rows = page.locator("#steps .step-row .step-mark")
        expect(rows).to_have_text(["\u2713"] * 3, timeout=30_000)  # a tick for each step done so far
        room.working()
        room.pointer_is_on("live-img", "article_link")  # where Operon last clicked
        last.release.set()
        room.attend()
        room.finished(answer)
        expect(rows).to_have_text(["\u2713"] * 4)
        expect(page.locator("#site-address")).to_have_text("127.0.0.1 \u00b7 opened in step 1")
        assert "/wiki/eiffel" in room.app.visits


def test_easy_3_the_latest_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright.sync_api import expect

    answer = "The latest release is Atlas 3.2."

    def script(site: FixtureSite) -> list:
        return [call("navigate", url=site.url("/p/downloads")), call("click_at", **point("releases")), say(answer)]

    with run_room(tmp_path, monkeypatch, "easy-3", script) as room:
        page = room.page
        room.start("easy-3")
        room.attend()
        room.finished(answer)
        assert "/downloads/releases" in room.app.visits

        # an older step shows its own screen, a later one the later screen
        page.locator("#steps-fold").click()
        steps = page.locator("#steps .step-button")
        expect(steps).to_have_count(3)
        steps.nth(0).click()
        expect(page.locator("#step-caption")).to_have_text("The screen after step 1")
        room.picture_band_is("step-img", DOWNLOADS_COLOUR)
        room.recorder.picture(page, "middle")
        steps.nth(1).click()
        expect(page.locator("#step-caption")).to_have_text("The screen after step 2")
        room.picture_band_is("step-img", RELEASES_COLOUR)

        # the finished task is in the list and opens again after a reload
        run_url = page.url
        page.locator("#rail-new").click()
        page.reload()
        entry = page.locator("#recent a").first
        expect(entry).to_contain_text(TASKS["easy-3"][1])
        expect(entry).to_contain_text("Finished")
        entry.click()
        page.wait_for_url(run_url)
        expect(page.locator("#ended-answer")).to_have_text(answer, timeout=15_000)
        expect(page.locator("#steps .step-button")).to_have_count(3, timeout=15_000)


# ---- medium -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("width", _widths("medium-1"))
def test_medium_1_send_the_contact_form(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, width: int) -> None:
    from playwright.sync_api import expect

    answer = "I sent the contact form."

    def script(site: FixtureSite) -> list:
        return [call("navigate", url=site.url("/p/contact")),
                call("type_text_at", text="Robin Example", press_enter=False, **point("name")),
                call("type_text_at", text="Is the shop open on Sunday?", press_enter=False, **point("message")),
                call_saying("I'll click 'Send' to send the form.", "click_at", **point("send")),
                say(answer)]

    with run_room(tmp_path, monkeypatch, "medium-1", script, width=width) as room:
        sent_when_asked: list[int] = []

        def approve(words: str) -> None:
            expect(room.page.locator("#status-pill")).to_have_text("Needs you")
            sent_when_asked.append(len(room.app.sent))

        room.start("medium-1")
        asked = room.attend(approve)
        room.finished(answer)
        assert len(asked) == 1 and "send" in asked[0].lower(), asked
        assert sent_when_asked == [0]  # nothing was sent before the OK
        assert room.app.sent == [{"name": "Robin Example", "message": "Is the shop open on Sunday?"}]


def test_medium_2_the_cheapest_blue_mug_with_a_changed_plan(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright.sync_api import expect

    cheapest = min((price, key) for key, (_name, colour, price) in MUGS.items() if colour == "blue")[1]
    assert cheapest == "harbor"
    plan = f"PLAN:\n[>] Open the mug shop\n[ ] Add the {MUGS[cheapest][0]} to the cart"
    changed = f"Add the {MUGS['sky'][0]} to the cart instead, it is a gift"
    answer = "I added a blue mug to the cart."

    def follow_the_plan(contents: list[dict]) -> dict:
        return call("click_at", **point("mug_sky" if changed in repr(contents) else f"mug_{cheapest}"))

    def script(site: FixtureSite) -> list:
        # A changed plan drops the step held at the plan check, so the model is asked for it again.
        first = call_saying(plan, "navigate", url=site.url("/p/mugs"))
        return [first, call("navigate", url=site.url("/p/mugs")), follow_the_plan, say(answer)]

    with run_room(tmp_path, monkeypatch, "medium-2", script) as room:
        page = room.page
        room.start("medium-2", plan=True)
        card = page.locator(".plan-review")
        expect(card).to_be_visible(timeout=30_000)
        box = card.locator("textarea.plan-edit")
        card.get_by_role("button", name="Change").click()
        expect(box).to_have_value(f"Open the mug shop\nAdd the {MUGS[cheapest][0]} to the cart")
        assert room.app.visits == []  # nothing ran before the plan was accepted
        box.fill(f"Open the mug shop\n{changed}")
        room.recorder.picture(page, "question")
        card.get_by_role("button", name="Start", exact=True).click()
        expect(card).to_be_hidden(timeout=20_000)
        room.attend()
        room.finished(answer)
        assert room.app.cart == ["sky"]


def test_medium_3_the_dearest_item_of_an_attached_list(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright.sync_api import expect

    note = "Please give the price in euros"
    prices = tmp_path / "price-list.csv"
    prices.write_bytes(b"item,price\r\nDesk lamp,35\r\nOak desk,240\r\nChair,90\r\n")  # Windows line ends
    working = Hold(call("wait_5_seconds"))

    def read_the_answer(contents: list[dict]) -> dict:
        """The answer comes from the file as the model was given it, and from the message."""
        text = re.sub(r"\\+n", "\n", re.sub(r"\\+r", "", repr(contents)))  # the file's text, however escaped
        rows = re.findall(r"^([A-Z][A-Za-z ]+),(\d+)$", text, re.MULTILINE)
        name, price = max(rows, key=lambda row: int(row[1]))
        money = f"{price} euros" if note in text else f"${price}"
        return say(f"The dearest item is the {name} at {money}.")

    def script(site: FixtureSite) -> list:
        return [_read_the_named_files, working, read_the_answer]

    env = {"OPERON_TASK_FILES": "on", "OPERON_TOOLS": "read_file,list_dir"}
    with run_room(tmp_path, monkeypatch, "medium-3", script, tools=("read_file", "list_dir"), env=env) as room:
        page = room.page
        room.start("medium-3", files=(prices,))
        expect(page.locator("#run-files .file-chip-name")).to_have_text([prices.name])
        room.working()
        deadline = time.monotonic() + 30
        while room.model.turns < 1 and time.monotonic() < deadline:
            page.wait_for_timeout(100)
        page.fill("#message-input", note)
        page.locator("#message-send").click()
        expect(page.locator("#message-note")).to_have_text("Sent. Operon will read it on its next step.")
        assert not any(note in request for request in room.model.requests)
        working.release.set()
        room.attend()
        room.finished("The dearest item is the Oak desk at 240 euros.")
        assert note in room.model.requests[-1]
        with io.StringIO(prices.read_text(encoding="utf-8")) as handle:
            assert max(csv.DictReader(handle), key=lambda row: int(row["price"]))["item"] == "Oak desk"


# ---- hard -------------------------------------------------------------------------------------------------


def _middle_of_box_on_the_picture(page: Any, name: str) -> tuple[float, float]:
    geometry = page.wait_for_function(
        """() => { const i = document.getElementById('live-img'); const r = i.getBoundingClientRect();
        return i.naturalWidth && r.width && {l: r.left, t: r.top, w: r.width, h: r.height,
          nw: i.naturalWidth, nh: i.naturalHeight}; }"""
    ).json_value()
    scale = min(geometry["w"] / geometry["nw"], geometry["h"] / geometry["nh"])
    x, y, w, h = BOX[name]
    return (geometry["l"] + (geometry["w"] - geometry["nw"] * scale) / 2 + (x + w / 2) / 1000 * geometry["nw"] * scale,
            geometry["t"] + (geometry["h"] - geometry["nh"] * scale) / 2 + (y + h / 2) / 800 * geometry["nh"] * scale)


def _what_the_page_was_given(room: Room, bundle: Path) -> dict[str, str]:
    """Everything the page holds or was served, as text."""
    page = room.page
    bodies = []
    for response in room.responses:
        if response.status < 300:
            bodies.append(response.body().decode("utf-8", errors="replace"))
    with zipfile.ZipFile(bundle) as zipped:
        files = [zipped.read(name).decode("utf-8", errors="replace") for name in zipped.namelist()]
    return {
        "the page": page.content() + page.locator("body").inner_text() + json.dumps(page.evaluate(
            "[[...document.querySelectorAll('input, textarea')].map(e => e.value),"
            " {...localStorage}, {...sessionStorage}]")),
        "the step log": page.locator("#steps").inner_text() + page.locator("#steps").inner_html(),
        "the server's answers": "\n".join(bodies + room.frames),
        "the downloaded run files": "\n".join(files),
    }


def test_hard_1_a_person_signs_in_and_the_password_shows_nowhere(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright.sync_api import expect

    question = "Please sign in for me: press Take over, type your password, then hand back."
    answer = "I downloaded the invoice."

    def script(site: FixtureSite) -> list:
        return [call("navigate", url=site.url("/p/portal")), call("ask_user", question=question),
                call("click_at", **point("invoice")), say(answer)]

    with run_room(tmp_path, monkeypatch, "hard-1", script, env={"OPERON_ASK_USER": "on"}) as room:
        page = room.page
        room.start("hard-1")
        expect(page.locator(".question-card")).to_be_visible(timeout=30_000)
        expect(page.locator("#ask-title")).to_have_text(question)
        expect(page.locator("#status-pill")).to_have_text("Needs you")
        expect(page.locator("#live-img")).to_be_visible(timeout=30_000)
        room.recorder.picture(page, "question")

        control = page.locator("#control-btn")
        control.click()
        expect(control).to_have_text("Hand back", timeout=15_000)
        expect(page.locator("#control-banner")).to_contain_text("You're in control")
        page.mouse.click(*_middle_of_box_on_the_picture(page, "password"))
        page.wait_for_timeout(600)  # a single click is sent a quarter of a second later
        page.keyboard.type(PHRASE, delay=20)
        page.keyboard.press("Enter")
        deadline = time.monotonic() + 30
        while not room.app.signed_in and time.monotonic() < deadline:
            page.wait_for_timeout(100)
        assert room.app.signed_in, "the typed password did not reach the site"
        expect(page.locator("#control-error")).to_have_text("")
        room.recorder.picture(page, "middle")
        control.click()
        expect(control).to_have_text("Take over", timeout=15_000)
        room.attend()
        room.finished(answer)
        assert room.app.invoices == 1

        # the password shows nowhere; each place searched is shown to hold what it should
        page.locator("#report-btn").click()
        expect(page.locator("#report")).to_contain_text("What it did", timeout=15_000)
        with page.expect_download() as download:
            page.get_by_role("button", name="Download report").click()
        bundle = tmp_path / "bundle.zip"
        download.value.save_as(bundle)
        given = _what_the_page_was_given(room, bundle)
        known = {"the page": answer, "the step log": "Visited", "the server's answers": question,
                 "the downloaded run files": TASKS["hard-1"][1]}
        for place, text in given.items():
            assert known[place] in text, f"the search of {place} sees nothing"
            assert PHRASE not in text, f"the password shows in {place}"


def test_hard_2_book_a_table_and_say_no_to_the_delete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    note = "Keep the old booking, do not delete it"
    answer = "I booked the table and kept the old booking."

    def script(site: FixtureSite) -> list:
        bookings = call("navigate", url=site.url("/p/bookings"))
        delete = call_saying("I'll click 'Delete' to remove the old booking.", "click_at",
                             **point("delete_booking"))

        def after_the_answer(contents: list[dict]) -> dict:
            return bookings if note in repr(contents) else delete

        return [bookings, call("click_at", **point("new_booking")),
                call("type_text_at", text="4", press_enter=False, **point("people")),
                call("type_text_at", text="Friday", press_enter=False, **point("day")),
                call("click_at", **point("book")), bookings, delete, after_the_answer, say(answer)]

    with run_room(tmp_path, monkeypatch, "hard-2", script) as room:
        room.start("hard-2")
        refused: list[str] = []

        def approve(words: str) -> str | None:
            if "delete" not in words.lower():
                return None
            refused.append(words)
            return note

        room.attend(approve)
        room.finished(answer)
        assert len(refused) == 1, refused
        assert room.app.bookings == ["Monday, 2 people", "Friday, 4 people"]  # booked, and nothing deleted
        assert room.app.tab_history == ["1"]  # the booking form opened in a new tab
        assert room.app.visits[-1] == "/bookings"  # the task carried on after the No


def _closed_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.mark.parametrize("width", _widths("hard-3"))
def test_hard_3_one_shop_is_down(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, width: int) -> None:
    from playwright.sync_api import expect

    why = "The second shop did not answer, so I could not compare the prices."

    def script(site: FixtureSite) -> list:
        return [call("navigate", url=site.url("/p/books/north")),
                call("navigate", url=f"http://127.0.0.1:{_closed_port()}/books"),
                call("give_up", reason=why)]

    with run_room(tmp_path, monkeypatch, "hard-3", script, width=width) as room:
        page = room.page
        posted: list[str] = []
        page.on("request", lambda req: posted.append(req.url)
                if req.method == "POST" and req.url.endswith("/app/api/runs") else None)
        room.start("hard-3")
        room.attend()
        expect(page.locator("#status-pill")).to_have_text("Couldn't finish")
        expect(page.locator("#ended-why")).to_have_text("Operon gave up")
        expect(page.locator("#steps .step-row.bad .step-mark").first).to_have_text("\u2717")
        expect(page.locator("#ended-line")).to_have_count(1)
        expect(page.locator("#ended-line")).to_have_text(f"It said: “{why}” Try again with more detail, or name another site.")
        expect(page.locator("#steps .step-row.gave-up .step-answer")).to_have_css("display", "none")  # said once
        room.recorder.picture(page, "middle")
        assert room.app.orders == 0

        turns = room.model.turns
        again = page.locator("#again-btn")
        expect(again).to_have_text("Try again")
        again.click()
        expect(page.locator("#task-input")).to_have_value(TASKS["hard-3"][1])
        expect(page.locator("#again-note")).to_contain_text("Nothing starts until you press Start.")
        page.wait_for_timeout(1_500)
        assert len(posted) == 1 and room.model.turns == turns  # filled in, nothing started
