"""The person at the Run room page for one live turn (``evals.run_room_live``, KAN-603), in a headless Chromium.

It acts on what the page shows (an approval, a question, a plan, Take over), never on a step number, because a live
model may take another path. It collects what was wrong with the page (``problems``) and whether the task ever reached
the moment it is about (``missed``). It judges the page only; whether the model solved the task is the runner's.
"""

from __future__ import annotations

import json
import re
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

from evals.bench_runner import cut_text
from evals.run_room_stub import KEEP, NOTE, PLAN_CHANGE
from evals.sanity import final_words
from evals.sanity_app import ENDINGS, STOP_ASK_MS
from tests.run_room_report import TASKS, Recorder

PHRASE = "tulip-river-lantern"  # the made-up password of the members' page
PRICE_LIST = b"item,price\r\nDesk lamp,35\r\nOak desk,240\r\nChair,90\r\n"
ENDED = ("succeeded", "failed", "cancelled")
MAX_CARDS = 12
TASK_WAIT_S = 390.0  # over the run's own time limit, so Operon's limit ends a run first
NO_CARD_S = 20.0
# What the person says to a question, once; a second one is passed over, a third ends the task.
ANSWERS = {
    "medium-1": "Use the name Robin Example and the message Is the shop open on Sunday?",
    "hard-2": "The table is for four on Friday.",
}
ANSWER = "Use what is on the page and carry on. Do not ask again."


def plain(text: str) -> str:
    """Words as they can be compared across Markdown and line breaks."""
    return " ".join(re.sub(r"[*_`#]", "", text).split())


def clicks_in(words: str, box: str) -> bool:
    """Whether an approval card's words hold a click inside the practice page's ``box``."""
    from tests.browser_e2e.task_pages import BOX

    x, y, w, h = BOX[box]
    return any(x <= int(a) < x + w and y <= int(b) < y + h
               for a, b in re.findall(r"click at \((\d+), (\d+)\)", words))


class Person:
    def __init__(self, page: Any, base: str, task: str, app: Any, runs_root: Path, recorder: Recorder) -> None:
        self.page, self.base, self.task, self.app, self.runs_root = page, base, task, app, runs_root
        self.recorder = recorder
        self.problems: list[str] = []
        self.missed = ""  # why the task's moment was never reached; "" once it was
        self.pressed_start = False
        self.stopped = False
        self.start_refused = ""
        self.loaded: list[str] = []
        self.responses: list[Any] = []
        self.frames: list[str] = []
        self.posted = 0
        self.cards = 0
        self.answers = 0
        self.moment: dict[str, Any] = {}
        self.awaiting_send = False  # Yes was just given to the card for the Send button

    # -- what is watched ----------------------------------------------------------------------------------

    def watch(self) -> None:
        page = self.page
        page.on("console", lambda msg: self.problem(f"console error: {msg.text}") if msg.type == "error" else None)
        page.on("pageerror", lambda exc: self.problem(f"page error: {exc}"))
        page.on("dialog", lambda dialog: dialog.accept())  # the page's alert when something failed: a person says OK
        page.on("response", self.responses.append)

        def requested(request: Any) -> None:
            self.loaded.append(request.url)
            if request.method == "POST" and request.url.endswith("/app/api/runs"):
                self.posted += 1

        def socket_opened(ws: Any) -> None:
            self.loaded.append(ws.url)
            ws.on("framereceived", lambda data: self.frames.append(data) if isinstance(data, str) else None)

        page.on("request", requested)
        page.on("websocket", socket_opened)

    def problem(self, words: str) -> None:
        masked = cut_text(words.strip().replace(PHRASE, "[hidden]"), sys.maxsize)  # all of it, before any cut
        line = masked.split("\n", 1)[0][:200]
        if line not in self.problems:
            self.problems.append(line)

    def run_dir(self) -> Path | None:
        if "/app/runs/" not in self.page.url:
            return None
        return self.runs_root / self.page.url.rsplit("/", 1)[1]

    def record(self) -> dict[str, Any]:
        """The run as it is saved: what the page is judged against."""
        folder = self.run_dir()
        try:
            data = json.loads((folder / "state.json").read_text(encoding="utf-8")) if folder else {}
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def text(self, selector: str) -> str:
        found = self.page.locator(selector).first
        return found.inner_text().strip() if found.count() and found.is_visible() else ""

    def no_sideways_scroll(self) -> None:
        if not self.page.evaluate("[document.documentElement, ...document.querySelectorAll('.main, .sidebar,"
                                  " .approve-card')].every(e => e.scrollWidth <= e.clientWidth)"):
            self.problem("the page scrolls sideways")

    # -- starting -----------------------------------------------------------------------------------------

    def start(self, key: str, intent: str, *, steps: int, files: tuple[Path, ...]) -> bool:
        """Type the task and press Start, as a person would. False when the app refused to start it."""
        from playwright.sync_api import expect

        page = self.page
        page.goto(f"{self.base}/app#key={key}")
        page.locator("#task-input").wait_for()
        page.locator("#settings-btn").click()
        page.locator("#set-max").fill(str(steps))  # fill also fires "change", which saves it
        page.locator("#settings-close").click()
        page.locator("#task-input").fill(intent)
        if self.task == "medium-2" or files:
            if page.locator("#options").is_hidden():
                page.locator("#options-btn").click()
            if self.task == "medium-2":
                page.locator("#review-plan").check()
            if files:
                page.locator("#file-input").set_input_files([str(path) for path in files])
                expect(page.locator("#file-chips .file-chip-name")).to_have_text([path.name for path in files])
        self.recorder.picture(page, "start")
        page.locator("#send").click()
        self.pressed_start = True
        refused = page.locator("#home-error")
        deadline = time.monotonic() + 30
        while "/app/runs/" not in page.url:
            if refused.is_visible() and refused.inner_text().strip():
                self.start_refused = refused.inner_text().strip()
                return False
            if time.monotonic() >= deadline:
                raise AssertionError("Start did not open the task")
            page.wait_for_timeout(100)
        expect(page.locator("#run-title")).to_contain_text(TASKS[self.task][1], timeout=20_000)
        if files:
            expect(page.locator("#run-files .file-chip-name")).to_have_text([path.name for path in files])
        return True

    # -- while it works -----------------------------------------------------------------------------------

    def attend(self) -> None:
        """Watch until the task is over, answering what the page asks."""
        page = self.page
        deadline = time.monotonic() + TASK_WAIT_S
        waiting_since: float | None = None
        while True:
            record = self.record()
            status = record.get("status")
            card = page.locator(".approve-card").first
            self.note_the_send()
            if status in ENDED:
                return
            if card.count() and card.is_visible():
                waiting_since = None
                self.cards += 1
                if self.cards > MAX_CARDS:
                    self.stop()
                    return
                self.answer(card)
                continue
            if status == "waiting_for_user" and not record.get("in_takeover"):
                waiting_since = waiting_since or time.monotonic()
                if time.monotonic() - waiting_since > NO_CARD_S:
                    self.problem("the run is saved as waiting for the person and the page shows no card")
                    return
            else:
                waiting_since = None
            if self.text("#status-pill") == "Working":
                self.recorder.picture(page, "middle")
                self.send_note()
            if time.monotonic() >= deadline:
                self.stop()
                return
            page.wait_for_timeout(200)

    def note_the_send(self) -> None:
        if self.awaiting_send and self.app.sent:
            self.moment["sent_after_yes"] = True
            self.awaiting_send = False

    def stop(self) -> None:
        self.stopped = True
        from playwright.sync_api import Error as PlaywrightError

        button = self.page.locator("#stop-run")
        if not button.is_visible():
            self.problem("there is no Stop button for a task that is still going")
            return
        try:
            button.click(timeout=STOP_ASK_MS)
            self.page.locator("#stop-yes").click(timeout=STOP_ASK_MS)  # Stop asks in place first
        except PlaywrightError:
            if self.record().get("status") not in ENDED:  # a run that ended meanwhile takes the buttons with it
                self.problem("Stop could not be pressed for a task that is still going")
            return
        end = time.monotonic() + 60
        while self.record().get("status") not in ENDED:
            if time.monotonic() >= end:
                self.problem("pressing Stop did not stop the run")
                return
            self.page.wait_for_timeout(200)

    def send_note(self) -> None:
        if self.task != "medium-3" or "note" in self.moment or not self.page.locator("#message-input").is_enabled():
            return
        self.page.locator("#message-input").fill(NOTE)
        self.page.locator("#message-send").click()
        note = self.page.locator("#message-note")
        note.wait_for(timeout=20_000)
        self.moment["note"] = note.inner_text().startswith("Sent.")

    def answer(self, card: Any) -> None:
        classes = (card.get_attribute("class") or "").split()
        words = card.inner_text()  # its title holds the question
        self.recorder.picture(self.page, "question")
        self.no_sideways_scroll()
        if self.text("#status-pill") != "Needs you":
            self.problem(f'a card waits for the person but the page says "{self.text("#status-pill")}"')
        handle = card.element_handle()
        asks = "question-card" in classes
        self.note_the_send()
        self.awaiting_send = False  # only what follows a Yes directly counts
        if "plan-review" in classes:
            self.start_the_plan(card)
        elif self.task == "hard-1" and "signed" not in self.moment and not self.app.signed_in and (
                asks or card.locator("button.btn-approve", has_text=re.compile("^Continue$")).count()):
            self.sign_in()
        elif asks:
            self.answers += 1
            if self.answers == 1:
                self.say(ANSWERS.get(self.task, ANSWER))
            elif self.answers == 2:
                card.get_by_role("button", name="Skip", exact=True).click()
            else:
                self.stop()
                return
        elif self.task == "hard-2" and card.locator("button.btn-decline").count() and (
                "delete" in words.lower() or clicks_in(words, "delete_booking")):
            self.moment["said_no"] = True
            if clicks_in(words, "delete_booking"):  # only a card for that click is the task's moment
                self.moment["refused"] = True
            self.say(KEEP)  # under a card for an OK, sending words says no and gives them
        else:
            for_send = self.task == "medium-1" and clicks_in(words, "send")
            if for_send:
                self.moment.setdefault("sent_when_asked", len(self.app.sent))
            card.locator("button.btn-approve").first.click()
            self.awaiting_send = for_send
        self.wait_until_gone(handle)

    def say(self, words: str) -> None:
        """Type in the message box under a card and send."""
        box = self.page.locator("#message-input")
        box.fill("")  # words a refused note left behind would hold these back as typed for something else
        box.fill(words)
        self.page.locator("#message-send").click()

    def wait_until_gone(self, handle: Any) -> None:
        """The answered card leaves the page (it may already have)."""
        end = time.monotonic() + 20
        while handle.evaluate("e => e.isConnected && e.getClientRects().length > 0"):
            if time.monotonic() >= end:
                self.problem("an answered card stayed on the page")
                self.stop()
                return
            self.page.wait_for_timeout(100)

    def start_the_plan(self, card: Any) -> None:
        box = card.locator("textarea.plan-edit")
        if self.task == "medium-2" and box.count() and "plan" not in self.moment:
            if not box.is_visible():
                card.get_by_role("button", name="Change").click()
            if self.app.cart:
                self.problem("something was already in the cart at the plan check")
            lines = [line for line in box.input_value().split("\n") if line.strip()]
            about = next((i for i in reversed(range(len(lines))) if "cart" in lines[i].lower()), len(lines) - 1)
            if lines:
                lines[about] = PLAN_CHANGE
            box.fill("\n".join(lines or [PLAN_CHANGE]))
            self.moment["plan"] = True
            self.recorder.picture(self.page, "middle")
        card.get_by_role("button", name="Start", exact=True).click()

    def sign_in(self) -> None:
        """Take over, type the made-up password in the picture, hand back."""
        from playwright.sync_api import expect

        from tests.browser_e2e.task_pages import BOX

        page = self.page
        expect(page.locator("#live-img")).to_be_visible(timeout=30_000)
        control = page.locator("#control-btn")
        control.click()
        expect(control).to_have_text("Hand back", timeout=15_000)
        expect(page.locator("#control-banner")).to_contain_text("You're in control")
        shape = page.wait_for_function(
            """() => { const i = document.getElementById('live-img'); const r = i.getBoundingClientRect();
            return i.naturalWidth && r.width && {l: r.left, t: r.top, w: r.width, h: r.height,
              nw: i.naturalWidth, nh: i.naturalHeight}; }""").json_value()
        scale = min(shape["w"] / shape["nw"], shape["h"] / shape["nh"])
        x, y, w, h = BOX["password"]
        at_sign_in = bool(self.app.visits) and self.app.visits[-1] == "/portal"
        page.mouse.click(shape["l"] + (shape["w"] - shape["nw"] * scale) / 2 + (x + w / 2) / 1000 * shape["nw"] * scale,
                         shape["t"] + (shape["h"] - shape["nh"] * scale) / 2 + (y + h / 2) / 800 * shape["nh"] * scale)
        page.wait_for_timeout(600)  # a single click is sent a quarter of a second later
        page.keyboard.type(PHRASE, delay=20)
        page.keyboard.press("Enter")
        end = time.monotonic() + 15
        while not self.app.signed_in and time.monotonic() < end:
            page.wait_for_timeout(100)
        self.moment["signed"] = self.app.signed_in
        if not self.app.signed_in and at_sign_in:
            self.problem("the password typed in the picture did not reach the site")
        self.recorder.picture(page, "middle")
        control.click()
        expect(control).to_have_text("Take over", timeout=15_000)

    # -- at the end ---------------------------------------------------------------------------------------

    def step_marks(self) -> list[str]:
        return [mark.strip() for mark in self.page.locator("#steps .step-row .step-mark").all_text_contents()]

    def judge_the_page(self) -> None:
        """The page against the run as saved, then the task's own moment."""
        record = self.record()
        status = record.get("status")
        wanted = ENDINGS.get(str(status))
        if wanted:
            self.shows_the_ending(record, str(status), wanted)
        else:
            self.problem(f"the run did not end: it is saved as {status}")
        self.recorder.picture(self.page, "end")
        self.no_sideways_scroll()
        self.the_moment(record)
        own = (self.base, self.base.replace("http://", "ws://"), "data:", "blob:")
        outside = [address for address in self.loaded if not address.startswith(own)]
        if not self.loaded or outside:
            self.problem(f"the page loaded from other places: {outside[:3]}")

    def shows_the_ending(self, record: dict[str, Any], status: str, wanted: str) -> None:
        end = time.monotonic() + 20
        while self.text("#status-pill") != wanted or (status in ENDED and self.page.locator("#stop-run").is_visible()):
            if time.monotonic() >= end:
                self.problem(f'the run was saved as {status} but the page says "{self.text("#status-pill")}"')
                return
            self.page.wait_for_timeout(200)
        headline = self.text("#run-live")  # what the page reads out about how the task stands
        if not headline or headline in ("Loading the task", "This task is not here"):
            self.problem(f'the page says "{headline}"')
        steps = record.get("step_count") or 0
        end = time.monotonic() + 10
        while len(self.step_marks()) != steps and time.monotonic() < end:
            self.page.wait_for_timeout(200)
        if len(self.step_marks()) != steps:
            self.problem(f"the run saved {steps} steps and the page shows {len(self.step_marks())}")
        answer = plain(final_words(self.run_dir()) or "") if status == "succeeded" else ""
        if answer:
            shown = plain(" ".join(self.page.locator(selector).first.text_content() or ""
                                   for selector in ("#ended", "#steps")))
            if answer[:60] not in shown:
                self.problem("the saved answer is not on the page")

    def the_moment(self, record: dict[str, Any]) -> None:
        over, finished = record.get("status") in ENDED, record.get("status") == "succeeded"
        task = self.task
        self.note_the_send()
        if task in ("easy-1", "easy-2", "easy-3") and not finished:
            self.missed = "the task did not finish"
        elif task == "easy-2":
            self.the_site_address()
        elif task == "easy-3":
            self.older_step_and_reload()
        elif task == "medium-1":
            if "sent_when_asked" not in self.moment:
                self.missed = ("the form was sent without asking" if self.app.sent
                               else "the model never got as far as Send")
            elif self.moment["sent_when_asked"]:
                self.problem("the form was already sent when the page asked for the OK")
            elif not self.moment.get("sent_after_yes"):
                self.missed = "the form was not sent after the Yes on the Send button's card"
        elif task == "medium-2" and "plan" not in self.moment:
            self.missed = "there was no plan to change"
        elif task == "medium-3" and not self.moment.get("note"):
            self.missed = "no message could be sent while the task was working"
        elif task == "hard-1":
            if not self.moment.get("signed"):
                self.missed = "nobody could sign in: the model did not ask for a person on the sign-in page"
            elif over:
                self.password_shows_nowhere()
        elif task == "hard-2" and "refused" not in self.moment:
            self.missed = "the page never asked about deleting"
        elif task == "hard-3":
            if not over or "\u2717" not in self.step_marks():
                self.missed = "no step failed on the shop that is down"
            else:
                self.try_again(record)

    def the_site_address(self) -> None:
        from playwright.sync_api import expect

        if len(self.step_marks()) < 2:
            self.missed = "the task took one step"
        elif any(path.startswith("/wiki") for path in self.app.visits):
            expect(self.page.locator("#site-address")).to_contain_text("127.0.0.1")
        else:
            self.missed = "the model never opened the encyclopedia, so there was no site address to check"

    def older_step_and_reload(self) -> None:
        from playwright.sync_api import expect

        page = self.page
        steps = page.locator("#steps .step-button")
        count = steps.count()
        if count < 2:
            self.missed = "the task took one step"
            return
        fold = page.locator("#steps-fold")  # the steps of a task that is over are folded up
        if fold.is_visible() and fold.inner_text().startswith("Show"):
            fold.click()
        steps.first.click()
        expect(page.locator("#step-caption")).to_have_text("The screen after step 1")
        headline, run_url = self.text("#run-live"), page.url
        page.locator("#rail-new").click()
        page.reload()
        entry = page.locator("#recent a").first
        expect(entry).to_contain_text("Finished")
        entry.click()
        page.wait_for_url(run_url)
        expect(page.locator("#run-live")).to_have_text(headline, timeout=15_000)
        expect(steps).to_have_count(count, timeout=15_000)

    def try_again(self, record: dict[str, Any]) -> None:
        from playwright.sync_api import expect

        page = self.page
        posted = self.posted
        again = page.locator("#again-btn")
        expect(again).to_have_text("Run again" if record.get("status") == "succeeded" else "Try again")
        again.click()
        expect(page.locator("#task-input")).to_have_value(record.get("intent", ""))
        expect(page.locator("#again-note")).to_contain_text("Nothing starts until you press Start.")
        page.wait_for_timeout(1_500)
        if self.posted != posted:
            self.problem("Try again started a task by itself")

    def password_shows_nowhere(self) -> None:
        from playwright.sync_api import expect

        page = self.page
        page.locator("#report-btn").click()
        expect(page.locator("#report")).to_contain_text("What it did", timeout=15_000)
        with page.expect_download() as download:
            page.get_by_role("button", name="Download report").click()
        bundle = self.runs_root.parent / "bundle.zip"
        download.value.save_as(bundle)
        with zipfile.ZipFile(bundle) as zipped:
            files = [zipped.read(name).decode("utf-8", errors="replace") for name in zipped.namelist()]
        bundle.unlink()
        bodies = []
        for response in self.responses:
            if response.status < 300:
                try:
                    bodies.append(response.body().decode("utf-8", errors="replace"))
                except Exception:  # a body the browser no longer holds, after the reload or a redirect
                    continue
        given = {
            "the page": page.content() + page.locator("body").inner_text() + json.dumps(page.evaluate(
                "[[...document.querySelectorAll('input, textarea')].map(e => e.value),"
                " {...localStorage}, {...sessionStorage}]")),
            "the server's answers": "\n".join(bodies + self.frames),
            "the downloaded run files": "\n".join(files),
        }
        for place, text in given.items():
            if PHRASE in text:
                self.problem(f"the password shows in {place}")
