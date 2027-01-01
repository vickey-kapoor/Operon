"""The phone page's start form (KAN-678): a lost reply may mean the task started, so the page says so."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

PAGE = Path(__file__).resolve().parents[2] / "src" / "operon" / "api" / "remote" / "page" / "remote.js"
MAY_HAVE_STARTED = (
    "Operon didn't answer, and the task may have started. Look for it in the list before you press Start again."
)

# Loads the real page script with a fake page and server, presses Start and reports what the page shows.
# A reply given as [status] alone has a body that cannot be read.
DRIVER = r"""
const vm = require("vm");
const src = require("fs").readFileSync(process.argv[1], "utf8");
const given = JSON.parse(process.argv[2]);
const ids = {};
const listeners = {};
const $ = (id) => ids[id] || (ids[id] = {
  textContent: "", value: "", hidden: false, checked: false, items: [],
  replaceChildren(...items) { this.items = items; }, append() {},
  addEventListener(event, handler) { listeners[id + " " + event] = handler; },
});
const calls = [];
let key = "device-key";
let started = false;
let release = null;
const reply = (status, body) => ({
  ok: status < 400, status, statusText: "Status " + status,
  json: async () => { if (body === undefined) throw new SyntaxError("Unexpected token <"); return body; },
});
const fetch = async (path, options) => {
  const call = (options.method || "GET") + " " + path;
  calls.push(call);
  if (call === "POST /api/runs") {
    started = true;
    if (given.hold) await new Promise((resolve) => { release = resolve; });
    if (given.start === "drop") throw new TypeError("Failed to fetch");
    return reply(given.start[0], given.start[1]);
  }
  if (call === "GET /api/runs") {
    if (started && given.list === "drop") throw new TypeError("Failed to fetch");
    return reply(200, { runs: started ? [{ run_id: "new", intent: "buy milk", state_label: "Working" }] : [] });
  }
  if (given.open === "drop") throw new TypeError("Failed to fetch");
  return reply(200, { run_id: "old", intent: "old task", state_label: "Done", steps: [], done: true });
};
const context = {
  document: { getElementById: $, createElement: () => ({ addEventListener() {}, append() {} }) },
  localStorage: { getItem: () => key, removeItem() { key = null; } },
  setTimeout: () => 0, clearTimeout() {}, URL, fetch,
};
const settle = () => new Promise((resolve) => setTimeout(resolve, 10));
(async () => {
  vm.createContext(context);
  vm.runInContext(src, context);
  await settle();
  $("intent").value = "buy milk";
  listeners["start-form submit"]({ preventDefault() {} });
  await settle();
  if (given.hold) {
    context.attempt(() => context.open("old"));
    await settle();
    release();
    await settle();
  }
  console.log(JSON.stringify({
    note: $("note").textContent, typed: $("intent").value, listed: $("runs").items.length,
    starts: calls.filter((call) => call === "POST /api/runs").length,
    shown: ["pair", "home", "run"].filter((id) => !$(id).hidden),
    runId: vm.runInContext("runId", context), calls,
  }));
})();
"""


def _press_start(**given: Any) -> dict[str, Any]:
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    result = subprocess.run([node, "-e", DRIVER, str(PAGE), json.dumps(given)],
                            capture_output=True, text=True, encoding="utf-8", check=False, timeout=30)
    assert result.returncode == 0, result.stderr
    seen: dict[str, Any] = json.loads(result.stdout)
    assert seen["starts"] == 1  # never sent again
    return seen


@pytest.mark.parametrize(
    "start",
    ["drop", [202], [502], [500, {}], [503, {"detail": ""}], [500, {"detail": {"code": 1}}]],
    ids=["dropped", "unreadable", "502-no-words", "500-no-detail", "empty-detail", "detail-not-words"],
)
def test_a_lost_start_reply_says_the_task_may_have_started_and_lists_the_tasks(start: Any) -> None:
    seen = _press_start(start=start)
    assert seen["note"] == MAY_HAVE_STARTED
    assert seen["typed"] == "buy milk"
    assert seen["listed"] == 1 and seen["shown"] == ["home"]


def test_a_list_that_cannot_be_read_keeps_the_may_have_started_words() -> None:
    seen = _press_start(start="drop", list="drop")
    assert seen["note"] == MAY_HAVE_STARTED and seen["typed"] == "buy milk"
    assert seen["calls"].count("GET /api/runs") == 2


def test_the_new_list_does_not_leave_a_task_opened_while_the_start_was_out() -> None:
    seen = _press_start(start="drop", hold=True)
    assert seen["note"] == MAY_HAVE_STARTED
    assert seen["shown"] == ["run"] and seen["runId"] == "old" and seen["listed"] == 1


def test_only_a_lost_start_reply_gets_the_may_have_started_words() -> None:
    assert _press_start(start="drop")["note"] == MAY_HAVE_STARTED
    for status, words in ((500, "The desktop did not start"), (429, "All slots are busy"), (401, "Pair this phone again")):
        seen = _press_start(start=[status, {"detail": words}])
        assert seen["note"] == words and seen["typed"] == "buy milk", status
        assert seen["shown"] == (["pair"] if status == 401 else ["home"])
    opened = _press_start(start=[200, {"run_id": "old"}])
    assert opened["note"] == "" and opened["typed"] == "" and opened["shown"] == ["run"]
    # The start went through and only opening the task failed: its own words, not "may have started".
    failed = _press_start(start=[200, {"run_id": "old"}], open="drop")
    assert failed["note"] == "Failed to fetch" and failed["typed"] == ""


# KAN-697: a button on an open task whose reply is lost. The poll's timer is kept and run by hand.
BUTTONS = r"""
const vm = require("vm");
const src = require("fs").readFileSync(process.argv[1], "utf8");
const given = JSON.parse(process.argv[2]);
const ids = {};
const listeners = {};
const $ = (id) => ids[id] || (ids[id] = {
  textContent: "", value: "", hidden: false, checked: false,
  replaceChildren() {}, append() {},
  addEventListener(event, handler) { listeners[id + " " + event] = handler; },
});
const calls = [];
let timer = null;
let readable = true;
let key = "device-key";
let release = null;
let posted = false;
let unpaired = false;
const reply = (status, body) => ({
  ok: status < 400, status, statusText: "Status " + status, json: async () => body,
});
const fetch = async (path, options) => {
  const call = (options.method || "GET") + " " + path;
  calls.push(call);
  if (options.method === "POST") {
    posted = true;
    if (given.hold) await new Promise((resolve) => { release = resolve; });
    if (given.post === "drop") throw new TypeError("Failed to fetch");
    return reply(given.post[0], given.post[1]);
  }
  if (path === "/api/runs") return reply(200, { runs: [] });
  if (!readable) throw new TypeError("Failed to fetch");
  const shot = path.endsWith("/screenshot");
  if (unpaired || (posted && given.unauth === (shot ? "shot" : "look"))) {
    return reply(401, { detail: "Pair this phone again" });
  }
  const id = path.split("/")[3];
  if (given.unread && id === "other") await new Promise(() => {});
  const steps = posted && given.unauth === "shot" ? [{ step: 1, screenshot: true, ok: true }] : [];
  return reply(200, { run_id: id, intent: id === "old" ? given.intent || "old task" : "other task",
                      state_label: "Working", steps, done: false,
                      waiting: { kind: "question", question: "q" } });
};
const context = {
  document: { getElementById: $, createElement: () => ({ addEventListener() {}, append() {} }) },
  localStorage: { getItem: () => key, removeItem() { key = null; } },
  setTimeout: (callback) => { timer = callback; return 1; }, clearTimeout() {}, URL, fetch,
};
const settle = () => new Promise((resolve) => setTimeout(resolve, 10));
(async () => {
  vm.createContext(context);
  vm.runInContext(src, context);
  await settle();
  context.open("old");
  await settle();
  $("answer").value = "blue";
  $("message").value = "use the red one";
  const note = () => $("note").textContent;
  const poll = async () => { const next = timer; timer = null; if (next) next(); await settle(); return note(); };
  if (given.unread) {
    context.attempt(() => context.open("other"));
    await settle();
  }
  listeners[given.press]({ preventDefault() {} });
  await settle();
  if (given.away) {
    listeners["back click"]({ preventDefault() {} });
    await settle();
    if (given.away === "other") context.attempt(() => context.open("other"));
    await settle();
  }
  if (given.unpairWhileOut) {
    unpaired = true;
    await poll();
  }
  if (release) release();
  await settle();
  const seen = { pressed: note(), answer: $("answer").value, message: $("message").value };
  seen.polled = await poll();
  readable = false;
  seen.failedPoll = await poll();
  readable = true;
  seen.shown = ["pair", "home", "run"].filter((id) => !$(id).hidden);
  seen.runId = vm.runInContext("runId", context);
  seen.posts = calls.filter((call) => call.startsWith("POST ")).length;
  listeners["back click"]({ preventDefault() {} });
  await settle();
  seen.after = note();
  console.log(JSON.stringify(seen));
})();
"""


def _press(press: str, post: Any, **more: Any) -> dict[str, Any]:
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    given = json.dumps({"press": press, "post": post, **more})
    result = subprocess.run([node, "-e", BUTTONS, str(PAGE), given],
                            capture_output=True, text=True, encoding="utf-8", check=False, timeout=30)
    assert result.returncode == 0, result.stderr
    seen: dict[str, Any] = json.loads(result.stdout)
    assert seen["posts"] == 1  # never sent again
    return seen


@pytest.mark.parametrize(
    ("press", "maybe"),
    [
        ("pause click", "the task may have been paused"),
        ("stop click", "the task may have been stopped"),
        ("approve click", "your yes may have arrived"),
        ("decline click", "your no may have arrived"),
        ("end-task click", "the task may have ended"),
        ("answer-form submit", "your answer may have arrived"),
        ("message-form submit", "your note may have arrived"),
    ],
)
def test_a_dropped_reply_to_a_button_says_what_may_have_happened(press: str, maybe: str) -> None:
    seen = _press(press, "drop")
    words = f"Operon gave no good answer; {maybe}. Check the task before you try again."
    assert (seen["pressed"], seen["polled"], seen["failedPoll"]) == (words, words, words)
    assert (seen["answer"], seen["message"]) == ("blue", "use the red one")
    assert seen["after"] == ""


@pytest.mark.parametrize("press", ["answer-form submit", "stop click"])
def test_a_refused_button_keeps_operons_own_words(press: str) -> None:
    seen = _press(press, [409, {"detail": "That question is old"}])
    assert seen["pressed"] == "That question is old"
    assert seen["polled"] == "" and seen["answer"] == "blue"


@pytest.mark.parametrize("away", ["other", "list"])
def test_a_lost_reply_for_a_task_no_longer_open_names_that_task(away: str) -> None:
    long = "order the usual weekly groceries from the shop near the office, then tell me"
    seen = _press("stop click", "drop", hold=True, away=away, intent=long)
    words = (f'Operon gave no good answer about "{long[:60]}..."; the task may have been stopped. '
             "Check that task before you try again.")
    failed = f"Failed to fetch {words}" if away == "other" else words  # the open task cannot be read
    assert (seen["pressed"], seen["polled"], seen["failedPoll"]) == (words, words, failed)
    assert (seen["shown"], seen["runId"]) == ((["run"], "other") if away == "other" else (["home"], None))
    assert seen["after"] == ""


def test_a_press_before_the_task_has_loaded_never_names_the_previous_one() -> None:
    seen = _press("stop click", "drop", unread=True, hold=True, away="list")
    assert seen["pressed"] == ("Operon gave no good answer about another task; the task may have been stopped. "
                               "Check that task before you try again.")
    assert seen["shown"] == ["home"]


@pytest.mark.parametrize(
    "unpaired",
    [{"unauth": "look"}, {"unauth": "shot"}, {"hold": True, "unpairWhileOut": True}],
    ids=["look-after", "screenshot-only", "while-the-post-is-out"],
)
def test_an_unpaired_phone_shows_the_servers_words_over_a_lost_reply(unpaired: dict[str, Any]) -> None:
    seen = _press("stop click", "drop", **unpaired)
    words = "Pair this phone again"
    assert (seen["pressed"], seen["polled"], seen["failedPoll"]) == (words, words, words)
    assert seen["shown"] == ["pair"]


# KAN-697: several presses at once. Every POST is held until a step drops or answers it.
STEPS = r"""
const vm = require("vm");
const src = require("fs").readFileSync(process.argv[1], "utf8");
const steps = JSON.parse(process.argv[2]);
const ids = {};
const listeners = {};
const $ = (id) => ids[id] || (ids[id] = {
  textContent: "", value: "", hidden: false, checked: false,
  replaceChildren() {}, append() {},
  addEventListener(event, handler) { listeners[id + " " + event] = handler; },
});
const posts = [];
const held = [];
let key = "device-key";
let unpaired = false;
let broken = false;
const reply = (status, body) => ({
  ok: status < 400, status, statusText: "Status " + status, json: async () => body,
});
const fetch = async (path, options) => {
  if (options.method === "POST") {
    posts.push(path);
    return new Promise((resolve, reject) => held.push({ resolve, reject }));
  }
  if (broken) throw new TypeError("Failed to fetch");
  if (unpaired) return reply(401, { detail: "Pair this phone again" });
  if (path === "/api/runs") return reply(200, { runs: [] });
  const id = path.split("/")[3];
  return reply(200, { run_id: id, intent: id + " task", state_label: "Working", steps: [], done: false,
                      waiting: { kind: "question", question: "q" } });
};
const context = {
  document: { getElementById: $, createElement: () => ({ addEventListener() {}, append() {} }) },
  localStorage: { getItem: () => key, removeItem() { key = null; } },
  setTimeout: () => 1, clearTimeout() {}, URL, fetch,
};
const settle = () => new Promise((resolve) => setTimeout(resolve, 10));
(async () => {
  vm.createContext(context);
  vm.runInContext(src, context);
  await settle();
  context.attempt(() => context.open("old"));
  await settle();
  $("intent").value = "buy milk";
  const notes = [];
  for (const [step, which, status, body] of steps) {
    if (step === "press") listeners[which]({ preventDefault() {} });
    if (step === "open") context.attempt(() => context.open(which));
    if (step === "drop") held[which].reject(new TypeError("Failed to fetch"));
    if (step === "answer") held[which].resolve(reply(status, body));
    if (step === "poll") context.poll();
    if (step === "unpair") unpaired = true;
    if (step === "break") broken = true;
    await settle();
    if (step === "see") notes.push($("note").textContent);
  }
  console.log(JSON.stringify({ notes, posts, shown: ["pair", "home", "run"].filter((id) => !$(id).hidden) }));
})();
"""

PAUSE = ["press", "pause click"]
NOTE = ["press", "message-form submit"]
BACK = ["press", "back click"]
START = ["press", "start-form submit"]
SEE = ["see"]
POLL = ["poll"]
ENDED = [409, {"detail": "This task has ended"}]
PAUSED_HERE = "Operon gave no good answer; the task may have been paused. Check the task before you try again."
PAUSED_OLD = ('Operon gave no good answer about "old task"; the task may have been paused. '
              "Check that task before you try again.")


def _steps(*steps: list[Any]) -> dict[str, Any]:
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    result = subprocess.run([node, "-e", STEPS, str(PAGE), json.dumps(steps)],
                            capture_output=True, text=True, encoding="utf-8", check=False, timeout=30)
    assert result.returncode == 0, result.stderr
    seen: dict[str, Any] = json.loads(result.stdout)
    return seen


@pytest.mark.parametrize("first", [0, 1], ids=["pause-lost-first", "start-lost-first"])
def test_two_lost_presses_both_show_the_newest_first(first: int) -> None:
    seen = _steps(PAUSE, BACK, START, ["drop", first], ["drop", 1 - first], SEE, POLL, SEE, BACK, SEE)
    both = f"{MAY_HAVE_STARTED} {PAUSED_OLD}"
    assert seen["notes"] == [both, both, ""]  # the next press clears it all
    assert seen["posts"] == ["/api/runs/old/pause", "/api/runs"]


@pytest.mark.parametrize(
    "replies",
    [[["answer", 1, *ENDED], ["drop", 0]], [["drop", 0], ["answer", 1, *ENDED]]],
    ids=["lost-after-the-refusal", "lost-before-it"],
)
def test_an_older_lost_reply_does_not_hide_a_newer_refusal(replies: list[Any]) -> None:
    seen = _steps(PAUSE, NOTE, *replies, SEE, POLL, SEE)
    assert seen["notes"] == [f"This task has ended {PAUSED_HERE}", PAUSED_HERE]
    assert len(seen["posts"]) == 2


def test_an_older_refusal_names_its_task_after_a_newer_lost_start() -> None:
    seen = _steps(PAUSE, BACK, START, ["drop", 1], ["answer", 0, *ENDED], SEE)
    assert seen["notes"] == [f'{MAY_HAVE_STARTED} About "old task": This task has ended']


def test_a_slow_good_start_makes_the_lost_words_name_their_task() -> None:
    seen = _steps(BACK, START, ["open", "other"], PAUSE, ["drop", 1], SEE,
                  ["answer", 0, 202, {"run_id": "new"}], SEE)
    assert seen["notes"] == [PAUSED_HERE, PAUSED_OLD.replace("old task", "other task")]
    assert seen["shown"] == ["run"]


def test_a_start_warning_stays_after_the_pairing_words() -> None:
    seen = _steps(BACK, START, ["unpair"], ["drop", 0], SEE)
    assert seen["notes"] == [f"Pair this phone again {MAY_HAVE_STARTED}"]
    assert seen["shown"] == ["pair"]


@pytest.mark.parametrize("first", [0, 1])
def test_two_lost_presses_of_one_button_show_the_words_once(first: int) -> None:
    seen = _steps(PAUSE, PAUSE, ["drop", first], ["drop", 1 - first], SEE)
    assert seen["notes"] == [PAUSED_HERE]
    assert len(seen["posts"]) == 2


@pytest.mark.parametrize(
    "order",
    [[["drop", 0], ["break"], POLL], [["break"], POLL, ["drop", 0]]],
    ids=["read-fails-after", "read-fails-before"],
)
def test_older_words_do_not_hide_that_the_open_task_cannot_be_read(order: list[Any]) -> None:
    seen = _steps(PAUSE, BACK, ["open", "other"], *order, SEE)
    assert seen["notes"] == [f"Failed to fetch {PAUSED_OLD}"]
