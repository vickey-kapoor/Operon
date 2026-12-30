"""KAN-575: the Run room's question card and the CLI's prompt send words to ``/answer`` and approve nothing."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from operon import cli

JS = Path(__file__).resolve().parents[2] / "src" / "operon" / "api" / "runroom" / "runroom.js"

_PAGE = r"""
const fs = require("fs");
const vm = require("vm");
const src = fs.readFileSync(process.argv[2], "utf8");
function between(x, y) { const i = src.indexOf(x); return src.slice(i, src.indexOf(y, i)); }
function el(tag, cls, text) {
  let own = text || "";
  return {
    tag, className: cls || "", children: [], on: {}, value: "",
    appendChild(c) { this.children.push(c); return c; },
    setAttribute() {}, focus() {},
    addEventListener(name, fn) { this.on[name] = fn; },
    get firstChild() { return this.children[0] || null; },
    querySelector() { return null; },
    get textContent() { return own; },
    set textContent(v) { own = v; this.children = []; },
  };
}
function all(n) { return n.children.flatMap((c) => [c, ...all(c)]); }
const sent = [], ids = {};
const $ = (id) => ids[id] || (ids[id] = el("div"));
const ctx = {
  el, $, stepLog: { tail: el("div"), approvalSig: "" }, window: { alert() {} }, refreshNow() {},
  noGoodAnswer: () => false, encodeURIComponent, document: { activeElement: null }, say() {}, renderFollowHint() {},
  setText: (n, t) => { n.textContent = t; }, currentRunId: "r", lastRun: null,
  api: (path, opts) => { sent.push([path.split("/").pop(), opts.body]); return Promise.resolve({}); },
};
vm.createContext(ctx);
vm.runInContext(between("  var CATEGORY_WORDS", "  function refreshNow()")
  + between("  // ---- the message box", "  // The open run may not be the one followed"), ctx);
// The one-answer guard reaches for the card's buttons: an element a stand-in page lacks holds none.
{ const real = ctx.$; ctx.$ = (id) => { const n = real(id) || {}; if (!n.querySelectorAll) n.querySelectorAll = () => []; return n; }; }
if (!ctx.isWide) ctx.isWide = () => true;
if (!ctx.scroller) ctx.scroller = () => ctx.$("talk");
for (const [name, stand_in] of Object.entries({ setComposer() {}, document: {}, lastRun: null })) if (!(name in ctx)) ctx[name] = stand_in;
const nodes = () => all(ctx.stepLog.tail);
const find = (pred) => nodes().find(pred);
const box = $("message-input");
const send = () => ctx.sendMessage({ preventDefault() {} });
const show = (r) => { ctx.lastRun = r; ctx.renderTail(r, []); ctx.setComposer(r); };
"""

DRIVER = _PAGE + r"""
const run = { run_id: "r", status: "waiting_for_user", step_count: 1,
  waiting: { kind: "question", reason: "<b>Which?</b>", question: "q1" } };
show(run);
const card = ctx.stepLog.tail.firstChild;
if (box.placeholder !== "Or type an answer") throw new Error("the box does not say it answers");
// A short question is the card's title itself; a long one has the general title and is shown whole in the card.
if (ctx.askWords(run) !== "<b>Which?</b>") throw new Error("question not the title");
if (!find((n) => n.tag === "h2" && n.textContent === "<b>Which?</b>")) throw new Error("no question shown");
const long = Object.assign({}, run, { waiting: Object.assign({}, run.waiting, { reason: "<b>Which?</b>\nTell me." }) });
if (ctx.askWords(long) !== "Operon has a question") throw new Error("no title");
if (!find((n) => /password or code.*press Take over and type it on screen/.test(n.textContent))) throw new Error("no password warning");
box.value = "half typed";
show(run);
if (ctx.stepLog.tail.firstChild !== card || box.value !== "half typed") throw new Error("a poll redrew the card");
box.value = "  ";
send();
if (sent.length) throw new Error("sent a blank answer");
box.value = " work ";
send();
setTimeout(() => { // the server has to take the first answer before a second one is let through
ctx.stepLog.approvalSig = "";
vm.runInContext("answered = null", ctx);
show(run);
find((n) => n.textContent === "Skip").on.click();
ctx.stepLog.approvalSig = "";
vm.runInContext("answered = null", ctx);
box.value = "";
show(long);
if (!find((n) => n.textContent === "<b>Which?</b>\nTell me.")) throw new Error("question not shown as text");
const want = JSON.stringify([["answer", { text: "work", question: "q1" }], ["approve", { question: "q1" }]]);
if (JSON.stringify(sent) !== want) throw new Error(JSON.stringify(sent));
}, 0);
"""


CHOICES_DRIVER = _PAGE + r"""
const said = [], alerts = [];
let polls = 0, refusal = null;
ctx.say = (runId, text) => said.push([runId, text]);
ctx.window.alert = (words) => alerts.push(words);
ctx.refreshNow = () => { polls++; };
ctx.api = (path, opts) => {
  sent.push([path.split("/").pop(), opts.body]);
  return refusal ? Promise.reject(refusal) : Promise.resolve({});
};
const choices = ["<img src=x onerror=alert(1)>", "See https://example.test", "Neither"];
const asked = (question, extra) => ({ run_id: "r", status: "waiting_for_user", step_count: 1,
  waiting: Object.assign({ kind: "question", reason: "Which?", question: question }, extra) });
const buttons = () => nodes().filter((n) => n.tag === "button");
const labels = () => JSON.stringify(buttons().map((n) => n.textContent));
const fresh = () => { ctx.stepLog.approvalSig = ""; vm.runInContext("answered = null", ctx); };
const settle = () => new Promise((done) => setTimeout(done, 0));
(async () => {
  show(asked("q1", { choices }));
  if (labels() !== JSON.stringify(choices.concat("Skip"))) throw new Error(labels());
  // One look for every choice; markup and links are only ever words.
  const picks = buttons().slice(0, 3);
  if (picks.some((n) => n.className !== "btn-choice" || n.type !== "button" || n.children.length)) throw new Error("choice");
  if (buttons()[3].className !== "btn-decline btn-quiet") throw new Error("Skip is not the quieter one");
  box.value = "half typed";
  const card = ctx.stepLog.tail.firstChild;
  show(asked("q1", { choices }));
  if (ctx.stepLog.tail.firstChild !== card) throw new Error("a poll redrew the card");
  // The server withholds the choices of the same question once one became a saved secret: the buttons go too.
  show(asked("q0", { choices }));
  show(asked("q0"));
  if (labels() !== JSON.stringify(["Skip"])) throw new Error("a withheld choice stayed: " + labels());
  show(asked("q1", { choices }));
  picks.splice(0, 3, ...buttons().slice(0, 3));
  picks[0].on.click();
  picks[0].on.click();
  picks[1].on.click();
  buttons()[3].on.click();
  await settle();
  const want = JSON.stringify([["answer", { text: choices[0], question: "q1" }]]);
  if (JSON.stringify(sent) !== want) throw new Error(JSON.stringify(sent));
  if (JSON.stringify(said) !== JSON.stringify([["r", choices[0]]])) throw new Error(JSON.stringify(said));
  if (box.value !== "half typed") throw new Error("the draft is gone");
  if (ctx.stepLog.tail.firstChild.textContent !== "You answered. Continuing\u2026") throw new Error("no line");

  // A refused click: the reason is told, nothing is quoted as typed, and the run's new question is drawn.
  fresh();
  show(asked("q2", { choices }));
  refusal = { status: 409, detail: "The question changed" };
  const before = polls;
  ctx.currentRunId = "r";
  buttons()[2].on.click();
  await settle();
  if (polls !== before + 1 || JSON.stringify(alerts) !== '["The question changed"]') throw new Error(JSON.stringify(alerts));
  if (said.length !== 1) throw new Error("a refused answer is shown as said");
  // The same, after the person opened another task.
  refusal = { status: 409, detail: "The question changed" };
  buttons()[2].on.click();
  ctx.currentRunId = "other";
  await settle();
  if (alerts[1] !== "About the task you left: The question changed") throw new Error(alerts[1]);
  ctx.currentRunId = "r";
  show(asked("q3", { choices: ["New one", "New two"] }));
  if (labels() !== '["New one","New two","Skip"]') throw new Error(labels());

  // No choices: the card is as it was.
  fresh();
  show(asked("q4", {}));
  if (labels() !== '["Skip"]') throw new Error(labels());
  if (buttons()[0].className !== "btn-decline") throw new Error("the card without choices changed");
})().catch((e) => { console.error(e.stack || e); process.exit(1); });
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
@pytest.mark.parametrize("script", [DRIVER, CHOICES_DRIVER], ids=["words", "choices"])
def test_the_question_card(tmp_path: Path, script: str) -> None:
    driver = tmp_path / "driver.js"
    driver.write_text(script, encoding="utf-8")
    done = subprocess.run(["node", str(driver), str(JS)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


PHONE = JS.parents[1] / "remote" / "page" / "remote.js"
PHONE_DRIVER = r"""
const fs = require("fs");
const vm = require("vm");
const src = fs.readFileSync(process.argv[2], "utf8");
const ids = {};
const $ = (id) => ids[id] || (ids[id] = { textContent: "", hidden: false, replaceChildren() {} });
const ctx = { $, question: null, document: {} };
vm.createContext(ctx);
vm.runInContext(src.slice(src.indexOf("function render(run)"), src.indexOf("// The picture needs")), ctx);
const show = (waiting) => ctx.render({ intent: "i", state_label: "s", step_count: 1, max_steps: 2, steps: [], waiting });
const line = $("waiting-choices");
show({ kind: "question", reason: "Which?", question: "q1", choices: ["<b>Yes, today</b>", "No"] });
if (line.hidden || line.textContent !== "Possible answers: <b>Yes, today</b> / No") throw new Error(line.textContent);
show({ kind: "question", reason: "Which?", question: "q2" });
if (!line.hidden || line.textContent) throw new Error("the last question's answers stayed");
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
def test_the_phone_page_shows_the_possible_answers_as_text(tmp_path: Path) -> None:
    assert '<p id="waiting-choices" hidden>' in (PHONE.parent / "index.html").read_text(encoding="utf-8")
    driver = tmp_path / "phone.js"
    driver.write_text(PHONE_DRIVER, encoding="utf-8")
    done = subprocess.run(["node", str(driver), str(PHONE)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


PHONE_GAVE_UP = PHONE_DRIVER.split("const line")[0] + r"""
const until = "2026-12-30T22:32:00Z";
show({ kind: "gave_up", reason: "<b>A robot check</b>", question: "q1", until });
const at = new Date(until).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
if ($("waiting-reason").textContent !== "I can't go on.\n<b>A robot check</b>") throw new Error($("waiting-reason").textContent);
if ($("ends-at").textContent !== "If nobody helps, this task ends at " + at + ".") throw new Error($("ends-at").textContent);
if ($("answer-form").hidden || $("end-task").hidden || !$("yes-no").hidden) throw new Error("buttons");
if (!$("message-form").hidden || !$("pause").hidden) throw new Error("a second box");
show({ kind: "question", reason: "Which?", question: "q2" });
if (!$("end-task").hidden || !$("ends-at").hidden || $("message-form").hidden) throw new Error("the give-up stayed");
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
def test_the_phone_page_shows_a_give_up_with_words_and_an_end_button(tmp_path: Path) -> None:
    driver = tmp_path / "phone.js"
    driver.write_text(PHONE_GAVE_UP, encoding="utf-8")
    done = subprocess.run(["node", str(driver), str(PHONE)], capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr


class _Client:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    async def answer(self, run_id, text, question=None):
        self.calls.append(("answer", text, question))
        return {}

    async def approve(self, run_id, plan=None, question=None):
        self.calls.append(("approve", question))
        return {}

    async def stop(self, run_id):
        self.calls.append(("stop",))
        return {}

    async def take_over(self, run_id):
        self.calls.append(("take",))
        return {}


@pytest.mark.parametrize(
    ("typed", "call"),
    [
        ("the work one", ("answer", "the work one", "q1")),
        ("", ("approve", "q1")),
        # A short word is an answer; only a slash word is a command.
        ("s", ("answer", "s", "q1")),
        ("t", ("answer", "t", "q1")),
        ("stop", ("answer", "stop", "q1")),
        ("/stop", ("stop",)),
        ("/take", ("take",)),
    ],
)
async def test_the_terminal_answers_or_continues(typed, call) -> None:
    client, printed, asked = _Client(), [], []
    waiting = {"kind": "question", "reason": "Which?", "question": "q1"}

    def ask(prompt: str) -> str:
        asked.append(prompt)
        return typed

    await cli._answer(client, "r", waiting, ask, printed.append)

    assert client.calls == [call] and printed[0] == "Operon has a question: Which?"
    assert "password or code" in " ".join(printed + asked) and "/take" in asked[0]
    assert not any("Possible answers" in line for line in printed)


async def test_the_terminal_lists_the_possible_answers_and_still_takes_typed_words() -> None:
    client, printed = _Client(), []
    waiting = {"kind": "question", "reason": "Which?", "question": "q1", "choices": ["Yes, today", "No", "Later"]}

    await cli._answer(client, "r", waiting, lambda _prompt: "2", printed.append)

    assert printed[1] == "Possible answers: Yes, today / No / Later"
    assert client.calls == [("answer", "2", "q1")]  # a number is just words: nothing is picked by it


# KAN-634: the card of a run that gave up and waits.
GAVE_UP_DRIVER = _PAGE + r"""
const took = [], said = [];
ctx.toggleControl = (note) => took.push(note);
ctx.inControl = () => false;
ctx.say = (runId, text) => said.push(text);
const until = "2026-12-30T22:32:00Z";
const asked = (question) => ({ run_id: "r", status: "waiting_for_user", step_count: 2,
  waiting: { kind: "gave_up", reason: "<b>A robot check</b>", question: question, until: until } });
const fresh = () => { ctx.stepLog.approvalSig = ""; vm.runInContext("answered = null", ctx); };
const settle = () => new Promise((done) => setTimeout(done, 0));
const button = (label) => find((n) => n.tag === "button" && n.textContent === label);
(async () => {
  const run = asked("q1");
  show(run);
  const card = ctx.stepLog.tail.firstChild;
  if (ctx.askWords(run) !== "I can't go on.") throw new Error("title " + ctx.askWords(run));
  const words = nodes().map((n) => n.textContent).filter(Boolean);
  const at = new Date(until).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  for (const want of ["I can't go on.", "<b>A robot check</b>", "If nobody helps, this task ends at " + at + "."]) {
    if (words.filter((text) => text === want).length !== 1) throw new Error("not once: " + want + " in " + words);
  }
  const classOf = (text) => find((n) => n.textContent === text).className;
  if (classOf("<b>A robot check</b>") !== "ask-text") throw new Error("the reason is not the dark line");
  if (classOf("If nobody helps, this task ends at " + at + ".") !== "approve-why") throw new Error("the end time is not quiet");
  const labels = JSON.stringify(nodes().filter((n) => n.tag === "button").map((n) => [n.textContent, n.className]));
  if (labels !== JSON.stringify([["Take over", "btn-approve"], ["End task", "btn-decline btn-quiet"]])) throw new Error(labels);
  if (box.placeholder !== "Or tell Operon what to try") throw new Error(box.placeholder);
  show(asked("q1"));
  if (ctx.stepLog.tail.firstChild !== card) throw new Error("a poll redrew the card");
  show(asked("q2"));
  if (ctx.stepLog.tail.firstChild === card) throw new Error("a new give-up kept the old card");
  button("Take over").on.click();
  if (JSON.stringify(took) !== '[""]' || sent.length) throw new Error("take over");
  box.value = " try Bing ";
  send();
  await settle();
  fresh();
  show(asked("q3"));
  button("End task").on.click();
  await settle();
  const want = JSON.stringify([["answer", { text: "try Bing", question: "q2" }], ["end", { question: "q3" }]]);
  if (JSON.stringify(sent) !== want) throw new Error(JSON.stringify(sent));
  if (ctx.stepLog.tail.firstChild.textContent !== "You ended the task.") throw new Error("no line");
})().catch((error) => { console.error(error); process.exit(1); });
"""


def test_the_gave_up_card(tmp_path) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    driver = tmp_path / "gave_up.js"
    driver.write_text(GAVE_UP_DRIVER, encoding="utf-8")
    done = subprocess.run([node, str(driver), str(JS)], capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
