"""KAN-575: the Run room's question card and the CLI's prompt send words to ``/answer`` and approve nothing."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from operon import cli

JS = Path(__file__).resolve().parents[2] / "src" / "operon" / "api" / "runroom" / "runroom.js"

DRIVER = r"""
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
const run = { run_id: "r", status: "waiting_for_user", step_count: 1,
  waiting: { kind: "question", reason: "<b>Which?</b>", question: "q1" } };
const nodes = () => all(ctx.stepLog.tail);
const find = (pred) => nodes().find(pred);
const box = $("message-input");
const send = () => ctx.sendMessage({ preventDefault() {} });
const show = (r) => { ctx.lastRun = r; ctx.renderTail(r, []); ctx.setComposer(r); };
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


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
def test_the_question_card(tmp_path: Path) -> None:
    driver = tmp_path / "driver.js"
    driver.write_text(DRIVER, encoding="utf-8")
    done = subprocess.run(["node", str(driver), str(JS)], capture_output=True, text=True)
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
