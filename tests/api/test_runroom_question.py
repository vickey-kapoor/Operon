"""KAN-473: the Run room sends the question it answers, and shows the new one when its answer is refused.

Runs the page's own approve card and tail code in Node with a fake DOM."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

JS = Path(__file__).resolve().parents[2] / "src" / "operon" / "api" / "runroom" / "runroom.js"

DRIVER = r"""
const fs = require("fs");
const vm = require("vm");
const src = fs.readFileSync(process.argv[2], "utf8");
const a = src.indexOf("  var CATEGORY_WORDS"), b = src.indexOf("  function refreshNow()", a);
if (a < 0 || b < 0) throw new Error("missing card code");

function el(tag, cls, text) {
  let own = text || "";
  const node = {
    tag, className: cls || "", children: [], on: {}, value: "",
    appendChild(c) { this.children.push(c); return c; },
    setAttribute() {}, focus() {},
    addEventListener(name, fn) { this.on[name] = fn; },
    get firstChild() { return this.children[0] || null; },
    querySelector(sel) { return all(this).find((n) => n.className.split(" ").includes(sel.slice(1))) || null; },
    get textContent() { return own; },
    set textContent(v) { own = v; this.children = []; },
  };
  return node;
}
function all(n) { return n.children.flatMap((c) => [c, ...all(c)]); }

let sent, seen, refuse;
const ids = {};
const $ = (id) => ids[id] || (ids[id] = el("div"));
const ctx = {
  $, document: { activeElement: null }, say() {}, renderFollowHint() {}, setText: (n, t) => { n.textContent = t; },
  currentRunId: "r1", lastRun: null,
  el, stepLog: { tail: el("div"), approvalSig: "" },
  window: { alert: (t) => seen.push("alert: " + t) },
  refreshNow: () => seen.push("refreshNow"),
  noGoodAnswer: () => false,
  encodeURIComponent,
  api: (path, opts) => {
    sent.push([path.split("/").pop(), opts.body]);
    return refuse ? Promise.reject({ status: 409, detail: "something else" }) : Promise.resolve({});
  },
};
vm.createContext(ctx);
const c = src.indexOf("  // ---- the message box"), d = src.indexOf("  // The open run may not be the one followed", c);
vm.runInContext(src.slice(a, b) + src.slice(c, d), ctx);
// The one-answer guard reaches for the card's buttons: an element a stand-in page lacks holds none.
{ const real = ctx.$; ctx.$ = (id) => { const n = real(id) || {}; if (!n.querySelectorAll) n.querySelectorAll = () => []; return n; }; }
if (!ctx.isWide) ctx.isWide = () => true;
if (!ctx.scroller) ctx.scroller = () => ctx.$("talk");
for (const [name, stand_in] of Object.entries({ setComposer() {}, document: {}, lastRun: null })) if (!(name in ctx)) ctx[name] = stand_in;

const tail = () => ctx.stepLog.tail;
const button = (label) => all(tail()).find((n) => n.tag === "button" && n.textContent === label);
const shown = () => all(tail()).map((n) => n.textContent).filter(Boolean);
const tick = () => new Promise((done) => setTimeout(done, 0));
function reset() {
  sent = []; seen = []; refuse = false;
  ctx.stepLog.approvalSig = ""; tail().textContent = "";
  vm.runInContext("answered = null", ctx);
}
function run(question, extra, step) {
  return { run_id: "r1", status: "waiting_for_user", step_count: step || 0,
           waiting: Object.assign({ kind: "needs_you", reason: "Same words", question }, extra),
           plan: { steps: [{ text: "Click Save" }] } };
}
const press = async (label) => { button(label).on.click(); await tick(); };

(async () => {
  const out = {};
  reset();
  ctx.renderTail(run("q1"), []);
  await press("Continue");
  out.approve = sent;

  // Two questions with the same words: the card is redrawn, so its button answers the new one.
  reset();
  ctx.renderTail(run("q1"), []);
  ctx.renderTail(run("q2"), []);
  await press("Continue");
  out.redrawn = sent;

  // After an answer, the same question is an old poll; another one is drawn at the same step.
  reset();
  ctx.renderTail(run("q1"), []);
  await press("Continue");
  ctx.renderTail(run("q1"), []);
  out.old_poll = !!button("Continue");
  ctx.renderTail(run("q2"), []);
  out.new_question = !!button("Continue");

  reset();
  refuse = true;
  ctx.renderTail(run("q1"), []);
  await press("Continue");
  out.refused = seen;

  reset();
  ctx.renderTail(run(undefined, { kind: "asking" }), []);
  out.asking = [!!button("Continue"), !!button("Yes"), shown()];

  reset();
  ctx.renderTail(run("p1", { kind: "plan" }), []);
  await press("Start");
  out.plan = sent;
  reset();
  ctx.renderTail(run("p1", { kind: "plan" }), []);
  ctx.renderTail(run("p2", { kind: "plan" }), []);
  await press("Start");
  out.plan_redrawn = sent[0][1].question;

  // Words from the message box decline with their question, on an OK card and on a plan; a bare one sends none.
  const decline = async (kind, question, words, button) => {
    reset();
    ctx.lastRun = run(question, { kind });
    ctx.renderTail(ctx.lastRun, []);
    $("message-input").value = words;
    if (button) button_(button);
    else ctx.sendMessage({ preventDefault() {} });
    await tick();
    return sent;
  };
  const button_ = (label) => button(label).on.click();
  out.declined = await decline("approval", "q1", " savings, go ahead ");
  out.plan_declined = await decline("plan", "p1", "search first");
  out.bare = await decline("approval", "q1", "  ", "No");
  console.log(JSON.stringify(out));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_run_room_answers_the_question_it_shows(tmp_path: Path) -> None:
    driver = tmp_path / "question.js"
    driver.write_text(DRIVER, encoding="utf-8")
    proc = subprocess.run(
        ["node", str(driver), str(JS)], capture_output=True, text=True, encoding="utf-8", check=False
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["approve"] == [["approve", {"question": "q1"}]]
    assert out["redrawn"] == [["approve", {"question": "q2"}]]
    assert out["old_poll"] is False and out["new_question"] is True
    assert out["refused"] == ["refreshNow", "alert: something else"]
    assert out["asking"] == [False, False, ["\u2026", "Waiting for you"]]
    assert out["plan"] == [["approve", {"question": "p1", "plan": ["Click Save"]}]]
    assert out["plan_redrawn"] == "p2"
    assert out["declined"] == [["decline", {"note": "savings, go ahead", "question": "q1"}]]
    assert out["plan_declined"] == [["decline", {"note": "search first", "question": "p1"}]]
    assert out["bare"] == [["decline", {}]]
