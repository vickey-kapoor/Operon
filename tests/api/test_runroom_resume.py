"""KAN-558: the Run room lists the runs a restart interrupted and resumes one when asked.

Runs the page's own source in Node with a fake api and a fake DOM: no browser, no server.
"""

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
function between(a, b) {
  const i = src.indexOf(a), j = src.indexOf(b, i);
  if (i < 0 || j < 0) throw new Error("missing " + a);
  return src.slice(i, j);
}
const code = between("  function ApiError", "  function detailText")
  + between("  // ---- runs a restart interrupted", "  // ---- files or a folder")
  + between("  function pillFor(", "  function renderRun(")
  + between("  var CATEGORY_WORDS", "  function refreshNow()")
  + between("  // ONE ANSWER AT A TIME", "  function boxPurpose");

function el(tag, cls, text) {
  let own = text || "";
  return {
    tag, className: cls || "", children: [], on: {}, dataset: {}, value: "", disabled: false, hidden: false,
    appendChild(c) { this.children.push(c); return c; },
    setAttribute(name, v) { this[name] = v; }, getAttribute(name) { return this[name]; }, focus() {},
    addEventListener(name, fn) { this.on[name] = fn; },
    get firstChild() { return this.children[0] || null; },
    querySelector(sel) { return all(this).find((n) => n.className.split(" ").includes(sel.slice(1))) || null; },
    get textContent() { return own; },
    set textContent(v) { own = v; this.children = []; },
  };
}
function all(n) { return n.children.flatMap((c) => [c, ...all(c)]); }

const els = { "message-send": { disabled: false } };
["interrupted", "interrupted-list", "interrupted-error"].forEach((id) => { els[id] = el("div"); });
const calls = [], went = [], alerts = [];
let listed = [], answer;
const ctx = {
  el, $: (id) => els[id], document: { activeElement: null }, stepLog: { tail: el("div"), approvalSig: "" }, currentRunId: null, compared: null,
  getKey: () => "k", encodeURIComponent,
  navigate: (to) => went.push(to),
  refreshNow() {}, refreshRuns() {}, isWide: () => true,
  window: { alert: (t) => alerts.push(t) },
  api(path, opts) {
    calls.push([(opts && opts.method) || "GET", path]);
    if (path === "/app/api/interrupted") return Promise.resolve({ runs: listed });
    return new Promise((res, rej) => { answer = { res, rej }; });
  },
};
vm.createContext(ctx);
vm.runInContext(code, ctx);
// The one-answer guard reaches for the card's buttons: an element a stand-in page lacks holds none.
{ const real = ctx.$; ctx.$ = (id) => { const n = real(id) || {}; if (!n.querySelectorAll) n.querySelectorAll = () => []; return n; }; }
if (!ctx.isWide) ctx.isWide = () => true;
if (!ctx.scroller) ctx.scroller = () => ctx.$("talk");
for (const [name, stand_in] of Object.entries({ setComposer() {}, document: {}, lastRun: null })) if (!(name in ctx)) ctx[name] = stand_in;
const run = (name) => vm.runInContext(name, ctx);
const tick = () => new Promise((r) => setImmediate(r));
const box = () => els["interrupted-list"];
const nodes = (tag) => all(box()).filter((n) => n.tag === tag);
const texts = () => all(box()).map((n) => n.textContent).filter(Boolean);
const posts = () => calls.filter((c) => c[0] === "POST").map((c) => c[1]);
const entry = (i) => ({ run_id: "r" + i, intent: "task " + i, environment: i === 1 ? "desktop" : "browser",
  step_count: i, interrupted_from: "running" });

(async () => {
  const out = {};
  await run("refreshInterrupted")(); await tick();
  out.empty_hidden = els.interrupted.hidden;

  listed = [entry(2), entry(1)];
  await run("refreshInterrupted")(); await tick();
  out.shown = !els.interrupted.hidden;
  out.texts = texts();
  out.posted_by_itself = posts().length;
  nodes("a")[0].on.click({ button: 0, preventDefault() {} });
  out.opened = went.splice(0);

  // Unchanged data is not redrawn; a change while a resume is in flight keeps the button disabled.
  const first = nodes("button")[0];
  await run("refreshInterrupted")(); await tick();
  out.same_node = nodes("button")[0] === first;
  first.on.click();
  out.disabled = first.disabled;
  listed = [entry(3), entry(2), entry(1)];
  await run("refreshInterrupted")(); await tick();
  out.after_redraw = nodes("button").map((b) => b.disabled);
  nodes("button")[1].on.click();  // even if it could be pressed, it sends nothing
  out.posts = posts().splice(0);
  answer.res({ run_id: "r2" }); await tick();
  out.went = went.splice(0);

  // The server's own words, then no good answer: the button comes back and nothing is sent again.
  calls.length = 0;
  listed = [entry(1)];
  await run("refreshInterrupted")(); await tick();
  nodes("button")[0].on.click();
  answer.rej({ status: 409, detail: "owned by another process", said: true }); await tick();
  out.refused = [els["interrupted-error"].textContent, nodes("button")[0].disabled];
  nodes("button")[0].on.click();
  listed = [];  // it did resume, so it is no longer listed
  answer.rej({ status: 0 }); await tick();
  await run("refreshInterrupted")(); await tick();
  out.lost = [els["interrupted-error"].textContent, els.interrupted.hidden];
  out.lost_posts = posts().length;

  listed = Array.from({ length: 25 }, (_, i) => entry(i));
  await run("refreshInterrupted")(); await tick();
  out.capped = nodes("button").length;

  // The run page: an interrupted run has one Resume button and its own pill.
  calls.length = 0;
  ctx.currentRunId = "r1";
  const interrupted = { run_id: "r1", status: "waiting_for_user", step_count: 3,
    state: "needs_you", state_label: "Needs you",
    waiting: { kind: "interrupted", gate: null, reason: "Operon restarted" } };
  const tail = () => ctx.stepLog.tail;
  const buttons = () => all(tail()).filter((n) => n.tag === "button");
  els["run-ask"] = { querySelectorAll: (sel) => sel === "button" ? buttons() : [] };  // the card's own place
  out.pill = run("pillFor")(interrupted);
  // The person had approved this very question just before the server died.
  run("renderTail")({ run_id: "r1", status: "waiting_for_user", step_count: 3,
    waiting: { kind: "approval", gate: "trust", reason: "Buy?", question: "q1" } }, []);
  buttons().find((b) => b.textContent === "Yes").on.click();
  answer.res({}); await tick();
  run("renderTail")(interrupted, []);
  out.card = buttons().map((b) => b.textContent);
  calls.length = 0;
  const resume = buttons()[0];
  resume.on.click();
  out.card_disabled = resume.disabled;
  run("renderTail")(interrupted, []);  // a poll while the request is in flight
  out.card_kept = buttons()[0] === resume;
  answer.res({ run_id: "r1" }); await tick();
  out.card_posts = posts();
  // It had been waiting, so it pauses again at the same step with the same question.
  run("renderTail")({ run_id: "r1", status: "waiting_for_user", step_count: 3,
    waiting: { kind: "approval", gate: "trust", reason: "Buy?", question: "q1" } }, []);
  out.repaused = buttons().map((b) => b.textContent);

  ctx.stepLog.approvalSig = ""; tail().textContent = "";
  run("renderTail")(interrupted, []);
  buttons()[0].on.click();
  answer.rej({ status: 0 }); await tick();
  out.card_lost = [alerts.pop(), buttons()[0].disabled];
  console.log(JSON.stringify(out));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_interrupted_runs_are_listed_and_resumed_only_on_a_click(tmp_path: Path) -> None:
    driver = tmp_path / "driver.js"
    driver.write_text(DRIVER, encoding="utf-8")
    done = subprocess.run(
        ["node", str(driver), str(JS)], capture_output=True, text=True, encoding="utf-8", timeout=30, check=True
    )
    out = json.loads(done.stdout)

    assert out["empty_hidden"] is True and out["shown"] is True
    assert out["texts"] == [
        "task 2", "2 steps done \u00b7 browser", "Resume", "task 1", "1 step done \u00b7 desktop", "Resume"]
    assert out["posted_by_itself"] == 0
    assert out["opened"] == ["/app/runs/r2"]
    assert out["same_node"] is True and out["disabled"] is True
    assert out["after_redraw"] == [False, True, False]
    assert out["posts"] == ["/app/api/runs/r2/resume-interrupted"]
    assert out["went"] == ["/app/runs/r2"]
    assert out["refused"] == ["owned by another process", False]
    assert "may have resumed" in out["lost"][0] and out["lost"][1] is False
    assert out["lost_posts"] == 2
    assert out["capped"] == 20
    assert out["pill"] == {"text": "Needs you", "kind": "waiting"}
    assert out["card"] == ["Resume"] and out["card_disabled"] is True and out["card_kept"] is True
    assert out["card_posts"] == ["/app/api/runs/r1/resume-interrupted"]
    assert out["repaused"] == ["Yes", "No"]
    assert "may have resumed" in out["card_lost"][0] and out["card_lost"][1] is False
