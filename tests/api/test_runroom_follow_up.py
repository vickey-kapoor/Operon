"""KAN-554: once a run has ended, the Run room's message box starts a follow-up task.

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
const code = between("  function setText(", "  // ---- the API key")
  + between("  // ---- which model a task uses", "  // ---- options of a new task")
  + between("  function ApiError", "  function detailText")
  + between("  // ---- the message box", "  function loadReportOnce(");
const els = {};
["message-input", "message-send", "message-note", "message-label", "composer", "mode-select", "follow-hint", "follow-model-row"]
  .forEach((id) => { els[id] = { value: "", disabled: false, hidden: false, textContent: "", placeholder: "" }; });
const calls = [], went = [];
const ctx = {
  currentRunId: "r1", lastRun: { done: true, environment: "desktop" }, settings: { maxSteps: 10 }, server: { mode: "auto" },
  $: (id) => els[id],
  api(path, opts) { calls.push([path, opts.body]); return Promise.resolve({ run_id: "r2" }); },
  refreshRuns() {}, navigate(to) { went.push(to); }, inControl() { return false; }, toggleControl() {}, say() {},
  encodeURIComponent,
};
vm.createContext(ctx);
vm.runInContext(code, ctx);
// The one-answer guard reaches for the card's buttons: an element a stand-in page lacks holds none.
{ const real = ctx.$; ctx.$ = (id) => { const n = real(id) || {}; if (!n.querySelectorAll) n.querySelectorAll = () => []; return n; }; }
if (!ctx.isWide) ctx.isWide = () => true;
if (!ctx.scroller) ctx.scroller = () => ctx.$("talk");
for (const [name, stand_in] of Object.entries({ setComposer() {}, document: {}, lastRun: null })) if (!(name in ctx)) ctx[name] = stand_in;
if (!ctx.window) ctx.window = { alert() {} };
(async () => {
  vm.runInContext("setComposer", ctx)({ done: true });
  const shown = { hint: els["message-input"].placeholder,
    typing: !els["message-input"].disabled, label: els["message-label"].textContent, panel: !els.composer.hidden,
    note: els["follow-hint"].hidden ? "" : els["follow-hint"].textContent };
  els["message-input"].value = "now also do this";
  vm.runInContext("sendMessage", ctx)({ preventDefault() {} });
  await new Promise((r) => setImmediate(r));
  const first = calls.slice();
  // A message still being typed when the run ends: the first Send only says so.
  calls.length = 0;
  ctx.lastRun = { done: false };
  els["message-input"].value = "";  // another run: the box starts empty
  vm.runInContext("setComposer", ctx)(ctx.lastRun);
  els["message-input"].value = "click the other button";
  ctx.lastRun = { done: true, environment: "desktop" };
  vm.runInContext("setComposer", ctx)(ctx.lastRun);
  vm.runInContext("sendMessage", ctx)({ preventDefault() {} });
  const held = { calls: calls.length, note: els["message-note"].textContent, shown: !els["message-note"].hidden,
    draft: els["message-input"].value };
  vm.runInContext("sendMessage", ctx)({ preventDefault() {} });
  held.callsAfterSecond = calls.length;
  calls.splice(0, calls.length, ...first);
  // KAN-554: a follow-up of r1 is still in flight when another ended run is opened.
  await new Promise((r) => setImmediate(r));
  const other = [];
  for (const outcome of ["resolve", "reject"]) {
    let settle;
    ctx.api = () => new Promise((res, rej) => { settle = outcome === "resolve" ? res : rej; });
    ctx.currentRunId = "r1";
    ctx.lastRun = { done: true, environment: "desktop" };
    vm.runInContext("setComposer", ctx)(ctx.lastRun);
    els["message-input"].value = "again";
    vm.runInContext("sendMessage", ctx)({ preventDefault() {} });
    ctx.currentRunId = "r9";
    vm.runInContext("setComposer", ctx)(ctx.lastRun);
    const during = els["message-send"].disabled;
    ctx.currentRunId = "r1";                                  // back: its own answer is still on its way
    vm.runInContext("setComposer", ctx)(ctx.lastRun);
    const back = els["message-send"].disabled;
    ctx.currentRunId = "r9";
    settle(outcome === "resolve" ? { run_id: "r2" } : new Error("no"));
    await new Promise((r) => setImmediate(r));
    other.push([during, back, els["message-send"].disabled]);
  }
  console.log(JSON.stringify({ shown, calls, went: went.slice(0, 1), held, other }));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_an_ended_run_takes_a_follow_up_task(tmp_path: Path) -> None:
    driver = tmp_path / "driver.js"
    driver.write_text(DRIVER, encoding="utf-8")
    done = subprocess.run(["node", str(driver), str(JS)], capture_output=True, text=True, timeout=30, check=True)
    out = json.loads(done.stdout)

    assert out["shown"] == {"hint": "What should I do next?", "typing": True,
                           "label": "What should I do next?", "panel": True,
                           "note": "Starts a new task right away. It knows what this one did. Ask me is set to never. "
                                   "Blocked actions still stop, and the intent check, if on, can still ask."}
    assert out["calls"] == [["/app/api/runs", {
        "intent": "now also do this", "environment": "desktop", "max_steps": 10, "follow_up_of": "r1"}]]
    assert out["went"] == ["/app/runs/r2"]
    assert out["held"]["calls"] == 0 and out["held"]["shown"]
    assert out["held"]["note"] == "This changed while you were typing. Press Send again to start a new task with it."
    assert out["held"]["draft"] == "click the other button" and out["held"]["callsAfterSecond"] == 1
    assert out["other"] == [[False, True, False], [False, True, False]]  # only the run that is waiting is off
