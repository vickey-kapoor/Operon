"""KAN-391: a draft typed while a message or task is sending must survive the earlier request's success.

Runs the page's own sendMessage/sendTask source in Node with a fake api and a fake DOM: no browser, no server.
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
const code = between("  function ApiError", "  function detailText")  // the failure path asks noGoodAnswer
  + between("  // ---- which model a task uses", "  // ---- options of a new task")
  + between("  function sendTask(ev)", "  function stopRunWork")
  + between("  // ---- the message box", "  function loadReportOnce(");
const els = {};
const mk = (o) => Object.assign({ value: "", disabled: false, hidden: false, textContent: "" }, o);
["task-input", "message-input", "send", "message-send", "message-note", "home-error", "mode-select", "review-plan"]
  .forEach((id) => { els[id] = mk({}); });
els["mode-select"].value = "";
const pending = [];
const ctx = {
  currentRunId: "r1", lastRun: null, settings: { maxSteps: 10 }, server: {},
  $: (id) => els[id],
  document: { querySelector: () => ({ value: "browser" }) },
  api() { return new Promise((res, rej) => pending.push({ res, rej })); },
  refreshRuns() {}, navigate() {},
  given: { files: [], folder: null }, renderGiven() {}, renderOptions() {},
  inControl() { return false; }, toggleControl() {}, say() {},
  encodeURIComponent,
};
vm.createContext(ctx);
vm.runInContext(code, ctx);
// The one-answer guard reaches for the card's buttons: an element a stand-in page lacks holds none.
{ const real = ctx.$; ctx.$ = (id) => { const n = real(id) || {}; if (!n.querySelectorAll) n.querySelectorAll = () => []; return n; }; }
if (!ctx.isWide) ctx.isWide = () => true;
if (!ctx.scroller) ctx.scroller = () => ctx.$("talk");
for (const [name, stand_in] of Object.entries({ setComposer() {}, document: {}, lastRun: null })) if (!(name in ctx)) ctx[name] = stand_in;
const tick = () => new Promise((r) => setImmediate(r));
const ev = { preventDefault() {} };
(async () => {
  const out = {};
  els["message-input"].value = "first";
  vm.runInContext("sendMessage", ctx)(ev);
  els["message-input"].value = "second draft";   // typed while the POST is in flight
  pending.shift().res({});
  await tick(); await tick();
  out.messageDraft = els["message-input"].value;

  els["message-input"].value = "again";
  vm.runInContext("sendMessage", ctx)(ev);
  pending.shift().res({});                         // untouched: cleared as before
  await tick(); await tick();
  out.messageCleared = els["message-input"].value;

  els["message-input"].value = "fail";
  vm.runInContext("sendMessage", ctx)(ev);
  pending.shift().rej({ status: 500 });
  await tick(); await tick();
  out.messageKeptOnFailure = els["message-input"].value;

  els["task-input"].value = "task one";
  vm.runInContext("sendTask", ctx)(ev);
  els["task-input"].value = "task two draft";
  pending.shift().res({ run_id: "x" });
  await tick(); await tick();
  out.taskDraft = els["task-input"].value;
  console.log(JSON.stringify(out));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_draft_typed_while_sending_is_kept(tmp_path: Path) -> None:
    driver = tmp_path / "driver.js"
    driver.write_text(DRIVER, encoding="utf-8")
    out = subprocess.run(
        ["node", str(driver), str(JS)], capture_output=True, text=True, encoding="utf-8", check=True
    ).stdout
    got = json.loads(out)
    assert got["messageDraft"] == "second draft"
    assert got["messageCleared"] == ""
    assert got["messageKeptOnFailure"] == "fail"
    assert got["taskDraft"] == "task two draft"


HANDBACK = r"""
const fs = require("fs");
const vm = require("vm");
const src = fs.readFileSync(process.argv[2], "utf8");
function between(a, b) {
  const i = src.indexOf(a), j = src.indexOf(b, i);
  if (i < 0 || j < 0) throw new Error("missing " + a);
  return src.slice(i, j);
}
const code = between("  function toggleControl(noteText)", "  function sendInput(body)")
  + between("  // ONE ANSWER AT A TIME", "  function boxPurpose");
const els = {};
const mk = (o) => Object.assign({ value: "", disabled: false, hidden: false, textContent: "" }, o);
["message-input", "message-send", "control-btn", "control-error"].forEach((id) => { els[id] = mk({}); });
const pending = [], said = [];
const ctx = {
  currentRunId: "r1",
  lastRun: { run_id: "r1", in_takeover: true, done: false },
  control: { queue: Promise.resolve(), busy: false, wheelTimer: null },
  $: (id) => els[id],
  inControl() { return true; },
  heldDraft() { return false; }, say(runId, text) { said.push(text); }, document: { activeElement: null },
  controlError() {},
  flushPointer() {},
  api() { return new Promise((res, rej) => pending.push({ res, rej })); },
  refreshNow() {},
  window: { alert() {} },
  encodeURIComponent,
};
vm.createContext(ctx);
vm.runInContext(code, ctx);
// The one-answer guard reaches for the card's buttons: an element a stand-in page lacks holds none.
{ const real = ctx.$; ctx.$ = (id) => { const n = real(id) || {}; if (!n.querySelectorAll) n.querySelectorAll = () => []; return n; }; }
if (!ctx.isWide) ctx.isWide = () => true;
if (!ctx.scroller) ctx.scroller = () => ctx.$("talk");
for (const [name, stand_in] of Object.entries({ setComposer() {}, document: {}, lastRun: null })) if (!(name in ctx)) ctx[name] = stand_in;
const tick = () => new Promise((r) => setImmediate(r));
(async () => {
  const out = {};
  els["message-input"].value = "note";
  vm.runInContext("toggleControl", ctx)();
  els["message-input"].value = "later draft";
  await tick();
  pending.shift().res({ run_id: "r1", in_takeover: false });
  await tick(); await tick(); await tick();
  out.kept = els["message-input"].value;

  ctx.control.busy = false;
  ctx.lastRun.in_takeover = true;
  els["message-input"].value = "note";
  vm.runInContext("toggleControl", ctx)();
  await tick();
  pending.shift().res({ run_id: "r1", in_takeover: false });
  await tick(); await tick(); await tick();
  out.cleared = els["message-input"].value;

  ctx.control.busy = false;
  ctx.lastRun.in_takeover = true;
  els["message-input"].value = "note";
  vm.runInContext("toggleControl", ctx)();
  ctx.currentRunId = "r2";
  els["message-input"].value = "note";
  await tick();
  pending.shift().res({ run_id: "r1", in_takeover: false });
  await tick(); await tick(); await tick();
  out.otherRun = els["message-input"].value;
  out.said = said;
  console.log(JSON.stringify(out));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_draft_typed_while_handing_back_is_kept(tmp_path: Path) -> None:
    driver = tmp_path / "handback.js"
    driver.write_text(HANDBACK, encoding="utf-8")
    out = subprocess.run(
        ["node", str(driver), str(JS)], capture_output=True, text=True, encoding="utf-8", check=True
    ).stdout
    got = json.loads(out)
    assert got["kept"] == "later draft"
    assert got["cleared"] == ""
    assert got["otherRun"] == "note"
    assert got["said"] == ["note", "note", "note"]  # the note shows in the conversation once the server took it
