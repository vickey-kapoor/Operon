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
const code = between("  function sendTask(ev)", "  function stopRunWork")
  + between("  function sendMessage(ev)", "  function loadReportOnce(");
const els = {};
const mk = (o) => Object.assign({ value: "", disabled: false, hidden: false, textContent: "" }, o);
["task-input", "message-input", "send", "message-send", "message-note", "home-error", "mode-select"]
  .forEach((id) => { els[id] = mk({}); });
els["mode-select"].value = "";
const pending = [];
const ctx = {
  currentRunId: "r1", lastRun: null, settings: { maxSteps: 10 },
  $: (id) => els[id],
  document: { querySelector: () => ({ value: "browser" }) },
  api() { return new Promise((res, rej) => pending.push({ res, rej })); },
  refreshRuns() {}, navigate() {},
  inControl() { return false; }, toggleControl() {},
  encodeURIComponent,
};
vm.createContext(ctx);
vm.runInContext(code, ctx);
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
