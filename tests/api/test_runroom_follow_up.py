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
const code = between("  function ApiError", "  function detailText")
  + between("  function setComposer(run)", "  function stopRun()")
  + between("  function sendMessage(ev)", "  function loadReportOnce(");
const els = {};
["message-input", "message-send", "message-note", "composer-stop", "mode-select"]
  .forEach((id) => { els[id] = { value: "", disabled: false, hidden: false, textContent: "", placeholder: "" }; });
const calls = [], went = [];
const ctx = {
  currentRunId: "r1", lastRun: { done: true, environment: "desktop" }, settings: { maxSteps: 10 },
  $: (id) => els[id],
  api(path, opts) { calls.push([path, opts.body]); return Promise.resolve({ run_id: "r2" }); },
  refreshRuns() {}, navigate(to) { went.push(to); }, inControl() { return false; }, toggleControl() {},
  encodeURIComponent,
};
vm.createContext(ctx);
vm.runInContext(code, ctx);
(async () => {
  vm.runInContext("setComposer", ctx)({ done: true });
  const shown = { button: els["message-send"].textContent, hint: els["message-input"].placeholder,
    typing: !els["message-input"].disabled, stop: !els["composer-stop"].disabled };
  els["message-input"].value = "now also do this";
  vm.runInContext("sendMessage", ctx)({ preventDefault() {} });
  await new Promise((r) => setImmediate(r));
  const first = calls.slice();
  // A message still being typed when the run ends: the first Send only says so.
  calls.length = 0;
  ctx.lastRun = { done: false };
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
  console.log(JSON.stringify({ shown, calls, went: went.slice(0, 1), held }));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_an_ended_run_takes_a_follow_up_task(tmp_path: Path) -> None:
    driver = tmp_path / "driver.js"
    driver.write_text(DRIVER, encoding="utf-8")
    done = subprocess.run(["node", str(driver), str(JS)], capture_output=True, text=True, timeout=30, check=True)
    out = json.loads(done.stdout)

    assert out["shown"] == {"button": "Start follow-up", "hint": "Now also do this...", "typing": True, "stop": False}
    assert out["calls"] == [["/app/api/runs", {
        "intent": "now also do this", "environment": "desktop", "max_steps": 10, "follow_up_of": "r1"}]]
    assert out["went"] == ["/app/runs/r2"]
    assert out["held"]["calls"] == 0 and out["held"]["shown"] and "run ended" in out["held"]["note"]
    assert out["held"]["draft"] == "click the other button" and out["held"]["callsAfterSecond"] == 1
