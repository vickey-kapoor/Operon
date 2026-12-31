"""KAN-391: refreshNow must leave exactly one Run room polling chain, even with a status request in flight.

Runs the page's own poll/refreshNow source in Node with a fake api and fake timers: no browser, no server.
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
const code = between("  function poll(id, token)", "  function pillFor(")
  + between("  function refreshNow()", "  function setComposer(");
const timers = new Map();
let nextTimer = 1;
const pending = [];
const ctx = {
  currentRunId: "r1", pollTimer: null, runPoll: {}, renders: 0, fetches: 0, live: {},
  api() { ctx.fetches++; return new Promise((res) => pending.push(res)); },
  renderRun() { ctx.renders++; },
  setPill() {}, showLiveNote() {},
  setTimeout(fn) { const id = nextTimer++; timers.set(id, fn); return id; },
  clearTimeout(id) { timers.delete(id); },
};
vm.createContext(ctx);
vm.runInContext(code, ctx);
const tick = () => new Promise((r) => setImmediate(r));
(async () => {
  vm.runInContext("poll(currentRunId, runPoll)", ctx);   // request 1 in flight
  vm.runInContext("refreshNow()", ctx);                  // request 2, as after an approval
  pending.forEach((res) => res({ done: false }));
  await tick(); await tick();
  const timersAfterResponses = timers.size;
  const fetchesBefore = ctx.fetches;
  [...timers.values()].forEach((fn) => fn());            // fire every live timer once
  console.log(JSON.stringify({ timersAfterResponses, newFetches: ctx.fetches - fetchesBefore, renders: ctx.renders }));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_refresh_during_a_poll_leaves_one_polling_chain(tmp_path: Path) -> None:
    driver = tmp_path / "driver.js"
    driver.write_text(DRIVER, encoding="utf-8")
    out = subprocess.run(
        ["node", str(driver), str(JS)], capture_output=True, text=True, encoding="utf-8", check=True
    ).stdout
    got = json.loads(out)
    assert got["timersAfterResponses"] == 1
    assert got["newFetches"] == 1
    assert got["renders"] == 1  # the stale in-flight response is dropped
