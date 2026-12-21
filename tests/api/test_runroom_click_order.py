"""KAN-392: a delayed live-view click stays on its run, keeps a second click, and lands before later keys.

Runs the page's own click, key and input functions in Node with a fake image and controlled timers.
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
const code = between("  var NAMED_KEYS", "  // ---- wiring ----");
const listeners = {};
const sent = [];
const img = {
  naturalWidth: 100,
  naturalHeight: 100,
  hidden: false,
  tabIndex: 0,
  classList: { toggle() {} },
  setAttribute() {},
  focus() {},
  blur() {},
  getBoundingClientRect() { return { left: 0, top: 0, width: 100, height: 100 }; },
  addEventListener(name, fn) { listeners[name] = fn; },
};
const btn = { addEventListener() {}, focus() {} };
const err = { textContent: "" };
const timers = [];
let nextTimer = 1;
const ctx = {
  currentRunId: "run-a",
  lastRun: { run_id: "run-a", in_takeover: true, done: false, live_view: true },
  $: (id) => (id === "live-img" ? img : id === "control-error" ? err : btn),
  api(url, opts) { sent.push({ url, body: opts.body }); return Promise.resolve(); },
  encodeURIComponent,
  setTimeout(fn, ms) { const id = nextTimer++; timers.push({ id, fn, ms, cleared: false }); return id; },
  clearTimeout(id) { const t = timers.find((x) => x.id === id); if (t) t.cleared = true; },
};
vm.createContext(ctx);
vm.runInContext(code, ctx);
vm.runInContext("initControl()", ctx);
const tick = () => new Promise((r) => setImmediate(r));
function fire(ms) {
  for (const t of timers) {
    if (!t.cleared && !t.fired && t.ms === ms) { t.fired = true; t.fn(); }
  }
}
function click(x, y, detail) {
  listeners.click({ detail, clientX: x, clientY: y, preventDefault() {} });
}
function key(name) {
  listeners.keydown({
    key: name, ctrlKey: false, altKey: false, metaKey: false, shiftKey: false,
    isComposing: false, preventDefault() {},
  });
}
(async () => {
  const out = {};
  click(10, 10, 1);
  click(80, 80, 1);
  fire(250);
  await tick(); await tick();
  out.twoClicks = sent.map((s) => s.body);

  sent.length = 0;
  timers.length = 0;
  click(20, 20, 1);
  key("a");
  fire(250);
  await tick(); await tick();
  out.clickThenKey = sent.map((s) => s.body);

  sent.length = 0;
  timers.length = 0;
  click(30, 30, 1);
  ctx.currentRunId = "run-b";
  ctx.lastRun = { run_id: "run-b", in_takeover: true, done: false, live_view: true };
  fire(250);
  await tick(); await tick();
  out.afterSwitch = sent.map((s) => ({ url: s.url, type: s.body.input_type }));

  sent.length = 0;
  timers.length = 0;
  ctx.currentRunId = "run-a";
  ctx.lastRun = { run_id: "run-a", in_takeover: true, done: false, live_view: true };
  click(40, 40, 1);
  click(40, 40, 2);
  listeners.dblclick({ clientX: 40, clientY: 40, preventDefault() {} });
  fire(250);
  await tick(); await tick();
  out.doubleClick = sent.map((s) => s.body.input_type);
  console.log(JSON.stringify(out));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_delayed_click_keeps_order_and_stays_on_its_run(tmp_path: Path) -> None:
    driver = tmp_path / "clicks.js"
    driver.write_text(DRIVER, encoding="utf-8")
    proc = subprocess.run(
        ["node", str(driver), str(JS)], capture_output=True, text=True, encoding="utf-8", check=False
    )
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert [c["input_type"] for c in got["twoClicks"]] == ["click", "click"]
    assert got["twoClicks"][0]["x_ratio"] == pytest.approx(0.1)
    assert got["twoClicks"][1]["x_ratio"] == pytest.approx(0.8)
    assert [c["input_type"] for c in got["clickThenKey"]] == ["click", "type"]
    assert got["clickThenKey"][1]["text"] == "a"
    assert got["afterSwitch"] == []
    assert got["doubleClick"] == ["dblclick"]
