"""KAN-392: a delayed live-view click stays on its run, keeps a second click, and lands before later keys,
and a waiting scroll is sent before a click, double-click, key, committed text or hand back that follows it.

A slow double-click sends two clicks, not click and dblclick, and an input method's committed text is typed.
Runs the page's own click, key, composition and input functions in Node with a fake image, a fake capture
field and controlled timers.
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
  + between("  var NAMED_KEYS", "  // ---- wiring ----")
  + between("  // ONE ANSWER AT A TIME", "  function boxPurpose");
const listeners = {};
const keyListeners = {};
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
const keys = {
  value: "", tabIndex: -1, focused: 0,
  setAttribute() {}, blur() {}, focus() { this.focused++; },
  addEventListener(name, fn) { keyListeners[name] = fn; },
};
const btn = { addEventListener() {}, focus() {} };
const err = { textContent: "" };
const timers = [];
let nextTimer = 1;
const ctx = {
  currentRunId: "run-a",
  lastRun: { run_id: "run-a", in_takeover: true, done: false, live_view: true },
  $: (id) => (id === "live-img" ? img : id === "live-keys" ? keys : id === "control-error" ? err : btn),
  api(url, opts) { sent.push({ url, body: opts.body }); return Promise.resolve(); },
  encodeURIComponent,
  refreshNow() {},
  document: { activeElement: null },
  setTimeout(fn, ms) { const id = nextTimer++; timers.push({ id, fn, ms, cleared: false }); return id; },
  clearTimeout(id) { const t = timers.find((x) => x.id === id); if (t) t.cleared = true; },
};
vm.createContext(ctx);
vm.runInContext(code, ctx);
// The one-answer guard reaches for the card's buttons: an element a stand-in page lacks holds none.
{ const real = ctx.$; ctx.$ = (id) => { const n = real(id) || {}; if (!n.querySelectorAll) n.querySelectorAll = () => []; return n; }; }
if (!ctx.isWide) ctx.isWide = () => true;
if (!ctx.scroller) ctx.scroller = () => ctx.$("talk");
for (const [name, stand_in] of Object.entries({ setComposer() {}, document: {}, lastRun: null })) if (!(name in ctx)) ctx[name] = stand_in;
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
  (keyListeners.keydown || listeners.keydown)({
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

  // A slow double-click: the 250 ms timer already sent the first click, so dblclick must send only one more.
  sent.length = 0;
  timers.length = 0;
  click(50, 50, 1);
  fire(250);
  await tick(); await tick();
  click(50, 50, 2);
  listeners.dblclick({ clientX: 50, clientY: 50, preventDefault() {} });
  await tick(); await tick();
  out.slowDoubleClick = sent.map((s) => s.body.input_type);

  // IME: composing keys send nothing, and the committed text is typed once, after a waiting click.
  sent.length = 0;
  timers.length = 0;
  click(60, 60, 1);
  (keyListeners.keydown || listeners.keydown)({
    key: "Process", ctrlKey: false, altKey: false, metaKey: false, shiftKey: false,
    isComposing: true, preventDefault() { out.composingPrevented = true; },
  });
  (keyListeners.compositionend || (() => {}))({ data: "" });
  await tick(); await tick();
  out.composingOnly = sent.map((s) => s.body);
  (keyListeners.compositionend || (() => {}))({ data: "你好" });
  await tick(); await tick();
  out.committed = sent.map((s) => s.body);
  out.keysValue = keys.value;
  out.inputListener = typeof keyListeners.input;
  out.imgKeydown = typeof listeners.keydown;

  // A wheel waits 80 ms; a key or committed text right after it must not reach the run before the scroll.
  function wheel(dy) { listeners.wheel({ deltaY: dy, deltaMode: 0, clientX: 70, clientY: 70, preventDefault() {} }); }
  sent.length = 0;
  timers.length = 0;
  wheel(300);
  (keyListeners.keydown || listeners.keydown)({
    key: "Home", ctrlKey: true, altKey: false, metaKey: false, shiftKey: false,
    isComposing: false, preventDefault() {},
  });
  fire(80);
  await tick(); await tick();
  out.wheelThenKey = sent.map((s) => s.body.input_type);
  sent.length = 0;
  timers.length = 0;
  wheel(300);
  (keyListeners.compositionend || (() => {}))({ data: "你好" });
  fire(80);
  await tick(); await tick();
  out.wheelThenIme = sent.map((s) => s.body.input_type);
  // A wheel and then a click both still waiting: the scroll came first, so it is sent first.
  sent.length = 0;
  timers.length = 0;
  wheel(300);
  click(70, 70, 1);
  key("b");
  fire(80); fire(250);
  await tick(); await tick();
  out.wheelClickKey = sent.map((s) => s.body.input_type);
  // A scroll still waiting, then a double-click or two clicks: the scroll is sent before any of them.
  sent.length = 0;
  timers.length = 0;
  wheel(300);
  click(70, 70, 1);
  click(70, 70, 2);
  listeners.dblclick({ clientX: 70, clientY: 70, preventDefault() {} });
  fire(80); fire(250);
  await tick(); await tick();
  out.wheelDoubleClick = sent.map((s) => s.body.input_type);
  sent.length = 0;
  timers.length = 0;
  wheel(300);
  click(70, 70, 1);
  click(20, 20, 1);
  fire(80); fire(250);
  await tick(); await tick();
  out.wheelTwoClicks = sent.map((s) => s.body.input_type);
  // Hand back with a scroll and then a click both still waiting: the scroll is sent first, then the hand back.
  sent.length = 0;
  timers.length = 0;
  wheel(300);
  click(70, 70, 1);
  ctx.toggleControl("");
  for (let i = 0; i < 6; i++) await tick();
  out.wheelClickHandback = sent.map((s) => (s.body && s.body.input_type) || s.url.split("/").pop());
  // KAN-431: a new live frame reports size 0 until it loads, with the last frame still on screen.
  sent.length = 0;
  timers.length = 0;
  (listeners.load || (() => {}))();
  img.naturalWidth = 0;
  img.naturalHeight = 0;
  click(20, 60, 1);
  fire(250);
  wheel(300);
  fire(80);
  click(20, 60, 1);
  click(20, 60, 2);
  listeners.dblclick({ clientX: 20, clientY: 60, preventDefault() {} });
  await tick(); await tick(); await tick();
  out.whileFrameLoads = sent.map((s) => s.body);
  // With no picture on screen (another run was opened), there is nothing to point at.
  sent.length = 0;
  timers.length = 0;
  vm.runInContext("control.picture = null", ctx);
  click(20, 60, 1);
  fire(250);
  await tick(); await tick();
  out.noPicture = sent.map((s) => s.body);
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
    assert got["slowDoubleClick"] == ["click", "click"]
    assert "composingPrevented" not in got
    assert got["composingOnly"] == []
    assert got["committed"] == [
        {"input_type": "click", "x_ratio": 0.6, "y_ratio": 0.6},
        {"input_type": "type", "text": "你好"},
    ]
    assert got["keysValue"] == ""
    assert got["inputListener"] == "undefined"
    assert got["imgKeydown"] == "undefined"
    assert got["wheelThenKey"] == ["scroll", "key"]
    assert got["wheelThenIme"] == ["scroll", "type"]
    assert got["wheelClickKey"] == ["scroll", "click", "type"]
    # Codex on #538 (60bd127): Hand back sends a waiting scroll before a waiting click, as a key does.
    assert got["wheelClickHandback"] == ["scroll", "click", "handback"]
    # Codex on #538 (bd1fd10): a click or double-click never overtakes a scroll that is still waiting.
    assert got["wheelDoubleClick"] == ["scroll", "dblclick"]
    assert got["wheelTwoClicks"] == ["scroll", "click", "click"]
    # KAN-431: input made while the next frame loads is sent, placed on the frame the person sees.
    assert got["whileFrameLoads"] == [
        {"input_type": "click", "x_ratio": 0.2, "y_ratio": 0.6},
        {"input_type": "scroll", "x_ratio": 0.7, "y_ratio": 0.7, "delta_y": 300},
        {"input_type": "dblclick", "x_ratio": 0.2, "y_ratio": 0.6},
    ]
    assert got["noPicture"] == []
