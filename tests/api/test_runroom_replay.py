"""KAN-567: the Run room replays a run's steps, and never leaves one step's picture up for another."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "src" / "operon" / "api" / "runroom"
HTML = (ROOT / "index.html").read_text(encoding="utf-8")
JS = ROOT / "runroom.js"

# Runs the page's own replay, thumbnail and shown-picture functions on a fake page, with a fake fetch and fake timers.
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
  + between("  function freeStepLog()", "  function stepKey(")
  + between("  function dropThumb(", "  function mergeSteps(")
  + between("  // ---- the shown picture", "  // ---- replay (KAN-567)")
  + between("  // ---- replay (KAN-567)", "  // ---- the larger picture")
  + between("  // ONE ANSWER AT A TIME", "  function boxPurpose");
const doc = { activeElement: null };
function node() {
  const attrs = {}, on = {}, classes = new Set();
  return {
    hidden: false, disabled: false, children: [], text: "", style: {}, on,
    set textContent(v) { this.text = v; this.children = []; }, get textContent() { return this.text; },
    appendChild(c) { this.children.push(c); }, addEventListener(n, fn) { on[n] = fn; },
    setAttribute(k, v) { attrs[k] = String(v); }, getAttribute(k) { return k in attrs ? attrs[k] : null; },
    removeAttribute(k) { delete attrs[k]; }, contains(n) { return n === this; },
    set src(v) { attrs.src = v; }, get src() { return attrs.src || ""; },
    classList: { add: (c) => classes.add(c), remove: (c) => classes.delete(c),
      toggle: (c, v) => (v ? classes.add(c) : classes.delete(c)) },
    focus() { doc.activeElement = this; }, blur() {},
  };
}
const nodes = {}, fetches = [], timers = [], revoked = [];
let made = 0;
const ctx = {
  stepLog: null, shotWatcher: null, document: doc, plainLabel: (label) => label || "",
  $: (id) => nodes[id] || (nodes[id] = node()),
  el: (tag) => { const n = node(); n.tag = tag; return n; },
  view: { picked: null, you: null }, live: { on: true }, lastRun: { environment: "desktop", done: true }, control: {},
  getKey: () => "k", closeLarge() {}, reveal() {}, toNewest() {}, togglePictures() {},
  inControl: () => false, drivesLive: () => false,
  URL: { createObjectURL: () => "blob:" + (++made), revokeObjectURL: (u) => revoked.push(u) },
  fetch: (url, opts) => new Promise((resolve) => fetches.push({ url, opts, resolve })),
  setTimeout(fn, ms) { timers.push({ fn, ms, cleared: false }); return timers.length; },
  clearTimeout(id) { if (timers[id - 1]) timers[id - 1].cleared = true; },
};
vm.createContext(ctx);
ctx.isWide = () => true;
ctx.scroller = () => ctx.$("talk");
vm.runInContext(code + "; initReplay();", ctx);
const tick = () => new Promise((r) => setTimeout(r, 0));
const answer = async (n, status) => {
  fetches[n].resolve({ status, ok: status === 200, blob: () => Promise.resolve({}) });
  await tick(); await tick();
};
const $ = ctx.$;
const press = (id) => $(id).on.click();
const seen = () => ({
  picture: $("step-img").hidden ? "" : $("step-img").src, note: $("step-note").hidden ? "" : $("step-note").text,
  count: $("replay-count").text, label: $("replay-label").text,
});
const row = (key, step, url, extra) => ({ key, data: Object.assign({ step, label: "move " + step, screenshot_url: url }, extra || {}),
  blobUrl: null, shotUrl: null, inflight: false, tries: 0, shot: node(), button: node(), thumb: node(), more: node() });
(async () => {
  const out = {};
  ctx.stepLog = {
    order: ["1", "2r1", "2", "3"],
    rows: { "1": row("1", 1, "/s/1"), "2r1": row("2r1", 2, "/never", { checked_by: "retried" }), "2": row("2", 2, null),
      "3": row("3", 3, "/s/3", { answer: "done" }) },
  };
  const rows = ctx.stepLog.rows;
  ctx.syncReplay();
  out.button = $("replay-btn").hidden;
  press("replay-btn");
  out.loading = seen();
  await answer(0, 200);
  out.first = seen();
  out.headers = fetches[0].opts;
  out.open = [$("replay-bar").hidden, $("replay-btn").hidden, doc.activeElement === $("replay-play"), $("replay-play").text,
    rows["1"].more.hidden, rows["1"].thumb.getAttribute("aria-pressed")];
  press("replay-next");
  out.secret = seen();
  press("replay-next"); // step 3's picture is on its way
  out.on_the_way = seen();
  press("replay-back");
  await answer(1, 200); // late: that step is no longer shown
  out.late = seen();
  // Left and right arrows move while the keyboard is in the controls.
  const arrow = (key) => $("replay-bar").on.keydown({ key, preventDefault() {} });
  arrow("ArrowRight");
  out.arrowed = [seen().count, seen().picture, rows["3"].more.hidden];
  arrow("ArrowLeft");
  out.arrowed.push(seen().count);
  // Play on the last step starts over, waits for each picture or note, and ends on the last picture.
  arrow("ArrowRight");
  press("replay-play");
  out.restarted = [seen(), $("replay-play").text];
  timers[timers.length - 1].fn();
  out.playedOn = seen();
  timers[timers.length - 1].fn();
  out.playedLast = [seen().count, seen().picture];
  $("replay-bar").contains = () => true; // the keyboard is in the controls
  timers[timers.length - 1].fn();
  out.playedEnd = [$("replay-bar").hidden, ctx.view.picked, doc.activeElement === $("replay-btn"), $("replay-btn").hidden];
  // The server now withholds the picture on screen: it goes, and its copy with it.
  press("replay-btn");
  press("replay-next"); press("replay-next");
  const shownBefore = seen().picture;
  rows["3"].data = row("3", 3, null).data;
  ctx.dropThumb(rows["3"]);
  out.withheld = [shownBefore !== "", seen(), revoked.includes(shownBefore)];
  // Done stops the countdown and goes back to the last picture.
  press("replay-back"); press("replay-play");
  const running = timers[timers.length - 1];
  press("replay-done");
  out.closed = [$("replay-bar").hidden, running.cleared, ctx.view.picked, doc.activeElement === $("replay-btn")];
  // A picture that cannot be loaded says so.
  ctx.dropThumb(rows["1"]);
  press("replay-btn");
  await answer(fetches.length - 1, 404);
  out.trying = [seen().note];
  timers[timers.length - 1].fn();            // the second try
  await answer(fetches.length - 1, 404);
  out.trying.push(seen().note);
  timers[timers.length - 1].fn();            // the third and last
  await answer(fetches.length - 1, 404);
  out.failed = seen().note;
  // The run works again: the replay ends by itself and the keyboard leaves its hidden bar.
  press("replay-btn");
  ctx.lastRun = { environment: "desktop", done: false, over: true };
  ctx.syncReplay();
  out.stillOver = $("replay-bar").hidden;
  ctx.lastRun = { environment: "desktop", done: false, over: false };
  ctx.syncReplay();
  out.resumed = [$("replay-bar").hidden, $("replay-btn").hidden, ctx.view.picked, doc.activeElement === $("message-input")];
  ctx.lastRun = { environment: "desktop", done: true };
  ctx.syncReplay();
  press("replay-btn");
  ctx.freeStepLog();
  out.freed = [$("replay-bar").hidden, revoked.length === made];
  console.log(JSON.stringify(out));
})();
"""


def test_the_page_has_a_replay_button_and_its_controls_on_the_screen_panel() -> None:
    assert 'id="replay-btn"' in HTML and "replay-panel" not in HTML
    bar = HTML[HTML.index('id="replay-bar"'):HTML.index("</section>", HTML.index('id="replay-bar"'))]
    for name in ("replay-back", "replay-play", "replay-next", "replay-done", "replay-count", "replay-label"):
        assert f'id="{name}"' in bar, name
    js = JS.read_text(encoding="utf-8")
    for owner in ("function freeStepLog()", "function showConnect(message)"):
        body = js[js.index(owner):].split("\n  }\n")[0]
        assert "quitReplay(false);" in body, owner


def test_the_player_shows_only_the_picture_of_its_step(tmp_path: Path) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    driver = tmp_path / "driver.js"
    driver.write_text(DRIVER, encoding="utf-8")
    done = subprocess.run([node, str(driver), str(JS)], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)
    note = "There is no picture for this step. It may be private, or it was not kept."
    assert out["button"] is False
    assert out["loading"]["picture"] == "" and out["loading"]["note"] == "Loading the picture..."
    assert out["first"] == {"picture": "blob:1", "note": "", "count": "Step 1 of 3", "label": "move 1"}
    assert out["headers"] == {"headers": {"X-API-Key": "k"}, "cache": "no-store"}
    assert out["open"] == [False, True, True, "Pause", False, "true"]
    assert out["secret"] == {"picture": "", "note": note, "count": "Step 2 of 3", "label": "move 2"}
    assert out["on_the_way"]["picture"] == "" and out["on_the_way"]["count"] == "Step 3 of 3"
    assert out["late"]["picture"] == "" and out["late"]["note"] == note and out["late"]["count"] == "Step 2 of 3"
    assert out["arrowed"] == ["Step 3 of 3", "blob:2", False, "Step 2 of 3"]
    assert out["restarted"][0]["count"] == "Step 1 of 3" and out["restarted"][1] == "Pause"
    assert out["playedOn"]["note"] == note and out["playedOn"]["count"] == "Step 2 of 3"
    assert out["playedLast"] == ["Step 3 of 3", "blob:2"]
    assert out["playedEnd"] == [True, None, True, False]
    assert out["withheld"] == [True, {"picture": "", "note": note, "count": "Step 3 of 3", "label": "move 3"}, True]
    assert out["closed"] == [True, True, None, True]
    assert out["trying"] == ["Loading the picture..."] * 2  # not said to have failed while it is still tried
    assert out["failed"] == "The picture could not be loaded."
    assert out["stillOver"] is False
    assert out["resumed"] == [True, True, None, True]
    assert out["freed"] == [True, True]
