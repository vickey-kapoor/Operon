"""KAN-567: a picture the server stops serving leaves the Run room page, wherever it was shown."""

from __future__ import annotations

import json
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import pytest

JS = Path(__file__).resolve().parents[2] / "src" / "operon" / "api" / "runroom" / "runroom.js"

# Runs the page's own thumbnail, larger view, live picture and connect panel functions on a fake page.
DRIVER = r"""
const fs = require("fs");
const vm = require("vm");
const src = fs.readFileSync(process.argv[2], "utf8");
function between(a, b) {
  const i = src.indexOf(a), j = src.indexOf(b, i);
  if (i < 0 || j < 0) throw new Error("missing " + a);
  return src.slice(i, j);
}
const code = between("  function setText(", "  // ---- the API key") + between("  function showConnect(", "  function ApiError")
  + between("  " + (src.includes("  function dropThumb(") ? "function dropThumb(" : "function loadThumb("), "  function mergeSteps(")
  + between("  function clearImage()", "  function closeLive()")
  + between("  // ---- the shown picture", "  // ---- replay (KAN-567)")
  + between("  // ---- the larger picture", "  // ---- approve, steer and stop")
  + between("  function lastShotUrl(", "  // ---- take control and hand back")
  + between("  function nowhere(", "  function lateFocus(");
function node() {
  return {
    hidden: false, children: [], text: "", open: false, classList: { toggle() {} }, style: {},
    set textContent(v) { this.text = v; this.children = []; }, get textContent() { return this.text; },
    appendChild(c) { this.children.push(c); }, showModal() { this.open = true; }, close() { this.open = false; },
    setAttribute() {}, getAttribute(k) { return this[k] || null; }, removeAttribute(k) { delete this[k]; },
    addEventListener() {}, focus() {}, blur() {},
  };
}
const nodes = {}, fetches = [], revoked = [];
let made = 0, note = "";
const ctx = {
  stepLog: { order: [], rows: {} }, view: { picked: null }, lastRun: null, drivesLive: () => false, inControl: () => false,
  wantShot() {}, replayWait() {}, quitReplay() {}, keepFocus() {}, live: { on: true, ws: null, objectUrl: null, shotPath: null, shotToken: 0 }, control: {},
  currentRunId: "r1",
  $: (id) => nodes[id] || (nodes[id] = node()),
  el: () => node(), document: { activeElement: null },
  getKey: () => "k", closePicker() {}, closeLive() {}, openLive() {}, setCaption() {},
  stepCaption: () => "", showLiveNote: (t) => { note = t; },
  showFrameUrl: (url) => { ctx.live.objectUrl = url; nodes["live-img"].src = url; nodes["live-img"].hidden = false; },
  URL: { createObjectURL: () => "blob:" + (++made), revokeObjectURL: (u) => revoked.push(u) },
  fetch: () => new Promise((resolve) => fetches.push(resolve)),
};
vm.createContext(ctx);
vm.runInContext(code, ctx);
const tick = () => new Promise((r) => setTimeout(r, 0));
// The oldest fetch not yet answered; none when the page asked for nothing.
const answer = async () => {
  const resolve = fetches.shift();
  if (resolve) resolve({ ok: true, blob: () => Promise.resolve({}) });
  await tick(); await tick();
};
(async () => {
  const out = {};
  const row = { key: "1", data: { step: 1, label: "Waited", screenshot_url: "/s/1" }, shot: node(), shotUrl: null,
    blobUrl: null, inflight: false, tries: 0, button: node(), thumb: node(), more: node() };
  ctx.stepLog = { order: ["1"], rows: { "1": row } };
  ctx.loadThumb(row, "/s/1");
  await answer();
  // The step is picked and looked at in the larger picture.
  ctx.view.picked = "1";
  ctx.showPicture();
  ctx.openLarge();
  const larger = () => [$("large").open, $("large-body").children.includes($("stage")), $("step-img").src || null,
    $("step-img").hidden];
  const $ = ctx.$;
  out.large_before = larger();
  row.data = { step: 1, label: "Waited", screenshot_url: null };
  ctx.loadThumb(row, null);
  out.thumb = [row.shot.children.length, row.blobUrl, row.shotUrl, revoked.slice()];
  out.large_after = larger().concat([$("step-note").textContent]);
  ctx.loadThumb(row, "/s/1");
  ctx.loadThumb(row, null);
  await answer(); // late
  out.late = [row.shot.children.length, row.blobUrl, row.inflight];

  const run = (url, extra) => Object.assign({ run_id: "r1", recent_steps: [{ screenshot_url: url }] }, extra);
  nodes["live-img"] = node();
  ctx.updateLiveView(run("/s/2"));
  await answer();
  ctx.updateLiveView(run(null));
  out.live = [nodes["live-img"].hidden, nodes["live-img"].src || null, note];
  ctx.updateLiveView(run("/s/3"));
  ctx.updateLiveView(run(null));
  await answer(); // late
  out.liveLate = [nodes["live-img"].hidden, nodes["live-img"].src || null];

  ctx.openLarge();
  ctx.showConnect("");
  out.connect = [ctx.$("large").open, ctx.$("frame").children.includes(ctx.$("stage"))];
  console.log(JSON.stringify(out));
})();
"""


@lru_cache
def _out(driver_dir: Path) -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    driver = driver_dir / "driver.js"
    driver.write_text(DRIVER, encoding="utf-8")
    done = subprocess.run([node, str(driver), str(JS)], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.fixture(scope="module")
def out(tmp_path_factory: pytest.TempPathFactory) -> dict:
    return _out(tmp_path_factory.mktemp("withheld"))


def test_a_withheld_picture_leaves_the_step_list(out: dict) -> None:
    assert out["thumb"] == [0, None, None, ["blob:1"]]
    assert out["late"] == [0, None, False]


def test_the_larger_view_loses_a_withheld_picture(out: dict) -> None:
    assert out["large_before"] == [True, True, "blob:1", False]
    assert out["large_after"] == [
        True, True, None, True, "There is no picture for this step. It may be private, or it was not kept."]


def test_the_live_picture_of_the_step_before_does_not_stay_up(out: dict) -> None:
    assert out["live"] == [True, None, "No picture for this step."]
    assert out["liveLate"] == [True, None]


def test_the_connect_panel_is_not_covered_by_a_larger_view(out: dict) -> None:
    assert out["connect"] == [False, True]
