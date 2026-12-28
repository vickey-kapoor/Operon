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
const code = between("  function showConnect(", "  function ApiError")
  + between("  " + (src.includes("  function dropThumb(") ? "function dropThumb(" : "function loadThumb("), "  function mergeSteps(")
  + between("  function clearImage()", "  function closeLive()")
  + between("  function lastShotUrl(", "  // ---- take control and hand back");
function node() {
  return {
    hidden: false, children: [], text: "", removed: false,
    set textContent(v) { this.text = v; this.children = []; }, get textContent() { return this.text; },
    appendChild(c) { this.children.push(c); }, remove() { this.removed = true; },
    setAttribute() {}, removeAttribute(k) { delete this[k]; }, addEventListener() {}, focus() {},
  };
}
const nodes = {}, fetches = [], revoked = [], overlays = [];
let made = 0, note = "";
const ctx = {
  stepLog: {}, live: { on: true, ws: null, objectUrl: null, shotPath: null, shotToken: 0 }, control: {},
  currentRunId: "r1",
  $: (id) => nodes[id] || (nodes[id] = node()),
  el: () => node(), document: { body: { appendChild: (o) => overlays.push(o) } },
  getKey: () => "k", showPicture() {}, closePicker() {}, closeReplay() {}, closeLive() {}, openLive() {}, setCaption() {},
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
  const row = { shot: node(), shotUrl: null, blobUrl: null, inflight: false, tries: 0 };
  ctx.loadThumb(row, "/s/1");
  await answer();
  ctx.openLightbox(row.blobUrl);
  ctx.loadThumb(row, null);
  out.thumb = [row.shot.children.length, row.blobUrl, row.shotUrl, revoked.slice(), overlays[0].removed];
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

  ctx.openLightbox("blob:other");
  ctx.showConnect("");
  out.connect = overlays[overlays.length - 1].removed;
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
    assert out["thumb"][:4] == [0, None, None, ["blob:1"]]
    assert out["late"] == [0, None, False]


def test_the_larger_view_of_a_withheld_picture_closes(out: dict) -> None:
    assert out["thumb"][4] is True


def test_the_live_picture_of_the_step_before_does_not_stay_up(out: dict) -> None:
    assert out["live"] == [True, None, "No picture for this step."]
    assert out["liveLate"] == [True, None]


def test_the_connect_panel_is_not_covered_by_a_larger_view(out: dict) -> None:
    assert out["connect"] is True
