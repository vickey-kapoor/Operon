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

# Runs the page's own replay functions with a fake page, a fake fetch and controlled timers.
DRIVER = r"""
const fs = require("fs");
const vm = require("vm");
const src = fs.readFileSync(process.argv[2], "utf8");
const i = src.indexOf("  // ---- replay (KAN-567)"), j = src.indexOf("  // ---- approve, steer and stop", i);
if (i < 0 || j < 0) throw new Error("no replay section");
function node() {
  return {
    hidden: false, disabled: false, open: false, children: [], text: "",
    set textContent(v) { this.text = v; this.children = []; }, get textContent() { return this.text; },
    appendChild(c) { this.children.push(c); }, addEventListener() {}, focus() {},
    showModal() { this.open = true; }, close() { this.open = false; },
  };
}
const nodes = {}, fetches = [], timers = [], revoked = [];
let made = 0;
const ctx = {
  stepLog: null, document: { activeElement: null }, plainLabel: (label) => label || "",
  $: (id) => nodes[id] || (nodes[id] = node()),
  el: (tag, cls, text) => { const n = node(); n.tag = tag; if (text !== undefined) n.text = text; return n; },
  getKey: () => "k", closeLightbox() {}, showConnect() {}, ApiError: function () {}, wrapTab() {},
  URL: { createObjectURL: () => "blob:" + (++made), revokeObjectURL: (u) => revoked.push(u) },
  fetch: (url, opts) => new Promise((resolve) => fetches.push({ url, opts, resolve })),
  setTimeout(fn, ms) { timers.push({ fn, ms, cleared: false }); return timers.length; },
  clearTimeout(id) { if (timers[id - 1]) timers[id - 1].cleared = true; },
};
vm.createContext(ctx);
const a = src.indexOf("  function setText("), b = src.indexOf("  // ---- the API key", a);
if (a < 0 || b < 0) throw new Error("no text helpers");
vm.runInContext(src.slice(a, b) + src.slice(i, j), ctx);
const tick = () => new Promise((r) => setTimeout(r, 0));
const answer = async (n, status) => {
  fetches[n].resolve({ status, ok: status === 200, blob: () => Promise.resolve({}) });
  await tick(); await tick();
};
const seen = () => ({
  pictures: nodes["replay-picture"].children.map((c) => c.tag === "img" ? "img " + c.src : c.text),
  count: nodes["replay-count"].text, label: nodes["replay-label"].text,
});
const row = (step, url, extra) => ({ data: Object.assign({ step, label: "move " + step, screenshot_url: url }, extra || {}) });
(async () => {
  const out = {};
  ctx.stepLog = {
    order: ["1", "2r1", "2", "3"],
    rows: { "1": row(1, "/s/1"), "2r1": row(2, "/never", { checked_by: "retried" }), "2": row(2, null), "3": row(3, "/s/3", { answer: "done" }) },
  };
  ctx.syncReplay();
  out.button = nodes["replay-btn"].hidden;
  ctx.openReplay();
  await answer(0, 200);
  out.first = seen();
  out.headers = fetches[0].opts;
  ctx.moveReplay(1);
  out.secret = seen();
  out.revoked = revoked.slice();
  ctx.moveReplay(1);
  out.loading = seen();
  ctx.moveReplay(-1);
  await answer(1, 200); // late: that step is no longer shown
  out.late = seen();
  ctx.moveReplay(1);
  await answer(2, 404);
  out.deleted = seen();
  out.stopAnswer = nodes["replay-answer"].text;
  // Play on the last step starts over, waits for each picture or note, and stops at the end.
  ctx.togglePlay();
  await answer(3, 200);
  out.restarted = seen();
  timers[timers.length - 1].fn();
  out.playedOn = seen();
  timers[timers.length - 1].fn();
  await answer(4, 200);
  out.playedEnd = [seen().count, nodes["replay-play"].text];
  // The server now withholds the picture on screen: it goes.
  ctx.stepLog.rows["3"].data = row(3, null).data;
  ctx.syncReplay();
  out.withheld = seen();
  ctx.moveReplay(-1); ctx.togglePlay();
  const running = timers[timers.length - 1];
  ctx.closeReplay();
  out.closed = [nodes["replay-panel"].open, running.cleared, nodes["replay-picture"].children.length, revoked.length === made];
  console.log(JSON.stringify(out));
})();
"""


def test_the_page_has_a_replay_button_and_a_dialog() -> None:
    assert 'id="replay-btn"' in HTML and '<dialog id="replay-panel"' in HTML
    for name in ("replay-back", "replay-play", "replay-next", "replay-close", "replay-picture"):
        assert f'id="{name}"' in HTML, name
    js = JS.read_text(encoding="utf-8")
    for owner in ("function freeStepLog()", "function showConnect(message)"):
        body = js[js.index(owner):].split("\n  }\n")[0]
        assert "closeReplay();" in body, owner


def test_the_player_shows_only_the_picture_of_its_step(tmp_path: Path) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    driver = tmp_path / "driver.js"
    driver.write_text(DRIVER, encoding="utf-8")
    done = subprocess.run([node, str(driver), str(JS)], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)
    note = ["No picture for this step. Private screens are never shown."]
    assert out["button"] is False
    assert out["first"] == {"pictures": ["img blob:1"], "count": "Step 1 of 3", "label": "move 1"}
    assert out["headers"] == {"headers": {"X-API-Key": "k"}, "cache": "no-store"}
    assert out["secret"] == {"pictures": note, "count": "Step 2 of 3", "label": "move 2"}
    assert out["revoked"] == ["blob:1"]
    assert out["loading"]["pictures"] == []
    assert out["late"]["pictures"] == note and out["late"]["count"] == "Step 2 of 3"
    assert out["deleted"]["pictures"] == note
    assert out["stopAnswer"] == "Final answer: done"
    assert out["restarted"]["count"] == "Step 1 of 3"
    assert out["playedOn"]["pictures"] == note and out["playedOn"]["count"] == "Step 2 of 3"
    assert out["playedEnd"] == ["Step 3 of 3", "Play"]
    assert out["withheld"]["pictures"] == note
    assert out["closed"] == [False, True, 0, True]
