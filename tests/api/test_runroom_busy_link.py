"""KAN-645: a refused takeover input, message, take over or hand back links to the task that has the desktop.

Runs the page's own api, sendInput, sendMessage and toggleControl in Node with a fake fetch. The other links are pressed in
a real browser (``tests/browser_e2e/test_run_room_desktop_busy.py``).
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
function el(tag, cls, text) {
  return { tag, text: text || "", children: [], value: "", hidden: true,
    appendChild(node) { this.children.push(node); }, addEventListener() {}, querySelectorAll: () => [],
    setAttribute(name, value) { this[name] = value; },
    get textContent() { return this.text + this.children.map((c) => c.textContent).join(""); },
    set textContent(value) { this.text = value; this.children = []; } };
}
const ids = {};
const $ = (id) => ids[id] || (ids[id] = el("div"));
const WORDS = "Another task is using this PC's desktop. Wait for it to end, or stop it.";
const ctx = {
  el, $, currentRunId: "run-a", lastRun: { status: "running" }, encodeURIComponent,
  control: { queue: Promise.resolve(), inputErrors: 0 }, drivesLive: () => true,
  controlError: (text) => { $("control-error").textContent = text; $("large-error").textContent = text; },
  document: { createTextNode: (text) => el("#text", "", text), activeElement: null },
  window: { alert() {} }, getKey: () => "k", showConnect() {}, setText: (node, text) => { node.textContent = text; },
  renderFollowHint() {}, refreshNow() {}, flushPointer() {},
  fetch: () => Promise.resolve({ status: 409, ok: false,
    json: () => Promise.resolve({ detail: WORDS, run_id: "other" }) }),
};
vm.createContext(ctx);
vm.runInContext(between("  function ApiError", "  // ---- settings kept")
  + between("  function toggleControl", "  // Where a pointer event")
  + between("  // ---- the message box", "  // The open run may not be the one followed"), ctx);
ctx.setComposer = () => {};  // after a send it redraws the box, which this test does not look at
const shown = (id) => {
  const link = $(id).children.find((c) => c.tag === "a");
  return [$(id).textContent, link ? link.href : null];
};
(async () => {
  ctx.sendInput({ input_type: "click" });
  await ctx.control.queue;
  const out = { control: shown("control-error"), large: shown("large-error") };
  $("message-input").value = "go on";
  ctx.sendMessage({ preventDefault() {} });
  await new Promise((done) => setTimeout(done, 0));
  out.message = shown("message-note");
  for (const [name, mine] of [["takeOver", false], ["handBack", true]]) {
    $("message-note").textContent = "";
    ctx.inControl = () => mine;
    ctx.toggleControl("");
    await new Promise((done) => setTimeout(done, 0));
    out[name] = shown("message-note");
  }
  console.log(JSON.stringify(out));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_each_of_these_refusals_links_to_the_task_that_has_the_desktop(tmp_path: Path) -> None:
    driver = tmp_path / "busy_link.js"
    driver.write_text(DRIVER, encoding="utf-8")
    proc = subprocess.run(
        ["node", str(driver), str(JS)], capture_output=True, text=True, encoding="utf-8", check=False
    )
    assert proc.returncode == 0, proc.stderr
    line = "Another task is using this PC's desktop. Wait for it to end, or stop it. Open that task"
    linked = [line, "/app/runs/other"]
    assert json.loads(proc.stdout) == dict.fromkeys(("control", "large", "message", "takeOver", "handBack"), linked)
