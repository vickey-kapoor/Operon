"""KAN-639: what the Run room's Tools list shows and what a task sends of it.

Runs the page's own source in Node with a fake DOM: no browser, no server.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOM = Path(__file__).resolve().parents[2] / "src" / "operon" / "api" / "runroom"

DRIVER = r"""
const fs = require("fs");
const vm = require("vm");
const src = fs.readFileSync(process.argv[2], "utf8");
function between(a, b) {
  const i = src.indexOf(a), j = src.indexOf(b, i);
  if (i < 0 || j < 0) throw new Error("missing " + a);
  return src.slice(i, j);
}
const code = between("  // ---- what a task sends of the tools list", "  // ---- options of a new task");
const row = (id, on, extra) => Object.assign({ id, on, available: true, locked: false }, extra);
const rows = [row("zoom", false, { available: false }), row("lessons", false), row("write_file", true),
  row("batch_hint", true, { locked: true }), row("task_files", false)];
let env = "browser";
const asked = [];
const ctx = {
  settings: { mode: "", tools: {} }, server: { mode: "risky" }, given: { on: false, files: [], folder: null },
  document: { querySelector: () => ({ value: env }) },
  choiceFor: () => null, taskModel: () => "", renderOptions() {}, renderGiven() {},
  api: (path) => { asked.push(path); return new Promise(() => {}); },
  encodeURIComponent, JSON, Object,
};
vm.createContext(ctx);
vm.runInContext(code, ctx);
const run = (js) => vm.runInContext(js, ctx);
const out = {};
run("learnTools")({ browser: rows, desktop: rows });
out.untouched = run("sentTools()");
ctx.settings.tools = { lessons: true, write_file: true, zoom: true, batch_hint: false };
out.sent = run("sentTools()"); // only what differs and can be changed
ctx.settings.tools = { task_files: true };
out.filesOn = run("filesOn()");
ctx.settings.tools = {};
out.filesOff = run("filesOn()");
ctx.given.files = ["a.csv"];
out.problem = run("toolsProblem()");
ctx.settings.mode = "auto";
run("toolRows()");
run("toolRows()");
out.asked = asked;
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_task_sends_only_what_the_person_changed_and_may_change(tmp_path: Path) -> None:
    driver = tmp_path / "driver.js"
    driver.write_text(DRIVER, encoding="utf-8")
    done = subprocess.run(["node", str(driver), str(ROOM / "runroom.js")], capture_output=True, text=True,
                          encoding="utf-8", check=True)
    out = json.loads(done.stdout)

    assert out["untouched"] is None
    assert out["sent"] == {"lessons": True}
    assert (out["filesOn"], out["filesOff"]) == (True, False)
    assert "Use my files or a folder" in out["problem"]
    assert out["asked"] == ["/app/api/defaults?permission_mode=auto"]  # judged again once for another "Ask me"
