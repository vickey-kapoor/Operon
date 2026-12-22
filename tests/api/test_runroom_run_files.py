"""KAN-397: the page's list of a run's files is rebuilt only when what it names changes, not on every poll.

Also the folder picker's child paths. Runs the page's own source in Node with a fake DOM: no browser, no server.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from operon.agent import task_files

JS = Path(__file__).resolve().parents[2] / "src" / "operon" / "api" / "runroom" / "runroom.js"

DRIVER = r"""
const fs = require("fs");
const vm = require("vm");
const src = fs.readFileSync(process.argv[2], "utf8");
const i = src.indexOf("  function renderGiven()"), j = src.indexOf("  // ---- home ----", i);
if (i < 0 || j < 0) throw new Error("missing renderRunFiles");
// Everything after renderGiven up to the home page holds renderRunFiles and its own state.
const tail = src.slice(i, j);
let builds = 0;
const list = {
  items: [], hidden: false,
  set textContent(v) { builds += 1; this.items = []; },
  appendChild(item) { this.items.push(item); },
  get firstChild() { return this.items[0] || null; },
};
const ctx = { $: () => list, fileChip: (text) => text, String, JSON };
vm.createContext(ctx);
vm.runInContext(tail, ctx);
const out = [];
const render = (run) => { ctx.renderRunFiles(run); out.push([builds, list.items.slice(), list.hidden]); };
render({});                                  // a run page opens
render({ files: ["a.csv"] });
render({ files: ["a.csv"] });                // the next poll
render({});                                  // switched to another run
render({ work_folder: "/w" });
render({ work_folder: "/w" });
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_run_files_are_rebuilt_only_when_they_change(tmp_path: Path) -> None:
    driver = tmp_path / "driver.js"
    driver.write_text(DRIVER, encoding="utf-8")
    out = subprocess.run(
        ["node", str(driver), str(JS)], capture_output=True, text=True, encoding="utf-8", check=True
    ).stdout
    got = json.loads(out)
    builds = [row[0] for row in got]
    assert builds[1] == builds[2] and builds[4] == builds[5]
    assert builds[3] == builds[2] + 1 and builds[4] == builds[3] + 1
    assert got[2][1] == ["a.csv"] and got[3][1:] == [[], True] and got[5][1] == ["Folder: /w"]


PICKER = r"""
const fs = require("fs");
const vm = require("vm");
const src = fs.readFileSync(process.argv[2], "utf8");
const i = src.indexOf("  function childPath("), j = src.indexOf("  function openFolder(", i);
if (i < 0 || j < 0) throw new Error("missing showListing");
const made = [], opened = [];
const fake = () => ({ appendChild() {}, addEventListener(kind, run) { this.click = run; } });
const ctx = { $: fake, picker: {}, openFolder: (path) => opened.push(path),
  el: () => { const item = fake(); made.push(item); return item; } };
vm.createContext(ctx);
vm.runInContext(src.slice(i, j), ctx);
ctx.showListing(JSON.parse(process.argv[3]));
made.forEach((item) => { if (item.click) item.click(); });
console.log(JSON.stringify(opened));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
@pytest.mark.skipif(os.name != "posix", reason="Windows cannot hold a backslash in a name")
def test_the_picker_opens_a_folder_inside_one_with_a_backslash_in_its_name(tmp_path: Path) -> None:
    parent = tmp_path / "a\\b"
    (parent / "child").mkdir(parents=True)
    driver = tmp_path / "picker.js"
    driver.write_text(PICKER, encoding="utf-8")
    listing = json.dumps(task_files.list_folders(str(parent)))
    out = subprocess.run(
        ["node", str(driver), str(JS), listing], capture_output=True, text=True, encoding="utf-8", check=True
    ).stdout
    assert json.loads(out) == [str(parent.resolve() / "child")]
