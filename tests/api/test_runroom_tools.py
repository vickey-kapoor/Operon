"""KAN-639: what the Run room's Tools list shows and what a task sends of it.

Runs the page's own source in Node with a fake DOM: no browser, no server.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOM = Path(__file__).resolve().parents[2] / "src" / "operon" / "api" / "runroom"
PAGE = Path(__file__).with_name("runroom_page.js")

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


# The whole page: the server's own model (Claude) cannot have "Write files" or files, the picked one (Gemini) can.
# A read of its list stays on its way until the test answers it.
START = r"""
const page = require(process.argv[2]);
const ROOM = process.argv[3];
const row = (id, on, available) => ({ id, name: id, group: "g", says: "s", on, available, locked: false });
const list = (gemini) => [row("write_file", true, gemini), row("task_files", false, gemini)];
const lists = (rows) => ({ browser: rows, desktop: rows });
const MODELS = { default: "claude", options: [{ id: "claude", name: "Claude" }, { id: "gemini", name: "Gemini" }] };
const answer = (status, body) => ({ ok: status < 400, status, json: () => Promise.resolve(body) });
(async () => {
  const out = {};
  const reads = [];
  const open = async (stored, setup, run) => {
    const p = page(ROOM, { path: run ? "/app/runs/r1" : "/app",
      stored: { "operon.settings": JSON.stringify({ tools: stored }) } });
    p.server.defaults = { model_choice: { browser: MODELS, desktop: MODELS }, abilities: lists(list(false)) };
    p.server.get = (path) => path.startsWith("/app/api/defaults?")
      ? new Promise((done) => reads.push({ path, ok: () => done(answer(200, { abilities: lists(list(true)) })),
        fail: () => done(answer(500, { detail: "broken" })) })) : null;
    if (setup) setup(p.server);
    await p.open(run || null);
    return p;
  };
  const pick = async (p, id) => { p.$("model-select").value = id; p.fire(p.$("model-select"), "change"); await p.settle(); };
  const press = async (p) => { p.fire(p.$("task-form"), "submit"); await p.settle(); };
  const read = async (p, how) => { reads.splice(0).forEach((r) => r[how]()); await p.settle(); };
  const later = async (p) => {
    p.$("schedule-on").checked = true; p.fire(p.$("schedule-on"), "change");
    p.$("schedule-at").value = "2999-01-02T08:00"; await p.settle();
  };
  const button = (p) => [p.$("send").textContent, p.$("send").disabled];
"""


def _play(tmp_path: Path, script: str) -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    driver = tmp_path / "driver.js"
    driver.write_text(START + script + "\n  console.log(JSON.stringify(out));\n})();\n", encoding="utf-8")
    done = subprocess.run([node, str(driver), str(PAGE), str(ROOM)], capture_output=True, text=True, timeout=60,
                          encoding="utf-8", check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_start_and_run_it_later_wait_for_the_list_of_the_model_sent(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  for (const schedule of [false, true]) {
    const p = await open({ write_file: false });
    if (schedule) await later(p);
    await pick(p, "gemini");
    p.$("task-input").value = "tidy up";
    await press(p);
    const waiting = button(p);
    await press(p); // a second press
    const before = p.server.posts.length;
    await pick(p, "claude"); // changed again while waiting: the press's own model and words are sent
    p.$("task-input").value = "another";
    await read(p, "ok");
    out[schedule ? "later" : "now"] = { waiting, before, posts: p.server.posts, words: p.$("task-input").value };
  }
""")
    for name, label, path in (("now", "Starting", "/app/api/runs"), ("later", "Scheduling", "/app/api/schedules")):
        assert out[name]["waiting"] == [label, True] and out[name]["before"] == 0
        [[posted, body]] = out[name]["posts"]
        assert posted == path
        assert (body["intent"], body["model"], body["abilities"]) == ("tidy up", "gemini", {"write_file": False})
        assert out[name]["words"] == "another"


def test_nothing_starts_when_the_list_cannot_be_read(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const p = await open({ write_file: false });
  await pick(p, "gemini");
  p.$("task-input").value = "tidy up";
  await press(p);
  await read(p, "fail");
  out.failed = [p.server.posts.length, p.shown("home-error"), p.$("task-input").value, button(p)];
  await press(p);
  await read(p, "ok");
  out.posts = p.server.posts;
""")
    posts, said, words, button = out["failed"]
    assert (posts, words, button) == (0, "tidy up", ["Start", False])
    assert "couldn't read the tools" in said and "nothing started" in said
    assert [body["abilities"] for _, body in out["posts"]] == [{"write_file": False}]


def test_with_no_switch_changed_start_does_not_wait(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const p = await open({});
  await pick(p, "gemini");
  p.$("task-input").value = "tidy up";
  await press(p);
  out.posts = p.server.posts;
""")
    [[_, body]] = out["posts"]
    assert body["model"] == "gemini" and "abilities" not in body


def test_run_again_brings_back_the_folder_the_task_itself_switched_on(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const run = { run_id: "r1", intent: "sum them", state: "finished", over: true, environment: "browser",
    work_folder: "/home/me/books", steps: [], files: [], model: { id: "gemini", name: "Gemini", offered: true },
    abilities: ["task_files"], abilities_changed: [{ id: "task_files", name: "task_files", on: true }] };
  const q = await open({}, (server) => { server.taskFiles = { on: false, max_files: 10, max_bytes: 1000 }; }, run);
  await q.click("again-btn");
  out.chips = q.$("file-chips").children.map((c) => c.children[0].textContent);
  await press(q);
  await read(q, "ok");
  out.posts = q.server.posts;
""")
    assert out["chips"] == ["/home/me/books"]
    [[_, body]] = out["posts"]
    assert (body["work_folder"], body["abilities"]) == ("/home/me/books", {"task_files": True})
