"""KAN-581: Home says what a new task will really do, and the task list carries what needs the person.

Runs the page's own source in Node with a fake api and a fake DOM: no browser, no server.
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
const code = between("  function setText(", "  // ---- the API key")
  + between("  var SAMPLES", "  function $(id)")
  + between("  function ApiError", "  function detailText")
  + between("  // ---- task list ----", "  // ---- runs a restart interrupted")
  + between("  // ---- runs a restart interrupted", "  // ---- files or a folder")
  + between("  function renderGiven()", "  function addFiles()")
  + between("  // ---- what the server does when a task says nothing", "  // ---- run page")
  + between("  // A new run that is told what the ended one did", "  // ---- finished run")
  + between("  // ---- finished run", "  function loadReportOnce(")
  + between("    SAMPLES.forEach", "    renderMode();")
  + between("  // ONE ANSWER AT A TIME", "  function boxPurpose");

const doc = { activeElement: null };
function el(tag, cls, text) {
  let own = text === undefined ? "" : String(text);
  const classes = new Set();
  const attrs = {};
  return {
    tag, className: cls || "", children: [], on: {}, dataset: {}, value: "", disabled: false, hidden: false,
    checked: false, scrollTop: 0, href: "",
    appendChild(c) { this.children.push(c); return c; },
    setAttribute(k, v) { attrs[k] = v; }, getAttribute(k) { return k === "href" ? this.href : attrs[k]; },
    removeAttribute(k) { delete attrs[k]; },
    addEventListener(n, fn) { this.on[n] = fn; },
    focus() { doc.activeElement = this; },
    contains(n) { return n === this || this.children.some((c) => c.contains(n)); },
    classList: { add: (c) => classes.add(c), remove: (c) => classes.delete(c),
      toggle: (c, on) => (on ? classes.add(c) : classes.delete(c)), contains: (c) => classes.has(c) },
    get firstChild() { return this.children[0] || null; },
    get textContent() { return own + this.children.map((c) => c.textContent).join(""); },
    set textContent(v) { own = String(v); this.children = []; },
  };
}
const all = (n) => n.children.flatMap((c) => [c, ...all(c)]);
const ids = {};
const $ = (id) => ids[id] || (ids[id] = el("div"));
$("options").hidden = true;
let envValue = "browser";
const posts = [];
let reply = () => Promise.resolve({ run_id: "r9", next_at: "2999-01-04T08:00" });
let defaults = () => Promise.resolve({ permission_mode: "risky", desktop: "live" });
doc.querySelector = () => ({ value: envValue });
doc.querySelectorAll = () => $("recent").children.filter((n) => n.tag === "a");
const ctx = {
  $, el, document: doc, settings: { mode: "", maxSteps: 25 }, getKey: () => "k", encodeURIComponent, JSON, Promise,
  currentRunId: null, lastRun: { done: true, environment: "browser" },
  given: { on: true, files: [], folder: null }, fileChip: (t) => el("li", "file-chip", t),
  navigate: (to) => went.push(to), refreshSchedules() {}, setComposer() {}, window: {},
  api(path, opts) {
    if (path === "/app/api/defaults") return defaults();
    if (opts && opts.method === "POST") { posts.push([path, opts.body]); return reply(); }
    return Promise.resolve({ runs: listed });
  },
};
const went = [];
let listed = [];
vm.createContext(ctx);
vm.runInContext(code, ctx);
// The one-answer guard reaches for the card's buttons: an element a stand-in page lacks holds none.
{ const real = ctx.$; ctx.$ = (id) => { const n = real(id) || {}; if (!n.querySelectorAll) n.querySelectorAll = () => []; return n; }; }
for (const [name, stand_in] of Object.entries({ setComposer() {}, lastRun: null })) if (!(name in ctx)) ctx[name] = stand_in;
const tick = () => new Promise((r) => setImmediate(r));
const ev = { preventDefault() {} };
const button = () => $("options-btn").textContent;
const warned = () => all($("options-btn")).filter((n) => n.className === "warn").map((n) => n.textContent);
const load = async (body) => {
  defaults = () => (body ? Promise.resolve(body) : Promise.reject(new Error("no")));
  ctx.loadDefaults();
  await tick(); await tick();
};
const refresh = async (runs) => { listed = runs; await ctx.refreshRuns(); };
const row = (id, state, extra) => Object.assign({ run_id: id, intent: "task " + id, state, step_count: 2,
  state_label: { working: "Working", needs_you: "Needs you", finished: "Finished", couldnt_finish: "Couldn't finish",
    stopped: "Stopped", never_started: "Never started" }[state], over: state !== "working" && state !== "needs_you" }, extra);
const rows = () => $("recent").children.map((a) => a.children.map((c) => c.textContent));
const waiting = () => [$("waiting").hidden, $("waiting-text").textContent, $("waiting-count").hidden,
  $("waiting-count").textContent];
const start = async (submit) => {
  posts.length = 0;
  $("task-input").value = "do it";
  submit();
  await tick(); await tick();
  return posts.map((p) => p[1].permission_mode === undefined ? "none" : p[1].permission_mode);
};
const send = () => ctx.sendTask(ev);
const later = () => ctx.scheduleTask("do it");
const followUp = () => ctx.startFollowUp("again");

(async () => {
  const out = {};
  ctx.renderSidebar();
  out.before_read = $("recent").textContent;
  ctx.renderMode();
  out.unknown = [button(), $("mode-select").value, $("desktop-label").textContent];
  await load({ permission_mode: "risky", desktop: "live" });
  out.usual = [button(), $("mode-select").value, $("set-mode").value, $("desktop-label").textContent,
    $("send").textContent, $("mode-hint").hidden];

  // Nothing picked: nothing sent, by any of the three ways to start.
  out.untouched = [await start(send)];
  $("schedule-at").value = "2999-01-04T08:00";
  out.untouched.push(await start(later), await start(followUp));

  // The server's own "never" is still said.
  await load({ permission_mode: "auto", desktop: "vm" });
  out.server_never = [button(), warned(), $("mode-hint").hidden, $("desktop-label").textContent];

  // A picked value is sent, also when it equals the server's.
  ctx.settings.mode = "auto";
  out.picked = [await start(send), await start(later), await start(followUp)];
  await load(null);
  out.failed = [$("mode-select").value, $("desktop-label").textContent];
  ctx.settings.mode = "";
  ctx.renderMode();
  out.failed_unset = [button(), $("mode-select").value];

  // Every option that is not on its usual setting.
  await load({ permission_mode: "risky", desktop: "live" });
  ctx.settings.mode = "ask";
  envValue = "desktop";
  $("review-plan").checked = true;
  ctx.given.files = [{ file: { name: "a" } }, { file: { name: "b" } }];
  $("schedule-on").checked = true;
  $("schedule-weekly").checked = true;
  ctx.renderGiven();
  out.everything = button();
  out.line = [$("schedule-line").hidden, $("schedule-line").textContent, $("send").textContent];
  ctx.given.files = [];
  ctx.given.folder = { path: "/home/me/project" };
  $("schedule-on").checked = false;
  ctx.renderGiven();
  out.folder = [button(), $("schedule-line").hidden, $("send").textContent];
  $("schedule-on").checked = true;
  $("schedule-at").value = "";
  ctx.renderOptions();
  out.no_time = [button(), $("schedule-line").textContent];

  // What is wrong with a schedule is inside Options, so it opens them.
  posts.length = 0;
  ctx.scheduleTask("do it");
  out.opened = [$("options").hidden, $("options-btn").getAttribute("aria-expanded"), button(),
    $("home-error").textContent, posts.length];
  envValue = "browser";
  $("review-plan").checked = false;
  $("schedule-on").checked = false;
  ctx.given.folder = null;
  ctx.settings.mode = "";

  // A start with no good answer says the task may exist; a refusal says the server's words.
  reply = () => Promise.reject({ status: 0 });
  await start(send);
  out.lost = $("home-error").textContent;
  reply = () => Promise.reject({ status: 409, detail: "Another task is running", said: true });
  await start(send);
  out.refused = $("home-error").textContent;

  // The list: nothing is claimed before it was read (above), and an empty one says so.
  await refresh([]);
  out.empty = [$("recent").textContent, waiting()];
  await refresh([row("a", "working"), row("b", "needs_you"), row("c", "finished", { cost_usd: 0.5 }),
    row("d", "couldnt_finish"), row("e", "stopped"), row("f", "never_started"),
    row("g", "never_started", { over: false })]);
  out.rows = rows();
  out.one_waiting = waiting();
  await refresh([row("a", "needs_you"), row("b", "needs_you")]);
  out.two_waiting = waiting();

  // A redraw keeps the keyboard on the same task; an unchanged list is not redrawn.
  const first = $("recent").children[0];
  await refresh([row("a", "needs_you"), row("b", "needs_you")]);
  out.same_node = $("recent").children[0] === first;
  $("recent").children[1].focus();
  await refresh([row("z", "working"), row("a", "needs_you"), row("b", "finished")]);
  out.focus = [doc.activeElement === $("recent").children[2], doc.activeElement.dataset.runId];
  ctx.currentRunId = "a";
  ctx.renderSidebarCurrent();
  out.current = $("recent").children.map((a) => a.getAttribute("aria-current") || "");

  // The lists under the panel: a redraw keeps the keyboard on the same control of the same item.
  const controls = (id) => all($(id)).filter((n) => n.tag === "a" || n.tag === "button");
  const where = () => doc.activeElement === $("task-input") ? "task box" : doc.activeElement.dataset.focusKey;
  const run = (id) => ({ run_id: id, intent: id, step_count: 1, environment: "browser" });
  const task = (id) => ({ id, intent: id, next_at: "2999-01-04T08:00", last_status: "started", last_run_id: "x" });
  const lists = [["interrupted-list", ctx.renderInterrupted, "cutOff.runs", run, "resume"],
    ["scheduled-list", ctx.renderSchedules, "planned.list", task, "remove"]];
  out.lists = lists.map(([id, render, name, item, kind]) => {
    const set = (ids) => { ctx.items = ids.map(item); vm.runInContext(name + " = items", ctx); render(); };
    const seen = [];
    set(["a", "b", "c"]);
    const button = () => controls(id).find((n) => n.dataset.focusKey === "b|" + kind);
    button().focus();
    set(["z", "a", "b", "c"]);
    seen.push(where(), doc.activeElement === button());
    set(["z", "a", "c"]);  // the item is gone: the control now in its place
    seen.push(where());
    set([]);
    seen.push(where());
    // A pressed button is turned off, which drops the focus to nothing before the list changes.
    set(["a", "b"]);
    button().focus();
    ctx.rememberPress($(id), button());
    doc.activeElement = null;
    set(["a"]);
    seen.push(where());
    return seen;
  });
  // A turned-off Resume hands over to its own task's link.
  ctx.items = [run("a"), run("b")];
  vm.runInContext("cutOff.runs = items", ctx);
  ctx.renderInterrupted();
  controls("interrupted-list").find((n) => n.dataset.focusKey === "b|resume").focus();
  vm.runInContext("cutOff.resuming = { b: true }", ctx);
  ctx.renderInterrupted();
  out.resuming = where();

  // The Options button is rebuilt only when what it says changes, so a press is not lost.
  ctx.setOptions(false);
  const span = $("options-btn").children[0];
  ctx.renderMode();
  out.button_kept = [$("options-btn").children[0] === span];
  $("review-plan").checked = true;
  ctx.renderMode();
  out.button_kept.push($("options-btn").children[0] === span, button().includes("Plan first"));

  // The announced lines: a refresh that changes nothing does not write them again.
  const writes = [];
  for (const id of ["waiting-text", "waiting-count", "schedule-line"]) {
    const node = $(id);
    const real = Object.getOwnPropertyDescriptor(node, "textContent");
    Object.defineProperty(node, "textContent", { get: real.get, set(v) { writes.push(id); real.set.call(this, v); } });
  }
  $("schedule-on").checked = true;
  await refresh([row("a", "needs_you")]);
  ctx.renderMode();
  writes.length = 0;
  await refresh([row("a", "needs_you")]);
  ctx.renderMode();
  out.unchanged_writes = writes.slice();
  await refresh([row("a", "needs_you"), row("b", "needs_you")]);
  out.changed_writes = writes.slice();
  $("schedule-on").checked = false;

  // A sample only fills the box.
  went.length = 0;
  posts.length = 0;
  $("samples").children[0].on.click();
  out.samples = [$("samples").children.length, $("task-input").value, posts.length, went.length];
  console.log(JSON.stringify(out));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_home_says_what_a_task_will_do_and_the_list_says_who_waits(tmp_path: Path) -> None:
    driver = tmp_path / "home.js"
    driver.write_text(DRIVER, encoding="utf-8")
    done = subprocess.run(
        ["node", str(driver), str(ROOM / "runroom.js")],
        capture_output=True, text=True, encoding="utf-8", check=False,
    )
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)
    dot = " \u00b7 "

    assert out["unknown"] == ["Options" + dot + "Ask me: not known yet", "", "A desktop"]
    assert out["usual"] == ["Options", "risky", "risky", "This PC's desktop", "Start", True]
    assert out["untouched"] == [["none"], ["none"], ["none"]]
    assert out["server_never"] == [
        "Options" + dot + "Ask me: never", ["Ask me: never"], False, "A separate desktop, not this PC"]
    assert out["picked"] == [["auto"], ["auto"], ["auto"]]
    assert out["failed"] == ["auto", "A desktop"]
    assert out["failed_unset"] == ["Options" + dot + "Ask me: not known yet", ""]

    assert out["everything"] == dot.join([
        "Options", "Works in: This PC's desktop", "Ask me: before every step", "Plan first", "2 files",
        "Runs 2999-01-04 08:00, every week"])
    assert out["line"] == [False, "This task will run on 2999-01-04 08:00 and every week after that. "
                                  "Operon must be running then.", "Schedule"]
    assert out["folder"][0].endswith(dot + "Plan first" + dot + "Folder: /home/me/project")
    assert out["folder"][1:] == [True, "Start"]
    assert out["no_time"][0].endswith(dot + "Runs later, no time picked")
    assert out["no_time"][1] == "Pick a date and time in Options."
    assert out["opened"] == [False, "true", "Hide options", "Pick a date and time.", 0]

    assert out["lost"] == ("Operon didn't answer, and the task may have started. "
                           "Look for it in the list before you press Start again.")
    assert out["refused"] == "Another task is running"

    assert out["before_read"] == ""
    assert out["empty"] == ["Your tasks will show up here.", [True, "", True, ""]]
    assert [line for _, line in out["rows"]] == [
        "Working" + dot + "step 2", "Needs you", "Finished" + dot + "2 steps" + dot + "$0.50",
        "Couldn't finish" + dot + "2 steps", "Stopped" + dot + "2 steps", "Never started" + dot + "2 steps",
        "Never started" + dot + "you can resume it"]
    assert out["one_waiting"] == [False, "1 task needs you: task b", False, "1 needs you"]
    assert out["two_waiting"] == [False, "2 tasks need you", False, "2 need you"]
    assert out["same_node"] is True and out["focus"] == [True, "b"]
    assert out["current"] == ["", "page", ""]
    for kind, seen in zip(("resume", "remove"), out["lists"], strict=True):
        same, moved_with_item, next_one, emptied, pressed = seen[0], seen[1], seen[2], seen[3], seen[4]
        assert same == "b|" + kind and moved_with_item is True
        assert next_one.startswith("c|") and emptied == "task box"
        assert pressed.startswith("a|")
    assert out["resuming"] == "b|open"
    assert out["button_kept"] == [True, False, True]
    assert out["unchanged_writes"] == [] and out["changed_writes"] == ["waiting-text", "waiting-count"]
    assert out["samples"] == [3, "Search Wikipedia for the Eiffel Tower and tell me its height", 0, 0]
