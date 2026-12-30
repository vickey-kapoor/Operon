"""KAN-583: the page of a task that is over: the answer first, the report when asked, and "Run again".

Runs the page's own functions in Node with a fake DOM: no browser, no server.
"""

from __future__ import annotations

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
  + between("  // ---- which model a task uses", "  // ---- options of a new task")
  + between("  function ApiError", "  function detailText")
  + between("  function setPill(", "  function setHeaderForHome")
  + between("  // A real cost under half a cent", "  function renderSidebar()")
  + between("  function renderGiven()", "  function addFiles()")
  + between("  function sendLabel()", "  function initSchedule()")
  + between("  function submitTask(ev)", "  // ---- files or a folder")
  + between("  function sendTask(ev)", "  // ---- run page")
  + between("  var MODE_WORDS", "  function desktopLabel()")
  + between("  function pillFor(", "  // ---- step log")
  + between("  // ---- the shown picture", "  // ---- replay (KAN-567)")
  + between("  // ---- the message box", "  function stopRun()")
  + between("  // ---- finished run", "  // ---- live view ----")
  + between("  var SAMPLES", "  function $(id)")
  + between("    SAMPLES.forEach", '    $("set-max").value');

const doc = { title: "", body: null, activeElement: null };
let writes = {};
function el(tag, cls, text) {
  let own = text === undefined || text === null ? "" : String(text);
  const attrs = {}, classes = new Set();
  return {
    tag, className: cls || "", children: [], on: {}, hidden: false, disabled: false, value: "", checked: false,
    isConnected: true, inHidden: false, name: "",
    appendChild(c) { this.children.push(c); return c; },
    setAttribute(k, v) { attrs[k] = String(v); }, getAttribute(k) { return k in attrs ? attrs[k] : null; },
    removeAttribute(k) { delete attrs[k]; },
    addEventListener(n, fn) { this.on[n] = fn; }, focus() { doc.activeElement = this; }, blur() {},
    closest() { return this.inHidden || this.hidden ? this : null; },
    contains(n) { return n === this || this.children.some((c) => c.contains(n)); },
    classList: { add: (c) => classes.add(c), remove: (c) => classes.delete(c),
      toggle: (c, on) => (on ? classes.add(c) : classes.delete(c)), contains: (c) => classes.has(c) },
    get firstChild() { return this.children[0] || null; },
    querySelector() { return null; },
    get textContent() { return own + this.children.map((c) => c.textContent).join("\n"); },
    set textContent(v) { own = String(v); this.children = []; writes[this.name] = (writes[this.name] || 0) + 1; },
  };
}
const ids = {};
const $ = (id) => ids[id] || (ids[id] = Object.assign(el("div"), { name: id }));
const radios = {}; // one is checked at a time, as in a browser
let checked = "browser";
for (const value of ["browser", "desktop"]) {
  radios[value] = { value, get checked() { return checked === value; }, set checked(on) { if (on) checked = value; } };
}
doc.querySelector = (q) => radios[(/value="(\w+)"/.exec(q) || [0, checked])[1]];
const calls = [], asked = [], went = [], confirms = [];
let answer = false;
const ctx = {
  $, el, document: doc, JSON, Object, String, Number, Math, Array, Promise, encodeURIComponent,
  window: { confirm: (t) => { confirms.push(t); return answer; }, alert() {} },
  api: (path, opts) => new Promise((resolve, reject) => {
    calls.push([path, (opts && opts.method) || "GET"]);
    asked.push({ path, resolve, reject });
  }),
  getKey: () => "k", settings: { maxSteps: 25, mode: "" }, server: { mode: "risky" },
  given: { on: true, files: [], folder: null }, fileChip: (t) => el("li", "file-chip", t), renderOptions() {}, setOptions() {},
  currentRunId: "r1", lastRun: null, stepLog: null, view: { picked: null, you: null }, recentRuns: [],
  navigate: (to) => went.push(to), showPicture() {}, syncRow: () => false, renderSidebar() {}, renderRunFiles() {},
  renderPlan() {}, renderTail() {}, compareWhenOver() {}, updateLiveView() {}, updateControl() {}, showHeldNote() {},
  inControl: () => false, control: { was: false },
};
ctx.newStepLog = () => { ctx.stepLog = { rows: {}, order: [], asked: {} }; };
ctx.mergeSteps = (steps) => steps.forEach((s) => {
  const key = String(s.step);
  if (!ctx.stepLog.rows[key]) ctx.stepLog.order.push(key);
  ctx.stepLog.rows[key] = { key, data: s };
  ctx.stepLog.order.sort((a, b) => a - b);
});
vm.createContext(ctx);
vm.runInContext(code, ctx);
// The one-answer guard reaches for the card's buttons: an element a stand-in page lacks holds none.
{ const real = ctx.$; ctx.$ = (id) => { const n = real(id) || {}; if (!n.querySelectorAll) n.querySelectorAll = () => []; return n; }; }
if (!ctx.isWide) ctx.isWide = () => true;
if (!ctx.scroller) ctx.scroller = () => ctx.$("talk");
for (const [name, stand_in] of Object.entries({ setComposer() {}, document: {}, lastRun: null })) if (!(name in ctx)) ctx[name] = stand_in;
ctx.showPicture = () => {}; // the picture section declares its own
const tick = async () => { for (let i = 0; i < 4; i++) await new Promise((r) => setImmediate(r)); };
const STATES = { working: "Working", finished: "Finished", couldnt_finish: "Couldn't finish", stopped: "Stopped",
  never_started: "Never started" };
const step = (n, label, extra) => Object.assign({ step: n, label }, extra);
const stop = (n, said) => step(n, "Gave the answer", { answer: said, action_type: "stop" });
function run(state, extra) {
  const over = !["working", "needs_you"].includes(state);
  return Object.assign({ run_id: "r1", intent: "Find the tower", state, state_label: STATES[state], over,
    done: ["finished", "couldnt_finish", "stopped"].includes(state), step_count: 3, max_steps: 25,
    environment: "browser", permission_mode: "risky", recent_steps: [stop(3, "330 metres")],
    state_note: over ? { title: "Title " + state, text: "Text " + state } : null }, extra);
}
const report = (extra, card) => Object.assign({ run_id: "r1", state: "finished", takeovers: 0, cost_usd: 0.014,
  timeline: [], summary_card: Object.assign({ done: ["Visited a.com"], values: [], checked: ["Fine."],
    could_not: [], final_answer: "From the report" }, card) }, extra);
const open = () => {
  ctx.clearFinish(); ctx.stepLog = null; ctx.lastRun = null; calls.length = 0; asked.length = 0;
  $("run-live").textContent = ""; doc.activeElement = null;
};
const shown = (id) => ($(id).hidden ? "" : $(id).textContent);
const reply = async (body) => { asked.shift().resolve(body); await tick(); };
const render = (r) => ctx.renderRun(r);

(async () => {
  const out = {};
  // What is read out, then what the answer card shows.
  const look = () => [$("run-live").textContent, shown("ended-title"), shown("ended-why"), shown("ended-line"),
    shown("ended-answer")];
  // The report's own count of steps and cost, and the fold button's.
  const count = () => [shown("steps-fold"), (/Steps and cost\n([^\n]*)\n([^\n]*)/.exec(shown("report")) || [0]).slice(1)];
  const long = "word ".repeat(30) + "<b>end</b>";
  const show = (r) => { open(); render(r); return look(); };
  out.headlines = {
    short: show(run("finished")),
    long: show(run("finished", { recent_steps: [stop(3, long)] })),
    lines: show(run("finished", { recent_steps: [stop(3, "one\ntwo")] })),
    none: show(run("finished", { recent_steps: [step(3, "Waited")] })),
    retried: show(run("finished", { recent_steps: [stop(2, "kept"), step(3, "x", { answer: "no", checked_by: "retried" })] })),
    failed: show(run("couldnt_finish")),
    stopped: show(run("stopped")),
    never: show(run("never_started", { recent_steps: [], step_count: 0 })),
    resumable: show(run("never_started", { over: false, recent_steps: [], step_count: 0 })),
    markup: show(run("finished", { recent_steps: [stop(3, "<img src=x onerror=alert(1)>")] })),
  };

  // The headline is written once, and the report does not rewrite it.
  open(); writes = {};
  render(run("finished", { recent_steps: [step(3, "Waited")] }));
  render(run("finished", { recent_steps: [step(3, "Waited")] }));
  await reply(report());
  ctx.toggleReport();
  out.none_later = [look(), writes["run-live"], count(),
    $("run").getAttribute === undefined ? null : $("run").getAttribute("data-final")];
  open(); render(run("finished", { recent_steps: [step(3, "Waited")] }));
  await reply(report({}, { final_answer: "" }));
  out.no_answer = shown("ended-answer");

  // A cut answer says so.
  const cut = "a".repeat(3999) + "\u2026";
  show(run("finished", { recent_steps: [stop(3, cut)] }));
  out.cut = shown("ended-site");
  show(run("finished", { recent_steps: [stop(3, "and so on\u2026")] }));
  out.not_cut = shown("ended-site");

  // The site: only when nothing after the visit could have left it.
  const site = async (rows, extra, rep) => {
    open();
    render(run("finished", Object.assign({ recent_steps: rows.concat([stop(9, "ok")]) }, extra)));
    const before = [shown("ended-line"), shown("ended-site")];
    await reply(report(rep));
    return [before, [shown("ended-line"), shown("ended-site")]];
  };
  const visit = step(1, "Visited a.com", { action_type: "navigate" });
  out.site = {
    named: await site([visit, step(2, "Read text on the screen"), step(3, "Scrolled down"), step(4, "Typed text")]),
    later_visit: await site([step(1, "Clicked (1, 2)"), step(2, "Visited b.org", { action_type: "navigate" })]),
  };
  for (const [name, label] of Object.entries({
    click: "Clicked (1, 2)", enter: "Typed text and pressed Enter", more: "Waited, then Waited, then Waited (+2 more)",
    fake: "Clicked the 'x, then Visited evil.com' button", cut: "Waited, then Wai\u2026", page: "Visited a page",
    tried: "Tried to visit c.com",
  })) out.site[name] = (await site([visit, step(2, label)]))[1];
  const last = (label, extra) => step(2, label, Object.assign({ action_type: "stop" }, extra));
  for (const [name, row] of Object.entries({
    answered: last("Gave the answer", { answer: "330 metres" }), ended: last("Ended the task"),
    silent: last("Ended the task", { answer: "Acknowledged stop" }),
    batch_end: step(2, "Waited, then Ended the task", { action_type: "batch" }),
    sent_back: last("Done not accepted"), reported: last("Reported to the planner"),
    waiting: last("Waiting for you", { answer: "Sign in first" }),
  })) out.site[name] = (await site([visit, row]))[1];
  out.site.hidden_more = (await site([step(1, "Visited a.com (+2 more)", { action_type: "batch" })]))[1];
  out.site.takeover = (await site([visit], {}, { takeovers: 1 }))[1];
  out.site.desktop = (await site([visit], { environment: "desktop" }))[1];

  // Report phases: while it runs, when nothing runs it, when it is done.
  open();
  render(run("working"));
  render(run("working"));
  out.phases = [calls.length];
  await reply(report({ cost_usd: 9, summary_card: null }));
  render(run("couldnt_finish", { done: false }));
  out.phases.push(calls.length, count());
  $("report-btn").on.click = null;
  ctx.toggleReport();
  out.loading = [shown("report"), $("report-btn").textContent, $("report-btn").getAttribute("aria-expanded")];
  ctx.toggleReport(); ctx.toggleReport();
  out.one_at_a_time = calls.length;
  asked.shift().reject(new Error("no")); await tick();
  out.failed = shown("report");
  ctx.toggleReport(); ctx.toggleReport();
  out.asked_again = [calls.length, shown("report")];
  await reply(report({ state: "couldnt_finish", cost_usd: 0.5 }, { final_answer: "last words" }));
  writes = {};
  render(run("couldnt_finish", { done: false }));
  out.kept = [shown("report").indexOf("What it did") >= 0, shown("report").indexOf("last words") >= 0,
    writes.report || 0, count(), $("run").getAttribute("data-final")];
  render(run("working"));
  out.revived = [$("ended").hidden, $("finish").hidden, $("again-btn").hidden, $("steps-fold").hidden,
    $("run").classList.contains("ended"), $("live-img").alt, $("report").textContent];
  out.typing = [$("live-keys").hidden];
  render(run("finished"));
  out.typing.push($("live-keys").hidden);
  ctx.clearFinish();
  out.typing.push($("live-keys").hidden);
  render(run("finished"));
  out.ended_again = [calls.length, shown("steps-fold"), shown("report")];
  await reply(report({ cost_usd: 1.25 }));
  out.last = [count(), shown("report").indexOf("From the report"), $("live-img").alt];

  // An answer for another run is dropped, and so is its cost.
  open(); render(run("finished"));
  await reply(report({ run_id: "other" }));
  ctx.toggleReport();
  out.other = count();
  open(); render(run("finished"));
  out.closed = [$("finish").hidden, $("report").hidden, $("report-btn").textContent];

  // Files Operon wrote.
  const tool = (result, ran, ok) => ({ name: "write_file", ok: ok !== false, result, ran });
  open();
  render(run("finished", { recent_steps: [
    step(1, "Wrote a file", { tools: [tool("Wrote 3 bytes to /tmp/<a>.txt", "write_file: a.txt")] }),
    step(2, "Wrote a file", { tools: [tool("Wrote 3 bytes to /tmp/long\u2026", "write_file: /tmp/long/name.txt"),
      tool("Wrote 3 bytes to /tmp/cut\u2026", "write_file: /tmp/cu\u2026"), tool("failed: no", "write_file: b", false),
      tool("Wrote 3 bytes to /tmp/<a>.txt", "write_file: a.txt")] })] }));
  out.files = shown("ended-files");

  // Nothing was ever done: no empty picture or step list.
  open(); render(run("never_started", { recent_steps: [], step_count: 0 }));
  out.no_steps = [$("run").classList.contains("no-steps")];
  render(run("working", { recent_steps: [], step_count: 0 }));
  out.no_steps.push($("run").classList.contains("no-steps"));

  // The keyboard moves to "Run again" only when what held it is gone.
  const focus = (change) => {
    open();
    const held = el("button");
    $("run").children = [held];
    render(run("working"));
    doc.activeElement = held;
    change(held);
    render(run("finished"));
    return doc.activeElement === $("message-input") ? "moved" : doc.activeElement === held ? "stayed" : "other";
  };
  out.focus = [focus((h) => { h.hidden = true; }), focus((h) => { h.disabled = true; }),
    focus((h) => { h.isConnected = false; }), focus(() => {})];
  open(); $("run").children = [$("live-keys")]; render(run("working")); doc.activeElement = $("live-keys"); render(run("finished"));
  out.typing_focus = doc.activeElement === $("screen-title");
  // With no box to go to (cut off before an end), the keyboard goes to the next try.
  open(); const gone = el("button"); $("run").children = [gone]; render(run("working")); doc.activeElement = gone;
  gone.hidden = true; render(run("never_started", { done: false, over: true }));
  out.no_box = doc.activeElement === $("again-btn");
  open(); $("run").children = [$("stop-run")]; doc.activeElement = null; render(run("finished"));
  out.focus.push(doc.activeElement === null ? "untouched" : "taken");

  // "Run again" fills Home and starts nothing.
  const home = () => [$("task-input").value, radios.desktop.checked, $("review-plan").checked,
    $("schedule-on").checked, ctx.given.folder, ctx.given.files.length];
  const earlier = run("couldnt_finish", { intent: "Pay [secret] now", environment: "desktop", review_plan: true,
    permission_mode: "ask", max_steps: 40, start_url: "https://a.com", follow_up: true, files: ["a.pdf", "b.csv"],
    work_folder: "/home/me/work" });
  open(); render(earlier);
  out.button = $("again-btn").textContent;
  $("task-input").value = "my draft"; answer = false; calls.length = 0; went.length = 0;
  ctx.runAgain();
  out.refused = [$("task-input").value, went.length, confirms.length];
  answer = true; $("schedule-on").checked = true;
  ctx.runAgain();
  ctx.fillAgainFolder(true);
  out.filled = home();
  out.note = shown("again-note");
  out.posts = calls.filter((c) => c[1] !== "GET");
  out.settings = Object.assign({}, ctx.settings);
  ctx.clearAgain();
  out.cleared = $("again-note").hidden;
  $("task-input").value = ""; ctx.given.files = []; ctx.given.folder = null; ctx.given.on = false;
  open(); render(run("finished", { work_folder: "/home/me/work" }));
  out.finished_button = $("again-btn").textContent;
  const asks = confirms.length;
  ctx.runAgain();
  ctx.fillAgainFolder(true);
  out.no_folder = [confirms.length - asks, ctx.given.folder, shown("again-note")];

  // Start waits for the folder, and is normal again once it is known there will be none.
  const note = () => shown("again-note");
  const press = (how) => {
    calls.length = 0; $("home-error").hidden = true;
    how();
    return [calls.filter((c) => c[1] !== "GET").map((c) => c[0]), shown("home-error")];
  };
  const inFolder = run("finished", { environment: "desktop", review_plan: true, work_folder: "/home/me/work" });
  const fresh = (on) => {
    ctx.clearAgain(); ctx.given.on = on; ctx.given.files = []; ctx.given.folder = null; $("task-input").value = "";
    radios.browser.checked = true; $("review-plan").checked = false; open(); render(inFolder);
  };
  fresh(false);
  ctx.runAgain();
  out.waiting = [note().indexOf("The folder is still being filled in: /home/me/work.") >= 0,
    press(() => ctx.sendTask({ preventDefault() {} })), press(() => ctx.scheduleTask("Find the tower"))];
  ctx.fillAgainFolder(false);
  out.missed = [note().indexOf("could not be filled in") >= 0, press(() => ctx.sendTask({ preventDefault() {} }))[0]];
  $("send").disabled = false;
  fresh(true);
  ctx.runAgain();
  out.at_once = [ctx.given.folder, note().indexOf("still being") < 0];
  ctx.given.on = false; ctx.given.folder = null; // the server answers that it takes no folders now
  ctx.fillAgainFolder(true);
  out.turned_off = note().indexOf("could not be filled in") >= 0;

  // A sample or an emptied box takes back what "Run again" set, and nothing the person changed since.
  const options = () => [checked, $("review-plan").checked, ctx.given.folder && ctx.given.folder.path];
  ctx.initEnded();
  fresh(true); ctx.runAgain();
  $("samples").children[0].on.click(); // a sample is picked
  out.dropped = [options(), $("again-note").hidden];
  fresh(true); ctx.runAgain();
  $("task-input").value = "  "; $("task-input").on.input(); // the box is emptied
  out.emptied = [options(), $("again-note").hidden];
  fresh(true); ctx.runAgain();
  radios.browser.checked = true; ctx.given.folder = { path: "/mine" };
  $("samples").children[0].on.click();
  out.own = options();
  fresh(true); radios.desktop.checked = true; ctx.runAgain(); ctx.runAgain(); $("samples").children[0].on.click();
  out.own_env = options()[0];

  // Cut words say so in the report.
  const words = (why, said) => {
    open();
    const box = el("div");
    ctx.unfinishedWords(box, "couldnt_finish", { why, final_answer: said });
    return box.textContent.split("\n").filter((line) => line.indexOf("This is only") === 0);
  };
  const dots = (n, c) => c.repeat(n - 1) + "\u2026";
  out.cut_words = [words(dots(400, "e"), dots(4000, "s")), words("short\u2026", "and so on\u2026"),
    words(dots(400, "e"), "")];

  // The follow-up box warns when nothing will be asked.
  open(); render(run("finished"));
  out.hint = [shown("follow-hint")];
  ctx.settings.mode = "auto"; render(run("finished"));
  out.hint.push(shown("follow-hint"));
  render(run("working"));
  out.hint.push(shown("follow-hint"));
  console.log(JSON.stringify(out));
})();
"""


@pytest.fixture(scope="module")
def out(tmp_path_factory: pytest.TempPathFactory) -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    driver = tmp_path_factory.mktemp("ended") / "driver.js"
    driver.write_text(DRIVER, encoding="utf-8")
    done = subprocess.run(
        [node, str(driver), str(ROOM / "runroom.js")], capture_output=True, text=True, encoding="utf-8", check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_the_headline_is_read_out_and_the_answer_card_says_what_became_of_the_task(out: dict) -> None:
    seen = out["headlines"]
    long = "word " * 30 + "<b>end</b>"
    finished = ["", "", "Text finished"]
    assert seen["short"] == ["330 metres", *finished, "330 metres"]
    assert seen["long"] == ["Operon's answer is below", *finished, long]
    assert seen["lines"] == ["Operon's answer is below", *finished, "one\ntwo"]
    assert seen["none"] == ["Operon finished this task", *finished, ""]
    assert seen["retried"][0] == "kept"
    assert seen["failed"] == [
        "Title couldnt_finish", "I couldn't finish.", "Title couldnt_finish", "Text couldnt_finish", ""]
    for state in ("stopped", "never", "resumable"):
        name = "never_started" if state != "stopped" else state
        assert seen[state] == [f"Title {name}", f"Title {name}", "", f"Text {name}", ""], state
    assert seen["markup"][0] == "<img src=x onerror=alert(1)>" and seen["markup"][4] == "<img src=x onerror=alert(1)>"
    assert "innerHTML" not in (ROOM / "runroom.js").read_text(encoding="utf-8")


def test_the_report_brings_the_missing_answer_without_announcing_again(out: dict) -> None:
    look, writes, count, final = out["none_later"]
    assert look == ["Operon finished this task", "", "", "Text finished", "From the report"]
    assert writes == 1 and count == ["Show 3 steps", ["3 steps", "$0.01"]] and final == "1"
    assert out["no_answer"] == "Operon gave no final answer."
    assert "only the start of the answer. Download the report" in out["cut"]
    assert "only the start" not in out["not_cut"]


def test_the_site_is_named_only_when_the_steps_prove_it(out: dict) -> None:
    named = ["Text finished", "Operon read this on a.com."]
    bare = ["Text finished", ""]
    assert out["site"]["named"] == [bare, named]  # not before the report says nobody took over
    assert out["site"]["later_visit"][1] == ["Text finished", "Operon read this on b.org."]
    for why in ("answered", "ended", "silent", "batch_end"):
        assert out["site"][why] == named, why
    for why in ("sent_back", "reported", "waiting", "click", "enter", "more", "fake", "cut", "page", "tried", "hidden_more", "takeover", "desktop"):
        assert out["site"][why] == bare, why


def test_the_report_is_asked_for_once_a_phase_and_again_after_a_failure(out: dict) -> None:
    assert out["phases"] == [1, 2, ["Show 3 steps", []]]  # the cost of the running task's report is not shown
    assert out["loading"] == ["Loading the report...", "Hide report", "true"]
    assert out["one_at_a_time"] == 2
    assert out["failed"] == "The report could not be loaded."
    assert out["asked_again"] == [3, "Loading the report..."]
    assert out["kept"] == [True, True, 0, ["Show 3 steps", ["3 steps", "$0.50"]], "1"]


def test_a_task_that_works_again_loses_every_ended_part(out: dict) -> None:
    assert out["revived"] == [True, True, True, True, False, "Live view of the run", ""]
    assert out["ended_again"] == [4, "Show 3 steps", "Loading the report..."]
    assert out["typing"] == [False, True, False]  # the live typing box goes with the task and comes back
    assert out["last"][0] == ["Show 3 steps", ["3 steps", "$1.25"]]
    assert out["last"][1] == -1  # the answer is not repeated
    assert out["last"][2] == "The last screen of this task"
    assert out["other"] == ["Show 3 steps", []]  # another run's report brings no cost here
    assert out["closed"] == [False, True, "Show report"]


def test_written_files_stay_in_sight_and_an_empty_task_shows_no_empty_parts(out: dict) -> None:
    assert out["files"] == "Files Operon wrote\n/tmp/<a>.txt\n/tmp/long/name.txt"
    assert out["no_steps"] == [True, False]


def test_the_keyboard_moves_only_when_what_held_it_is_gone(out: dict) -> None:
    assert out["focus"] == ["moved", "moved", "moved", "stayed", "untouched"]
    assert out["typing_focus"] is True
    assert out["no_box"] is True


def test_run_again_fills_home_and_starts_nothing(out: dict) -> None:
    assert (out["button"], out["finished_button"]) == ("Try again", "Run again")
    assert out["refused"] == ["my draft", 0, 1]
    assert out["filled"] == ["Pay [secret] now", True, True, False, {"path": "/home/me/work"}, 0]
    assert out["posts"] == []
    assert out["settings"] == {"maxSteps": 25, "mode": ""}
    assert out["note"] == (
        "Filled in from your earlier task. Nothing starts until you press Start. "
        "Add these files again: a.pdf, b.csv. "
        'Ask me was "before every step"; it is now "before risky steps". '
        "The step limit was 40; it is now 25. You can change it in Settings. "
        "It started at https://a.com; name the site in the task if it matters. "
        "It followed up on an earlier task. The new one will not know what that one did. "
        "A secret in the text is hidden as [secret]. Type it again before you start."
    )
    assert out["cleared"] is True
    asks, folder, note = out["no_folder"]
    assert (asks, folder) == (0, None) and "The folder could not be filled in: /home/me/work." in note


def test_the_follow_up_box_says_when_nothing_will_be_asked(out: dict) -> None:
    usual, never, working = out["hint"]
    assert usual == "Starts a new task right away. It knows what this one did."
    assert never.startswith(usual + " Ask me is set to never.") and working == ""


def test_start_waits_for_the_folder_run_again_is_filling_in(out: dict) -> None:
    held = "The folder is still being filled in. Try again in a moment."
    assert out["waiting"] == [True, [[], held], [[], held]]  # nothing is sent by Start or Schedule
    assert out["missed"] == [True, ["/app/api/runs"]]
    assert out["at_once"] == [{"path": "/home/me/work"}, True]
    assert out["turned_off"] is True


def test_a_sample_takes_back_only_what_run_again_set(out: dict) -> None:
    assert out["dropped"] == [["browser", False, None], True]
    assert out["emptied"] == [["browser", False, None], True]
    assert out["own"] == ["browser", False, "/mine"]
    assert out["own_env"] == "desktop"  # it was the person's before "Run again"


def test_cut_words_in_the_report_say_they_are_only_the_start(out: dict) -> None:
    download = "This is only the start. Download the report to see all of it."
    assert out["cut_words"] == [["This is only the start.", download], [], ["This is only the start."]]
