"""KAN-580: the Run room words every state the same way in the list and on the page.

Runs the page's own functions in Node with a fake DOM."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from operon.api import run_state
from operon.models.common import RunStatus, StopReason
from operon.models.state import AgentState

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
  + between("  function setPill(", "  function setHeaderForHome")
  + between("  // A real cost under half a cent", "  function renderSidebar()")
  + between("  var CATEGORY_WORDS", "  function answer(")  // the headline's own words
  + between("  function pillFor(", "  // ---- step log")
  + between("  function renderPlan(", "  function toolCard(")
  + between("  // KAN-558: not answer()", "  function renderTail(")
  + between("  function renderTail(", "  function refreshNow()")
  + between("  // ---- the message box", "  function stopRun()")
  + between("  // A new run that is told what the ended one did", "  // The open run may not be the one followed")
  + between("  // ---- finished run", "  function loadReportOnce(")
  + between("  // ---- which model a task uses", "  // ---- options of a new task")
  + between("  // ---- live view ----", "  // ---- take control and hand back")
  + between("  function updateControl", "  // Hand back may carry");

function el(tag, cls, text) {
  let own = text === undefined || text === null ? "" : String(text);
  const attrs = {};
  return {
    tag, className: cls || "", children: [], on: {}, hidden: false, disabled: false, dataset: {}, value: "",
    appendChild(c) { this.children.push(c); return c; },
    setAttribute(k, v) { attrs[k] = v; }, getAttribute(k) { return attrs[k]; },
    removeAttribute(k) { delete attrs[k]; delete this[k]; },
    addEventListener(n, fn) { this.on[n] = fn; }, focus() {}, blur() {},
    classList: { toggle() {} },
    get firstChild() { return this.children[0] || null; },
    querySelector() { return null; },
    get textContent() { return own + this.children.map((c) => c.textContent).join("\n"); },
    set textContent(v) { own = String(v); this.children = []; },
  };
}
const ids = {};
const $ = (id) => ids[id] || (ids[id] = el("div"));
const all = (n) => n.children.flatMap((c) => [c, ...all(c)]);
let renders = 0, fetched = [];
const ctx = {
  $, el, document: { title: "" }, window: {}, JSON, Object, String, encodeURIComponent,
  URL: { createObjectURL: () => "blob:x", revokeObjectURL() {} },
  setTimeout: () => 1, clearTimeout() {},
  fetch: (path) => { fetched.push(path); return Promise.resolve({ ok: true, blob: () => Promise.resolve({}) }); },
  api: () => new Promise(() => {}),
  getKey: () => "k", renderLargeHow() {},
  live: { on: true, ws: null, retry: null, objectUrl: null, shotPath: null, shotToken: 0, taken: null },
  control: { was: false, busy: false, picture: null },
  currentRunId: "r1", lastRun: null, recentRuns: [], answered: null, settings: { maxSteps: 25, mode: "" },
  server: { mode: "" },
  stepLog: { tail: el("div"), approvalSig: "" },
  view: { picked: null, you: null }, showPicture() {},
  renderSidebar: () => renders++, renderRunFiles() {}, renderSteps() {}, controlError() {}, openLive() {},
  downloadBundle() {}, compareWhenOver() {},
};
vm.createContext(ctx);
vm.runInContext(code, ctx);
// The one-answer guard reaches for the card's buttons: an element a stand-in page lacks holds none.
{ const real = ctx.$; ctx.$ = (id) => { const n = real(id) || {}; if (!n.querySelectorAll) n.querySelectorAll = () => []; return n; }; }
if (!ctx.isWide) ctx.isWide = () => true;
if (!ctx.scroller) ctx.scroller = () => ctx.$("talk");
for (const [name, stand_in] of Object.entries({ setComposer() {}, document: {}, lastRun: null })) if (!(name in ctx)) ctx[name] = stand_in;
const tick = () => new Promise((done) => setTimeout(done, 0));
const STATES = {
  working: "Working", needs_you: "Needs you", finished: "Finished", couldnt_finish: "Couldn't finish",
  stopped: "Stopped", never_started: "Never started",
};

function run(state, extra) {
  const over = !["working", "needs_you"].includes(state);
  return Object.assign({
    run_id: "r1", intent: "Do it", state, state_label: STATES[state], over, step_count: 3, max_steps: 25,
    done: ["finished", "couldnt_finish", "stopped"].includes(state), live_view: false,
    status: state === "needs_you" ? "waiting_for_user" : "running",
    state_note: over ? { title: "Title " + state, text: "Text " + state } : null,
    recent_steps: [{ step: 3, screenshot_url: "/shot/3" }],
  }, extra);
}

function report(state, card) {
  return { run_id: "r1", state, state_note: { title: "Title " + state, text: "Text " + state },
           banner: { text: "Model says done", tone: "ok" }, outcome: "Model says done",
           summary_card: Object.assign({ done: [], values: [], checked: [], could_not: [] }, card) };
}

function finish(state, card) {
  $("report").textContent = "";
  ctx.renderFinish(report(state, card));
  const nodes = all($("report"));
  const byClass = (c) => nodes.filter((n) => n.className.split(" ").includes(c));
  return {
    text: $("report").textContent,
    details: byClass("raw-error").map((n) => [n.tag, !!n.open, n.textContent]),
  };
}
const shown = (id) => ($(id).hidden ? "" : $(id).textContent);

(async () => {
  const out = { list: {}, row: {}, pill: {}, steps: {} };
  for (const state of Object.keys(STATES)) {
    const one = run(state);
    out.list[state] = ctx.statusLine(one).text;
    out.row[state] = ctx.statusLine(Object.assign({ cost_usd: 0.5 }, one)).text;
    ctx.renderRun(one);
    await tick();
    out.pill[state] = [$("status-pill").textContent, $("status-pill").className];
    out.steps[state] = shown("steps-fold");
  }
  out.no_step = ctx.stateText(run("working", { step_count: 0 }));
  out.one_step = ctx.stateText(run("stopped", { step_count: 1 }));
  out.takeover = ctx.pillFor(run("needs_you", { in_takeover: true })).text;

  // The open run's row follows its poll.
  ctx.recentRuns = [{ run_id: "r1", state: "working", state_label: "Working", over: false, step_count: 1 }];
  renders = 0;
  ctx.renderRun(run("needs_you"));
  ctx.renderRun(run("needs_you"));
  out.synced = [ctx.recentRuns[0].state, ctx.recentRuns[0].step_count, renders];

  const card = { why: "Boom happened", final_answer: "I could not do it" };
  out.finished = finish("finished", { final_answer: "All done" });
  out.failed = finish("couldnt_finish", card);
  out.same = finish("couldnt_finish", { why: "Boom happened", final_answer: "  boom   happened " });
  out.stopped = finish("stopped", card);

  // A long give-up explanation: the error is only its cut start, so the whole words are shown, once.
  const long = "Model gave up: the page " + "kept loading ".repeat(40) + "THE END";
  out.cut_words = finish("couldnt_finish", { why: long.slice(0, 80) + "\u2026", final_answer: long });
  out.other_start = finish("couldnt_finish", { why: "Model gave up: the page kept\u2026",
    final_answer: long.slice(15) });
  out.inside = finish("couldnt_finish", { why: "Timeout", final_answer: "I saw a timeout on the second page" });

  // What the page says above the report, for each state that is over.
  out.above = {};
  for (const state of ["finished", "couldnt_finish", "stopped"]) {
    ctx.renderRun(run(state, { recent_steps: [{ step: 3, answer: state === "finished" ? "All done" : "I could not" }] }));
    out.above[state] = [shown("run-live"), shown("ended-title"), shown("ended-line"), shown("ended-answer")];
  }

  // An abandoned run, then the same run working after all.
  ctx.clearFinish();
  ctx.stepLog.tail.appendChild(el("p", "answered-line", "You approved."));
  ctx.lastRun = run("never_started", { in_takeover: false });
  ctx.renderRun(ctx.lastRun);
  ctx.renderTail(ctx.lastRun, []);
  const snapshot = () => ({
    stop: $("stop-run").hidden, control: $("control-btn").hidden, composer: $("message-input").disabled,
    send: $("message-send").disabled, line: shown("ended-line"), said: $("run-live").textContent,
    headline: $("headline-text").textContent,
    report: !$("finish").hidden, again: !$("again-btn").hidden, tail: ctx.stepLog.tail.textContent,
  });
  out.abandoned = snapshot();
  ctx.renderRun(run("working"));
  out.back = snapshot();

  // Each over state, then a poll that says it is working after all.
  const header = () => [$("status-pill").textContent, shown("steps-fold"), $("stop-run").hidden,
    !!$("finish").hidden, shown("ended-line"), $("message-input").placeholder];
  out.revived = {};
  for (const state of ["couldnt_finish", "never_started"]) {
    $("message-input").value = "typed while it ran";
    ctx.renderRun(run("working"));
    ctx.renderRun(run(state, { done: false }));
    const ended = [header(), !!$("message-note").hidden];
    ctx.renderRun(run("working"));
    out.revived[state] = [ended, header(), !!$("message-note").hidden];
  }
  $("message-input").value = "";
  ctx.renderRun(run("needs_you", { stop_reason: "interrupted" }));
  out.interrupted = [$("status-pill").textContent, $("stop-run").hidden, shown("ended-line"),
    $("message-input").disabled];

  // Cut off before its first step: the server's "not over", so Stop and Resume stay beside the note.
  const cut = run("never_started", { over: false, done: false, status: "waiting_for_user", step_count: 0,
    recent_steps: [], state_note: { title: "Cut", text: "Press Resume to start it." },
    waiting: { kind: "interrupted", reason: "Operon restarted" } });
  ctx.renderRun(cut);
  ctx.renderTail(cut, []);
  out.cut = [$("status-pill").textContent, shown("steps-fold"), $("stop-run").hidden,
    shown("ended-line"), $("message-input").disabled, $("live-note").textContent,
    all(ctx.stepLog.tail).filter((n) => n.tag === "button").map((n) => n.textContent), ctx.statusLine(cut).text];
  ctx.renderRun(run("working"));
  out.cut_back = [shown("ended-line"), $("status-pill").textContent];

  // The limits, worded by the server, and the step table of a finished and an unfinished run.
  const table = { rows: [{ step: 1, label: "Clicked", seconds: 2, cost_usd: 0.5, models: ["m"] }], other: null,
    total: { seconds: 2, cost_usd: 0.5, models: ["m"] } };
  out.limits = {};
  for (const [name, limit] of Object.entries(JSON.parse(process.argv[3]))) {
    ctx.renderRun(run("couldnt_finish", { state_note: limit.note }));
    $("report").textContent = "";
    ctx.renderFinish(Object.assign(report("couldnt_finish", { why: limit.why }), { state_note: limit.note }));
    out.limits[name] = [shown("ended-why"), shown("ended-line"), $("report").textContent].join("\n");
  }
  out.tables = ["finished", "couldnt_finish"].map((state) => {
    $("report").textContent = "";
    ctx.renderFinish(Object.assign(report(state, {}), { step_table: table }));
    return all($("report")).filter((n) => n.className === "step-times").length;
  });

  // The plan's current-step mark goes once the run is over, and comes back if it is working after all.
  ctx.stepLog.plan = el("section");
  const plan = { steps: [{ text: "a", status: "done" }, { text: "b", status: "now" }] };
  out.plan = [false, true, false].map((over) => {
    ctx.renderPlan(plan, over);
    return all(ctx.stepLog.plan).filter((n) => n.tag === "li")
      .map((n) => [n.className, n.children[0].textContent]);
  });

  // The caption names the picture that is on screen.
  const caption = () => $("live-caption").textContent;
  ctx.clearImage();
  out.captions = [caption()];
  ctx.showFrameUrl("blob:live", "On screen now");
  out.captions.push(caption());
  ctx.lastRun = run("working");
  ctx.closeLive();
  out.captions.push(caption());
  ctx.showFrameUrl("blob:live", "On screen now");
  ctx.live.shotPath = null;
  ctx.updateLiveView(run("finished"));
  await tick(); await tick();
  out.captions.push(caption());

  // A step with no after-image: its picture is the screen before it, a live frame left over is not.
  const beforeOnly = [{ step: 4, screenshot_url: "/shot/4", screen_before: true }];
  ctx.updateLiveView(run("finished", { recent_steps: beforeOnly }));
  await tick(); await tick();
  out.before = [caption()];
  ctx.showFrameUrl("blob:live", "On screen now");
  ctx.lastRun = run("working", { recent_steps: beforeOnly });
  ctx.closeLive();
  out.before.push(caption());

  ctx.live.on = false;
  ctx.setLiveButton();
  ctx.updateLiveView(run("working"));
  out.off = [$("live-text").textContent, $("live-toggle").getAttribute("aria-pressed"), $("live-note").textContent, caption()];
  ctx.live.on = true;
  ctx.setLiveButton();
  out.on = $("live-text").textContent;
  ctx.updateLiveView(run("never_started", { recent_steps: [], step_count: 0 }));
  out.never = [$("live-note").textContent, caption()];
  console.log(JSON.stringify(out));
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_run_room_shows_the_true_state(tmp_path: Path) -> None:
    driver = tmp_path / "states.js"
    driver.write_text(DRIVER, encoding="utf-8")
    limits = {}
    for name, stop_reason, why in (
        ("cost", StopReason.COST_LIMIT_REACHED, "Cost limit reached: the limit is $1.00."),
        ("time", StopReason.TIME_LIMIT_REACHED, "Step time limit reached: step 2 ran too long."),
    ):
        record = AgentState(run_id="r1", intent="x", status=RunStatus.FAILED, stop_reason=stop_reason,
                            failure_detail=why)
        limits[name] = {"why": why, "note": run_state.state_fields(record, run_state.Evidence())["state_note"]}
    proc = subprocess.run(
        ["node", str(driver), str(ROOM / "runroom.js"), json.dumps(limits)],
        capture_output=True, text=True, encoding="utf-8", check=False,
    )
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    dot = " \u00b7 "
    assert out["list"] == {
        "working": "Working" + dot + "step 3", "needs_you": "Needs you", "finished": "Finished" + dot + "3 steps",
        "couldnt_finish": "Couldn't finish" + dot + "3 steps", "stopped": "Stopped" + dot + "3 steps",
        "never_started": "Never started" + dot + "3 steps",
    }
    assert out["row"]["finished"] == "Finished" + dot + "3 steps" + dot + "$0.50"
    assert out["row"]["working"] == "Working" + dot + "step 3"
    assert out["no_step"] == "Working" and out["one_step"] == "Stopped" + dot + "1 step"
    assert out["pill"] == {
        "working": ["Working", "pill progress"], "needs_you": ["Needs you", "pill waiting"],
        "finished": ["Finished", "pill ok"], "couldnt_finish": ["Couldn't finish", "pill bad"],
        "stopped": ["Stopped", "pill"], "never_started": ["Never started", "pill"],
    }
    assert out["takeover"] == "Your turn"
    assert out["steps"]["working"] == "" and out["steps"]["stopped"] == "Show 3 steps"
    assert out["synced"] == ["needs_you", 3, 1]

    finished, failed, same, stopped = (out[k] for k in ("finished", "failed", "same", "stopped"))
    assert out["above"] == {
        "finished": ["All done", "", "Text finished", "All done"],
        "couldnt_finish": ["Title couldnt_finish", "I couldn't finish.", "Text couldnt_finish", ""],
        "stopped": ["Title stopped", "Title stopped", "Text stopped", ""],
    }
    assert finished["details"] == [] and "All done" not in finished["text"]  # the answer is not repeated
    assert "How it was checked\nNothing was checked." in finished["text"]
    assert failed["details"] == [["details", False, "The error, word for word\nBoom happened"]]
    assert failed["text"].count("Boom happened") == 1
    assert "What Operon said last\nI could not do it" in failed["text"]
    assert same["text"].lower().count("boom") == 1 and "What Operon said last" not in same["text"]
    assert stopped["details"] == []
    assert "Boom happened" not in stopped["text"]
    for shown in (finished, failed, same, stopped):
        assert "Model says done" not in shown["text"]

    assert out["abandoned"] == {
        "stop": True, "control": True, "composer": True, "send": True, "line": "Text never_started",
        "said": "Title never_started", "headline": "", "report": True, "again": True, "tail": "",
    }
    assert out["back"] == {"stop": False, "control": False, "composer": False, "send": False, "line": "",
                           "said": "Working", "headline": "Getting started", "report": False, "again": False, "tail": ""}
    for state, label in (("couldnt_finish", "Couldn't finish"), ("never_started", "Never started")):
        (ended, note_hidden), back, back_note_hidden = out["revived"][state]
        assert ended[0] == label and ended[1] == "Show 3 steps" and ended[2] is True and ended[3] is False
        assert ended[5] == "This task has ended. Start a new one from the home page."
        assert note_hidden  # no "Press Send again" on a box that cannot send
        assert back[:4] == ["Working", "", False, True] and back[4] == ""
        assert back[5] == "Message Operon" and back_note_hidden
    assert out["interrupted"] == ["Needs you", False, "", False]
    assert out["cut"] == [
        "Never started", "", False, "Press Resume to start it.", False,
        "There is no picture for this task.", ["Resume"], "Never started \u00b7 you can resume it"]
    assert out["cut_back"] == ["", "Working"]
    assert "This task reached its dollar limit" in out["limits"]["cost"]
    assert "OPERON_MAX_TASK_USD" in out["limits"]["cost"] and "the limit is $1.00" in out["limits"]["cost"]
    assert "This task reached a time limit" in out["limits"]["time"]
    assert "step 2 ran too long" in out["limits"]["time"]
    assert out["tables"] == [1, 1]
    working = [["plan-item done", "\u2713"], ["plan-item now", "\u2192"]]
    assert out["plan"] == [working, [working[0], ["plan-item todo", "\u00b7"]], working]
    assert out["before"] == ["The screen before step 4", "The screen after step 4"]
    cut, other, inside = (out[k]["text"] for k in ("cut_words", "other_start", "inside"))
    assert cut.count("Model gave up") == 1 and "THE END" in cut and out["cut_words"]["details"] == []
    assert "THE END" in other and len(out["other_start"]["details"]) == 1  # the words do not hold all of the error
    assert "What Operon said last\nI saw a timeout" in inside and len(out["inside"]["details"]) == 1
    assert out["captions"] == ["", "On screen now", "The screen after step 3", "The screen after step 3"]
    assert out["off"] == ["Show picture", "false", "The picture is hidden. Operon keeps working.", ""]
    assert out["on"] == "Hide picture"
    assert out["never"] == ["There is no picture for this task.", ""]


def test_the_page_no_longer_says_live() -> None:
    page = (ROOM / "index.html").read_text(encoding="utf-8")
    script = (ROOM / "runroom.js").read_text(encoding="utf-8")
    assert 'id="live-caption"' in page and ">Hide picture<" in page
    assert ">LIVE<" not in page and '"LIVE"' not in script
    assert "Model says done" not in script and "Starting run" not in script
