"""KAN-580: the Run room words every state the same way in the list and on the page.

Runs the page's own functions in Node with a fake DOM."""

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
const code = between("  function setPill(", "  function setHeaderForHome")
  + between("  // A real cost under half a cent", "  function renderSidebar()")
  + between("  function pillFor(", "  // ---- step log")
  + between("  function renderTail(", "  function refreshNow()")
  + between("  function setComposer(", "  function stopRun()")
  + between("  // ---- finished run", "  function loadReportOnce(")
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
  getKey: () => "k",
  live: { on: true, ws: null, retry: null, objectUrl: null, shotPath: null, shotToken: 0, taken: null },
  control: { was: false, busy: false, picture: null },
  currentRunId: "r1", lastRun: null, recentRuns: [], answered: null,
  stepLog: { tail: el("div"), approvalSig: "" },
  renderSidebar: () => renders++, renderRunFiles() {}, renderSteps() {}, controlError() {}, openLive() {},
  downloadBundle() {},
};
vm.createContext(ctx);
vm.runInContext(code, ctx);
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
  $("finish").textContent = "";
  ctx.renderFinish(report(state, card));
  const nodes = all($("finish"));
  const byClass = (c) => nodes.filter((n) => n.className.split(" ").includes(c));
  return {
    text: $("finish").textContent, banner: byClass("banner").map((n) => n.className),
    why: byClass("banner-why").map((n) => n.textContent), answer: byClass("final-card").length,
    details: byClass("raw-error").map((n) => [n.tag, !!n.open, n.textContent]),
  };
}

(async () => {
  const out = { list: {}, row: {}, pill: {}, counter: {} };
  for (const state of Object.keys(STATES)) {
    const shown = run(state);
    out.list[state] = ctx.statusLine(shown).text;
    out.row[state] = ctx.statusLine(Object.assign({ cost_usd: 0.5 }, shown)).text;
    ctx.renderRun(shown);
    await tick();
    out.pill[state] = [$("status-pill").textContent, $("status-pill").className];
    out.counter[state] = $("step-counter").textContent;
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

  // An abandoned run, then the same run working after all.
  ctx.clearFinish();
  ctx.stepLog.tail.appendChild(el("p", "answered-line", "You approved."));
  ctx.lastRun = run("never_started", { in_takeover: false });
  ctx.renderRun(ctx.lastRun);
  ctx.renderTail(ctx.lastRun, []);
  const snapshot = () => ({
    stop: $("stop-run").hidden, control: $("control-btn").hidden, composer: $("message-input").disabled,
    send: $("message-send").disabled, finish: $("finish").hidden ? "" : $("finish").textContent,
    tail: ctx.stepLog.tail.textContent,
  });
  out.abandoned = snapshot();
  ctx.renderRun(run("working"));
  out.back = snapshot();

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
    proc = subprocess.run(
        ["node", str(driver), str(ROOM / "runroom.js")],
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
        "finished": ["Finished", "pill progress"], "couldnt_finish": ["Couldn't finish", "pill bad"],
        "stopped": ["Stopped", "pill"], "never_started": ["Never started", "pill"],
    }
    assert out["takeover"] == "Needs you"
    assert out["counter"]["working"] == "Step 3 of 25" and out["counter"]["stopped"] == "3 steps"
    assert out["synced"] == ["needs_you", 3, 1]

    finished, failed, same, stopped = (out[k] for k in ("finished", "failed", "same", "stopped"))
    assert finished["banner"] == ["banner ok"] and finished["why"] == ["Text finished"]
    assert finished["answer"] == 1 and finished["details"] == [] and "All done" in finished["text"]
    assert finished["text"].count("Title finished") == 1
    assert failed["banner"] == ["banner bad"] and failed["answer"] == 0
    assert failed["details"] == [["details", False, "The error, word for word\nBoom happened"]]
    assert failed["text"].count("Boom happened") == 1
    assert "What Operon said last\nI could not do it" in failed["text"]
    assert same["text"].lower().count("boom") == 1 and "What Operon said last" not in same["text"]
    assert stopped["banner"] == ["banner stopped"] and stopped["answer"] == 0 and stopped["details"] == []
    assert "Boom happened" not in stopped["text"]
    for shown in (finished, failed, same, stopped):
        assert "Model says done" not in shown["text"]

    assert out["abandoned"] == {
        "stop": True, "control": True, "composer": True, "send": True,
        "finish": "Title never_started\nText never_started", "tail": "",
    }
    assert out["back"] == {"stop": False, "control": False, "composer": False, "send": False, "finish": "", "tail": ""}
    assert out["captions"] == ["", "On screen now", "The screen after step 3", "The screen after step 3"]
    assert out["off"] == ["Show picture", "false", "The picture is hidden.", ""]
    assert out["on"] == "Hide picture"
    assert out["never"] == ["There is no picture for this task.", ""]


def test_the_page_no_longer_says_live() -> None:
    page = (ROOM / "index.html").read_text(encoding="utf-8")
    script = (ROOM / "runroom.js").read_text(encoding="utf-8")
    assert 'id="live-caption"' in page and ">Hide picture<" in page
    assert ">LIVE<" not in page and '"LIVE"' not in script
    assert "Model says done" not in script and "Starting run" not in script
