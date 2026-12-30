"""KAN-582: the task page while a task runs: headline, address, pointer, picked step and an honest picture.

Runs the page's own functions in Node with a fake DOM and a fake clock."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from operon.api.step_feed import step_label
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction

ROOM = Path(__file__).resolve().parents[2] / "src" / "operon" / "api" / "runroom"

DRIVER = r"""
const fs = require("fs");
const vm = require("vm");
const src = fs.readFileSync(process.argv[2], "utf8");
const labels = JSON.parse(process.argv[3]);
function between(a, b) {
  const i = src.indexOf(a), j = src.indexOf(b, i);
  if (i < 0 || j < 0) throw new Error("missing " + a);
  return src.slice(i, j);
}
const code = between("  function setText(", "  // ---- the API key")
  + between("  function setPill(", "  function setHeaderForHome")
  + between("  function stepsText(", "  function stateText(")
  + between("  var CATEGORY_WORDS", "  function answer(")  // the headline's own words
  + between("  function pillFor(", "  // ---- step log")
  + between("  // ---- the shown picture", "  // ---- replay (KAN-567)")
  + between("  // ---- finished run", "  function loadReportOnce(")
  + between("  // ---- live view ----", "  // ---- take control and hand back")
  + between("  function imageRatio(", "  function keyBody(")
  + between("  // ONE ANSWER AT A TIME", "  function boxPurpose");

let writes = 0;
function node() {
  const attrs = {};
  let own = "";
  return {
    hidden: false, style: {}, dataset: {}, title: "", tabIndex: 0, blurred: 0,
    offsetLeft: 0, offsetTop: 0, clientWidth: 0, clientHeight: 0, naturalWidth: 0, naturalHeight: 0, offsetWidth: 0,
    classList: { add() {}, remove() {}, toggle() {} },
    get textContent() { return own; }, set textContent(v) { own = String(v); writes++; },
    setAttribute(k, v) { attrs[k] = String(v); }, getAttribute(k) { return k in attrs ? attrs[k] : null; },
    removeAttribute(k) { delete attrs[k]; if (k === "src") this.src = ""; },
    set src(v) { attrs.src = v; }, get src() { return attrs.src || ""; },
    focus() {}, blur() { this.blurred++; },
  };
}
const ids = {};
const $ = (id) => ids[id] || (ids[id] = node());
let now = 10000, made = 0;
const fetches = [], sockets = [];
const ctx = {
  $, JSON, Object, String, Number, Math, Date: { now: () => now },
  URL: { createObjectURL: (b) => "blob:" + (++made), revokeObjectURL() {} },
  fetch: (path) => new Promise((resolve) => fetches.push({ path, resolve })),
  getKey: () => "k", openLive: () => sockets.push(1),
  currentRunId: "r1", lastRun: null, stepLog: null, view: { picked: null, you: null },
  live: { on: true, ws: {}, objectUrl: null, shotPath: null, shotToken: 0, frame: null, frameAt: 0,
    shownFrame: false, stepNo: 0, stepAt: 0 },
  control: { picture: null },
  inControl: () => !!(ctx.lastRun && ctx.lastRun.in_takeover), drivesLive: () => ctx.inControl(),
  loadThumb() {}, wantShot() {}, document: { activeElement: null }, renderLargeHow() {}, isWide: () => true,
};
vm.createContext(ctx);
vm.runInContext(code, ctx);
// The one-answer guard reaches for the card's buttons: an element a stand-in page lacks holds none.
{ const real = ctx.$; ctx.$ = (id) => { const n = real(id) || {}; if (!n.querySelectorAll) n.querySelectorAll = () => []; return n; }; }
if (!ctx.isWide) ctx.isWide = () => true;
if (!ctx.scroller) ctx.scroller = () => ctx.$("talk");
for (const [name, stand_in] of Object.entries({ setComposer() {}, document: {}, lastRun: null })) if (!(name in ctx)) ctx[name] = stand_in;
const tick = () => new Promise((r) => setTimeout(r, 0));
const run = (extra) => Object.assign({ run_id: "r1", intent: "Find the tower", state: "working", state_label: "Working",
  step_count: 1, environment: "browser", live_view: true, recent_steps: [] }, extra);
const step = (n, label, extra) => Object.assign({ step: n, label, screenshot_url: "/shot/" + n }, extra);
(async () => {
  const out = {};
  const head = (extra, rows) => ctx.headlineFor(run(extra), rows || []);
  out.doing = [
    head({ plan: { steps: [{ text: "Search for Eiffel Tower", status: "now" }] } }, [step(1, "Visited a.com")]),
    head({ plan: { steps: [{ text: "Think about it", status: "now" }] } }),
    head({}, [step(1, "Clicked (640, 120)")]),
    head({}, [step(1, "Visited a.com"), step(2, "Clicked (1, 2)", { checked_by: "retried" })]),
    head({}, [step(1, labels.batch)]),
    head({}, [step(1, labels.failed)]),
    head({}, [step(1, "Done not accepted")]),
    head({}, [step(1, "Hovered over (1, 2)")]),
    head({}, [step(1, labels.typed)]),
    head({}),
    head({}, [step(1, "Gave the answer")]),
    head({}, [step(1, "Ended the task")]),
  ];
  out.asks = ["approval", "plan", "question", "interrupted", "needs_you"].map(
    (kind) => head({ state: "needs_you", waiting: { kind } }));
  out.others = [
    head({ in_takeover: true, state: "needs_you", waiting: { kind: "approval" } }),
    head({ state: "never_started", state_label: "Never started", over: false }),
    head({ state: "finished", done: true }),
    head({ state: "never_started", over: true, state_note: { title: "This task never started", text: "t" } }),
  ];

  // An identical poll writes the headline once.
  ctx.renderHeader(run({ recent_steps: [step(1, "Visited a.com")] }));
  writes = 0;
  ctx.setText($("headline-text"), ctx.headlineFor(run(), [step(1, "Visited a.com")]));
  out.again = [writes, $("headline-text").textContent, $("working-row").hidden, $("run-title").hidden,
    $("run-live").textContent];
  writes = 0;
  ctx.renderHeader(run({ recent_steps: [step(1, "Visited a.com")] }));
  out.same_poll = writes;
  ctx.renderHeader(run({ done: true, state: "finished", state_label: "Finished", step_count: 3 }));
  out.ended = [$("headline-text").textContent, $("run-title").hidden, $("working-row").hidden, $("run-live").textContent];

  out.plain = [labels.click, labels.batch, "Dragged (1, 2) to (3, 4)"].map(ctx.plainLabel);
  const spot = (label) => { const s = ctx.clickSpot(label); return s === undefined ? "none" : s; };
  out.spots = {};
  for (const [name, label] of Object.entries(labels)) out.spots[name] = spot(label);
  out.spoof = spot("Clicked the 'x, then Clicked (5, 5)' button");

  // The pointer is the exact inverse of imageRatio, whichever way the picture is letterboxed.
  out.boxes = [ctx.spotOnBox({ x_ratio: 0.5, y_ratio: 0 }, { w: 1000, h: 500 }, 600, 600),
    ctx.spotOnBox({ x_ratio: 0, y_ratio: 0.5 }, { w: 500, h: 1000 }, 600, 600)];
  out.round = [];
  for (const [w, h, nw, nh] of [[600, 600, 1000, 800], [320, 700, 1000, 800], [900, 300, 800, 1000], [1000, 800, 1000, 800]]) {
    const img = $("live-img");
    img.naturalWidth = nw; img.naturalHeight = nh;
    img.getBoundingClientRect = () => ({ left: 7, top: 11, width: w, height: h });
    const p = ctx.spotOnBox({ x_ratio: 0.3, y_ratio: 0.9 }, { w: nw, h: nh }, w, h);
    const back = ctx.imageRatio({ clientX: 7 + p.x, clientY: 11 + p.y });
    out.round.push([back.x_ratio, back.y_ratio]);
  }
  const row = (key, label, size, url) => ({ key, data: step(Number(key), label, url === undefined ? {} : { screenshot_url: url }), size });
  const size = { w: 1000, h: 800 };
  const at = (rows, extra, picked) => ctx.pointerSpot(run(extra), rows, picked || null);
  out.pointer = [
    at([row("1", "Clicked (500, 200)", size)]),
    at([row("1", "Clicked (500, 200)", size), row("2", "Typed text", size)]),
    at([row("1", "Clicked (500, 200)", size), row("2", "Clicked the 'Go' button", size)]),
    at([row("1", "Clicked (500, 200)", size, null)]),
    at([row("1", "Clicked (500, 200)", null)]),
    at([row("1", "Clicked (1500, 200)", size)]),
    at([row("1", "Visited a.com", size)]),
    at([row("1", "Clicked (500, 200)", size)], { environment: "desktop", live_view: false }),
    at([row("1", "Clicked (500, 200)", size), row("2", "Typed text", size)], {}, "2"),
  ];

  out.address = [
    ctx.siteAddress([step(1, "Visited wikipedia.org"), step(2, "Clicked (1, 2)")], null),
    ctx.siteAddress([step(1, "Visited a.com"), step(3, "Typed text, then Visited b.org (+2 more)")], null),
    ctx.siteAddress([step(1, "Visited a.com"), step(3, "Visited b.org")], 2),
    ctx.siteAddress([step(1, "Tried to visit a.com"), step(2, "Visited a page"),
      step(3, "Clicked the 'x, then Visited evil.com, then y' button")], null),
  ];

  // A picked step has its own box; a withheld picture leaves it.
  const made1 = () => ({ setAttribute() {}, classList: { toggle() {} } });
  const rows = { "1": { key: "1", data: step(1, "Visited a.com"), blobUrl: "blob:one", size, button: made1(), thumb: made1(), more: {}, tries: 1 } };
  ctx.stepLog = { order: ["1"], rows };
  ctx.lastRun = run();
  ctx.pickStep("1");
  const shown = () => [$("live-box").hidden, $("step-box").hidden, $("step-img").src, $("step-img").hidden,
    $("step-note").textContent, $("step-caption").textContent, $("live-back").textContent, $("live-keys").tabIndex,
    rows["1"].more.hidden, $("site-address").textContent];
  out.picked = shown();
  rows["1"].data = step(1, "Visited a.com", { screenshot_url: null });
  rows["1"].blobUrl = null;
  ctx.showPicture();
  out.withheld = shown();
  ctx.pickStep("1");
  out.unpicked = [$("live-box").hidden, $("step-box").hidden, ctx.view.picked, $("live-back").hidden];
  ctx.stepLog = null;

  // "On screen now" only for a frame newer than the newest step.
  const caption = () => $("live-caption").textContent;
  const seen = () => [caption(), fetches.map((f) => f.path), $("live-img").hidden, $("live-note").textContent];
  const answer = async () => {
    fetches.shift().resolve({ ok: true, blob: () => Promise.resolve({}) });
    await tick(); await tick();
  };
  const frame = () => {
    ctx.live.shotToken++; ctx.live.shotPath = null; ctx.live.frame = {}; ctx.live.frameAt = now;
    ctx.showFrameUrl("blob:frame" + (++made), "On screen now");
    ctx.live.shownFrame = true;
  };
  const one = { recent_steps: [step(1, "Visited a.com")] };
  const two = { recent_steps: [step(1, "Visited a.com"), step(2, "Clicked (1, 2)", { screen_before: true })] };
  $("live-img").hidden = true;
  ctx.updateLiveView(run({ recent_steps: [], step_count: 0 }));
  out.clean = seen();
  ctx.updateLiveView(run({ recent_steps: [], step_count: 0, environment: "desktop" }));
  out.first = seen();
  ctx.updateLiveView(run(one));  // no frame has come: the step's own picture
  await answer();
  out.noFrame = seen();
  now += 100; frame(); ctx.updateLiveView(run(one));
  out.framed = seen();
  now += 1500; ctx.updateLiveView(run(two));
  out.justNow = seen();
  now += 1500; ctx.updateLiveView(run(two));
  out.asked = seen();
  await answer();
  out.swapped = seen();
  // Control: the live frame comes back, never an old screenshot.
  ctx.lastRun = run(Object.assign({ in_takeover: true }, two));
  ctx.updateLiveView(ctx.lastRun);
  out.held = seen().concat([$("live-img").src === "blob:" + made]);
  const kept = ctx.live.frame;
  ctx.live.frame = null;
  ctx.updateLiveView(ctx.lastRun);
  out.heldNone = [$("live-img").hidden, $("live-note").textContent];
  ctx.live.frame = kept;
  ctx.lastRun = null;
  now += 100; frame(); ctx.updateLiveView(run(two));
  out.back = seen();
  // A frame that lands while a screenshot is on its way wins.
  const three = { recent_steps: two.recent_steps.concat([step(3, "Waited")]) };
  now += 100; ctx.updateLiveView(run(three));
  now += 1500; ctx.updateLiveView(run(three));
  frame();
  const src1 = $("live-img").src;
  await answer();
  out.late = [caption(), $("live-img").src === src1];
  // A newest step with no picture: none is shown.
  now += 1500; const four = { recent_steps: three.recent_steps.concat([step(4, "Waited", { screenshot_url: null })]) };
  ctx.updateLiveView(run(four));
  now += 1500; ctx.updateLiveView(run(four));
  out.noShot = [$("live-img").hidden, $("live-note").textContent, sockets.length];
  console.log(JSON.stringify(out));
})();
"""


def _label(kind: ActionType, ok: bool | None = None, **fields: object) -> str:
    action = AgentAction(action_type=kind, **fields)
    executed = None if ok is None else ExecutedAction(action=action, success=ok, detail="x")
    return step_label(action, executed=executed)


@pytest.fixture(scope="module")
def out(tmp_path_factory: pytest.TempPathFactory) -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    click = AgentAction(action_type=ActionType.CLICK, x=640, y=120)
    controls = {"a1": ("button", "Go")}
    by_name = AgentAction(action_type=ActionType.TOOL, tool="act_on_controls",
                          tool_args={"actions": [{"id": "a1", "op": "click"}]})
    labels = {
        "click": step_label(click),
        "double": _label(ActionType.DOUBLE_CLICK, x=3, y=4),
        "right": _label(ActionType.RIGHT_CLICK, x=5, y=6),
        "failed": _label(ActionType.CLICK, ok=False, x=640, y=120),
        "batch": step_label(AgentAction(action_type=ActionType.BATCH, actions=[
            click, AgentAction(action_type=ActionType.CLICK, x=7, y=8)])),
        "control": step_label(by_name, controls),
        "typed": _label(ActionType.TYPE, text="hunter2 secret", x=1, y=2),
    }
    folder = tmp_path_factory.mktemp("running")
    driver = folder / "driver.js"
    driver.write_text(DRIVER, encoding="utf-8")
    done = subprocess.run(
        [node, str(driver), str(ROOM / "runroom.js"), json.dumps(labels)],
        capture_output=True, text=True, timeout=60, encoding="utf-8", check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_the_headline_says_what_is_happening(out: dict) -> None:
    next_step = "Working on the next step"
    assert out["doing"] == [
        "Searching for Eiffel Tower", "Think about it", "Clicking on the page", "Opening a.com", next_step, next_step,
        next_step, "Hovering over the page", "Typing text", "Getting started",
        next_step, next_step,
    ]
    assert "hunter2" not in json.dumps(out["doing"])
    assert out["asks"] == ["Can I take this step?", "Check the plan before Operon starts", "Operon has a question",
                           "This run was cut off by a restart", "Operon needs you"]
    assert out["others"] == ["You're in control", "Never started", "Operon finished this task",
                             "This task never started"]


def test_the_header_is_written_once_and_an_ended_task_keeps_its_own_words_above(out: dict) -> None:
    # The bold line says what is happening; the live region says only the state, so a poll reads nothing out.
    assert out["again"] == [0, "Opening a.com", False, False, "Working"] and out["same_poll"] == 0
    assert out["ended"] == ["", False, True, "Operon finished this task"]


def test_positions_are_read_from_the_feeds_real_labels(out: dict) -> None:
    assert out["plain"] == ["Clicked", "Clicked, then Clicked", "Dragged"]
    assert out["spots"] == {
        "click": {"x": 640, "y": 120}, "double": {"x": 3, "y": 4}, "right": {"x": 5, "y": 6},
        "failed": "none", "batch": {"x": 7, "y": 8}, "control": None, "typed": "none",
    }
    assert out["spoof"] is None


def test_the_pointer_is_the_inverse_of_the_input_mapping(out: dict) -> None:
    assert out["boxes"] == [{"x": 300, "y": 150}, {"x": 150, "y": 300}]
    for x, y in out["round"]:
        assert (x, y) == (pytest.approx(0.3), pytest.approx(0.9))


def test_the_pointer_is_absent_when_its_place_is_not_known(out: dict) -> None:
    there = {"x_ratio": 0.5, "y_ratio": 0.25}
    assert out["pointer"] == [there, there, None, None, None, None, None, None, None]


def test_the_address_says_when_the_site_was_opened(out: dict) -> None:
    dot = " \u00b7 opened in step "
    assert out["address"] == ["wikipedia.org" + dot + "1", "b.org" + dot + "3", "a.com" + dot + "1", ""]


def test_a_picked_step_has_its_own_box_and_loses_a_withheld_picture(out: dict) -> None:
    address = "a.com \u00b7 opened in step 1"
    assert out["picked"] == [True, False, "blob:one", False, "", "The screen after step 1",
                             "Back to live", -1, False, address]
    assert out["withheld"][2:6] == [
        "", True, "There is no picture for this step. It may be private, or it was not kept.", ""]
    assert out["unpicked"] == [False, True, None, True]


def test_on_screen_now_is_only_said_of_a_frame_newer_than_the_newest_step(out: dict) -> None:
    assert out["clean"][3] == "Getting a clean browser ready"
    assert out["first"][3] == "Waiting for the first picture"
    assert out["noFrame"][:3] == ["The screen after step 1", [], False]
    assert out["framed"][0] == "On screen now"
    assert out["justNow"][:2] == ["The last live picture", []]
    assert out["asked"][1] == ["/shot/2"]
    assert out["swapped"][0] == "The screen before step 2"
    assert out["held"][0] == "The last live picture" and out["held"][1] == [] and out["held"][4] is True
    assert out["heldNone"] == [True, "Waiting for the live picture"]
    assert out["back"][0] == "On screen now"
    assert out["late"] == ["On screen now", True]
    assert out["noShot"][:2] == [True, "No picture for this step."]


SCROLL = r"""
const fs = require("fs");
const vm = require("vm");
const src = fs.readFileSync(process.argv[2], "utf8");
const a = src.indexOf("  var CATEGORY_WORDS"), b = src.indexOf("  function refreshNow()", a);
let cardTop = -300, still = false, focused = 0, shown = true;
const scrolls = [];
const page = { scrollHeight: 2000, clientHeight: 800, getBoundingClientRect: () => ({ top: 0, bottom: 800, height: 800 }) };
function el(tag, cls, text) {
  let own = text || "";
  return {
    tag, className: cls || "", children: [],
    get textContent() { return own; }, set textContent(v) { own = v; this.children = []; },
    appendChild(c) { this.children.push(c); return c; },
    setAttribute() {}, addEventListener() {}, focus() { focused++; },
    get firstChild() { return this.children[0] || null; },
    querySelector() { return null; },
    getBoundingClientRect: () => ({ top: cardTop, bottom: cardTop + 200, height: 200 }),
    getClientRects: () => (shown ? [1] : []),
    scrollIntoView: (how) => scrolls.push(["card", how]),
  };
}
const ctx = {
  el, stepLog: { tail: el("div"), approvalSig: "" }, setTimeout: (fn) => fn(),
  // A narrow screen: the page itself scrolls.
  $: () => page,
  window: { matchMedia: () => ({ matches: still }) },
};
vm.createContext(ctx);
vm.runInContext(src.slice(a, b), ctx);
// The one-answer guard reaches for the card's buttons: an element a stand-in page lacks holds none.
{ const real = ctx.$; ctx.$ = (id) => { const n = real(id) || {}; if (!n.querySelectorAll) n.querySelectorAll = () => []; return n; }; }
if (!ctx.isWide) ctx.isWide = () => true;
if (!ctx.scroller) ctx.scroller = () => ctx.$("talk");
for (const [name, stand_in] of Object.entries({ setComposer() {}, document: {}, lastRun: null })) if (!(name in ctx)) ctx[name] = stand_in;
const ask = (question) => ctx.renderTail({ run_id: "r", status: "waiting_for_user", step_count: 1,
  waiting: { kind: "question", reason: "Which?", question } }, []);
const out = [];
ask("q1"); ask("q1"); out.push(scrolls.splice(0));
still = true; ask("q2"); out.push(scrolls.splice(0));
cardTop = 100; ask("q3"); out.push(scrolls.splice(0));
cardTop = -20; still = false; ask("q4"); out.push(scrolls.splice(0)); // the question at its top is out of view
// Drawn while the run is not shown: nothing can scroll, and it comes into view once when it is shown again.
shown = false; ask("q5"); ctx.showUnseenCard(); out.push(scrolls.splice(0));
shown = true; ctx.showUnseenCard(); ctx.showUnseenCard(); out.push(scrolls.splice(0));
// A card that has gone meanwhile is not scrolled to.
shown = false; ask("q6"); ctx.stepLog.tail.children.length = 0; shown = true; ctx.showUnseenCard(); out.push(scrolls.splice(0));
// A wide screen does not scroll the page: the card is pinned in view.
page.scrollHeight = 800; cardTop = -300; ask("q7"); out.push(scrolls.splice(0));
console.log(JSON.stringify({ scrolls: out, focused }));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_new_card_out_of_view_is_scrolled_to_once_without_taking_the_keyboard(tmp_path: Path) -> None:
    driver = tmp_path / "scroll.js"
    driver.write_text(SCROLL, encoding="utf-8")
    done = subprocess.run(
        ["node", str(driver), str(ROOM / "runroom.js")], capture_output=True, text=True, timeout=60,
        encoding="utf-8", check=False,
    )
    assert done.returncode == 0, done.stderr
    smooth = ["card", {"block": "start", "behavior": "smooth"}]
    assert json.loads(done.stdout) == {
        "scrolls": [[smooth], [["card", {"block": "start", "behavior": "auto"}]], [], [smooth], [], [smooth], [], []],
        "focused": 0,
    }


HEADLINES = r"""
const fs = require("fs");
const vm = require("vm");
const src = fs.readFileSync(process.argv[2], "utf8");
const a = src.indexOf("  function pillFor("), b = src.indexOf("  // ---- step log", a);
const ctx = {};
vm.createContext(ctx);
vm.runInContext(src.slice(a, b), ctx);
// The one-answer guard reaches for the card's buttons: an element a stand-in page lacks holds none.
{ const real = ctx.$; ctx.$ = (id) => { const n = real(id) || {}; if (!n.querySelectorAll) n.querySelectorAll = () => []; return n; }; }
if (!ctx.isWide) ctx.isWide = () => true;
if (!ctx.scroller) ctx.scroller = () => ctx.$("talk");
for (const [name, stand_in] of Object.entries({ setComposer() {}, document: {}, lastRun: null })) if (!(name in ctx)) ctx[name] = stand_in;
console.log(JSON.stringify(JSON.parse(process.argv[3]).map(
  (label) => ctx.headlineFor({ state: "working" }, [{ label }]))));
"""


def _controls(*ops: str) -> str:
    ids = {"a1": ("button", "Go"), "a2": ("textbox", "Name"), "a3": ("combobox", "Size"),
           "a4": ("button", "Save and Clicked, then; close"), "a5": ("control", "")}
    actions = [{"id": i, "op": op, **({"text": "x"} if op != "click" else {})}
               for i, op in (item.split(":") for item in ops)]
    return step_label(AgentAction(action_type=ActionType.TOOL, tool="act_on_controls",
                                  tool_args={"actions": actions}), ids)


def _tool(name: str, **args: object) -> str:
    return step_label(AgentAction(action_type=ActionType.TOOL, tool=name, tool_args=args))


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_every_single_action_label_reads_as_a_headline(tmp_path: Path) -> None:
    next_step = "Working on the next step"
    kind = ActionType
    cases = [
        (_label(kind.CLICK, x=1, y=2), "Clicking on the page"),
        (_label(kind.DOUBLE_CLICK, x=1, y=2), "Double-clicking on the page"),
        (_label(kind.TRIPLE_CLICK, x=1, y=2), "Triple-clicking on the page"),
        (_label(kind.RIGHT_CLICK, x=1, y=2), "Right-clicking on the page"),
        (_label(kind.HOVER, x=1, y=2), "Hovering over the page"),
        (_label(kind.DRAG, x=1, y=2, x_end=3, y_end=4), "Dragging on the page"),
        (_label(kind.SELECT, x=1, y=2, text="v"), "Choosing an option"),
        (_label(kind.WAIT, wait_ms=5), "Waiting"),
        (_label(kind.WAIT_FOR_USER, text="v"), next_step),
        (_label(kind.STOP, text="v"), next_step),
        (_label(kind.LAUNCH_APP, text="v"), "Opening an app"),
        (_label(kind.READ_CLIPBOARD), "Reading the clipboard"),
        (_label(kind.WRITE_CLIPBOARD, text="v"), "Copying text"),
        (_label(kind.SCREENSHOT_REGION, x=1, y=2, x_end=3, y_end=4), "Looking closer at the screen"),
        (_label(kind.UPLOAD_FILE, x=1, y=2, text="v"), "Uploading a file"),
        (_label(kind.UPLOAD_FILE_NATIVE, x=1, y=2, text="v"), "Uploading a file"),
        (_label(kind.READ_TEXT), "Reading text on the screen"),
        (_label(kind.TYPE, x=1, y=2, text="v"), "Typing text"),
        (_label(kind.TYPE, x=1, y=2, text="v", press_enter=True), "Typing text and pressing Enter"),
        (_label(kind.PRESS_KEY, key="Enter"), "Pressing Enter"),
        (_label(kind.HOTKEY, key="ctrl+a"), "Pressing ctrl+a"),
        (_label(kind.NAVIGATE, url="https" + "://a.com"), "Opening a.com"),
        (_label(kind.SCROLL, x=1, y=2, scroll_amount=3), "Scrolling up"),
        (_label(kind.SCROLL, x=1, y=2, scroll_amount=-3), "Scrolling down"),
        (_tool("read_controls"), "Reading the controls on screen"),
        (_tool("read_file", path="a"), "Reading a file"),
        (_tool("list_dir", path="a"), "Listing a folder"),
        (_tool("write_file", path="a", content="v"), "Writing a file"),
        (_tool("run_shell", command="ls"), "Running a command"),
        (_tool("http_get", url="https" + "://a.com"), "Fetching a.com"),
        (_tool("other"), "Using the other tool"),
        (_controls("a1:click"), "Clicking the 'Go' button"),
        (_controls("a2:type"), "Typing into the 'Name' field"),
        (_controls("a3:select"), "Choosing an option in the 'Size' field"),
        (_controls("a4:click"), "Clicking the 'Save and Clicked, then; close' button"),
        (_controls("a5:click"), "Clicking a control"),
        (_controls("a2:type", "a1:click"), next_step),
        (_controls("a2:type", "a3:select", "a1:click"), next_step),
    ]
    driver = tmp_path / "headlines.js"
    driver.write_text(HEADLINES, encoding="utf-8")
    done = subprocess.run(
        ["node", str(driver), str(ROOM / "runroom.js"), json.dumps([label for label, _ in cases])],
        capture_output=True, text=True, timeout=60, encoding="utf-8", check=False,
    )
    assert done.returncode == 0, done.stderr
    assert list(zip([label for label, _ in cases], json.loads(done.stdout))) == cases
