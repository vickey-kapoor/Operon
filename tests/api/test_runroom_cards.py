"""KAN-584: the headline asks the question, the card below holds the rest, and nothing sent changes.

Runs the page's own source in Node with a fake DOM: no browser, no server."""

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
const code = between("  function setText(", "  // ---- the API key")
  + between("  // ---- what the server does when a task says nothing", "  // ---- options of a new task")
  + between("  var MODE_WORDS", "  function desktopLabel()")
  + between("  function pillFor(", "  // ---- step log")
  + between("  var CATEGORY_WORDS", "  function refreshNow()")
  + between("  function setComposer(", "  function stopRun()")
  + between("  function updateControl", "  // Hand back may carry");

function el(tag, cls, text) {
  let own = text === undefined || text === null ? "" : String(text);
  const attrs = {};
  return {
    tag, className: cls || "", children: [], on: {}, hidden: false, disabled: false, value: "",
    appendChild(c) { this.children.push(c); return c; },
    setAttribute(k, v) { attrs[k] = String(v); }, getAttribute(k) { return k in attrs ? attrs[k] : null; },
    removeAttribute(k) { delete attrs[k]; },
    addEventListener(n, fn) { this.on[n] = fn; }, focus() { focused = this; }, blur() {},
    classList: { toggle() {} },
    get firstChild() { return this.children[0] || null; },
    querySelector(sel) { return all(this).find((n) => n.className.split(" ").includes(sel.slice(1))) || null; },
    get textContent() { return own; },
    set textContent(v) { own = String(v); this.children = []; },
  };
}
function all(n) { return n.children.flatMap((c) => [c, ...all(c)]); }
let focused = null;
const ids = {};
const $ = (id) => ids[id] || (ids[id] = el("div"));
const sent = [];
const ctx = {
  $, el, JSON, Object, String, encodeURIComponent, window: { alert() {} }, settings: { mode: "" }, getKey: () => "k",
  stepLog: { tail: el("div"), approvalSig: "" }, control: { busy: false, was: false }, followUpSending: false,
  composerRunning: false, draftHeld: false, showHeldNote() {}, controlError() {}, plainLabel: (s) => s,
  renderOptions() {}, refreshNow() {}, noGoodAnswer: () => false,
  api: (path, opts) => { sent.push([path.split("/").pop(), opts && opts.body]); return Promise.resolve({}); },
};
vm.createContext(ctx);
vm.runInContext(code, ctx);
const tick = () => new Promise((done) => setTimeout(done, 0));
const tail = () => ctx.stepLog.tail;
const nodes = () => all(tail());
const texts = () => nodes().filter((n) => n.tag === "p").map((n) => n.textContent);
const buttons = () => nodes().filter((n) => n.tag === "button").map((n) => n.textContent);
const press = async (label) => { nodes().find((n) => n.tag === "button" && n.textContent === label).on.click(); await tick(); };
const run = (waiting, extra) => Object.assign({ run_id: "r1", status: "waiting_for_user", state: "needs_you",
  step_count: 2, waiting }, extra);
const approval = (more) => Object.assign({ kind: "approval", reason: "Why.", question: "q1" }, more);
const head = (waiting, extra) => ctx.headlineFor(run(waiting, extra), []);
function reset() { sent.length = 0; ctx.stepLog.approvalSig = ""; tail().textContent = ""; vm.runInContext("answered = null", ctx); }
function draw(waiting, extra) {
  reset();
  ctx.renderTail(run(waiting, extra), []);
  const card = tail().firstChild;
  return { head: head(waiting, extra), texts: texts(), buttons: buttons(), cls: card.className,
    named: card.getAttribute("aria-labelledby"), described: card.getAttribute("aria-describedby") };
}

(async () => {
  const out = {};
  const named = { do: "press \u201cSend message\u201d", yes: "press it", named: true };
  const vague = { do: "click on the page", yes: "click there", named: false };
  out.named = draw(approval({ category: "send", action: named }));
  out.vague_with_category = draw(approval({ category: "irreversible_submit", action: vague }));
  out.vague_intent = draw(approval({ category: "intent", action: vague }));
  out.category_only = draw(approval({ category: "payment" }));
  out.nothing = draw(approval({}));
  out.no_yes = draw(approval({ action: { do: "press Enter", yes: null, named: true } }));
  out.dialog = draw(approval({ gate: "dialog", category: "send", action: named }));
  out.thrash = draw(approval({ gate: "coordinate_thrash", action: vague }));
  out.needs_you = draw({ kind: "needs_you", reason: "Hm.", question: "q1" });

  out.deny = draw(approval({ verdict: "deny", category: "payment", action: named,
    reason: "Blocked by policy: x. It will not run autonomously \u2014 review and resume to override, or stop the run." }));
  out.deny_category = head(approval({ verdict: "deny", category: "payment" }));
  out.deny_bare = head(approval({ verdict: "deny" }));
  await press("Skip this step");
  out.deny_sent = [sent.slice(), texts()];

  const why = (reason) => draw(approval({ reason })).texts[0];
  out.tails = [
    why("Send it? Resume to approve, or correct/stop."),
    why("Run it? Approve to run it, or correct/stop."),
    why("Open it. Approve to open it, or correct/stop."),
    why("Sure? Click Proceed to approve or enter a correction hint."),
    why("Resume to approve, or correct/stop. Then  more."),
    why("A. Resume to approve, or correct/stop. Resume to approve, or correct/stop."),
    why("Resume to approve, or correct/stop."),
  ];

  // No, then words: the same request as before.
  draw(approval({}));
  const no = () => nodes().find((n) => n.tag === "button" && n.textContent === "No");
  const form = () => nodes().find((n) => n.tag === "form");
  const before = [no().getAttribute("aria-expanded"), form().hidden];
  await press("No");
  const box = nodes().find((n) => n.tag === "input");
  out.no = [before, no().getAttribute("aria-expanded"), form().hidden, focused === box,
    nodes().find((n) => n.tag === "label").textContent];
  // A poll with the same data keeps the card node and the typed words.
  box.value = "half typed";
  const card = tail().firstChild;
  ctx.renderTail(run(approval({})), []);
  out.kept = [tail().firstChild === card, nodes().find((n) => n.tag === "input") === box, box.value];
  form().on.submit({ preventDefault() {} });
  await tick();
  out.said_no = [sent.slice(), texts()];
  // An old poll still reports the pause just answered: the headline must not ask it again.
  out.stale = [head(approval({})), head(approval({ question: "q2" })), head(approval({}), { step_count: 3 })];

  // Plan.
  const plan = (reason) => draw({ kind: "plan", reason, question: "p1" }, { plan: { steps: [{ text: "Click Save" }] } });
  out.plan = plan("Check the plan before Operon starts. No action has run yet.");
  out.plan_on = plan("Check the plan before Operon goes on.");
  out.plan_other = plan("Operon wrote no plan for this task. Write one, or start without one.");

  // Question.
  const ask = (reason) => draw({ kind: "question", reason, question: "q1" });
  out.short = ask("Which account?");
  out.lines = ask("Which account?\nWork or home?");
  out.long = ask("x".repeat(141));
  out.edge = ask("y".repeat(140)).head;
  out.cut_off = draw({ kind: "interrupted", reason: "Operon restarted" });

  // Server words are text: no element comes out of them.
  const markup = "<img src=x onerror=alert(1)>";
  const bad = draw(approval({ reason: markup, action: { do: markup, yes: markup, named: true } }));
  out.markup = [bad.head, bad.texts[0], bad.buttons[0], nodes().some((n) => n.tag === "img")];

  // Take control is hidden while the plan is checked, unless the person already has it.
  const control = (kind, on) => {
    ctx.updateControl(run(kind ? { kind } : null, { in_takeover: !!on }));
    return $("control-btn").hidden;
  };
  out.control = [control("plan"), control("plan", true), control("approval"), control(null)];

  // The follow-up line.
  const line = () => [$("follow-mode").hidden, $("follow-mode").children.map((c) => c.textContent).join(""),
    $("follow-mode").children.map((c) => c.className)[0]];
  const follow = {};
  ctx.setComposer({ done: false, over: false });
  follow.running = $("follow-mode").hidden;
  ctx.setComposer({ done: true, over: true });
  ctx.renderMode();
  follow.unknown = line();
  vm.runInContext("server.mode = 'risky'", ctx);
  ctx.renderMode();
  follow.server = line();
  ctx.settings.mode = "auto";
  ctx.renderMode();
  follow.never = line();
  ctx.setComposer({ done: false, over: true });
  follow.dead = $("follow-mode").hidden;
  out.follow = follow;

  // The model, in words.
  const model = (models) => { vm.runInContext("server.models = " + JSON.stringify(models), ctx); ctx.renderMode();
    return $("model-line").textContent; };
  out.models = [model(null), model({ browser: "m1", desktop: "m1" }), model({ browser: "m1", desktop: "m2" }),
    model({ browser: "m1" }), model({ desktop: "m2" }), model({ browser: 5, desktop: "m2" }), model({ browser: {} })];
  console.log(JSON.stringify(out));
})();
"""


@pytest.fixture(scope="module")
def out(tmp_path_factory: pytest.TempPathFactory) -> dict:
    if shutil.which("node") is None:
        pytest.skip("needs node")
    driver = tmp_path_factory.mktemp("cards") / "cards.js"
    driver.write_text(DRIVER, encoding="utf-8")
    done = subprocess.run(["node", str(driver), str(JS)], capture_output=True, text=True, encoding="utf-8",
                          timeout=60, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_the_headline_asks_with_the_best_words_there_are(out: dict) -> None:
    send = "press \u201cSend message\u201d"
    assert out["named"]["head"] == f"Can I {send}?" and out["named"]["buttons"] == ["Yes, press it", "No", "Say no"]
    assert "This step would send or post something." in out["named"]["texts"]
    assert out["vague_with_category"]["head"] == "Can I submit something that can't be undone?"
    assert out["vague_with_category"]["buttons"][0] == "Yes"
    assert not any("This step would" in t for t in out["vague_with_category"]["texts"])  # not said twice
    assert out["vague_intent"]["head"] == "Can I click on the page?"
    assert out["vague_intent"]["buttons"][0] == "Yes, click there"
    assert out["vague_intent"]["texts"][0] == "This step may not match what you asked for."
    assert out["category_only"]["head"] == "Can I make a payment?"
    assert out["nothing"]["head"] == "Can I take this step?" and out["nothing"]["buttons"][0] == "Yes"
    assert out["no_yes"]["head"] == "Can I press Enter?" and out["no_yes"]["buttons"][0] == "Yes"
    assert out["dialog"]["head"] == "Can I accept what the page is asking?"
    assert out["dialog"]["buttons"][0] == "Yes, accept it"
    assert out["thrash"]["head"] == "Can I try the same spot again?" and out["thrash"]["buttons"][0] == "Yes, try again"
    assert out["needs_you"]["head"] == "Operon needs you" and out["needs_you"]["buttons"][:2] == ["Continue", "No"]
    assert out["named"]["texts"][-2:] == ["Why.", "Operon is waiting for you."]
    assert out["named"]["named"] == "headline-text" and out["named"]["described"] == "ask-line-0 ask-line-1 ask-line-2"


def test_a_step_a_rule_stopped_cannot_be_approved(out: dict) -> None:
    assert out["deny"]["head"] == "Operon can't press \u201cSend message\u201d"
    assert out["deny"]["buttons"] == ["Skip this step"] and "blocked" in out["deny"]["cls"]
    assert out["deny"]["texts"] == [
        "Your rules don't allow this step, so it can't be approved here. Operon can skip it and carry on, "
        "or you can take control and do it yourself.",
        "Blocked by policy: x.",
    ]
    assert out["deny_category"] == "Operon can't make a payment here"
    assert out["deny_bare"] == "Operon can't do this step here"
    assert out["deny_sent"] == [[["decline", {}]], ["You skipped this step. Continuing\u2026"]]


def test_only_a_known_sentence_at_the_very_end_of_the_reason_is_cut(out: dict) -> None:
    assert out["tails"] == [
        "Send it?", "Run it?", "Open it.", "Sure?",
        "Resume to approve, or correct/stop. Then  more.",
        "A. Resume to approve, or correct/stop.",
        "Resume to approve, or correct/stop.",
    ]


def test_no_opens_a_box_that_survives_polls_and_sends_what_was_sent_before(out: dict) -> None:
    assert out["no"] == [["false", True], "true", False, True, "What should Operon do instead? (optional)"]
    assert out["kept"] == [True, True, "half typed"]
    assert out["said_no"] == [[["decline", {"note": "half typed", "question": "q1"}]],
                              ["You said no. Continuing\u2026"]]
    assert out["stale"] == ["Working on the next step", "Can I take this step?", "Can I take this step?"]


def test_the_plan_card_says_only_what_the_headline_does_not(out: dict) -> None:
    assert out["plan"]["head"] == "Check the plan before Operon starts"
    assert out["plan"]["texts"] == ["No action has run yet."]
    assert out["plan_on"]["head"] == "Check the plan before Operon goes on" and out["plan_on"]["texts"] == []
    assert out["plan_other"]["texts"] == ["Operon wrote no plan for this task. Write one, or start without one."]
    assert out["plan"]["buttons"] == ["Start with this plan", "Ask for a new plan", "Ask"]
    assert out["control"] == [True, False, False, False]


def test_a_long_or_many_lined_question_is_shown_whole_in_the_card(out: dict) -> None:
    warning = "Don't type a password or code here; press Take control and type it on screen."
    assert out["short"]["head"] == "Which account?" and out["short"]["texts"] == [warning]
    assert out["lines"]["head"] == "Operon has a question"
    assert out["lines"]["texts"] == ["Which account?\nWork or home?", warning]
    assert out["long"]["head"] == "Operon has a question" and out["long"]["texts"][0] == "x" * 141
    assert out["edge"] == "y" * 140
    assert out["cut_off"]["head"] == "This run was cut off by a restart"
    assert out["cut_off"]["texts"] == ["Operon restarted"] and out["cut_off"]["buttons"] == ["Resume"]


def test_server_words_stay_text(out: dict) -> None:
    markup = "<img src=x onerror=alert(1)>"
    assert out["markup"] == [f"Can I {markup}?", markup, f"Yes, {markup}", False]


def test_a_follow_up_says_how_often_it_will_ask_and_the_model_is_named(out: dict) -> None:
    follow = out["follow"]
    assert follow["running"] is True and follow["dead"] is True
    assert follow["unknown"][:2] == [False, "Ask me: not known yet. Change it in Settings."]
    assert follow["server"] == [False, "Ask me: before risky steps. Change it in Settings.", ""]
    assert follow["never"] == [False, "Ask me: never. Change it in Settings.", "warn"]
    desktop_only = "In a browser: not known\nOn a desktop: m2"
    assert out["models"] == ["Not known yet", "m1", "In a browser: m1\nOn a desktop: m2",
                             "In a browser: m1\nOn a desktop: not known", desktop_only, desktop_only, "Not known yet"]
