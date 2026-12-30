"""KAN-628: the task page as a chat. The whole page script, run in Node on a stand-in page: no browser, no server."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from operon.api import run_state
from operon.models.common import RunStatus
from operon.models.state import AgentState

ROOM = Path(__file__).resolve().parents[2] / "src" / "operon" / "api" / "runroom"
PAGE = Path(__file__).with_name("runroom_page.js")

START = r"""
const page = require(process.argv[2]);
const ROOM = process.argv[3];
const step = (n, more) => Object.assign({ step: n, label: "Clicked button " + n, ok: true, screenshot_url: "/shot/" + n,
  tools: [] }, more);
const steps = (n) => Array.from({ length: n }, (_, i) => step(i + 1));
const run = (more) => Object.assign({ run_id: "r1", intent: "Find the tower", environment: "browser", state: "working",
  state_label: "Working", status: "running", over: false, done: false, live_view: false, step_count: 2,
  recent_steps: steps(2), plan: null, waiting: null, files: [] }, more);
const asks = (waiting, more) => run(Object.assign({ state: "needs_you", state_label: "Needs you",
  status: "waiting_for_user", waiting: Object.assign({ kind: "approval", reason: "Why.", question: "q1" }, waiting) }, more));
const over = (more) => run(Object.assign({ state: "finished", state_label: "Finished", status: "succeeded", over: true,
  done: true, state_note: { title: "Finished", text: "Nothing double-checked it." } }, more));
(async () => {
  const out = {};
  const open = async (first, options) => { const p = page(ROOM, options); await p.open(first); return p; };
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


def test_words_typed_for_one_purpose_are_never_sent_for_another(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const p = await open(run());
  const box = () => p.$("message-input");
  await p.type("use the other menu");
  await p.poll(asks());                       // a card appears under the half-typed message
  out.asked = [box().placeholder, p.shown("message-note")];
  await p.send();
  out.first = p.server.posts.slice();
  await p.send();
  out.second = p.server.posts.splice(0);
  out.box = box().value;
  // Words typed for a card are not sent as a follow-up when the task ends.
  await p.poll(asks({ question: "q2" }, { step_count: 3 }));
  await p.type("not that one");
  await p.poll(over());
  await p.send();
  out.ended = [p.server.posts.slice(), p.shown("message-note"), box().value];
  // Nor does taking over send them as the hand-back note.
  const q = await open(run());
  await q.type("half a message");
  await q.poll(run({ in_takeover: true }));
  await q.click("control-btn");
  out.handback = [q.server.posts, q.$("message-input").value];
""")
    note = "This changed while you were typing. Press Send again to "
    assert out["asked"] == ["No, do this instead\u2026", note + "say no and tell Operon to do this instead."]
    assert out["first"] == []
    assert out["second"] == [["r1/decline", {"note": "use the other menu", "question": "q1"}]]
    assert out["box"] == ""
    assert out["ended"] == [[], note + "start a new task with it.", "not that one"]
    assert out["handback"] == [[["r1/handback", None]], "half a message"]  # no note goes with it


def test_a_refused_answer_keeps_the_words(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const p = await open(asks({ kind: "question", reason: "Which?" }));
  p.server.fail = [409, { detail: "moved on" }];
  await p.type("the work one");
  await p.send();
  out.kept = [p.server.posts, p.$("message-input").value, p.all(p.$("talk")).filter((n) => n.className === "said").length];
""")
    assert out["kept"] == [[["r1/answer", {"text": "the work one", "question": "q1"}]], "the work one", 0]


def test_stop_asks_in_place_and_sends_nothing_before_stop_task(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const p = await open(run());
  const look = () => [!p.$("stop-ask").hidden, !p.$("stop-run").hidden, p.server.posts.length, p.focused()];
  await p.click("stop-run");
  out.asked = look();
  await p.poll(run({ step_count: 3, recent_steps: steps(3) }));
  out.polled = look();
  await p.click("stop-keep");
  out.kept = look();
  await p.click("stop-run");
  await p.key("Escape");
  out.escaped = look();
  await p.click("stop-run");
  await p.click("stop-yes");
  out.stopped = p.server.posts;
  await p.click("stop-run");
  await p.poll(over());
  out.over = [!p.$("stop-ask").hidden, !p.$("stop-run").hidden];
""")
    assert out["asked"] == [True, False, 0, "stop-keep"] and out["polled"] == [True, False, 0, "stop-keep"]
    assert out["kept"] == [False, True, 0, "stop-run"] and out["escaped"] == out["kept"]
    assert out["stopped"] == [["r1/stop", {"by_person": True}]]
    assert out["over"] == [False, False]


def test_the_history_opens_over_the_page_and_gives_the_keyboard_back(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const other = { run_id: "r2", intent: "Other", state: "needs_you", state_label: "Needs you", over: false };
  const p = page(ROOM);
  p.server.others = [Object.assign({}, other, { run_id: "r1", state: "working", state_label: "Working" }), other];
  await p.open(run());
  const look = () => [!p.$("sidebar").hidden, !!p.$("work").inert, !!p.$("rail").inert,
    p.$("history-btn").getAttribute("aria-expanded"), p.focused()];
  out.waiting = [p.$("history-btn").getAttribute("aria-label"), !p.$("history-dot").hidden];
  out.closed = look();
  await p.click("history-btn");
  out.open = look();
  await p.key("Escape");
  out.escape = look();
  await p.click("history-btn");
  await p.click("scrim");
  out.outside = look();
  await p.click("history-btn");
  await p.click("side-close");
  out.button = look();
  await p.click("history-btn");
  await p.click(p.all(p.$("recent")).find((n) => n.tag === "a" && n.href === "/app/runs/r1"));
  out.chosen = [!p.$("sidebar").hidden, !!p.$("work").inert];
""")
    assert out["waiting"] == ["Task history, 1 task needs you", True]
    assert out["closed"][:4] == [False, False, False, "false"]
    assert out["open"] == [True, True, True, "true", "side-close"]
    for how in ("escape", "outside", "button"):
        assert out[how] == [False, False, False, "false", "history-btn"], how
    assert out["chosen"] == [False, False]


def test_the_larger_picture_holds_the_same_stage_and_closes_three_ways(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const p = await open(run());
  const stage = p.$("stage");
  const look = () => [p.$("large").open, stage.parentNode.id, p.focused()];
  await p.click("expand");
  out.open = look().concat([p.shown("large-state")]);
  await p.click("large-close");
  out.button = look();
  await p.click("expand");
  p.fire(p.$("large"), "click", { clientX: 5, clientY: 5 });   // the backdrop: the dialog's own box is at 0, 0
  out.outside = look();
  await p.click("expand");
  p.fire(p.$("live-box"), "click");              // on the picture
  out.on_picture = p.$("large").open;
  p.$("large").close();                          // what Escape does to a modal dialog
  out.escape = look();
  // While the run's browser has the keyboard, Escape is the run's.
  const q = await open(run({ in_takeover: true, live_view: false }));
  await q.click("expand");
  out.cancel_free = q.fire(q.$("large"), "cancel").defaultPrevented;
  await q.poll(run({ in_takeover: true, live_view: true }));
  q.$("live-keys").focus();
  out.cancel_driving = [q.focused(), q.fire(q.$("large"), "cancel").defaultPrevented];
  await p.click("expand");
  await p.click("live-toggle");                  // Hide picture
  out.hidden = [p.$("large").open, p.$("stage").parentNode.id, !p.$("expand").hidden, p.$("live-note").textContent];
""")
    assert out["open"] == [True, "large-body", "large-close", "Working"]
    for how in ("button", "outside", "escape"):
        assert out[how] == [False, "frame", "expand"], how
    assert out["on_picture"] is True
    assert out["cancel_free"] is False and out["cancel_driving"] == ["live-keys", True]
    assert out["hidden"] == [False, "frame", False, "The picture is hidden. Operon keeps working."]


def test_the_persons_words_stay_where_they_were_said(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const p = await open(run());
  const lines = () => p.all(p.$("steps")).filter((n) => n.tag === "li" && /step-row|said/.test(n.className))
    .map((n) => n.className === "said" ? n.textContent : n.querySelector(".step-label").textContent);
  await p.type("look at the footer");
  await p.send();
  await p.poll(run({ step_count: 3, recent_steps: steps(3) }));
  out.lines = lines();
  out.posts = p.server.posts;
""")
    assert out["posts"] == [["r1/message", {"note": "look at the footer"}]]
    assert out["lines"] == ["Clicked button 1", "Clicked button 2", "You said: look at the footer", "Clicked button 3"]


def test_new_lines_scroll_only_for_someone_at_the_bottom(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const p = await open(run());
  const talk = p.$("talk");
  talk.clientHeight = 100; talk.scrollHeight = 300;
  talk.scrollTop = 195;                                  // a few pixels from the end
  await p.poll(run({ step_count: 3, recent_steps: steps(3) }));
  out.follows = talk.scrollTop;
  talk.scrollTop = 20;                                   // reading further up
  await p.poll(run({ step_count: 4, recent_steps: steps(4) }));
  out.reading = talk.scrollTop;
  talk.scrollTop = 200;
  await p.click(p.all(p.$("steps")).find((n) => n.className === "step-button"));
  talk.scrollTop = 200;
  talk.scrollHeight = 400;
  await p.poll(run({ step_count: 5, recent_steps: steps(5) }));
  out.picked = talk.scrollTop;
""")
    assert out == {"follows": 200, "reading": 20, "picked": 200}


def test_the_steps_of_a_task_that_ends_fold_unless_the_person_is_in_them(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const look = (p) => [p.shown("steps-fold"), p.$("steps").classList.contains("folded"),
    p.$("steps-fold").getAttribute("aria-expanded")];
  const first = (p) => p.all(p.$("steps")).find((n) => n.className === "step-button");
  const p = await open(run());
  await p.poll(over());
  out.folds = look(p);
  await p.click("steps-fold");
  out.unfolds = look(p);
  const picked = await open(run());
  await picked.click(first(picked));
  await picked.poll(over());
  out.picked = look(picked);
  const held = await open(run());
  first(held).focus();
  await held.poll(over());
  out.focused = look(held);
""")
    assert out["folds"] == ["Show 2 steps", True, "false"]
    assert out["unfolds"] == ["Hide steps", False, "true"]
    assert out["picked"] == out["unfolds"] and out["focused"] == out["unfolds"]


def test_a_button_that_goes_away_hands_the_keyboard_on(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const loaded = await open(asks());
  out.on_load = loaded.focused();
  const answers = {};
  for (const [name, card, words] of [["yes", asks(), "Yes"], ["no", asks(), "No"],
    ["skip", asks({ kind: "question", reason: "Which?" }), "Skip"], ["rule", asks({ verdict: "deny" }), "Skip this step"],
    ["start", asks({ kind: "plan" }, { plan: { steps: [{ text: "Look" }] } }), "Start"]]) {
    const p = await open(card);
    await p.click(p.button(words));
    answers[name] = p.focused();
  }
  out.answers = answers;
  const plan = await open(asks({ kind: "plan" }, { plan: { steps: [{ text: "Look" }] } }));
  await plan.click(plan.button("Change"));
  out.change = [plan.focused(), plan.server.posts.length, !plan.$("plan-edit").hidden];
  const t = await open(run());
  await t.click("control-btn");                        // Take over
  await t.poll(run({ in_takeover: true }));
  out.took = [t.shown("control-btn"), t.focused(), t.shown("status-pill")];
  await t.click("control-btn");                        // Hand back
  await t.poll(run());
  out.handed = [t.shown("control-btn"), t.focused()];
  const e = await open(run());
  e.$("stop-run").focus();
  await e.poll(over());
  out.ended = e.focused();
  const still = await open(run());
  await still.poll(over());
  out.nobody = still.focused();
""")
    assert out["on_load"] == ""
    assert out["answers"] == dict.fromkeys(("yes", "no", "skip", "rule", "start"), "message-input")
    assert out["change"] == ["plan-edit", 0, True]
    assert out["took"] == ["Hand back", "control-btn", "Your turn"]
    assert out["handed"] == ["Take over", "control-btn"]
    assert out["ended"] == "message-input" and out["nobody"] == ""


@pytest.mark.parametrize("observer", [True, False])
def test_a_steps_picture_is_fetched_when_its_button_can_be_seen(tmp_path: Path, observer: bool) -> None:
    out = _play(tmp_path, r"""
  const p = await open(run({ step_count: 40, recent_steps: steps(40) }), { observer: %s });
  const strip = () => p.all(p.$("shots")).filter((n) => n.className.startsWith("shot") && n.tag === "button");
  out.buttons = strip().length;
  out.names = strip().slice(0, 2).map((n) => n.getAttribute("aria-label"));
  out.first = [...new Set(p.server.fetched)];
  p.server.fetched.length = 0;
  if (p.watchers.length) p.watchers[0].fn([{ isIntersecting: true, target: strip()[4] },
    { isIntersecting: false, target: strip()[5] }]);
  await p.settle();
  out.seen = p.server.fetched.slice();
  p.server.fetched.length = 0;
  await p.click(p.all(p.$("steps")).filter((n) => n.className === "step-button")[9]);
  out.picked = [p.server.fetched, strip()[9].getAttribute("aria-pressed"), p.shown("live-back")];
""" % json.dumps(observer))
    assert out["buttons"] == 40 and out["names"] == ["Done Clicked button 1", "Done Clicked button 2"]
    if observer:
        # Only the newest (it may be on screen at once) until the strip says what is in view.
        assert out["first"] == ["/shot/40"] and out["seen"] == ["/shot/5"]
    else:
        assert out["first"] == [f"/shot/{n}" for n in range(35, 41)] and out["seen"] == []
    assert out["picked"] == [["/shot/10"], "true", "Back to live"]


def test_a_held_back_picture_is_an_empty_tile_never_another_steps(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const rows = [step(1), step(2, { screenshot_url: null }), step(3)];
  const p = await open(run({ step_count: 3, recent_steps: rows }));
  const tiles = () => p.all(p.$("shots")).filter((n) => n.tag === "button")
    .map((n) => p.all(n).filter((x) => x.tag === "img").length);
  out.tiles = tiles();
  await p.click(p.all(p.$("steps")).filter((n) => n.className === "step-button")[1]);
  await p.click("expand");
  out.larger = [p.$("step-img").hidden, p.$("step-img").getAttribute("src"), p.shown("step-note"), p.$("large").open];
""")
    assert out["tiles"] == [1, 0, 1]
    assert out["larger"] == [
        True, None, "There is no picture for this step. It may be private, or it was not kept.", True]


def test_the_card_says_double_checked_only_for_the_servers_own_sentence(tmp_path: Path) -> None:
    record = AgentState(run_id="r1", intent="x", status=RunStatus.SUCCEEDED)
    notes = {
        name: run_state._note(run_state.RunState.FINISHED, record, run_state.Evidence(), checked, picture)["text"]
        for name, checked, picture in (
            ("yes", True, True), ("no", False, True), ("no_picture", False, False), ("unknown", None, True))
    }
    out = _play(tmp_path, r"""
  for (const [name, text] of Object.entries(%s)) {
    const p = await open(over({ state_note: { title: "Finished", text } }));
    out[name] = [p.shown("ended-line"), p.$("ended-line").classList.contains("checked")];
  }
""" % json.dumps(notes))
    assert out == {
        "yes": ["Double-checked", True],
        "no": ["Not double-checked. Compare it with the screen.", False],
        "no_picture": ["Not double-checked.", False],
        "unknown": [notes["unknown"], False],
    }


def test_each_state_shows_its_own_parts_once(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const parts = (p) => ({
    state: p.shown("status-pill"), bold: p.shown("headline-text"), box: p.$("message-input").placeholder,
    cards: p.all(p.$("run-ask")).filter((n) => n.tag === "h2").map((n) => n.textContent),
    buttons: ["control-btn", "stop-run", "replay-btn", "report-download", "again-btn", "compare-btn", "report-btn"]
      .map((id) => p.shown(id)).filter(Boolean),
    answer: p.shown("ended"), plan: p.shown("run-plan") !== "",
  });
  const plan = { steps: [{ text: "Look", status: "done" }, { text: "Read", status: "now" }] };
  for (const [name, first] of Object.entries({
    working: run({ plan }), plan: asks({ kind: "plan" }, { plan }), ok: asks({ category: "send" }),
    control: run({ in_takeover: true }),
    couldnt: over({ state: "couldnt_finish", state_label: "Couldn't finish",
      state_note: { title: "Step limit", text: "Try again." } }),
  })) out[name] = parts(await open(first));
""")
    stop = ["Take over", "Stop"]  # Replay comes only once the task is over
    assert out["working"] == {"state": "Working", "bold": "Reading", "box": "Message Operon", "cards": [],
                              "buttons": stop, "answer": "", "plan": True}
    assert out["plan"]["cards"] == ["Check the plan before Operon starts"]
    assert out["plan"]["plan"] is False and out["plan"]["box"] == "Ask for a different plan"
    assert out["plan"]["buttons"] == ["Stop"] and out["plan"]["bold"] == ""
    assert out["ok"]["cards"] == ["Can I send or post something?"] and out["ok"]["bold"] == ""
    assert out["control"]["state"] == "Your turn" and out["control"]["box"] == "Tell me what you did"
    assert out["control"]["buttons"] == ["Hand back", "Stop"] and out["control"]["bold"] == ""
    assert out["couldnt"]["answer"].startswith("I couldn't finish.Step limitTry again.")
    assert out["couldnt"]["buttons"] == ["Replay", "Download report", "Try again", "Compare", "Show report"]


def test_in_control_the_waiting_card_is_put_aside_and_comes_back_as_it_was(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const plan = { plan: { steps: [{ text: "Look" }, { text: "Read" }] } };
  const p = await open(asks({ kind: "plan" }, plan));
  await p.click(p.button("Change"));
  const box = p.$("plan-edit");
  box.value = "Look twice";
  out.rows = box.rows;
  await p.poll(asks({ kind: "plan" }, Object.assign({ in_takeover: true }, plan)));
  out.aside = [p.$("run-ask").hidden, p.shown("control-banner") !== ""];
  await p.poll(run(Object.assign({ in_takeover: true }, plan)));        // the server says nothing waits
  await p.poll(asks({ kind: "plan" }, plan));                           // handed back, still asked
  out.back = [p.$("run-ask").hidden, p.$("plan-edit") === box, box.value, p.shown("control-banner")];
  await p.poll(asks({ kind: "plan" }, Object.assign({ in_takeover: true }, plan)));
  await p.poll(run(plan));                                              // handed back, no longer asked
  out.gone = p.all(p.$("run-ask")).filter((n) => n.tag === "h2").length;
""")
    assert out == {"rows": 2, "aside": [True, True], "back": [False, True, "Look twice", ""], "gone": 0}


def test_a_new_plan_is_asked_for_in_the_message_box_even_when_the_plan_is_withheld(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const p = await open(asks({ kind: "plan" }, { step_count: 0, recent_steps: [], plan: { steps: [{ text: "" }] } }));
  out.buttons = p.all(p.$("run-ask")).filter((n) => n.tag === "button").map((n) => n.textContent);
  out.box = p.$("message-input").placeholder;
  await p.type("visit the other museum");
  await p.send();
  out.posts = p.server.posts;
""")
    assert out == {"buttons": ["Start"], "box": "Ask for a different plan",
                   "posts": [["r1/decline", {"note": "visit the other museum", "question": "q1"}]]}


def test_a_plan_that_waits_before_anything_ran_says_the_screen_comes_later(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const look = (p) => [p.$("stage").classList.contains("blank"), p.shown("live-note")];
  const p = await open(asks({ kind: "plan" }, { step_count: 0, recent_steps: [], live_view: true,
    plan: { steps: [{ text: "Look" }] } }));
  out.waiting = look(p);
  await p.poll(run());
  out.started = p.$("stage").classList.contains("blank");
  const later = await open(asks({ kind: "plan" }, { plan: { steps: [{ text: "Look" }] } }));  // steps already ran
  out.later = later.$("stage").classList.contains("blank");
""")
    assert out == {"waiting": [True, "The screen shows here once Operon starts."], "started": False, "later": False}


def test_an_ended_task_opens_at_its_top_and_one_that_ends_while_watched_shows_its_answer(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const sized = () => {
    const p = page(ROOM), talk = p.$("talk"), card = p.$("ended");
    talk.clientHeight = 100; talk.scrollHeight = 500;
    talk.rect = { top: 0 };
    Object.defineProperty(card, "rect", { get: () => ({ top: 250 - talk.scrollTop }) });
    return p;
  };
  const opened = sized();
  await opened.open(over());
  out.opened = opened.$("talk").scrollTop;
  const watched = sized();
  await watched.open(run());
  watched.$("talk").scrollTop = 400;
  await watched.poll(over());
  out.watched = watched.$("talk").scrollTop;
""")
    assert out == {"opened": 0, "watched": 250}


def test_the_message_box_has_one_focus_ring_around_the_whole_box() -> None:
    css = (ROOM / "runroom.css").read_text(encoding="utf-8")
    assert ".composer-row:focus-within:has(.composer-input:focus) { border-color: transparent; outline: 2px solid" in css
    assert ".run .composer-input:focus-visible { outline: none; }" in css


def test_tab_stays_in_the_larger_picture_unless_the_person_drives_it(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const p = await open(run());
  await p.click("expand");
  out.alone = [];
  for (const shiftKey of [false, true]) {
    out.alone.push([p.fire(p.doc.activeElement, "keydown", { key: "Tab", shiftKey }).defaultPrevented, p.focused()]);
  }
  const d = await open(run({ in_takeover: true, live_view: true }));
  await d.click("expand");
  await d.key("Tab", { shiftKey: true });                 // from Close, back round to the run's keyboard
  out.round = d.focused();
  const sent = d.server.posts.length;
  await d.key("Tab");                                     // the run's own key, though it is the last stop
  out.driving = [d.focused(), d.server.posts.length > sent];
""")
    assert out["alone"] == [[True, "large-close"], [True, "large-close"]]
    assert out["round"] == "live-keys" and out["driving"] == ["live-keys", True]


def test_escape_closes_what_is_on_top_first(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const p = await open(run());
  const look = () => [p.$("app").classList.contains("history"), !p.$("settings-panel").hidden, !p.$("stop-ask").hidden];
  await p.click("stop-run");
  await p.click("history-btn");
  await p.click("settings-btn");
  out.all = look();
  await p.click("history-btn");
  out.open = look();
  out.after = [];
  for (let i = 0; i < 3; i++) { await p.key("Escape"); out.after.push(look()); }
""")
    assert out["open"] == [True, True, True]
    assert out["after"] == [[False, True, True], [False, False, True], [False, False, False]]


def test_the_next_task_does_not_keep_the_last_ones_marks(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const look = (p) => [p.$("frame").classList.contains("needs-you"), p.$("frame").classList.contains("in-control"),
    p.$("live-box").classList.contains("in-control"), p.$("run-plan").open];
  out.marks = [];
  for (const first of [asks({}, { plan: { steps: [{ text: "Look" }] } }), run({ in_takeover: true })]) {
    const p = page(ROOM);
    p.server.others = [{ run_id: "gone", intent: "Old", state: "finished", state_label: "Finished", over: true }];
    await p.open(first);
    p.$("run-plan").open = true;
    const before = look(p);
    await p.click("history-btn");
    await p.click(p.all(p.$("recent")).find((n) => n.tag === "a" && n.href === "/app/runs/gone"));
    out.marks.push([before, look(p), p.shown("headline-text")]);
  }
""")
    (asked, after_asked, title), (held, after_held, _) = out["marks"]
    assert asked[0] is True and held[1:3] == [True, True] and asked[3] is True
    assert after_asked == after_held == [False, False, False, False]
    assert title == "This task is not here"


def test_send_stays_off_while_what_the_box_sent_is_on_its_way(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const during = async (p, after) => {
    await p.poll(after);
    const off = p.$("message-send").disabled;
    const sent = p.server.posts.length;
    p.fire(p.$("composer"), "submit");                    // Enter
    await p.settle();
    const again = p.server.posts.length - sent;
    p.server.hold = false;
    await p.release();
    return [off, again, p.$("message-send").disabled];
  };
  for (const [name, first, after] of [["message", run(), run()], ["answer", asks({ kind: "question" }), asks({ kind: "question" })],
    ["decline", asks(), asks()], ["handback", run({ in_takeover: true }), run({ in_takeover: true })]]) {
    const p = await open(first);
    await p.type("words");
    p.server.hold = true;
    await p.send();
    out[name] = await during(p, after);
  }
  const b = await open(asks());                           // the card's own button
  await b.type("words");
  b.server.hold = true;
  await b.click(b.button("Yes"));
  out.card = await during(b, asks());
  const h = await open(run({ in_takeover: true }));      // the Hand back button takes the words
  await h.type("words");
  h.server.hold = true;
  await h.click("control-btn");
  out.button = await during(h, run({ in_takeover: true }));
""")
    for how in ("message", "answer", "decline", "handback", "card", "button"):
        assert out[how] == [True, 0, False], how


def test_the_keyboard_moves_on_when_what_had_it_is_gone(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const p = await open(run());
  await p.click("expand");
  p.fire(p.$("live-toggle"), "click");                    // Hide picture: the opener goes with it
  out.larger = p.focused();
  const q = await open(run());
  q.$("control-btn").focus();
  await q.poll(asks({ kind: "plan" }, { plan: { steps: [{ text: "Look" }] } }));
  out.plan = [q.$("control-btn").hidden, q.focused()];
""")
    assert out["larger"] == "message-input"
    assert out["plan"] == [True, "message-input"]


def test_show_report_brings_it_into_sight_each_press_and_a_poll_does_not(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const ended = over({ done: false });                    // still polled, so a poll can be seen to leave it alone
  const p = await open(ended);
  p.$("report").rect = { top: 500 };
  const press = async () => { p.$("talk").scrollTop = 0; await p.click("report-btn"); return p.$("talk").scrollTop; };
  out.first = await press();
  out.hidden = await press();
  out.again = await press();
  p.$("talk").scrollTop = 7;
  await p.poll(ended);
  out.polled = p.$("talk").scrollTop;
""")
    assert out["first"] > 0 and out["hidden"] == 0 and out["again"] == out["first"]
    assert out["polled"] == 7


def test_the_larger_picture_says_what_the_person_driving_it_must_know(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const driving = run({ in_takeover: true, live_view: true });
  const p = page(ROOM, { socket: true });
  p.server.others = [{ run_id: "gone", intent: "Old", state: "finished", state_label: "Finished", over: true }];
  await p.open(driving);
  const lines = () => [p.$("large-error").textContent, p.$("control-error").textContent];
  await p.click("expand");
  out.how = p.$("large-how").textContent;
  p.$("live-keys").focus();
  p.server.fail = [409, { detail: "The run moved on." }];
  await p.key("a");
  out.failed = lines();
  p.server.fail = null;
  await p.key("b");
  out.cleared = lines();
  p.sockets[0].onmessage({ data: {} });                   // a frame, then the socket is lost
  await p.settle();
  out.live = p.$("large-how").textContent;
  p.sockets[0].onclose();
  await p.poll(driving);
  out.stale = p.$("large-how").textContent;
  p.server.fail = [409, { detail: "The run moved on." }];
  await p.key("c");
  await p.poll(run());                                    // handed back
  out.handed = lines().concat(p.$("large-how").textContent);
  await p.poll(driving);
  p.$("live-keys").focus();
  await p.key("d");
  p.$("large").close();
  await p.click("history-btn");
  await p.click(p.all(p.$("recent")).find((n) => n.tag === "a" && n.href === "/app/runs/gone"));
  out.switched = lines().concat(p.$("large-how").textContent);
  const q = await open(run({ in_takeover: true }));
  await q.click("expand");
  out.blind = q.$("large-how").textContent;
  out.roles = [q.$("large-error").getAttribute("role"), q.$("large-how").getAttribute("role")];
""")
    how = "You're in control. Click and type in the picture. Operon waits until you hand back. Press Ctrl+Escape to leave the picture."
    assert out["how"] == how and out["live"] == how
    assert out["failed"] == ["The run moved on."] * 2 and out["cleared"] == ["", ""]
    assert out["stale"] == how + " This picture is not live."
    assert out["handed"] == ["", "", ""] and out["switched"] == ["", "", ""]
    assert out["blind"].startswith("You're in control. Input cannot be sent from here:")
    assert out["roles"] == ["status", None]


def test_one_answer_at_a_time_from_the_card_the_box_and_take_over(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const approval = asks(), question = asks({ kind: "question", reason: "Which?" });
  const plan = asks({ kind: "plan" }, { plan: { steps: [{ text: "Look" }] } });
  const box = async (p) => { await p.type("words"); await p.send(); };
  const pressed = (words) => async (p) => { await p.click(p.button(words)); };
  const steering = (p) => [...p.all(p.$("run-ask")).filter((n) => n.tag === "button"), p.$("message-send"), p.$("control-btn")];
  // Every way to answer, tried behind the backs of the disabled buttons.
  const others = async (p) => {
    for (const node of steering(p)) p.fire(node, "click");
    p.fire(p.$("composer"), "submit");
    await p.settle();
  };
  for (const [name, card, first] of [["box_yes", approval, box], ["box_start", plan, box], ["box_skip", question, box],
    ["yes_send", approval, pressed("Yes")], ["no_send", approval, pressed("No")],
    ["control_yes", approval, async (p) => { await p.click("control-btn"); }]]) {
    const p = await open(card);
    await p.type("kept");
    p.server.hold = true;
    await first(p);
    const sent = p.server.posts.length;
    await p.poll(card);
    await p.poll(Object.assign({}, card, { step_count: 3 }));        // the card is built anew
    const off = steering(p).map((n) => n.disabled);
    const stop = p.$("stop-run").disabled;
    await others(p);
    const after = p.server.posts.length - sent;
    p.server.hold = false;
    p.server.fail = [500, { detail: "No." }];
    await p.release();
    await p.poll(card);
    out[name] = [sent, off.length > 1 && off.every(Boolean), stop, after, steering(p).some((n) => n.disabled)];
  }
""")
    for how in ("box_yes", "box_start", "box_skip", "yes_send", "no_send", "control_yes"):
        assert out[how] == [1, True, False, 0, False], how


def test_a_late_reply_says_which_task_and_leaves_the_open_one_alone(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  for (const [name, first] of [["yes", async (p) => { await p.click(p.button("Yes")); }],
    ["message", async (p) => { await p.type("words"); await p.send(); }]]) {
    for (const fail of [null, [409, { detail: "The run moved on." }]]) {
      const p = page(ROOM);
      p.server.others = [{ run_id: "r2", intent: "Other", state: "needs_you", state_label: "Needs you", over: false }];
      await p.open(name === "yes" ? asks() : run());
      p.server.hold = true;
      p.server.fail = fail;
      await first(p);
      p.server.second = asks({ question: "q9" }, { run_id: "r2" });
      await p.click("history-btn");
      await p.click(p.all(p.$("recent")).find((n) => n.tag === "a" && n.href === "/app/runs/r2"));
      const free = [p.button("Yes").disabled, p.$("message-send").disabled];
      await p.click(p.button("Yes"));                                 // the second task's own answer, held too
      await p.release();                                              // both replies arrive
      out[name + (fail ? "_refused" : "")] = [free, p.server.alerts, p.shown("message-note"),
        p.all(p.$("steps")).filter((n) => n.className === "said").length];
    }
  }
""")
    for how in ("yes", "message"):
        assert out[how] == [[False, False], [], "", 0], how
        free, alerts, note, said = out[how + "_refused"]
        typed = " You had typed: words" if how == "message" else ""
        assert free == [False, False] and alerts[0] == "About the task you left: The run moved on." + typed, how
        assert note == "" and said == 0, how


def test_resume_is_an_answer_too(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const p = await open(asks({ kind: "interrupted" }));
  p.server.hold = true;
  await p.click(p.button("Resume"));
  await p.type("words");
  await p.send();
  out.during = [p.server.posts.length, p.$("message-send").disabled, p.$("control-btn").disabled, p.focused()];
  p.server.hold = false;
  await p.release();
  out.after = [p.$("message-send").disabled, p.$("control-btn").disabled];
  // The Resume on Home claims the same run: its card, opened meanwhile, cannot send a second one.
  const home = page(ROOM);
  home.server.interrupted = [{ run_id: "r1", intent: "Cut off", step_count: 1, environment: "browser" }];
  home.server.others = [{ run_id: "r1", intent: "Cut off", state: "needs_you", state_label: "Needs you", over: false }];
  await home.open(asks({ kind: "interrupted" }));
  await home.click("rail-new");
  home.server.hold = true;
  await home.click(home.all(home.$("interrupted-list")).find((n) => n.textContent === "Resume"));
  await home.click("history-btn");
  await home.click(home.all(home.$("recent")).find((n) => n.tag === "a" && n.href === "/app/runs/r1"));
  out.card = [home.button("Resume").disabled, home.server.posts.length];
""")
    assert out["during"] == [1, True, True, "message-input"] and out["after"] == [False, False]
    assert out["card"] == [True, 1]


def test_on_a_narrow_screen_the_page_is_what_scrolls(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const p = await open(run(), { narrow: true });
  // A page 800 tall: the conversation ends at ``end`` and the picture comes under it.
  const main = p.$("main");
  let end = 1000;
  main.clientHeight = 800;
  main.rect = { top: 0 };
  Object.defineProperty(p.$("chat"), "rect", { get: () => ({ top: -main.scrollTop, height: end }) });
  const follow = async (at, n) => {
    main.scrollTop = at;
    end += 100;
    const was = end - 100;
    end = was;
    await p.poll(run({ step_count: n, recent_steps: steps(n) }));
    return main.scrollTop;
  };
  out.at_end = await follow(200, 3);
  out.looking_at_picture = await follow(500, 4);
  out.reading_above = await follow(50, 5);
  out.talk = p.$("talk").scrollTop;
  const ended = over({ done: false });
  await p.poll(ended);
  main.scrollTop = 0;
  p.$("report").rect = { top: 640 };
  await p.click("report-btn");
  out.report = main.scrollTop;
  main.scrollTop = 30;
  await p.poll(ended);
  out.polled = main.scrollTop;
""")
    assert out["at_end"] == 200 and out["looking_at_picture"] == 500 and out["reading_above"] == 50
    assert out["talk"] == 0 and out["report"] == 640 and out["polled"] == 30


def test_a_late_reply_does_not_take_the_keyboard_from_what_the_person_is_doing(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const moved = async (first, press, after, typed) => {
    const p = await open(first, { socket: true });
    p.server.hold = true;
    p.server.fail = after.fail || null;
    await press(p);
    p.$("message-input").focus();
    await p.key("w");
    await p.type(typed);
    await p.release();
    if (after.run) await p.poll(after.run);
    return [p.focused(), p.$("message-input").value];
  };
  const pressed = (words) => async (p) => { await p.click(p.button(words)); };
  const control = async (p) => { await p.click("control-btn"); };
  out.failed_no = await moved(asks(), pressed("No"), { fail: [409, { detail: "No." }] }, "wait");
  out.failed_yes = await moved(asks(), pressed("Yes"), { fail: [500, {}] }, "wait");
  const mine = run({ in_takeover: true });
  out.handback = await moved(mine, control, { run: run() }, "buy milk");
  out.takeover = await moved(run({ live_view: true }), control, { run: run({ live_view: true, in_takeover: true }) },
    "my secret");
  // Control taken somewhere else, while words are being typed.
  const e = await open(run({ live_view: true }), { socket: true });
  e.sockets[0].onmessage({ data: {} });                  // a live picture to drive
  e.$("message-input").focus();
  await e.type("use t");
  await e.poll(run({ live_view: true, in_takeover: true }));
  out.elsewhere = [e.$("control-btn").textContent, e.focused()];
  // Left alone, the keyboard still goes back to the button that was refused, and to the live view on Take over.
  const a = await open(asks());
  a.server.fail = [409, { detail: "No." }];
  await a.click(a.button("Yes"));
  out.alone = a.doc.activeElement.textContent;
  const t = await open(run({ live_view: true }), { socket: true });
  t.sockets[0].onmessage({ data: {} });
  t.server.hold = true;
  await t.click("control-btn");
  await t.release();
  await t.poll(run({ live_view: true, in_takeover: true }));
  out.taken = t.focused();
""")
    for how in ("failed_no", "failed_yes", "handback", "takeover"):
        assert out[how][0] == "message-input" and out[how][1], how
    assert out["elsewhere"] == ["Hand back", "message-input"]
    assert out["alone"] == "Yes" and out["taken"] == "live-keys"


def test_the_keyboard_is_never_left_behind_a_dialog_or_nowhere(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const driving = run({ in_takeover: true, live_view: true });
  const p = await open(driving, { socket: true });
  await p.click("expand");
  p.$("live-keys").focus();
  await p.poll(over());
  out.ended = [p.$("large").open, p.focused()];
  // "Show the last picture" from inside the larger picture: the step it came from is behind the dialog.
  const q = await open(run());
  await q.click(q.all(q.$("steps")).find((n) => n.className === "step-button"));
  await q.click("expand");
  await q.click("live-back");
  out.back = [q.$("large").open, q.focused()];
  const s = await open(asks({ kind: "question", reason: "Which?" }));
  s.button("Skip").focus();
  await s.poll(run({ in_takeover: true }));
  out.taken_elsewhere = s.focused();
""")
    assert out["ended"] == [True, "large-state"]
    assert out["back"] == [True, "large-close"]
    assert out["taken_elsewhere"] == "message-input"


def test_a_message_sent_before_the_first_answer_is_not_reported_as_failed(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const p = page(ROOM);
  p.server.slowRun = true;
  await p.open(run());
  await p.type("hello");
  await p.send();
  out.sent = [p.server.posts, p.shown("message-note"), p.$("message-input").value];
""")
    assert out["sent"] == [[["r1/message", {"note": "hello"}]], "Sent. Operon will read it on its next step.", ""]


def test_a_live_view_that_loses_the_keyboard_leaves_it_where_no_key_does_anything(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const driving = run({ in_takeover: true, live_view: true });
  const lost = async (next, large) => {
    const p = await open(driving, { socket: true });
    if (large) await p.click("expand");
    p.$("live-keys").focus();
    await p.poll(next);
    return [p.focused(), p.doc.activeElement.tabIndex];
  };
  out.handed = [await lost(run({ live_view: true })), await lost(run({ live_view: true }), true)];
  out.blind = [await lost(run({ in_takeover: true })), await lost(run({ in_takeover: true }), true)];
  out.ended = [await lost(over()), await lost(over(), true)];
""")
    for how in ("handed", "blind", "ended"):
        assert out[how] == [["screen-title", -1], ["large-state", -1]], how


def test_only_the_backdrop_or_close_closes_the_larger_picture(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const p = await open(run({ in_takeover: true }));
  await p.click("expand");
  p.$("large").rect = { left: 16, top: 16, right: 1350, bottom: 684 };
  out.stays = [["large-how", {}], ["large-state", {}], ["large-body", {}], ["large", { clientX: 20, clientY: 300 }]]
    .map(([id, at]) => { p.fire(p.$(id), "click", at); return p.$("large").open; });
  p.fire(p.$("large"), "click", { clientX: 4, clientY: 300 });
  out.backdrop = p.$("large").open;
""")
    assert out["stays"] == [True] * 4 and out["backdrop"] is False


def test_the_notes_under_the_box_stay_as_long_as_they_are_true(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const p = await open(run());
  await p.type("abc");
  await p.poll(asks());
  await p.send();                                        // refused: the words were typed for something else
  const note = () => p.shown("message-note");
  out.held = [note()];
  await p.poll(asks());
  out.held.push(note());
  await p.type("");
  out.held.push(note());
  const q = await open(run());
  await q.type("abc");
  await q.send();
  out.sent = [q.shown("message-note")];
  await q.poll(run());
  out.sent.push(q.shown("message-note"));
  await q.poll(run({ step_count: 3, recent_steps: steps(3) }));
  out.sent.push(q.shown("message-note"));
  const c = await open(run());
  await c.type("abc");
  await c.send();
  await c.poll(asks());
  out.card = c.shown("message-note");
""")
    held = "This changed while you were typing. Press Send again to send it as your answer."
    assert out["held"][0] == out["held"][1] != "" and out["held"][2] == "", held
    assert out["sent"][0] == out["sent"][1] != "" and out["sent"][2] == "" and out["card"] == ""


def test_play_goes_on_when_a_picture_is_withheld_on_its_way(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const ended = over({ done: false });
  const p = page(ROOM);
  p.server.holdShots = true;                             // every picture is still on its way
  await p.open(ended);
  await p.click("replay-btn");
  await p.click("replay-next");                          // step 2: its picture is on the way
  await p.click("replay-play");
  const withheld = over({ done: false, recent_steps: [step(1), step(2, { screenshot_url: null })] });
  await p.poll(withheld);
  await p.settle();
  out.waits = p.timers().filter((ms) => ms === 1500).length;
""")
    assert out["waits"] == 1
