"""KAN-625: the Gemini model of one task, picked in the Run room.

Runs the page's own source in Node with a fake api and a fake DOM: no browser, no server.
"""

import json
import re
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
  + between("  function ApiError", "  function detailText")
  + between("  // ---- settings kept", "  // ---- routing")
  + between("  function setPill(", "  // ---- task list")
  + between("  // ---- task list ----", "  // ---- runs a restart interrupted")
  + between("  // ---- runs a restart interrupted", "  // ---- files or a folder")
  + between("  function renderGiven()", "  function addFiles()")
  + between("  // ---- what the server does when a task says nothing", "  // ---- run page")
  + between("  function pillFor(", "  // ---- step log")
  + between("  // ---- the message box", "  function stopRun()")
  + between("  // A new run that is told what the ended one did", "  // ---- finished run")
  + between("  // ---- finished run", "  function loadReportOnce(")
  + between("    Array.prototype.forEach.call(document.querySelectorAll('input[name=\"env\"]')", "    $(\"stop-run\")");

const doc = { activeElement: null };
function el(tag, cls, text) {
  let own = text === undefined || text === null ? "" : String(text);
  const attrs = {};
  return {
    tag, className: cls || "", children: [], on: {}, dataset: {}, value: "", disabled: false, hidden: false,
    checked: false, href: "",
    appendChild(c) { this.children.push(c); return c; },
    setAttribute(k, v) { attrs[k] = v; }, getAttribute(k) { return attrs[k]; }, removeAttribute(k) { delete attrs[k]; },
    addEventListener(n, fn) { this.on[n] = fn; }, focus() {}, contains: () => false,
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    get firstChild() { return this.children[0] || null; },
    get textContent() { return own + this.children.map((c) => c.textContent).join(""); },
    set textContent(v) { own = String(v); this.children = []; },
  };
}
const all = (n) => n.children.flatMap((c) => [c, ...all(c)]);
const ids = {};
const $ = (id) => ids[id] || (ids[id] = el("div"));
$("options").hidden = true;
const radios = {};
["browser", "desktop"].forEach((v) => { radios[v] = Object.assign(el("input"), { value: v, checked: v === "browser" }); });
doc.querySelector = (sel) => sel.includes(":checked") ? (radios.desktop.checked ? radios.desktop : radios.browser)
  : radios[sel.includes("desktop") ? "desktop" : "browser"];
doc.querySelectorAll = (sel) => sel.includes("env") ? [radios.browser, radios.desktop] : [];
const store = {};
let posts = [], reply, defaults;
const ctx = {
  $, el, document: doc, window: {}, JSON, Object, String, Number, Math, Promise, Array, encodeURIComponent,
  localStorage: { getItem: (k) => store[k] || null, setItem: (k, v) => { store[k] = v; } },
  SETTINGS_NAME: "s", getKey: () => "k", stepLog: null, lastRun: null, currentRunId: null,
  given: { on: false, files: [], folder: null }, control: {}, planned: null,
  navigate: (to) => { if (to === "/app") ctx.showHome(); }, loadTaskFiles() {},
  api(path, opts) {
    if (path === "/app/api/defaults") return Promise.resolve(defaults);
    if (opts && opts.method === "POST") { posts.push(opts.body); return reply(); }
    return Promise.resolve({ runs: [], schedules: [] });
  },
};
vm.createContext(ctx);
vm.runInContext(code, ctx);
// The one-answer guard reaches for the card's buttons: an element a stand-in page lacks holds none.
{ const real = ctx.$; ctx.$ = (id) => { const n = real(id) || {}; if (!n.querySelectorAll) n.querySelectorAll = () => []; return n; }; }
if (!ctx.isWide) ctx.isWide = () => true;
if (!ctx.scroller) ctx.scroller = () => ctx.$("talk");
for (const [name, stand_in] of Object.entries({ setComposer() {}, document: {}, lastRun: null })) if (!(name in ctx)) ctx[name] = stand_in;
const tick = () => new Promise((r) => setImmediate(r));
const ok = () => Promise.resolve({ run_id: "r9", next_at: "2999-01-04T08:00" });
reply = ok;
const opt = (id, name, input, output, def) => ({ id, name, input_usd: input, output_usd: output, default: !!def });
const lite = opt("lite", "Lite", 0.1, 0.4), flash = opt("flash", "Flash", 0.75, 3.75), odd = opt("odd", "Odd", null, null);
const big = opt("big", "Big", 2, 12);
const choice = (def, list) => ({ default: def, options: list.map((o) => Object.assign({}, o, { default: o.id === def })) });
const BOTH = { browser: choice("lite", [lite, flash, odd]), desktop: choice("big", [big, flash]) };
const load = async (model_choice) => {
  defaults = { permission_mode: "risky", desktop: "live", models: { browser: "lite", desktop: "big" }, model_choice };
  ctx.loadDefaults();
  await tick(); await tick();
};
const fire = (id, value) => { $(id).value = value; $(id).on.change(); };
const env = (value) => {
  radios.browser.checked = value === "browser";
  radios.desktop.checked = value === "desktop";
  radios[value].on.change();
};
const select = (id) => ({ value: $(id).value, options: $(id).children.map((o) => [o.value, o.textContent]) });
const button = () => { ctx.setOptions(false); return $("options-btn").textContent; };
const sent = async (how) => {
  posts = [];
  $("task-input").value = "do it";
  how();
  await tick(); await tick();
  return posts.map((p) => JSON.stringify(p));
};
const start = () => sent(() => ctx.sendTask({ preventDefault() {} }));
const later = () => sent(() => { $("schedule-at").value = "2999-01-04T08:00"; ctx.scheduleTask("do it"); });

(async () => {
  const out = {};
  ctx.settings = ctx.loadSettings();
  await load(BOTH);
  out.first = [$("model-opt").hidden, select("model-select"), button()];
  out.untouched = [await start(), await later()];

  // One task only, by start and by schedule.
  fire("model-select", "flash");
  out.picked_button = button();
  const node = $("model-select").children[0];
  await load(BOTH);
  out.kept_on_refresh = [$("model-select").children[0] === node, $("model-select").value];
  env("desktop");
  out.switched = [select("model-select").value, select("model-select").options.map((o) => o[0])];
  env("browser");
  out.started = [await start(), $("model-select").value, await start()];
  fire("model-select", "odd");
  out.scheduled = [await later(), $("model-select").value];
  fire("model-select", "flash");
  reply = () => Promise.reject({ status: 409, detail: "busy" });
  await start();
  out.after_refusal = $("model-select").value;
  reply = ok;
  ctx.showHome();
  await tick(); await tick();
  out.opened_anew = $("model-select").value;
  // A pick another environment does not offer is left out there.
  fire("model-select", "odd");
  env("desktop");
  out.not_there = [$("model-select").value, await start()];
  env("browser");

  // The usual model.
  out.settings_first = [$("set-model-group").hidden, $("model-group").hidden, select("set-model"),
    $("set-model-hint").textContent, $("set-model-gone").hidden];
  fire("set-model", "flash");
  out.saved = [JSON.parse(store.s).model, ctx.loadSettings().model, $("model-select").value, button()];
  out.usual_sent = await start();
  env("desktop");
  out.usual_desktop = await start();
  env("browser");
  fire("set-model", "big");
  out.usual_elsewhere = [$("model-select").value, await start()];
  ctx.settings.model = "old-one";
  await load(BOTH);
  out.stale = [$("set-model").value, $("set-model-gone").hidden, $("set-model-gone").textContent,
    $("model-select").value, await start()];
  ctx.settings.model = "";

  // Claude or GPT, or not known: nothing to pick and nothing sent.
  fire("set-model", "flash");
  await load({ browser: null, desktop: null });
  out.none = [$("model-opt").hidden, $("set-model-group").hidden, $("model-group").hidden, $("model-line").textContent,
    await start()];
  await load(undefined);
  out.unknown = [$("model-opt").hidden, $("set-model-group").hidden, await start(), await later()];
  ctx.settings.model = "";
  out.unknown_unset = [await start(), await later()];
  // A pick from "Run again" while the choices are not in is sent too.
  ctx.lastRun = { run_id: "r1", intent: "Find it", environment: "browser", done: true,
    model: { id: "odd", name: "Odd", offered: true } };
  $("task-input").value = "";
  ctx.runAgain();
  await tick(); await tick();
  out.unknown_again = await start();
  await load(BOTH);
  const same = { browser: choice("lite", [lite, flash]), desktop: choice("lite", [lite]) };
  await load(same);
  out.same_default = select("set-model").options[0];
  await load({ browser: BOTH.browser, desktop: null });
  out.mixed = [$("set-model-group").hidden, $("model-group").hidden, $("model-line").textContent,
    $("set-model-hint").textContent];
  ctx.settings.model = "";
  await load(BOTH);

  // Follow-up: nothing sent, except when the earlier task's model is no longer offered.
  const ended = (model) => ({ run_id: "r1", intent: "Find it", environment: "browser", done: true, state: "finished",
    state_label: "Finished", step_count: 2, recent_steps: [], model });
  const open = (model) => { ctx.currentRunId = "r1"; ctx.lastRun = ended(model); vm.runInContext('followModel = ""', ctx);
    ctx.setComposer(ctx.lastRun); };
  const follow = async () => { posts = []; ctx.startFollowUp("again"); await tick(); await tick();
    return posts.map((p) => p.model === undefined ? "none" : p.model); };
  open({ id: "flash", name: "Flash", offered: true });
  out.follow_offered = [$("follow-model-row").hidden, await follow()];
  open(null);
  out.follow_unknown = [$("follow-model-row").hidden, await follow()];
  ctx.settings.model = "flash";
  open({ id: "gone", name: "Gone <b>", offered: false });
  out.follow_gone = [$("follow-model-row").hidden, $("follow-model-note").textContent, select("follow-model").value,
    await follow()];
  fire("follow-model", "lite");
  ctx.setComposer(ctx.lastRun);
  out.follow_default = [$("follow-model").value, await follow()];
  ctx.settings.model = "";

  // Run again.
  const again = async (model) => { ctx.lastRun = ended(model); $("task-input").value = ""; ctx.runAgain();
    await tick(); await tick(); };
  const note = () => $("again-note").textContent;
  await again({ id: "flash", name: "Flash", offered: true });
  out.again = [$("model-select").value, note(), await start()];
  await again({ id: "flash", name: "Flash", offered: true });
  fire("model-select", "odd");
  out.again_changed = note();
  ctx.dropAgain();
  out.again_dropped_own = $("model-select").value;
  await again({ id: "flash", name: "Flash", offered: true });
  ctx.dropAgain();
  out.again_dropped = $("model-select").value;
  await again({ id: "lite", name: "Lite", offered: true });
  out.again_default = [$("model-select").value, await start()];
  await again({ id: "gone", name: "Gone", offered: false });
  out.again_gone = [$("model-select").value, note()];
  await again(null);
  out.again_none = [$("model-select").value, note()];
  ctx.clearAgain();

  // KAN-624: the note that the dollar limit may not stop the task.
  const limit = () => [$("run-limit-note").hidden, $("run-limit-note").textContent];
  const noted = Object.assign(ended(null), { done: false, state: "working", limit_note: "No price for <b>." });
  ctx.renderHeader(noted);
  out.limit_shown = limit();
  ctx.renderHeader(Object.assign({}, noted, { limit_note: null }));
  out.limit_gone = limit();
  ctx.renderHeader(noted);
  ctx.setHeaderForHome();
  out.limit_home = $("run-limit-note").hidden;

  // The task's page and the report name it once; textContent only.
  ctx.stepLog = null;
  const working = (model) => Object.assign(ended(model), { done: false, state: "working", state_label: "Working" });
  ctx.renderHeader(working({ id: "flash", name: "<img>", offered: true }));
  out.header = [$("run-model").hidden, $("run-model").textContent, $("headline-text").textContent, $("run-live").textContent];
  ctx.renderHeader(ended({ id: "flash", name: "Flash", offered: true }));
  out.header_ended = $("run-model").hidden; // once over, the report names it
  ctx.renderHeader(working(null));
  out.header_none = [$("run-model").hidden, $("run-model").textContent];
  const report = (model) => { ctx.currentRunId = "r1"; ctx.renderFinish({ run_id: "r1", state: "finished", model,
    summary_card: {} }); return all($("report")).filter((n) => n.tag === "h2" && n.textContent === "Model")
    .length + "|" + $("report").textContent; };
  out.report = [report({ id: "flash", name: "Flash", offered: true }), report(null)];

  // The scheduled list names a model only where a schedule has one.
  const item = (id, model) => ({ id, intent: id, next_at: "2999-01-04T08:00", model, environment: "browser" });
  ctx.items = [item("a", "flash"), item("b", null), item("c", "gone")];
  vm.runInContext("planned.list = items", ctx);
  ctx.renderSchedules();
  out.schedules = $("scheduled-list").children.map((li) => li.children[1].textContent);
  // KAN-626: companies, a company with no key, and a model that works from the screen only.
  const by = (o, company, extra) => Object.assign({}, o, { company, available: true, screen_only: false }, extra);
  const addGpt = "To use GPT, add its key, then restart Operon.";
  const sonnet = by(opt("sonnet", "Sonnet", 2, 10), "Anthropic", { screen_only: true });
  const haiku = by(Object.assign(opt("haiku", "Haiku", 0.1, 0.5), { long: { above: 100000, input_usd: 0.5,
    output_usd: 2.5 } }), "Anthropic", { screen_only: true });
  const luna = by(opt("luna", "Luna", 0.1, 0.5), "OpenAI", { available: false, screen_only: true, add_key: addGpt });
  const g = by(lite, "Google"), add = "To use GPT, add its key, then restart Operon.";
  const many = () => ({ default: "lite", add_key: add,
    options: choice("lite", [g, sonnet, haiku, luna]).options });
  const groups = (id) => $(id).children.map((n) => n.tag !== "optgroup" ? n.value
    : [n.label, n.children.map((o) => [o.value, o.disabled])]);
  const line = () => [$("model-note").hidden, $("model-note").textContent];
  ctx.settings.model = "";
  ctx.showHome();
  await load({ browser: many(), desktop: null });
  out.grouped = [groups("model-select"), line(), groups("set-model")];
  out.long_price = $("model-select").children[1].children[1].textContent;
  out.settings_add = [$("set-model-add").hidden, $("set-model-add").textContent];
  fire("model-select", "sonnet");
  out.screen_only = line();
  ctx.given.files = [{ file: { name: "a.txt" } }];
  ctx.renderOptions();
  const refused = async (how) => [await how(), $("home-error").hidden, $("home-error").textContent];
  out.with_files = [line(), await refused(start)];
  ctx.given.files = [];
  ctx.given.folder = { path: "/x" };
  out.with_folder = await refused(start);
  ctx.given.folder = null;
  fire("model-select", "luna"); // greyed out: a person cannot pick it, and it is never sent
  out.no_key_pick = [await start(), $("home-error").hidden];
  ctx.settings.model = "luna";
  ctx.showHome();
  await tick(); await tick();
  await load({ browser: many(), desktop: null });
  out.saved_without_key = [$("model-select").value, $("set-model").value, $("set-model-gone").textContent, await start()];
  ctx.settings.model = "";
  // The default's own company has no key: nothing starts and nothing is scheduled.
  const none = () => ({ default: "lite", add_key: add,
    options: [Object.assign({}, g, { available: false, default: true, add_key: "To use Gemini, add its key." }), sonnet] });
  await load({ browser: none(), desktop: null });
  out.default_without_key = [await refused(start), await refused(later)];
  out.default_note = line();
  // The follow-up picker: a how-to only for the model shown there.
  const followNote = () => $("follow-model-note").textContent;
  await load({ browser: many(), desktop: null });
  open({ id: "luna", name: "Luna", offered: false, add_key: addGpt });
  const usable = followNote();
  await load({ browser: none(), desktop: null });
  open({ id: "luna", name: "Luna", offered: false, add_key: addGpt });
  out.follow_no_key = [usable, followNote()];
  // A saved model that cannot be used is explained at the task box, in the words Settings uses.
  ctx.clearAgain();
  const shown = async (model) => { ctx.settings.model = model; ctx.showHome(); await tick(); await tick();
    await load({ browser: many(), desktop: null }); return [$("model-select").value, line()]; };
  out.home_no_key = [await shown("luna"), $("set-model-gone").textContent];
  fire("model-select", "sonnet");
  out.home_picked_another = line();
  out.home_removed = await shown("old-one");
  out.home_usable = await shown("sonnet");
  await shown("luna");
  ctx.lastRun = ended({ id: "luna", name: "Luna", offered: false, add_key: addGpt });
  $("task-input").value = "";
  ctx.runAgain();
  await tick(); await tick();
  ctx.renderOptions();
  out.again_same_model = [line(), $("again-note").textContent];
  // The saved model is the default itself and has no key: nothing else is used instead, so nothing says so.
  ctx.clearAgain();
  ctx.settings.model = "luna";
  ctx.showHome();
  await load({ browser: { default: "luna", add_key: add, options: choice("luna", [g, luna]).options }, desktop: null });
  out.saved_default_no_key = [$("model-select").value, line(), $("set-model-gone").textContent];
  // The saved model is the desktop's own default, offered nowhere else: a browser task says it is passed over.
  ctx.settings.model = "big";
  ctx.showHome();
  await load(BOTH);
  const inBrowser = [$("model-select").value, line()];
  env("desktop");
  out.saved_for_desktop_only = [inBrowser, [$("model-select").value, line()]];
  env("browser");
  console.log(JSON.stringify(out));
})();
"""


@pytest.fixture(scope="module")
def out(tmp_path_factory: pytest.TempPathFactory) -> dict:
    if shutil.which("node") is None:
        pytest.skip("needs node")
    driver = tmp_path_factory.mktemp("model") / "model.js"
    driver.write_text(DRIVER, encoding="utf-8")
    done = subprocess.run(["node", str(driver), str(ROOM / "runroom.js")], capture_output=True, text=True,
                          encoding="utf-8", check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _models(bodies: list[str]) -> list[str | None]:
    return [json.loads(body).get("model") for body in bodies]


def test_options_offers_the_models_with_their_prices(out: dict) -> None:
    hidden, box, button = out["first"]
    assert hidden is False and box["value"] == "lite" and button == "Options"
    assert box["options"] == [
        ["lite", "Lite, $0.10 in and $0.40 out per million tokens, default"],
        ["flash", "Flash, $0.75 in and $3.75 out per million tokens"],
        ["odd", "Odd, price not known"],
    ]


def test_an_untouched_start_sends_the_default_the_page_shows_and_a_schedule_does_not(out: dict) -> None:
    # Named, so a server restarted with another default cannot run it on a model the person was not shown.
    start, later = out["untouched"]
    assert start == ['{"intent":"do it","environment":"browser","max_steps":25,"model":"lite"}']
    assert later == ['{"intent":"do it","environment":"browser","max_steps":25,"at":"2999-01-04T08:00",'
                     '"repeat":"once"}']


def test_a_pick_is_for_one_task(out: dict) -> None:
    assert out["picked_button"] == "Options"  # the pick shows in the list beside the arrow, not twice
    assert out["kept_on_refresh"] == [True, "flash"]  # not rebuilt
    assert out["switched"] == ["flash", ["big", "flash"]]  # offered there too: kept
    first, shown, second = out["started"]
    assert _models(first) == ["flash"] and shown == "lite" and _models(second) == ["lite"]
    scheduled, shown = out["scheduled"]
    assert _models(scheduled) == ["odd"] and shown == "lite"
    assert out["after_refusal"] == "flash" and out["opened_anew"] == "lite"
    assert out["not_there"][0] == "big" and _models(out["not_there"][1]) == ["big"]


def test_the_usual_model_is_saved_and_a_gone_one_is_never_sent(out: dict) -> None:
    group, fixed, box, hint, gone = out["settings_first"]
    assert (group, fixed, gone) == (False, True, True) and hint == "Used for every new task on this device."
    assert box["value"] == "" and box["options"][0] == ["", "Default (Lite in a browser, Big on a desktop)"]
    assert [value for value, _ in box["options"][1:]] == ["lite", "flash", "odd", "big"]
    assert out["saved"] == ["flash", "flash", "flash", "Options"]
    assert _models(out["usual_sent"]) == ["flash"] and _models(out["usual_desktop"]) == ["flash"]
    assert out["usual_elsewhere"][0] == "lite" and _models(out["usual_elsewhere"][1]) == ["lite"]
    value, hidden, words, shown, bodies = out["stale"]
    assert (value, hidden, shown) == ("", False, "lite") and _models(bodies) == ["lite"]
    assert words == "old-one is no longer offered, so the default is used."


def test_without_a_choice_nothing_is_offered_or_sent(out: dict) -> None:
    picker, group, fixed, line, bodies = out["none"]
    assert (picker, group, fixed) == (True, True, False) and _models(bodies) == [None]
    assert line == "In a browser: lite\nOn a desktop: big"
    assert out["unknown"][:2] == [True, True]
    assert out["mixed"] == [False, False, "On a desktop: big", "Used for every new browser task on this device."]


def test_before_the_choices_are_read_the_saved_or_picked_model_is_still_sent(out: dict) -> None:
    assert _models(out["unknown"][2]) == ["flash"] and _models(out["unknown"][3]) == ["flash"]
    assert [_models(bodies) for bodies in out["unknown_unset"]] == [[None], [None]]
    assert _models(out["unknown_again"]) == ["odd"]


def test_the_default_choice_in_settings_shows_its_price_when_there_is_one_default(out: dict) -> None:
    assert out["same_default"] == ["", "Default (Lite), $0.10 in and $0.40 out per million tokens"]


def test_a_follow_up_names_a_model_only_when_the_earlier_one_is_gone(out: dict) -> None:
    assert out["follow_offered"] == [True, ["none"]] and out["follow_unknown"] == [True, ["none"]]
    assert out["follow_gone"] == [
        False, "Gone <b> is no longer offered. Pick a model for this follow-up.", "flash", ["flash"]]
    assert out["follow_default"] == ["lite", ["lite"]]  # said, also when it is the default


def test_run_again_fills_the_model_of_that_task(out: dict) -> None:
    value, note, bodies = out["again"]
    assert value == "flash" and "model" not in note.lower() and _models(bodies) == ["flash"]
    assert "The model was Flash; it is now Odd." in out["again_changed"]
    assert out["again_dropped_own"] == "odd" and out["again_dropped"] == "lite"
    assert out["again_default"][0] == "lite" and _models(out["again_default"][1]) == ["lite"]
    value, note = out["again_gone"]
    assert value == "lite" and "This task used Gone, which is no longer offered. Pick a model in Options." in note
    assert out["again_none"][0] == "lite" and "model" not in out["again_none"][1].lower()


def test_the_task_page_the_report_and_the_schedules_name_the_model(out: dict) -> None:
    assert out["header"][:2] == [False, "<img>"] and "<img>" not in out["header"][2] + out["header"][3]
    assert out["header_ended"] is True
    assert out["header_none"] == [True, ""]
    named, unnamed = out["report"]
    assert named.startswith("1|") and "ModelFlash" in named
    assert unnamed.startswith("0|")
    assert [line.split(" \u00b7 ")[1:] for line in out["schedules"]] == [["Model: Flash"], [], ["Model: gone"]]


def test_the_task_page_says_when_the_dollar_limit_may_not_stop_it(out: dict) -> None:
    assert out["limit_shown"] == [False, "No price for <b>."]
    assert out["limit_gone"] == [True, ""] and out["limit_home"] is True


def test_every_model_box_has_a_label_and_the_task_page_line_is_not_announced() -> None:
    html = (ROOM / "index.html").read_text(encoding="utf-8")
    for box in ("model-select", "set-model", "follow-model"):
        assert f'<label for="{box}"' in html and f'<select id="{box}"' in html
    line = re.search(r'<p id="run-model".*</p>', html).group(0)
    assert "aria-live" not in line


def test_the_picker_groups_by_company_and_greys_out_one_without_a_key(out: dict) -> None:
    box, line, settings = out["grouped"]
    groups = [["Google", [["lite", False]]], ["Anthropic", [["sonnet", False], ["haiku", False]]],
              ["OpenAI (no key saved, see Settings)", [["luna", True]]]]
    assert box == groups and settings == ["", *groups]
    assert line == [True, ""]  # nothing on the home page about a company the shown model is not from
    assert out["settings_add"] == [False, "To use GPT, add its key, then restart Operon."]
    assert out["long_price"] == ("Haiku, $0.10 in and $0.50 out per million tokens, "
                                 "$0.50 and $2.50 above 100,000 tokens")


def test_a_screen_only_model_says_so_and_does_not_start_with_files(out: dict) -> None:
    assert out["screen_only"] == [False, "Sonnet works from the screen only."]
    words = "Sonnet works from the screen only, so it cannot use attached files or a folder. Remove them or pick a Gemini model."
    line, (sent, hidden, error) = out["with_files"]
    assert line[1].startswith(words) and sent == [] and hidden is False and error == words
    assert out["with_folder"] == [[], False, words]


def test_a_model_without_a_key_is_never_sent(out: dict) -> None:
    # A select's value can be set by script to a greyed-out option; the page then falls back to the default.
    assert _models(out["no_key_pick"][0]) == ["lite"]
    value, usual, gone, sent = out["saved_without_key"]
    assert (value, usual, gone) == ("lite", "", "Luna has no key saved, so the default is used.")
    assert _models(sent) == ["lite"]
    for sent, hidden, error in out["default_without_key"]:
        assert sent == [] and hidden is False and error == "Lite has no key saved, so this task cannot start."
    assert out["default_note"] == [False, "To use Gemini, add its key."]
    asked = "Luna has no key saved. Pick a model for this follow-up."
    assert out["follow_no_key"] == [asked, asked + " To use Gemini, add its key."]


def test_the_task_box_says_why_the_saved_model_is_not_the_one_shown(out: dict) -> None:
    (value, line), settings = out["home_no_key"]
    assert value == "lite" and line == [False, "Luna has no key saved, so the default is used."] and settings == line[1]
    assert out["home_picked_another"] == [False, "Sonnet works from the screen only."]
    assert out["home_removed"] == ["lite", [False, "old-one is no longer offered, so the default is used."]]
    assert out["home_usable"] == ["sonnet", [False, "Sonnet works from the screen only."]]
    line, again = out["again_same_model"]
    assert line == [True, ""] and "This task used Luna, which has no key saved." in again


def test_a_saved_default_without_a_key_is_not_said_to_be_replaced(out: dict) -> None:
    value, line, settings = out["saved_default_no_key"]
    assert value == "luna" and settings == "Luna has no key saved."
    assert line == [False, "Luna has no key saved. To use GPT, add its key, then restart Operon."]


def test_a_saved_model_the_other_kind_of_task_has_is_said_to_be_passed_over(out: dict) -> None:
    browser, desktop = out["saved_for_desktop_only"]
    assert browser == ["lite", [False, "Big is not offered for browser tasks, so the default is used."]]
    assert desktop == ["big", [True, ""]]
