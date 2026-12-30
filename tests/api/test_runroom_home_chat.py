"""KAN-628: Home and the task list in the chat look. The whole page script, run in Node on a stand-in page: no
browser, no server."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOM = Path(__file__).resolve().parents[2] / "src" / "operon" / "api" / "runroom"
PAGE = Path(__file__).with_name("runroom_page.js")

START = r"""
const page = require(process.argv[2]);
const ROOM = process.argv[3];
// Local times, in the zone the test sets. 30 December 2026 is a Wednesday.
const at = (y, m, d, h, min) => new Date(y, m - 1, d, h || 0, min || 0).getTime();
const clock = { now: at(2026, 12, 30, 23, 50) };
const row = (id, state, when, more) => Object.assign({ run_id: id, intent: "task " + id, state, step_count: 2,
  over: state !== "working" && state !== "needs_you", updated_at: when === null ? undefined : when / 1000,
  state_label: { working: "Working", needs_you: "Needs you", finished: "Finished" }[state] }, more);
const MODELS = { default: "lite", options: [{ id: "lite", name: "Lite", input_usd: 0.1, output_usd: 0.4 },
  { id: "flash", name: "Flash", input_usd: 0.75, output_usd: 3.75 }] };
(async () => {
  const out = {};
  const home = async (options, setup) => {
    const p = page(ROOM, Object.assign({ path: "/app", clock }, options));
    p.server.taskFiles = { on: true, max_files: 10, max_bytes: 1000 };
    if (setup) setup(p.server);
    await p.open(null);
    return p;
  };
  const list = (p) => p.$("recent").children.map((n) => (n.tag === "a" ? n.href.split("/").pop() : n.textContent));
  const files = async (p, names) => {
    p.$("file-input").files = names.map((name) => ({ name, size: 1 }));
    p.fire(p.$("file-input"), "change");
    await p.settle();
  };
  const chips = (p) => (p.$("file-chips").hidden ? [] : p.$("file-chips").children.map((c) => c.children[0].textContent));
  const menu = (p) => [!p.$("add-menu").hidden, p.$("add-btn").getAttribute("aria-expanded"), p.focused()];
"""


def _play(tmp_path: Path, script: str, zone: str = "Pacific/Auckland") -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    driver = tmp_path / "driver.js"
    driver.write_text(START + script + "\n  console.log(JSON.stringify(out));\n})();\n", encoding="utf-8")
    done = subprocess.run([node, str(driver), str(PAGE), str(ROOM)], capture_output=True, text=True, timeout=60,
                          encoding="utf-8", check=False, env={**os.environ, "TZ": zone})
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


# A zone far ahead of UTC, one far behind it, and one whose clocks change: the day is the computer's own.
@pytest.mark.parametrize("zone", ["Pacific/Auckland", "America/Los_Angeles", "Europe/London"])
def test_the_list_is_grouped_by_the_day_each_task_was_last_touched(tmp_path: Path, zone: str) -> None:
    out = _play(tmp_path, r"""
  const p = await home({}, (server) => { server.others = [
    row("a", "finished", at(2026, 12, 30, 23, 40)), row("b", "finished", at(2026, 12, 30, 0, 5)),
    row("c", "finished", at(2026, 12, 29, 23, 55)), row("d", "finished", at(2026, 12, 29, 0, 5)),
    row("e", "finished", at(2026, 12, 26, 12)), row("f", "finished", at(2026, 12, 24, 0, 5)),
    row("g", "finished", at(2026, 12, 23, 23, 55)), row("h", "finished", at(2026, 1, 2, 12)),
    row("i", "finished", at(2025, 12, 31, 12))]; });
  out.list = list(p);
  out.headings = p.$("recent").children.filter((n) => n.tag === "h2").length;
""", zone)
    assert out["list"] == ["Today", "a", "b", "Yesterday", "c", "d", "Saturday", "e", "Thursday", "f",
                           "23 December", "g", "2 January", "h", "31 December 2025", "i"]
    assert out["headings"] == 7  # real headings, so a screen reader can move by them


def test_the_groups_turn_over_at_midnight_with_no_new_run(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const p = await home({}, (server) => { server.others = [row("a", "finished", at(2026, 12, 30, 23, 40)),
    row("b", "finished", at(2026, 12, 29, 12))]; });
  out.before = list(p);
  p.$("recent").children[3].focus();
  p.$("recent").scrollTop = 40;
  const node = p.$("recent").children[1];
  await p.tick();
  out.kept = [p.$("recent").children[1] === node];     // nothing changed: nothing is redrawn
  clock.now = at(2026, 12, 31, 0, 10);
  await p.tick();
  out.after = list(p);
  out.focus = [p.doc.activeElement.href, p.$("recent").scrollTop];
""")
    assert out["before"] == ["Today", "a", "Yesterday", "b"] and out["kept"] == [True]
    assert out["after"] == ["Yesterday", "a", "Tuesday", "b"]
    assert out["focus"] == ["/app/runs/b", 40]


def test_a_row_shows_one_word_and_says_its_whole_state_in_its_title_and_name(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const p = await home({}, (server) => { server.others = [row("a", "working", null), row("b", "needs_you", null),
    row("c", "finished", null, { cost_usd: 0.5 })]; });
  out.rows = p.$("recent").children.map((a) => [a.title, a.children.map((n) =>
    [n.className, n.textContent, n.getAttribute("aria-hidden")])]);
  out.bar = p.$("waiting");
  out.count = [p.shown("waiting-count"), p.$("history-btn").getAttribute("aria-label")];
  out.title = [p.$("history-btn").getAttribute("title")];
  p.server.others = [];
  await p.tick();
  out.title.push(p.$("history-btn").getAttribute("title"));
""")
    dot = " \u00b7 "
    assert [title for title, _ in out["rows"]] == [
        "Working" + dot + "step 2", "Needs you", "Finished" + dot + "2 steps" + dot + "$0.50"]
    working, needs, finished = [parts for _, parts in out["rows"]]
    # The line is in the name through a part no eye sees; the word an eye sees is kept out of the name.
    assert working == [["r-intent", "task a", None], ["r-status sr-only", "Working" + dot + "step 2", None],
                       ["r-word work-now", "Working", "true"]]
    assert needs[2] == ["r-word wait", "Needs you", "true"]
    assert [name for name, _, _ in finished] == ["r-intent", "r-status sr-only"]
    assert out["bar"] is None  # the orange bar is gone: the row says it, and the narrow button keeps its count
    assert out["count"] == ["1 needs you", "Task history, 1 task needs you"]
    assert out["title"] == ["Task history, 1 task needs you", "Task history"]  # the tip says what the name says


def test_the_closed_options_button_does_not_repeat_what_the_box_shows(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const p = await home({}, (server) => { server.defaults = { model_choice: { browser: MODELS, desktop: MODELS } }; });
  const button = () => p.$("options-btn").textContent;
  out.model = [p.$("model-opt").hidden, p.$("model-opt").closest("#options"), p.$("model-select").children[0].textContent];
  const model = () => [p.$("model-name").textContent, p.$("model-name").getAttribute("aria-hidden"),
    p.$("model-select").title];
  out.closed = [model()];
  p.$("model-select").value = "flash";
  p.fire(p.$("model-select"), "change");
  out.closed.push(model());
  await files(p, ["a.csv", "b.txt"]);
  out.plain = button();
  out.chips = [chips(p), p.$("file-chips").closest("#options")];
  p.$("mode-select").value = "auto";
  p.fire(p.$("mode-select"), "change");
  p.$("review-plan").checked = true;
  p.fire(p.$("review-plan"), "change");
  out.changed = [button(), p.$("options-btn").children.filter((n) => n.className === "warn").map((n) => n.textContent)];
  await p.click("options-btn");
  out.open = [button(), p.$("options").hidden, p.$("options-btn").getAttribute("aria-expanded")];
""")
    assert out["model"] == [False, None, "Lite, $0.10 in and $0.40 out per million tokens, default"]
    # Closed: the name alone, hidden from a screen reader, which reads it as the list's value; the description
    # holds the price and "default", never the name again.
    assert out["closed"] == [["Lite", "true", "$0.10 in and $0.40 out per million tokens, default"],
                             ["Flash", "true", "$0.75 in and $3.75 out per million tokens"]]
    assert out["plain"] == "Options"
    assert out["chips"] == [["a.csv", "b.txt"], None]  # in the task box, in sight with Options closed
    dot = " \u00b7 "
    assert out["changed"] == ["Options" + dot + "Ask me: never" + dot + "Plan first", ["Ask me: never"]]
    assert out["open"] == ["Hide options", False, "true"]


def test_the_plus_menu_opens_closes_and_gives_the_keyboard_back(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const p = await home();
  let picks = 0;
  p.$("file-input").addEventListener("click", () => { picks += 1; });
  out.start = [p.$("task-files").hidden].concat(menu(p));
  await p.click("add-btn");
  out.open = menu(p);
  await p.key("Escape");
  out.escape = menu(p);
  await p.click("add-btn");
  p.doc.activeElement.blur();                 // a press on empty page takes the focus first
  p.fire(p.$("home"), "click");
  out.outside = menu(p);
  await p.click("add-btn");
  await p.click("task-input");               // a press in the task box keeps the keyboard there
  out.in_box = menu(p);
  await p.click("add-btn");
  p.fire(p.$("upload-btn"), "focusout", { relatedTarget: p.$("options-btn") });
  out.tabbed = menu(p)[0];
  await p.click("add-btn");
  await p.click("upload-btn");
  out.chosen = menu(p).concat([picks]);
  await files(p, ["a.csv"]);
  await p.click("add-btn");                  // files are attached: a folder cannot be
  out.with_files = [p.$("folder-btn").disabled, p.focused()];
  await p.key("Escape");
  await p.click(p.all(p.$("file-chips")).find((n) => n.tag === "button"));
  out.removed = [chips(p), p.focused()];
  await p.click("add-btn");
  await p.click("folder-btn");
  out.folder = [p.$("folder-panel").open, !p.$("add-menu").hidden, p.focused()];
  await p.click("folder-cancel");
  out.folder_closed = menu(p);
  const off = await home({}, (server) => { server.taskFiles = { on: false }; });
  out.off = [off.$("task-files").hidden, off.$("add-menu").hidden];
""")
    assert out["start"] == [False, False, "false", "task-input"]
    assert out["open"] == [True, "true", "upload-btn"]
    closed = [False, "false", "add-btn"]
    assert out["escape"] == closed and out["outside"] == closed and out["folder_closed"] == closed
    assert out["in_box"] == [False, "false", "task-input"]
    assert out["tabbed"] is False
    assert out["chosen"] == closed + [1]
    assert out["with_files"] == [True, "upload-btn"]
    assert out["removed"] == [[], "add-btn"]
    assert out["folder"] == [True, False, "folder-path"]
    assert out["off"] == [True, True]


def test_a_refresh_keeps_the_typed_words_the_keyboard_and_the_open_menu(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const p = await home({}, (server) => { server.others = [row("a", "working", at(2026, 12, 30, 9))]; });
  p.$("task-input").value = "half a task";
  await p.click("add-btn");
  p.server.others = [row("a", "needs_you", at(2026, 12, 30, 9))];
  await p.tick();
  out.kept = [p.$("task-input").value].concat(menu(p));
  out.row = p.$("recent").children[1].title;
""")
    assert out["kept"] == ["half a task", True, "true", "upload-btn"]
    assert out["row"] == "Needs you"


def test_a_suggestion_fills_the_task_and_starts_nothing(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const p = await home();
  out.seen = [];
  for (const chip of p.$("samples").children) {
    await p.click(chip);
    out.seen.push([chip.textContent, p.$("task-input").value, p.focused()]);
  }
  out.posts = p.server.posts.length;
""")
    assert out["seen"] == [
        ["Research", "Compare three quiet keyboards under $100 and tell me which to buy", "task-input"],
        ["Fill form", "Fill in the contact form on example.com with my details", "task-input"],
        ["Files", "Read the price list I attach and tell me the dearest item", "task-input"]]
    assert out["posts"] == 0


def test_the_arrow_is_named_for_what_it_will_do(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const p = await home();
  const arrow = () => [p.$("send").textContent, p.$("send").title, p.$("send").disabled];
  out.start = arrow();
  await p.click("send");                     // an empty task: said, not sent
  out.empty = [p.shown("home-error"), p.server.posts.length];
  p.$("schedule-on").checked = true;
  p.fire(p.$("schedule-on"), "change");
  out.later = arrow();
  p.server.hold = true;
  p.$("task-input").value = "do it";
  p.$("schedule-at").value = "2999-01-04T08:00";
  await p.click("send");
  out.scheduling = arrow();
  await p.release();
  p.$("schedule-on").checked = false;
  p.fire(p.$("schedule-on"), "change");
  p.$("task-input").value = "do it";
  await p.click("send");
  out.starting = arrow();
""")
    assert out["start"] == ["Start", "Start", False]
    assert out["empty"] == ["Type a task first.", 0]
    assert out["later"] == ["Schedule", "Schedule", False]
    assert out["scheduling"] == ["Scheduling", "Scheduling", True]
    assert out["starting"] == ["Starting", "Starting", True]


def test_the_task_box_is_as_tall_as_its_words_however_they_got_there(tmp_path: Path) -> None:
    out = _play(tmp_path, r"""
  const p = await home();
  const box = p.$("task-input");
  Object.defineProperty(box, "scrollHeight", { get: () => 20 * Math.max(2, box.value.split("\n").length) });
  const height = () => box.style.height;
  box.value = "one";
  p.fire(box, "input");
  out.typed = [height()];
  box.value = "1\n2\n3\n4";
  p.fire(box, "input");
  out.typed.push(height());
  await p.click(p.$("samples").children[0]);       // a suggestion fills it
  out.suggestion = height();
  box.value = "1\n2\n3";                            // filled by the page, then a refresh
  await p.tick();
  out.refreshed = height();
  box.style.height = "untouched";
  await p.tick();                                   // the same words: nothing is measured or moved
  out.same = height();
""")
    assert out["typed"] == ["40px", "80px"]
    assert out["suggestion"] == "40px" and out["refreshed"] == "60px" and out["same"] == "untouched"
