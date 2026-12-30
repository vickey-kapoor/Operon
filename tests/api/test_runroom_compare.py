"""KAN-640: the page that compares two runs. The whole page script, run in Node on a stand-in page."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from operon.api.server import create_app
from tests.api.test_runroom_chat import _play

# Two runs of one task and one of another, and the server's answers about them.
RUNS = r"""
  const column = (id, at, more) => Object.assign({ run_id: id, intent: "Find the tower", environment: "browser",
    started_at: at, state: "finished", state_label: "Finished", state_note: null, answer: "It is **tall**.",
    steps: 2, seconds: 72, time_note: null, cost_usd: 0.03, takeover_note: null, changes: [],
    step_list: [1, 2].map((n) => ({ step: n, label: "Clicked (" + n + ", 2)", ok: n === 1, seconds: 4,
      screenshot_url: "/shot/" + id + n, screen_before: false })) }, more);
  const old = column("r1", 1000, { changes: [{ label: "Tools", value: "As normal" }] });
  const late = column("r2", 2000, { cost_usd: null, seconds: 52,
    changes: [{ label: "Tool turned on", value: "Do several steps at once" }] });
  const pair = { sentence: "Same answer.", caveat: "One run each can be luck.", different_tasks: false,
    differ_from: 1, first: old, second: late };
  const single = { sentence: "", caveat: "", different_tasks: false, differ_from: null, first: old, second: null };
  const row = (id, at, more) => Object.assign({ run_id: id, intent: "Find the tower", state: "finished",
    over: true, started_at: at }, more);
  const rows = [row("r1", 1000), row("r2", 2000), row("r3", 3000, { intent: "Other task" }),
    row("r4", 4000, { over: false, state: "working" })];
  const serve = (p, replies) => { p.server.others = rows; p.server.replies = replies; };
  const api = "/app/api/runs/";
  const columns = (p) => p.all(p.$("cmp-cols")).filter((n) => n.tag === "section");
  const words = (node, p, cls) => p.all(node).filter((n) => n.className.split(" ").includes(cls)).map((n) => n.textContent);
  const heads = (p) => columns(p).map((c) => p.all(c).find((n) => n.tag === "h2").textContent
    + (p.all(c).some((n) => n.id === "cmp-pick") ? " (picker)" : ""));
"""


def test_the_newest_run_of_the_same_task_is_picked_and_the_older_run_is_first(tmp_path: Path) -> None:
    out = _play(tmp_path, RUNS + r"""
  const p = page(ROOM, { path: "/app/runs/r1/compare" });
  serve(p, { [api + "r1/compare"]: [200, single], [api + "r1/compare/r2"]: [200, pair] });
  await p.open({});
  out.heads = heads(p);
  out.top = [p.shown("cmp-title"), p.$("cmp-sum").textContent, p.shown("cmp-download")];
  const select = p.$("cmp-pick");
  out.groups = p.all(select).filter((n) => n.tag === "optgroup").map((g) =>
    [g.label, p.all(g).filter((n) => n.tag === "option").map((o) => o.value)]);
  out.answers = words(p.$("cmp-cols"), p, "cmp-answer");
  out.changes = words(p.$("cmp-cols"), p, "cmp-changes");
  out.numbers = columns(p).map((c) => p.all(c).filter((n) => n.tag === "dd").map((n) => n.textContent));
  out.split = columns(p).map((c) => p.all(c).filter((n) => n.tag === "li").map((li) => li.className || "step"));
  out.labels = words(columns(p)[0], p, "cmp-label");
  out.captions = p.all(p.$("cmp-cols")).filter((n) => n.tag === "figcaption").map((n) => n.textContent);
  out.shots = p.server.fetched.slice();
  await p.click("cmp-first-0");
  out.clicked = [p.focused(), p.$("cmp-first-0").getAttribute("aria-pressed"),
    p.$("cmp-first-1").getAttribute("aria-pressed"), p.server.fetched.slice(2)];
  await p.click("cmp-back");
  out.back = [p.$("compare").hidden, p.$("run").hidden];
""")
    assert out["heads"] == ["First run", "Second run (picker)"]
    assert out["top"] == ["Find the tower", "Same answer. One run each can be luck.", "Download report"]
    assert out["groups"] == [["Same task", ["r2"]], ["Other tasks", ["r3"]]]  # not itself, not one still going
    assert out["answers"] == ["It is tall.", "It is tall."]
    assert out["changes"] == ["ToolsAs normal", "Tool turned onDo several steps at once"]
    assert out["numbers"] == [["2", "1 min 12 s", "$0.03"], ["2", "52 s", "Not recorded"]]
    assert out["split"] == [["step", "cmp-split", "step"]] * 2
    assert out["labels"] == ["Clicked", "Clicked"]
    assert out["captions"] == ["The screen after step 2"] * 2
    assert out["shots"] == ["/shot/r12", "/shot/r22"]  # the last step is picked at first
    assert out["clicked"] == ["cmp-first-0", "true", "false", ["/shot/r11"]]
    assert out["back"] == [True, False]


def test_the_picker_sits_over_the_other_run_and_keeps_the_keyboard(tmp_path: Path) -> None:
    out = _play(tmp_path, RUNS + r"""
  const p = page(ROOM, { path: "/app/runs/r2/compare/r1" });
  const other = column("r3", 3000, { intent: "Other task" });
  serve(p, { [api + "r2/compare/r1"]: [200, pair], [api + "r2/compare/r3"]: [200, Object.assign({}, pair,
    { sentence: "These are two different tasks.", different_tasks: true, differ_from: null, first: late, second: other })] });
  await p.open({});
  out.heads = heads(p);
  const select = p.$("cmp-pick");
  select.focus();
  select.value = "r3";
  p.fire(select, "change");
  await p.settle();
  out.after = [heads(p), p.focused(), p.$("cmp-pick") !== select, p.shown("cmp-title"),
    words(p.$("cmp-cols"), p, "cmp-split"), words(p.$("cmp-cols"), p, "cmp-outcome").map((t) => t.split("Finished")[0])];
  out.groups = p.all(p.$("cmp-pick")).filter((n) => n.tag === "optgroup").map((g) =>
    [g.label, p.all(g).filter((n) => n.tag === "option").map((o) => o.value)]);
""")
    assert out["heads"] == ["First run (picker)", "Second run"]  # the person came from the newer run
    assert out["after"] == [["First run", "Second run (picker)"], "cmp-pick", True, "", [],
                            ["Find the tower", "Other task"]]
    assert out["groups"] == [["Same task", ["r1"]], ["Other tasks", ["r3"]]]  # by the task of the run come from


def test_with_no_second_run_the_column_says_to_pick_one(tmp_path: Path) -> None:
    out = _play(tmp_path, RUNS + r"""
  const p = page(ROOM, { path: "/app/runs/r1/compare" });
  serve(p, { [api + "r1/compare"]: [200, single] });
  rows.splice(1, 1);                                   // no other run of this task
  await p.open({});
  out.heads = heads(p);
  out.second = p.all(columns(p)[1]).filter((n) => n.tag === "p").map((n) => n.textContent);
  out.picker = p.all(p.$("cmp-pick")).filter((n) => n.tag === "option").map((n) => n.value);
  out.top = [p.$("cmp-sum").textContent, p.shown("cmp-download")];
""")
    assert out["heads"] == ["First run", "Second run (picker)"]
    assert out["second"] == ["Pick a run, or run this task again with changes."]
    assert out["picker"] == ["", "r3"]
    assert out["top"] == ["", ""]


def test_with_no_other_ended_run_at_all_the_column_says_so(tmp_path: Path) -> None:
    out = _play(tmp_path, RUNS + r"""
  const p = page(ROOM, { path: "/app/runs/r1/compare" });
  serve(p, { [api + "r1/compare"]: [200, single] });
  rows.splice(1);                                      // only the run itself
  await p.open({});
  out.second = p.all(columns(p)[1]).filter((n) => n.tag === "p").map((n) => n.textContent);
  out.picker = !!p.$("cmp-pick");
""")
    assert out["second"] == ["No other run to compare with yet."]
    assert out["picker"] is False


def test_a_late_reply_never_draws_on_another_page(tmp_path: Path) -> None:
    out = _play(tmp_path, RUNS + r"""
  const p = page(ROOM, { path: "/app/runs/r1/compare/r2" });
  serve(p, { [api + "r1/compare/r2"]: [200, pair] });
  p.server.holdPaths = [api + "r1/compare/r2"];
  await p.open(over());
  out.loading = p.$("cmp-sum").textContent;
  await p.click("cmp-back");                            // gone to the task before the answer came
  await p.release();
  out.after = [p.$("compare").hidden, columns(p).length, p.$("run").hidden];
""")
    assert out["loading"] == "Loading..."
    assert out["after"] == [True, 0, False]


def test_an_ended_task_has_a_compare_button_and_a_refusal_is_said(tmp_path: Path) -> None:
    out = _play(tmp_path, RUNS + r"""
  const p = await open(run());
  out.running = p.shown("compare-btn");
  await p.poll(over({ state: "stopped", state_label: "Stopped" }));
  serve(p, { [api + "r1/compare"]: [409, { detail: "That task has not ended yet" }] });
  await p.click("compare-btn");
  out.refused = [p.$("run").hidden, p.$("cmp-sum").textContent, columns(p).length];
  p.server.replies[api + "r1/compare"] = [404, { detail: "Run not found" }];
  await p.click("cmp-back");
  await p.click("compare-btn");
  out.gone = p.$("cmp-sum").textContent;
  const q = await open(over({ state: "never_started", state_label: "Never started" }));
  out.never = q.shown("compare-btn");
""")
    assert out["running"] == "" and out["never"] == ""
    assert out["refused"] == [True, "That task has not ended yet", 0]
    assert out["gone"] == "This run is no longer on this computer."


BOX = RUNS + r"""
  const box = { model: null, permission_mode: "risky", models: null, cannot_repeat: [], not_recorded: [],
    cost_usd: 0.03, limit_usd: 1, no_limit: [], same_folder: false, why_not: null, model_why: null, greyed_were_on: 0,
    rows: [["batch_hint", "Do several steps at once"], ["structure_read", "Read buttons by name"]]
      .map(([id, name]) => ({ id, name, group: "Tools", says: "Says.", on: false, available: true, note: null,
        costs_extra: false, locked: false })) };
  const again = api + "r1/again";
  const openBox = async (more) => {
    const p = page(ROOM, { path: "/app/runs/r1/compare/r2" });
    serve(p, { [api + "r1/compare/r2"]: [200, pair], [again]: [200, Object.assign({}, box, more)],
      [again + "?permission_mode=auto"]: [200, Object.assign({}, box, { permission_mode: "auto" })],
      [again + "?permission_mode=risky"]: [200, box],
      [api + "r2/compare"]: [200, single], [api + "r1/compare/r9"]: [200, pair] });
    await p.open(over());
    await p.click("cmp-again");
    return p;
  };
  const look = (p) => [p.$("redo-start").disabled, p.shown("redo-tools-words")];
  const change = async (p, node, value) => {
    if (value === undefined) node.checked = !node.checked; else node.value = value;
    p.fire(node, "change");
    await p.settle();
  };
"""


def test_nothing_starts_before_start_and_two_presses_start_one_run(tmp_path: Path) -> None:
    out = _play(tmp_path, BOX + r"""
  const p = await openBox();
  out.open = [p.$("redo-box").open, look(p), p.shown("redo-cost"), p.$("redo-warn").textContent,
    p.$("redo-model-field").hidden];
  await change(p, p.$("redo-mode"), "auto");
  out.never = [look(p), p.$("redo-warn").textContent];
  await change(p, p.$("redo-mode"), "risky");
  await change(p, p.$("redo-tool-batch_hint"));
  out.one = look(p);
  await change(p, p.$("redo-tool-batch_hint"));
  out.back = look(p);
  await change(p, p.$("redo-tool-batch_hint"));
  out.posts = p.server.posts.slice();
  p.server.hold = true;
  await p.click("redo-start");
  p.fire(p.$("redo-start"), "click");
  await p.settle();
  out.sent = [p.server.posts.slice(), p.$("redo-start").disabled, p.$("redo-cancel").disabled];
""")
    assert out["open"] == [True, [True, "Same as the first run"], "The first run cost $0.03. This one stops at about $1.00.",
                           "Operon does not ask before every booking or message. To be asked, choose Before every step.",
                           True]
    assert out["never"] == [[False, "Same as the first run"], "Operon can book, buy or send without asking you."]
    assert out["one"] == [False, "1 changed"] and out["back"] == [True, "Same as the first run"]
    assert out["posts"] == []
    assert out["sent"] == [[["r1/again", {"permission_mode": "risky", "abilities": {"batch_hint": True}}]], True, True]


@pytest.mark.parametrize(("ending", "typed", "opens"), [
    ("finished", "", True), ("couldnt_finish", "", True), ("stopped", "", False), ("finished", "wait", False),
])
def test_the_comparison_opens_when_the_new_run_ends_while_watched(
    tmp_path: Path, ending: str, typed: str, opens: bool,
) -> None:
    out = _play(tmp_path, BOX + r"""
  const p = await openBox();
  await change(p, p.$("redo-tool-batch_hint"));
  p.server.second = run({ run_id: "r2", compare_with: "r1" });
  p.server.fail = [202, { run_id: "r2" }];
  await p.click("redo-start");
  out.watching = [p.$("redo-box").open, p.$("compare").hidden, p.$("run").hidden];
  await p.type(""" + json.dumps(typed) + r""");
  p.server.second = over({ run_id: "r2", compare_with: "r1", state: """ + json.dumps(ending) + r""" });
  await p.poll(p.server.run);
  out.ended = [p.$("compare").hidden, p.$("run").hidden];
""")
    assert out["watching"] == [False, True, False]
    assert out["ended"] == ([False, True] if opens else [True, False])


def test_a_lost_reply_and_a_refusal_are_said_in_the_box(tmp_path: Path) -> None:
    out = _play(tmp_path, BOX + r"""
  const p = await openBox();
  await change(p, p.$("redo-tool-batch_hint"));
  p.server.fail = [409, { detail: "Another task is running. Wait for it to end, or stop it." }];
  await p.click("redo-start");
  out.busy = [p.shown("redo-error"), p.$("redo-box").open, p.$("redo-start").disabled];
  p.server.fail = [502, {}];
  await p.click("redo-start");
  out.lost = p.shown("redo-error");
  const q = await openBox({ why_not: "A file this task was given has changed.", cannot_repeat: ["Zoom in"] });
  out.why = [q.shown("redo-why"), q.shown("redo-notes"), look(q)];
""")
    assert out["busy"] == ["Another task is running. Wait for it to end, or stop it.", True, False]
    assert out["lost"].startswith("Operon didn't answer, and the task may have started.")
    assert out["why"] == ["A file this task was given has changed.", "Cannot be repeated now: Zoom in.",
                          [True, "1 changed"]]


def test_a_grey_tool_keeps_the_switch_and_counts_for_nothing_until_a_gemini_model_is_picked(tmp_path: Path) -> None:
    out = _play(tmp_path, BOX + r"""
  const models = { options: [{ id: "g", name: "Gemini" }, { id: "c", name: "Claude" }] };
  const gemini = Object.assign({}, box, { model: "g", models: models });
  const claude = Object.assign({}, gemini, {
    rows: box.rows.map((row) => Object.assign({}, row, row.id === "batch_hint" ? {}
      : { on: true, available: false, why_not: "Needs a Gemini model." })) });
  const used = Object.assign({}, claude, { model_why: "The first run used files. Pick a Gemini model." });
  const p = await openBox({ model: "g", models: models });
  const q = "&permission_mode=risky";
  Object.assign(p.server.replies, { [again + "?model=c" + q]: [200, claude], [again + "?model=g" + q]: [200, gemini] });
  const read = () => [p.$("redo-tool-structure_read").checked, p.$("redo-tool-structure_read").disabled,
    p.$("redo-tool-about-structure_read").textContent, look(p), p.shown("redo-model-why")];
  await change(p, p.$("redo-tool-structure_read"));
  out.on = read();
  await change(p, p.$("redo-model"), "c");
  out.grey = read();
  await change(p, p.$("redo-model"), "g");
  out.back = read();
  p.server.replies[again + "?model=c" + q] = [200, used];
  await change(p, p.$("redo-model"), "c");
  out.refused = read();
  p.server.replies[again + "?model=c" + q] = [200, Object.assign({}, claude, { greyed_were_on: 2 })];
  await change(p, p.$("redo-model"), "g");
  await change(p, p.$("redo-model"), "c");
  out.first_had = look(p);
  p.server.fail = [202, { run_id: "r2" }];
  p.server.second = run({ run_id: "r2", compare_with: "r1" });
  await p.click("redo-start");
  out.sent = p.server.posts;
""")
    assert out["on"] == [True, False, "Says.", [False, "1 changed"], ""]
    assert out["grey"] == [False, True, "Needs a Gemini model.", [False, "Same as the first run"], ""]
    assert out["back"] == out["on"]
    assert out["refused"][3:] == [[True, "Same as the first run"], "The first run used files. Pick a Gemini model."]
    assert out["first_had"] == [False, "2 changed"]
    assert out["sent"] == [["r1/again", {"permission_mode": "risky", "abilities": {}, "model": "c"}]]


def test_a_folder_the_first_run_did_not_have_is_said(tmp_path: Path) -> None:
    out = _play(tmp_path, BOX + r"""
  const p = await openBox({ new_folder: true });
  out.said = p.shown("redo-notes");
""")
    assert out["said"] == "The first run had no folder. This one also works in the folder set in OPERON_WORK_FOLDER."


def test_a_tool_on_as_in_the_first_run_but_off_now_is_said_until_switched_off(tmp_path: Path) -> None:
    out = _play(tmp_path, BOX + r"""
  const off = box.rows.map((row) => Object.assign({}, row,
    row.id === "batch_hint" ? { on: true, off_now: true } : {}));
  const p = await openBox({ rows: off });
  out.said = p.shown("redo-notes");
  await change(p, p.$("redo-tool-batch_hint"));
  out.after = p.shown("redo-notes");
""")
    assert out["said"] == ("Used in the first run, but off in Operon's settings now: "
                           "Do several steps at once.")
    assert out["after"] == ""


READS = BOX + r"""
  const models = { options: [{ id: "g", name: "Gemini" }, { id: "c", name: "Claude" }] };
  const on = box.rows.map((row) => Object.assign({}, row, { on: row.id === "batch_hint" }));
  const gemini = Object.assign({}, box, { model: "g", models: models, rows: on });
  const claude = Object.assign({}, gemini, { why_not: "Claude says no." });
  const q = "&permission_mode=risky";
  const open2 = async () => {
    const p = await openBox({ model: "g", models: models, rows: on });
    Object.assign(p.server.replies, { [again + "?model=c" + q]: [200, claude], [again + "?model=g" + q]: [200, gemini] });
    p.server.holdPaths = [];
    return p;
  };
  const read = (p) => [p.$("redo-start").disabled, p.shown("redo-why"), p.$("redo-tool-batch_hint").checked];
"""


def test_while_the_list_is_read_start_is_off_and_a_switch_is_kept(tmp_path: Path) -> None:
    out = _play(tmp_path, READS + r"""
  const p = await open2();
  p.server.holdPaths = [again + "?model=c" + q];
  await change(p, p.$("redo-model"), "c");
  await change(p, p.$("redo-tool-batch_hint"));  // switched off while the read is on its way
  out.held = [read(p), p.server.posts.length];
  await p.release();
  out.read = [p.shown("redo-why"), p.$("redo-tool-batch_hint").checked];
  p.server.holdPaths = [];
  await change(p, p.$("redo-model"), "g");
  await p.click("redo-start");
  out.sent = p.server.posts;
""")
    assert out["held"] == [[True, "", False], 0]
    assert out["read"] == ["Claude says no.", False]
    assert out["sent"] == [["r1/again", {"permission_mode": "risky", "abilities": {"batch_hint": False}, "model": "g"}]]


def test_a_late_answer_for_an_earlier_pick_is_dropped(tmp_path: Path) -> None:
    out = _play(tmp_path, READS + r"""
  const p = await open2();
  p.server.holdPaths = [again + "?model=c" + q, again + "?model=g" + q];
  await change(p, p.$("redo-model"), "c");
  await change(p, p.$("redo-model"), "g");
  await p.release(true);  // the newer pick is answered first
  out.after = [p.$("redo-model").value, p.shown("redo-why")];
""")
    assert out["after"] == ["g", ""]


def test_a_read_that_fails_is_said_and_a_new_pick_reads_again(tmp_path: Path) -> None:
    out = _play(tmp_path, READS + r"""
  const p = await open2();
  p.server.replies[again + "?model=c" + q] = [500, {}];
  await change(p, p.$("redo-model"), "c");
  await change(p, p.$("redo-tool-batch_hint"));
  out.failed = read(p);
  await change(p, p.$("redo-model"), "g");
  out.again = read(p);
""")
    assert out["failed"] == [True, "Operon didn't answer. Close this and try again.", False]
    assert out["again"] == [False, "", False]


def test_a_start_that_fails_after_the_model_changed_still_says_why(tmp_path: Path) -> None:
    out = _play(tmp_path, READS + r"""
  const p = await open2();
  await change(p, p.$("redo-tool-batch_hint"));
  p.server.hold = true;
  p.server.fail = [409, { detail: "Another task is running." }];
  await p.click("redo-start");
  p.server.holdPaths = [again + "?model=c" + q];
  await change(p, p.$("redo-model"), "c");  // the POST goes, the list for the new pick is still on its way
  await p.release();
  out.said = p.shown("redo-error");
""")
    assert out["said"] == "Another task is running."


def test_the_compare_addresses_serve_the_page() -> None:
    client = TestClient(create_app(), base_url="http://localhost")
    for path in ("/app/runs/abc/compare", "/app/runs/abc/compare/def"):
        response = client.get(path)
        assert response.status_code == 200 and "cmp-cols" in response.text, path
    assert client.get("/app/runs/abc/compare/has%20space").status_code == 404


def test_a_first_model_left_for_the_set_one_is_said_and_counts_as_a_change(tmp_path: Path) -> None:
    out = _play(tmp_path, BOX + r"""
  const p = await openBox({ model_note: "The first run's model cannot be picked now." });
  out.open = [look(p), p.shown("redo-notes"), p.$("redo-model-field").hidden];
  await p.click("redo-start");
  out.sent = p.server.posts.slice();
""")
    assert out["open"] == [[False, "Same as the first run"], "The first run's model cannot be picked now.", True]
    assert out["sent"] == [["r1/again", {"permission_mode": "risky", "abilities": {}}]]
