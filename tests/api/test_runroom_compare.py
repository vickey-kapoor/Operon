"""KAN-640: the page that compares two runs. The whole page script, run in Node on a stand-in page."""

from __future__ import annotations

from pathlib import Path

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
    assert out["second"] == ["Pick a run to compare with."]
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


def test_the_compare_addresses_serve_the_page() -> None:
    client = TestClient(create_app(), base_url="http://localhost")
    for path in ("/app/runs/abc/compare", "/app/runs/abc/compare/def"):
        response = client.get(path)
        assert response.status_code == 200 and "cmp-cols" in response.text, path
    assert client.get("/app/runs/abc/compare/has%20space").status_code == 404
