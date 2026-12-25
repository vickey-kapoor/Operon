"""The pages of dashboard/app.js (KAN-518), drawn in Node with a tiny stand-in for the browser: what a
reader sees for unfair, ungraded and grounding runs, and on Cost and Nightly check. All data is made up."""

from __future__ import annotations

import json
import re
import shutil
import subprocess

import pytest

from tests.evals.test_dashboard_brief import APP_JS, MODELS_JS

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")

# Just enough of the DOM for app.js to build its pages; text() joins the pieces with "|".
PRELUDE = """
class Node {
  constructor(tag) { this.tag = tag; this.children = []; this.attrs = {}; this.style = {}; this.clientWidth = 600; }
  append(...c) { this.children.push(...c); }
  replaceChildren(...c) { this.children = c; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  addEventListener() {}
  get childElementCount() { return this.children.length; }
  set textContent(v) { this.children = [{ text: String(v) }]; }
}
global.Node = Node;
global.document = {
  createElement: (t) => new Node(t), createElementNS: (_, t) => new Node(t),
  createTextNode: (s) => ({ text: String(s) }), getElementById: () => null,
};
"""
HELPERS = """
const text = (n) => (!n ? "" : Array.isArray(n) ? n.map(text).filter(Boolean).join("|")
  : n.children ? n.children.map(text).filter(Boolean).join("|") : n.text);
const all = (n, keep, out = []) => {
  if (!n) return out;
  if (Array.isArray(n)) { n.forEach((c) => all(c, keep, out)); return out; }
  if (keep(n)) out.push(n);
  (n.children || []).forEach((c) => all(c, keep, out));
  return out;
};
const run = (key, at, success, tasks, config = {}, extra = {}, mode = "osworld") => ({ key, mode, suite: mode,
  started_at: at, config: { backend: "computer_use", harness_profile: "thin-own", ...config },
  summary: { success, tasks, error: 0, mean_seconds: 20, ...extra } });
const grounding = (key, at, hit, error = 0, config = {}, samples = 100) => run(key, at, hit, samples * 3,
  { harness_profile: "grounding", model: "gemini-x-flash", ...config },
  { grounding: { error: error + 2, by_set: { pro: { hit, error, samples,
    accuracy: Math.round((hit / (samples - error)) * 1000) / 1000 } } } }, "grounding");
const task = (run_key, name, outcome) => ({ run_key, task: name, outcome });
"""


def _run(body: str):
    source = APP_JS.read_text(encoding="utf-8")
    assert source.rstrip().endswith("main();")
    script = "\n".join([PRELUDE, MODELS_JS.read_text(encoding="utf-8"), source.rstrip().removesuffix("main();"), HELPERS,
                        f"(async () => {{ {body} }})();"])
    done = subprocess.run(["node", "-"], input=script, capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(done.stdout)


def _show(expression: str, setup: str = ""):
    return _run(f"{setup}\nconst view = {expression};\nawait new Promise((r) => setTimeout(r, 0));\n"
                "process.stdout.write(JSON.stringify(text(view)));")


def test_every_css_variable_used_is_defined() -> None:
    files = {name: (APP_JS.parent / name).read_text(encoding="utf-8") for name in ("style.css", "app.js", "index.html")}
    defined = {name for body in files.values() for name in re.findall(r"(--[a-z0-9-]+)\s*:", body)}
    used = {name for body in files.values() for name in re.findall(r"var\(\s*(--[a-z0-9-]*)", body)}
    used.discard("--series-")  # var(--series-${n}): the suite colour slots have their own test
    assert used - defined == set()


@needs_node
def test_a_flagged_run_is_compared_with_nothing_and_nothing_is_compared_with_it() -> None:
    setup = """
    const a = run("a", "20261201T000000Z", 0, 1);
    const b = run("b", "20261202T000000Z", 1, 1, { flagged: "stopped at its cost cap" });
    const c = run("c", "20261203T000000Z", 1, 1);
    state.tasks = [task("a", "t1", "failure"), task("b", "t1", "success"), task("c", "t1", "success")];
    for (const r of [a, b, c]) state.reports[r.key] = { results: [] };"""
    assert "Since the run before" not in _show("runPanel(b, [a, b, c])", setup)
    assert "Since the run before: Now pass: t1." in _show("runPanel(c, [a, b, c])", setup)


@needs_node
def test_the_panel_says_when_the_run_before_has_no_task_results() -> None:
    setup = """
    const a = run("a", "20261201T000000Z", 0, 1), c = run("c", "20261203T000000Z", 1, 1);
    state.tasks = [task("c", "t1", "success")];
    state.reports.c = { results: [] };"""
    assert "Can't compare with the run before: its tasks are missing." in _show("runPanel(c, [a, c])", setup)


@needs_node
def test_an_ungraded_run_is_not_shown_as_zero_passed() -> None:
    setup = """
    const r = run("u", "20261224T000000Z", 0, 25, { flagged: "ungraded: no grader key; imported for its cost only" },
      { error: 25, cost_usd: 1 }, "mind2web");
    state.tasks = []; state.allRuns = [r]; state.costSelected = null;
    state.reports.u = { results: [{ task: "t1", outcome: "error" }] };"""
    panel = _show("runPanel(r, [r])", setup)
    assert "Not graded" in panel and "0 of 25" not in panel and "25 error" not in panel
    assert "t1|not graded" in panel
    every = _run(f"{setup}\nconst body = new Node('div'); everyRun(body); process.stdout.write(JSON.stringify(text(body)));")
    assert "not graded" in every and "0/25 passed" not in every


@needs_node
def test_the_panel_names_false_passes_and_compromised_runs_only_when_there_are_some() -> None:
    setup = """
    const bad = run("b", "20261201T000000Z", 1, 5, {}, { false_success: 2, compromised: 1 });
    const fine = run("f", "20261201T000000Z", 5, 5, {}, { false_success: 0, compromised: 0 });
    state.tasks = []; state.reports.b = { results: [] }; state.reports.f = { results: [] };"""
    panel = _show("runPanel(bad, [bad])", setup)
    assert "Said done but wrong: 2|" in panel and "Compromised: 1|" in panel
    clean = _show("runPanel(fine, [fine])", setup)
    assert "Said done" not in clean and "Compromised" not in clean


@needs_node
def test_grounding_uses_the_official_rate_with_errors_left_out() -> None:
    score = _run('process.stdout.write(JSON.stringify(scoreOf(grounding("g", "20261201T000000Z", 45, 10))));')
    assert score == {"hit": 45, "total": 90, "rate": 0.5}
    old = _run('const g = grounding("g", "20261201T000000Z", 45, 10); delete g.summary.grounding.by_set.pro.accuracy;'
               "process.stdout.write(JSON.stringify(scoreOf(g).rate));")
    assert old == 0.5
    panel = _show('runPanel(grounding("g", "20261201T000000Z", 45, 10), [])', "state.tasks = [];")
    assert "Errors, left out of the score: 12" in panel and "pro|45 of 90" in panel


@needs_node
@pytest.mark.parametrize(("config", "samples", "mark", "why"), [
    ("{ per_set: 20 }", 20, "small run", "was a small run"),
    ("{}", 20, "small run", "was a small run"),
    ("{ per_set: 100, zoom_mode: 'dense' }", 100, "zoom", "had zoom on"),
    ("{ per_set: 100, zoom_mode: 'always' }", 100, "zoom", "had zoom on"),
])
def test_a_small_or_zoomed_grounding_run_is_listed_but_is_not_the_score(config: str, samples: int, mark: str, why: str) -> None:
    setup = f"""
    const normal = grounding("n", "20261201T000000Z", 40, 0, {{ per_set: 100, zoom_mode: "off" }});
    const odd = grounding("o", "20261224T000000Z", {samples} - 1, 0, {config}, {samples});
    state.tasks = [];"""
    picked = _run(f"{setup}\nprocess.stdout.write(JSON.stringify([pickRun([normal, odd]).run.key, pickRun([odd]).why]));")
    assert picked == ["n", f"Dec 24 run {why}"]
    line = _show("runRow(odd, 0.4)", setup)
    assert mark in line and f"{(samples - 1) * 100 // samples}%" in line
    assert _run(f"{setup}\nprocess.stdout.write(JSON.stringify(latestByConfig([normal, odd]).map((r) => r.key)));") == ["n"]


@needs_node
@pytest.mark.parametrize("unfair", ["{ flagged: 'broken' }", "{}"])
def test_flagged_and_errors_only_runs_fill_no_grid_cell_comparison_or_total(unfair: str) -> None:
    errors = 0 if "flagged" in unfair else 10
    setup = f"""
    const good = run("g", "20261201T000000Z", 8, 10, {{ season: 1 }}, {{}}, "browser");
    const bad = run("b", "20261202T000000Z", 0, 10, {{ season: 1, ...{unfair} }}, {{ error: {errors} }}, "browser");
    good.suite = bad.suite = "core";
    const later = run("l", "20261203T000000Z", 9, 10, {{ season: 1 }}, {{}}, "browser");
    state.runs = [good, bad];"""
    found = _run(f"""{setup}
    process.stdout.write(JSON.stringify([
      planGrid([good, bad])[0].thin.key, leaderboardData().models[0].tasks, latestByConfig([good, bad])[0].key,
      previousRun(later, [good, bad, later]).key]));""")
    assert found == ["g", 10, "g", "g"]


@needs_node
def test_the_benchmarks_caveat_is_said_once_on_its_page_and_not_on_the_list() -> None:
    setup = """
    const a = run("a", "20261201T000000Z", 3, 25, { note: "One site only." }, {}, "webarena");
    const b = run("b", "20261202T000000Z", 4, 25, { note: "One site only." }, {}, "webarena");
    state.runs = [a, b]; state.tasks = []; state.selected = "b"; state.reports.b = { results: [] };"""
    assert _show('detailView("webarena/webarena")', setup).count("One site only.") == 1  # with a run open
    assert _show('detailView("webarena/webarena")', setup + "state.selected = null;").count("One site only.") == 1
    assert "One site only." not in _show("resultsView()", setup)


@needs_node
def test_cost_opens_with_the_budget_only_when_over_or_on_pace_to_go_over() -> None:
    warned = _run("""process.stdout.write(JSON.stringify([
      budgetWarning({ spent: 70, budget: 60, projected: 90 }, "November"),
      budgetWarning({ spent: 40, budget: 60, projected: 90 }, "November"),
      budgetWarning({ spent: 4, budget: 60, projected: 15 }, "November"),
      budgetWarning({ spent: 4, budget: null, projected: 15 }, "November")]));""")
    assert warned[0].startswith("Test runs: $70.00 spent") and warned[1].endswith("over the budget.")
    assert warned[2:] == [None, None]
    setup = """
    const now = new Date();
    const stamp = now.toISOString().replace(/[-:]/g, "").replace(/\\.\\d+/, "");
    state.allRuns = [run("a", stamp, 1, 1, {}, { cost_usd: 500 })]; state.budget = 100; state.judge = [];
    state.bill = { months: [] };"""
    assert _show("costView()", setup).startswith("Test runs: $500.00 spent: the $100.00 budget")
    assert not _show("costView()", setup + "state.budget = 100000;").startswith("Test runs:")


@needs_node
def test_an_earlier_runs_link_must_be_a_github_link() -> None:
    cell = """({ family: "Gemini", categoryName: "Browser", thin: { success: 1, tasks: 2, change: { label: "No clear change",
      previous: { started_at: "20261201T000000Z", success: 1, tasks: 2, github_run_url: URL } } } })"""
    assert "its workflow run" not in _show(f'flipsView({cell.replace("URL", chr(34) + "javascript:alert(1)" + chr(34))}, "thin")')
    assert "its workflow run" in _show(f'flipsView({cell.replace("URL", chr(34) + "https://github.com/a/b" + chr(34))}, "thin")')


@needs_node
@pytest.mark.parametrize(("value", "ticks"), [(0, ["0", "1"]), (2, ["0", "1", "2", "3"]), (17, ["0", "5", "10", "15", "20"])])
def test_a_count_chart_has_whole_distinct_axis_ticks(value: int, ticks: list[str]) -> None:
    body = f"""state.free = [{{ created_at: "2026-12-01T06:00:00Z", scorecard: {{ scenarios: {{ false_success: {value} }} }} }}];
    const body = new Node("div"); nightCharts(body);
    const labels = all(body, (n) => n.tag === "text" && n.attrs["text-anchor"] === "end").map(text);
    process.stdout.write(JSON.stringify(labels));"""
    assert _run(body) == ticks


@needs_node
def test_very_short_step_times_have_distinct_axis_ticks() -> None:
    body = """state.free = [{ created_at: "2026-12-01T06:00:00Z", scorecard: { scenarios: { seconds_per_step: 0.0085 } } }];
    const body = new Node("div"); nightCharts(body);
    process.stdout.write(JSON.stringify(all(body, (n) => n.tag === "text" && n.attrs["text-anchor"] === "end").map(text)));"""
    ticks = _run(body)
    assert len(ticks) == len(set(ticks)) == 5


@needs_node
def test_a_run_with_no_workflow_link_shows_no_stray_dash() -> None:
    setup = 'state.tasks = []; const g = grounding("g", "20261201T000000Z", 45);'
    assert "|–|" not in _show("runPanel(g, [g])", setup)


@needs_node
def test_a_suite_with_no_colour_slot_is_still_coloured() -> None:
    assert _run('process.stdout.write(JSON.stringify(suiteColor("browser|dynamic")));') == "var(--soft)"


@needs_node
def test_the_priciest_tasks_leave_a_cut_off_attempt_out_of_passed_but_keep_its_cost() -> None:
    body = _run("""
    const a = run("a", "20261201T000000Z", 1, 1, { flagged: "incomplete" }, { cost_usd: 4 }, "webarena");
    state.tasks = [{ ...task("a", "t1", "success"), cost_usd: 1 }, { ...task("a", "t1", "error"), cost_usd: 3, cut_off: true },
      { ...task("a", "t2", "error"), cost_usd: 1, cut_off: true }];
    const table = new Node("table"); document.getElementById = () => table;
    renderTopTasks([a]);
    process.stdout.write(JSON.stringify(text(table)));""")
    assert "t1|WebArena|2|100%" in body and "$2.00|$4.00" in body
    assert "t2|WebArena|1|–|–|" in body  # nothing finished: no pass rate and no step average


@needs_node
def test_the_priciest_tasks_average_steps_over_finished_attempts_only() -> None:
    body = _run("""
    const a = run("a", "20261201T000000Z", 1, 1, { flagged: "incomplete" }, { cost_usd: 4 }, "webarena");
    state.tasks = [{ ...task("a", "t1", "success"), cost_usd: 1, steps: 6 },
      { ...task("a", "t1", "error"), cost_usd: 3, steps: 30, cut_off: true }];
    const table = new Node("table"); document.getElementById = () => table;
    renderTopTasks([a]);
    process.stdout.write(JSON.stringify(text(table)));""")
    assert "t1|WebArena|2|100%|6.0|$2.00|$4.00" in body


@needs_node
def test_an_unknown_mean_time_is_left_out_of_a_leaderboard_cell() -> None:
    title = _run("""
    const a = run("a", "20261201T000000Z", 1, 1, {}, { mean_seconds: null }, "webarena");
    const table = new Node("table"); document.getElementById = () => table;
    renderLeaderboardMatrix({ suites: ["s"], models: [{ model: "m", bySuite: new Map([["s", a]]) }] });
    process.stdout.write(JSON.stringify(all(table, (n) => n.tag === "td" && n.attrs.title)[0].attrs.title));""")
    assert title.startswith("1/1 pass") and "s/task" not in title


@needs_node
def test_the_priciest_tasks_say_their_spend_includes_cut_off_attempts() -> None:
    titles = _run("""
    state.tasks = [];
    const table = new Node("table"); document.getElementById = () => table;
    renderTopTasks([]);
    process.stdout.write(JSON.stringify(Object.fromEntries(
      all(table, (n) => n.tag === "th" && n.attrs.title).map((n) => [text(n), n.attrs.title]))));""")
    assert titles == dict.fromkeys(["Per attempt", "Total"], "Includes the spend of cut-off attempts")
