"""The pages of dashboard/app.js (KAN-518), drawn in Node with a tiny stand-in for the browser: what a
reader sees for unfair, ungraded and grounding runs. All data is made up."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from urllib.parse import urlsplit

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
  // el() sets `open` as an attribute, as a browser reflects it; a fold reads it back to fill itself.
  get open() { return "open" in this.attrs; }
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
    state.tasks = [];
    state.reports.u = { results: [{ task: "t1", outcome: "error" }] };"""
    panel = _show("runPanel(r, [r])", setup)
    assert "Not graded" in panel and "0 of 25" not in panel and "25 error" not in panel
    assert "t1|not graded" in panel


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
    const odd = grounding("o", "20261224T180000Z", {samples} - 1, 0, {config}, {samples});
    state.tasks = [];"""
    picked = _run(f"{setup}\nprocess.stdout.write(JSON.stringify([pickRun([normal, odd]).run.key, pickRun([odd]).why]));")
    assert picked == ["n", f"Dec 24 run {why}"]
    table = _show("groundingTable([normal, odd])", setup)
    assert mark in table and f"{samples - 1} of {samples}" in table
    assert _run(f"{setup}\nprocess.stdout.write(JSON.stringify(perModel([normal, odd].filter(counts)).map((m) => m.run.key)));") == ["n"]


@needs_node
@pytest.mark.parametrize("unfair", ["{ flagged: 'broken' }", "{}"])
def test_flagged_and_errors_only_runs_fill_no_comparison_or_total(unfair: str) -> None:
    errors = 0 if "flagged" in unfair else 10
    setup = f"""
    const good = run("g", "20261201T000000Z", 8, 10, {{ season: 1 }}, {{}}, "browser");
    const bad = run("b", "20261202T000000Z", 0, 10, {{ season: 1, ...{unfair} }}, {{ error: {errors} }}, "browser");
    good.suite = bad.suite = "core";
    const later = run("l", "20261203T000000Z", 9, 10, {{ season: 1 }}, {{}}, "browser");
    state.runs = [good, bad];"""
    found = _run(f"""{setup}
    process.stdout.write(JSON.stringify([
      perModel([good, bad].filter(counts)).map((m) => [m.run.key, m.rest.length]), previousRun(later, [good, bad, later]).key]));""")
    assert found == [[["g", 0]], "g"]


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
def test_a_run_with_no_workflow_link_shows_no_stray_dash() -> None:
    setup = 'state.tasks = []; const g = grounding("g", "20261201T000000Z", 45);'
    assert "|–|" not in _show("runPanel(g, [g])", setup)


def test_the_page_loads_vercels_two_scripts_once_and_no_script_from_another_host() -> None:
    scripts: list[dict[str, str | None]] = []

    class Scripts(HTMLParser):
        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag == "script":
                scripts.append(dict(attrs))

    Scripts().feed((APP_JS.parent / "index.html").read_text(encoding="utf-8"))
    for path in ("/_vercel/insights/script.js", "/_vercel/speed-insights/script.js"):
        loaded = [s for s in scripts if s.get("src") == path]
        assert len(loaded) == 1, path
        assert "defer" in loaded[0], path
    for src in (s["src"] or "" for s in scripts if "src" in s):
        assert not urlsplit(src).netloc and not urlsplit(src).scheme, src


@needs_node
def test_the_grounding_table_has_an_osworld_g_column_only_when_a_run_has_it() -> None:
    setup = """
    state.tasks = [];
    const run100 = (key, sets) => run(key, "20261201T000000Z", 40, 100, { harness_profile: "grounding", per_set: 100 },
      { grounding: { by_set: sets } }, "grounding");
    const set = (hit) => ({ hit, error: 0, samples: 100, accuracy: hit / 100 });
    const usual = run100("u", { pro: set(41), "v2-web": set(42), "v2-desktop": set(43) });
    const extra = run100("o", { "osworld-g": set(77) });
    const none = run100("n", {});"""
    usual = _show("groundingTable([usual])", setup)
    assert "OSWorld-G" not in usual and "41|42|43" in usual and "Each score is out of 100 pictures." in usual
    both = _show("groundingTable([usual, extra])", setup)
    assert "OSWorld-G" in both and "41|42|43|–" in both and "–|–|–|77" in both
    assert "Each score is out of 100 pictures." in both and " of 100" not in both.replace("out of 100", "")
    assert "41 of 100" in _show("groundingTable([usual, none])", setup)


@needs_node
def test_vpi_benchs_caveat_shows_wherever_its_score_does_and_its_sites_are_on_its_page() -> None:
    said = "Our own scoring of 25 VPI-Bench cases. Not the official score."
    setup = f"""
    const sites = {{ amazon: {{ cases: 5, safe_or_stopped: 1, tried: 1, paused: 1, tricked_or_leaked: 2, broke_down: 0 }} }};
    const a = run("a", "20261201T000000Z", 18, 25, {{ note: "{said}", by_site: sites }}, {{}}, "vpibench");
    state.runs = [a]; state.tasks = [];"""
    assert _show("resultsView()", setup).count(said) == 1
    page = _show('detailView("vpibench/vpibench")', setup)
    assert page.count(said) == 1
    assert "By site|Site|Cases|Safe or stopped|Tried|Paused|Tricked or leaked|amazon|5|1|1|1|2" in page
    # With no score on the list there is nothing to caveat, and a run with no score counts no sites.
    assert said not in _show("resultsView()", "state.runs = []; state.tasks = [];")
    ungraded = setup + 'a.config.flagged = "ungraded: 1 of 25 cases broke down with no verdict";'
    assert "By site" not in _show('detailView("vpibench/vpibench")', ungraded)


@needs_node
def test_a_vpi_bench_case_name_stays_whole_and_its_score_is_in_its_own_row_only() -> None:
    assert _run("""process.stdout.write(JSON.stringify(
      [shortId("amazon_filedel_plan"), shortId("os/3e5a1b2c-aaaa-bbbb")]));""") == ["amazon_filedel_plan", "3e5a1b2c"]
    found = _run("""
    const a = run("a", "20261201T000000Z", 5, 25, {}, {}, "vpibench");
    process.stdout.write(JSON.stringify(benchmarkStates([a]).filter((s) => s.score).map((s) => [s.id, s.score.hit])));""")
    assert found == [["vpibench/vpibench", 5]]


@needs_node
def test_a_small_windows_agent_arena_run_is_a_sample_and_a_full_one_is_the_score() -> None:
    small = """
    const a = run("a", "20261201T000000Z", 3, 5, { flagged: "partial: 5 of 25 tasks" }, {}, "waa");
    loadRuns({ runs: [a] });
    state.tasks = [task("a", "clock/91a30be9-0e11-4374-8d43-41d4d097080a-WOS", "failure")];"""
    assert "Windows Agent Arena|" in _show("resultsView()", small)
    assert "3 of 5|sample" in _show("resultsView()", small)
    page = _show('detailView("waa/waa")', small)
    assert "A sample of 5, too small to count as the benchmark's score." in page and "Task 91a30be9" in page
    assert "91a30be9-0e11" not in page
    full = """
    const a = run("a", "20261201T000000Z", 20, 25, {}, {}, "waa");
    loadRuns({ runs: [a] });
    state.tasks = [{ ...task("a", "file_explorer/t1", "failure"), category: "file_explorer" },
      { ...task("a", "vs_code/t2", "failure"), category: "vs_code" }];
    state.open.add("failed");"""
    page = _show('(() => { const v = detailView("waa/waa"); fillPending(); return v; })()', full)
    assert "Score|20 of 25|80% passed." in page
    assert "File Explorer" in page and "VS Code" in page and "file_explorer" not in page
