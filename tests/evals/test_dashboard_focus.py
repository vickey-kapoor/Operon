"""KAN-543 point 11 (dashboard/app.js): only the five focus benchmarks' runs are on the site, on both tabs. Run in
Node like test_dashboard_pages.py. All data is made up."""

from __future__ import annotations

from tests.evals.test_dashboard_brief import APP_JS
from tests.evals.test_dashboard_pages import _run, _show, needs_node

pytestmark = needs_node

SETUP = """
const out = (v) => process.stdout.write(JSON.stringify(v));
const gh = (id) => `https://github.com/o/r/actions/runs/${id}`;
const mk = (key, mode, at, extra = {}, config = {}) => run(key, at, 1, 2, config, { cost_usd: 1, ...extra }, mode);
const vm = (id, usd) => [String(id), { run_id: String(id), vm: "operon-osworld", vm_seconds: 100, vm_cost_usd: usd,
  model_cost_gaps: [], detail: null }];
"""
ALL_MODES = ["osworld", "osworldfull", "osworld2", "mind2web", "webarena", "grounding", "browser", "desktop", "hybrid", "webgames"]
FOCUS = ALL_MODES[:6]


def test_only_the_focus_benchmarks_are_loaded_and_every_stored_run_still_shares_the_vm() -> None:
    found = _run(SETUP + f"""
    loadRuns({{ runs: {ALL_MODES}.map((m, i) => mk(m, m, "20261215T000000Z")) }});
    out([state.runs.map((r) => r.mode), state.allRuns.map((r) => r.mode), state.vmRuns.length]);""")
    assert found == [FOCUS, FOCUS, len(ALL_MODES)]


def test_an_in_house_run_on_the_same_vm_still_takes_its_share() -> None:
    found = _run(SETUP + """
    state.runCosts = new Map([vm(1, 2)]);
    loadRuns({ runs: ["osworld", "desktop"].map((m) => mk(m, m, "20261215T000000Z", { mean_seconds: 10 },
      { github_run_url: gh(1) })) });
    out([state.allRuns.length, runCost(state.allRuns[0]).vm]);""")
    assert found == [1, 1]


def test_old_addresses_of_removed_pages_go_to_results() -> None:
    routes = _run("""process.stdout.write(JSON.stringify(
      [["#nightly"], ["#free"], ["", "nightly"], ["", "free"]].map(([h, s]) => routeFor(h, s))));""")
    assert routes == [{"tab": "results", "suite": None}] * 4
    assert "All results" not in _show('detailView("desktop/core")', "state.runs = [];")


def test_the_page_asks_for_no_nightly_check_and_no_judge_checks() -> None:
    text = (APP_JS.parent / "app.js").read_text(encoding="utf-8") + (APP_JS.parent / "index.html").read_text(encoding="utf-8")
    for gone in ("api/freescore", "api/judge", "Nightly", "nightly check", "Older in-house", "Judge check"):
        assert gone not in text, gone


def test_results_open_on_the_list_with_no_headline_above_it() -> None:
    page = _show("resultsView()", SETUP + 'state.runs = [mk("a", "osworld", "20261215T000000Z")]; state.tasks = [];')
    assert page.startswith("Benchmarks") and "Operon passes" not in page
