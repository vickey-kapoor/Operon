"""KAN-543 points 2 and 11 (dashboard/app.js): only the five focus benchmarks' runs are on the site, and the Cost
tab adds the test runs since the typed bill. Run in Node like test_dashboard_pages.py. All data and amounts are
made up."""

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


BILL = SETUP + """
state.runCosts = new Map([vm(1, 0.5), vm(2, 0.25)]);
const month = (key, at, usd) => ({ month: key, updated_at: at, cap_usd: 50, items: [
  { group: "Cloud", item: "made-up cloud", usd, basis: "billed", counted: true, note: "" }] });
const typed = month("2026-12", "2026-12-10T12:00:00-06:00", 7);
const old = month("2026-11", "2026-11-30T12:00:00-06:00", 9);
state.bill = { configured: true, months: [typed, old], skipped: [] };
loadRuns({ runs: [
  mk("before", "osworld", "20261210T175959Z"),
  mk("same", "osworld", "20261210T180000Z"),
  mk("after", "osworld", "20261210T180001Z", { cost_usd: 1 }, { github_run_url: gh(1) }),
  mk("ground", "grounding", "20261220T000000Z", { cost_usd: 0.25 }),
  mk("inhouse", "browser", "20261220T000000Z", { cost_usd: 99 }),
  mk("november", "grounding", "20261201T030000Z", { cost_usd: 99 }),
] });
const NOW = new Date("2026-12-26T12:00:00Z");
"""


def test_the_headline_adds_the_test_runs_started_after_the_bill_was_typed() -> None:
    # 9 p.m. Dec 1 UTC-6 is still November; "same" started at the very instant the bill was typed.
    page = _show("billPart(NOW)", BILL)
    assert "$8.75 of $50" in page
    assert "Test runs since then|2 runs · our own estimate; free credit may cover it|$1.75" in page
    retyped = _show("billPart(NOW)", BILL + "typed.updated_at = '2026-12-25T00:00:00Z';")
    assert "$7.00 of $50" in retyped and "0 runs" in retyped


def test_a_run_with_a_missing_part_makes_the_amount_a_plus() -> None:
    page = _show("billPart(NOW)", BILL + "state.runCosts = new Map();")
    assert "$8.25+ of $50" in page and "|$1.25+" in page


def test_without_a_bill_for_this_month_every_run_of_the_month_counts() -> None:
    page = _show("billPart(NOW)", BILL + "state.bill.months = [old];")
    assert "No bill typed yet for December 2026" in page and "$3.75+|" in page and " of $50" not in page
    assert "4 runs" in page and "Where it went" not in page


def test_an_earlier_month_stays_as_typed() -> None:
    page = _show("billPart(NOW)", BILL + "state.billMonth = '2026-11';")
    assert "$9.00 of $50" in page and "Test runs" not in page


def test_while_the_vm_costs_load_no_amount_is_claimed() -> None:
    page = _show("billPart(NOW)", BILL + "state.runCosts = null;")
    assert "$8.75" not in page and "Loading" in page
