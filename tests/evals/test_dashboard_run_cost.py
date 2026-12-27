"""KAN-543 (dashboard/app.js): a run opens to what it cost (model, VM, grader), then its score, then the rest; and runs
kept only in notes are a score but never a baseline. Run in Node like test_dashboard_pages.py. All data is made up."""

from __future__ import annotations

import pytest

from tests.evals.test_dashboard_pages import _run, _show, needs_node

pytestmark = needs_node

SETUP = """
const gh = (id) => `https://github.com/o/r/actions/runs/${id}`;
const vmRow = (id, seconds, usd, extra = {}) => [String(id), { run_id: String(id), vm: "operon-osworld (n2-standard-4)",
  vm_seconds: seconds, vm_cost_usd: usd, model_cost_gaps: [], detail: null, ...extra }];
const costs = (...rows) => { state.runCosts = new Map(rows); };
const bare = (key, mode, id, extra = {}, config = {}) => run(key, "20261215T000000Z", 5, 10,
  { github_run_url: id ? gh(id) : undefined, ...config }, { cost_usd: 1, ...extra }, mode);
const out = (v) => process.stdout.write(JSON.stringify(v));
const c = (r) => { const x = runCost(r); return [x.model, x.vm, x.other, x.total, x.missing, x.perPass]; };
"""


def test_a_run_costs_its_model_its_vm_and_its_grader() -> None:
    found = _run(SETUP + """
    costs(vmRow(1, 3600, 0.5));
    const r = bare("a", "osworld", 1, { gpu_cost_usd: 0.25 });
    state.vmRuns = [r];
    out(c(r));""")
    assert found == [1.25, 0.5, 0, 1.75, [], 0.35]


def test_an_unknown_part_is_never_zero() -> None:
    found = _run(SETUP + """
    costs(vmRow(1, null, null, { vm: "Azure VM", detail: "ran on an Azure VM whose size is not recorded" }),
          vmRow(2, 0, 0, { vm: null }));
    const azure = bare("a", "osworld", 1), none = bare("b", "osworld", 2), norow = bare("d", "osworld", 3);
    const nomodel = bare("e", "osworld", 2, { cost_usd: undefined });
    state.vmRuns = [azure, none, norow, nomodel];
    out([c(azure), c(none), c(norow), c(nomodel)]);""")
    azure, none, norow, nomodel = found
    assert azure == [1, None, 0, 1, ["VM"], 0.2]
    assert none[1] == 0 and none[4] == []
    assert norow[1] is None and norow[4] == ["VM"]
    assert nomodel[0] is None and nomodel[3] == 0 and nomodel[4] == ["model"]


def test_modes_without_a_vm_cost_nothing_there_and_the_mind2web_grader_is_unknown() -> None:
    found = _run(SETUP + """
    costs();
    const all_ = ["grounding", "mind2web", "webarena", "webgames"].map((m) => bare(m, m, 9));
    state.vmRuns = all_;
    const judged = bare("j", "browser", 9, { judge_cost_usd: 0.2 });
    const unjudged = { ...bare("u", "browser", 9), judge_model: "gemini-x" };
    out([all_.map((r) => [runCost(r).vm, runCost(r).other]), runCost(judged).other, runCost(unjudged).other,
         runCost(bare("n", "browser", 9)).other]);""")
    assert found == [[[0, 0], [0, None], [0, 0], [0, 0]], 0.2, None, 0]


def test_a_recorded_mind2web_grader_cost_shows_and_a_free_grading_is_zero() -> None:
    found = _run(SETUP + """
    costs();
    out([0.2, 0].map((c) => runCost(bare("m", "mind2web", 9, { judge_cost_usd: c })).other));""")
    assert found == [0.2, 0]


def test_one_workflow_runs_vm_is_shared_by_run_time_among_the_runs_that_use_it() -> None:
    found = _run(SETUP + """
    costs(vmRow(1, 4000, 2));
    const a = bare("a", "osworld", 1, { mean_seconds: 30 }), b = bare("b", "osworld", 1, { mean_seconds: 10 });
    const web = bare("w", "webarena", 1), hidden = bare("h", "osworld", 1, { mean_seconds: 10 }, { backend: "x" });
    state.vmRuns = [a, b, web, hidden];
    const shared = [runCost(a).vm, runCost(b).vm, runCost(web).vm, runCost(a).notes.vm];
    delete b.summary.mean_seconds;
    out([shared, runCost(a).vm]);""")
    (a, b, web, note), unknown = found
    assert (a, b, web) == (1.2, 0.4, 0)
    assert "its share of the VM time of 3 runs" in note
    assert unknown is None


def test_a_model_cost_with_gaps_says_it_may_be_too_low() -> None:
    found = _run(SETUP + """
    costs(vmRow(1, 60, 0.1, { model_cost_gaps: ["grader_cost_unknown"] }), vmRow(2, 60, 0.1, { model_cost_gaps: ["cells_without_report"] }));
    const notes = [bare("a", "osworld", 1), bare("b", "osworld", 2), bare("d", "osworld", 1, { unpriced_calls: 1 })];
    state.vmRuns = notes;
    out(notes.map((r) => String(runCost(r).notes.model).includes("too low")));""")
    assert found == [False, True, True]


def test_a_run_with_a_cost_note_shows_it_instead_of_the_general_warning() -> None:
    found = _run(SETUP + """
    costs(vmRow(1, 60, 0.1));
    const r = bare("a", "osworld", 1, { cost_may_be_low: true, cost_note: "an estimate at the price charged" });
    state.allRuns = [r];
    out(runCost(r).notes.model);""")
    assert "an estimate at the price charged" in found and "not recorded" not in found


def test_the_panel_shows_what_it_cost_then_the_score_then_the_rest() -> None:
    page = _show("runPanel(r, [r])", SETUP + """
    costs(vmRow(1, 3960, 0.2136));
    const r = bare("a", "osworld", 1, { failure: 5, mean_seconds: 20 }, { model: "m1" });
    state.vmRuns = [r]; state.tasks = []; state.reports.a = { results: [] };""")
    order = ["What this run cost", "Model (API)", "Google VM", "1.1 h", "Grader", "Total", "Score", "5 of 10 passed", "20.0 s a task"]
    assert [page.index(word) for word in order] == sorted(page.index(word) for word in order)
    assert "estimated from VM time at list price, without disk, network or credits" in page
    assert "Cost per passed task|$0.243" in page and "Total|$1.21" in page


def test_an_incomplete_total_is_said_as_at_least_and_an_ungraded_run_has_no_cost_per_pass() -> None:
    setup = SETUP + """
    costs();
    const r = bare("a", "osworld", 7, { cost_usd: 0.12 });
    state.vmRuns = [r]; state.tasks = []; state.reports.a = { results: [] };"""
    page = _show("runPanel(r, [r])", setup)
    assert "Total|without the VM|at least $0.120" in page
    assert "$0.12+" in _show("runsTable([r], [r])", setup)
    ungraded = _show("runPanel(r, [r])", setup + "r.config.flagged = 'ungraded: no grader key; imported for its cost only';")
    assert "Cost per passed task" not in ungraded and "Not graded" in ungraded


def test_while_the_vm_costs_load_no_total_is_claimed() -> None:
    setup = SETUP + """
    const r = bare("a", "osworld", 7); state.vmRuns = [r]; state.runCosts = null;"""
    assert "$" not in _show("runsTable([r], [r])", setup) + _show("benchRow(benchmarkStates([r])[0])", setup)


def test_a_failed_load_of_the_vm_costs_is_said_once() -> None:
    page = _show('detailView("osworld/osworld")', SETUP + """
    costs(); state.runCostsError = "boom";
    const a = bare("a", "osworld", 1), b = bare("b", "osworld", 2);
    state.runs = [a, b]; state.vmRuns = [a, b]; state.tasks = [];""")
    # Once above the page, and once as the reason on the cost line that is missing.
    assert page.count("VM costs could not be loaded, so they are missing below.") == 1
    assert "Google VM|The VM costs could not be loaded.|Not logged" in page


NOTES = SETUP + """
const older = bare("o", "osworld", 1, { success: 9, tasks: 10 }, { harness_profile: "thin" });
older.started_at = "20261101T000000Z";
const notes = run("n", "20261115T000000Z", 21, 25, { harness_profile: "thin", from_notes: true, github_run_url: gh(5) },
  { cost_usd: 3.11, mean_seconds: undefined, error: undefined }, "osworld");
const later = bare("l", "osworld", 2, {}, { harness_profile: "thin" });
later.started_at = "20261201T000000Z";
costs(vmRow(5, null, null, { vm: "Azure VM", detail: "ran on an Azure VM whose size is not recorded" }));
state.runs = [older, notes, later]; state.vmRuns = state.runs; state.tasks = [];
"""


def test_a_run_from_notes_is_a_score_and_is_compared_but_is_no_baseline() -> None:
    found = _run(NOTES + """
    out([counts(notes), previousRun(later, state.runs).key, previousRun(notes, state.runs),
         perModel([notes].filter(counts)).length]);
    """)
    assert found == [True, "o", None, 1]
    page = _show('detailView("osworld/osworld")', NOTES + 'state.open = new Set(["runs"]);'
                 ' const v = () => { const x = detailView("osworld/osworld"); for (const f of pending.splice(0)) f(); return x; };')
    assert "OSWorld-Verified|" in page


def test_a_run_from_notes_opens_to_its_cost_and_score_without_fetching_a_report() -> None:
    page = _show("runPanel(notes, state.runs)", NOTES + "global.fetch = () => { throw new Error('no fetch'); };")
    assert "Taken from notes: the run's files on GitHub are gone, so there are no task details." in page
    assert "$3.11" in page and "Azure VM" in page and "size is not recorded" in page and "21 of 25 passed" in page
    assert "Loading" not in page


def test_a_from_notes_run_is_dropped_when_the_real_run_is_there_too() -> None:
    found = _run(NOTES + """
    const real = bare("r", "osworld", 5);
    out([withoutRepeatedNotes([notes, real]).map((r) => r.key), withoutRepeatedNotes([notes, older]).length]);""")
    assert found == [["r"], 2]


FULL = SETUP + """
const tasks = [];
const part = (key, at, id, names) => {
  for (const [name, outcome] of names) tasks.push({ run_key: key, task: name, category: name.split("/")[0], outcome });
  return run(key, at, names.filter(([, o]) => o === "success").length, names.length,
    { harness_profile: "thin", model: "m1", task_list: "l1", osworld_commit: "c1", github_run_url: gh(id),
      flagged: "part 1 of 2: 2 of 4 tasks" }, { cost_usd: 1, error: 0 }, "osworldfull");
};
const a = part("a", "20261225T000000Z", 1, [["chrome/1", "success"], ["chrome/2", "failure"]]);
const b = part("b", "20261226T000000Z", 2, [["vlc/1", "success"], ["vlc/2", "success"]]);
b.config.flagged = "part 2 of 2: 2 of 4 tasks";
for (const r of [a, b]) r.summary.tasks = 2;
a.config.flagged = "part 1 of 2: 2 of 4 tasks";
costs(vmRow(1, 3600, 0.5));
state.runs = [a, b]; state.vmRuns = state.runs; state.tasks = tasks; state.selected = "pass:a";
const pass = fullListPasses([a, b], tasks)[0];
"""


def test_the_full_list_pass_opens_to_the_parts_costs_and_passes_by_app() -> None:
    cost = _run(FULL + "out(c(pass));")
    assert cost == [2, 0.5, 0, 2.5, ["VM"], 2.5 / 3]
    page = _show("page()", FULL + """
    state.open = new Set(["parts-pass:a"]);
    const page = () => { const x = detailView("osworld/osworld"); for (const f of pending.splice(0)) f(); return x; };""")
    assert "$2.50+|Estimated. At least $0.83 for each task passed." in page
    assert "1.0 hours at list price, not known for every part." in page and "Total|$2.50+" in page
    assert "3 of 4|75% passed. 1 task failed." in page
    assert "By app, of the tasks that have a result." in page and "chrome|1 of 2" in page.lower() and "vlc|2 of 2" in page.lower()
    assert "The 2 parts" in page or "The two parts" in page


@pytest.mark.parametrize("low", [
    "{ unpriced_calls: 1 }", "{ steps_without_usage: 2 }", "{ calls_without_tokens: 1 }", "{ unreadable_usage_files: 1 }",
    "{ tasks_without_usage: 1 }", "{ incomplete: true }", "{ cost_may_be_low: true }",
])
def test_a_model_cost_known_to_be_too_low_makes_the_total_at_least(low: str) -> None:
    setup = SETUP + f"""
    costs(vmRow(1, 3600, 0.5));
    const r = bare("a", "osworld", 1, {low});
    state.vmRuns = [r]; state.tasks = []; state.reports.a = {{ results: [] }};"""
    assert _run(setup + "out([runCost(r).model, runCost(r).missing]);") == [1, ["model"]]
    page = _show("runPanel(r, [r])", setup)
    assert "may be too low" in page.lower() and "|at least $1.00|" in page
    assert "Total|without some of the model cost|at least $1.50" in page
    assert "$1.50+" in _show("runsTable([r], [r])", setup)
    nothing = _show("runPanel(r, [r])", setup + "r.summary.cost_usd = 0;")
    assert "|Not logged|Google VM" in nothing and "Total|without some of the model cost|at least $0.500" in nothing


def test_a_low_gap_on_the_cost_record_counts_and_the_grader_and_notes_gaps_do_not() -> None:
    found = _run(SETUP + """
    costs(vmRow(1, 60, 0.1, { model_cost_gaps: ["grader_cost_unknown", "from_notes"] }),
          vmRow(2, 60, 0.1, { model_cost_gaps: ["cells_without_report"] }));
    const a = bare("a", "osworld", 1), b = bare("b", "osworld", 2);
    state.vmRuns = [a, b];
    out([runCost(a).missing, runCost(b).missing]);""")
    assert found == [[], ["model"]]


def test_a_run_from_notes_is_never_the_headline_score() -> None:
    setup = NOTES + "state.runs = [older, notes]; state.allRuns = state.runs; notes.summary.success = 25;"
    assert _run(setup + "out([pickRun(state.runs).run.key, pickRun([notes]).run, pickRun([notes]).why]);") == [
        "o", None, "Only a run from notes"]
    page = _show("page()", setup + """
    state.open = new Set(["runs"]);
    const page = () => { const x = detailView("osworld/osworld"); for (const f of pending.splice(0)) f(); return x; };""")
    assert "Nov 14, from notes|25" in page and "9 of 10" in page


def test_an_estimated_task_cost_reads_about_and_is_counted_under_by_task() -> None:
    setup = """
    const r = run("a", "20261101T000000Z", 1, 3, {}, { cost_usd: 1,
      cost_corrected: { from_usd: 2, tasks_repriced: 1, tasks_estimated: 1, tasks_unchanged: 0 } });
    state.reports.a = { results: [{ task: "t1", cost_usd: 0.12, cost_estimated: true }, { task: "t2", cost_usd: 0.5 }] };"""
    page = _show("costPanel(r)", setup)
    assert "|about $0.120" in page and "about $0.500" not in page
    assert "By task|1 task cost is an estimate, because its tokens were not saved.|" in page
    assert "add up" not in page
    left = _show("costPanel(r)", setup + "r.summary.cost_corrected.tasks_estimated = 2; r.summary.cost_corrected.tasks_unchanged = 1;")
    assert ("2 task costs are estimates, because their tokens were not saved. 1 could not be repriced, so the tasks "
            "may not add up to the run's cost exactly.") in left
    assert "estimate" not in _show("costPanel(r)", setup + "delete r.summary.cost_corrected;").split("By task")[1].split("|")[1]


def test_every_task_table_marks_an_estimated_cost_and_says_how_many() -> None:
    setup = """
    const r = run("a", "20261101T000000Z", 1, 2, {}, { cost_usd: 1, cost_corrected: { tasks_estimated: 1 } }, "webarena");
    state.tasks = [{ run_key: "a", task: "t1", outcome: "success", cost_usd: 0.12, cost_estimated: true },
      { run_key: "a", task: "t2", outcome: "success", cost_usd: 0.5 }];"""
    page = _show("everyTask(r)", setup)
    assert "about $0.120" in page and "about $0.500" not in page
    assert page.endswith("1 task cost is an estimate, because its tokens were not saved.")
