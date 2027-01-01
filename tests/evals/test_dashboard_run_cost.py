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


def test_the_billed_vm_cost_replaces_the_estimate_and_says_so() -> None:
    found = _run(SETUP + """
    costs(vmRow(1, 3600, 0.5, { billed_vm_usd: 0.75 }), vmRow(2, 3600, 0.5));
    const billed = bare("a", "osworld", 1), estimate = bare("b", "osworld", 2);
    state.vmRuns = [billed, estimate];
    const both = [billed, estimate].map((r) => [runCost(r).vm, runCost(r).notes.vm]);
    out([...both, costLines(billed)[1][1], costLines(estimate)[1][1]]);""")
    (billed, billed_note), (estimate, estimate_note), billed_line, estimate_line = found
    assert billed == 0.75 and "Google's billed cost" in billed_note and "list price" not in billed_note
    assert estimate == 0.5 and "list price" in estimate_note
    assert "Google's billed cost" in billed_line and "list price" in estimate_line


def test_the_cost_note_does_not_claim_operons_count_for_a_billed_vm() -> None:
    found = _run(SETUP + """
    costs(vmRow(1, 3600, 0.5));
    const before = costNote();
    costs(vmRow(1, 3600, 0.5, { billed_vm_usd: 0.75 }));
    out([before, costNote()]);""")
    before, after = found
    assert "the VM, by Operon's own count" in before
    assert "the VM, by Operon's own count" not in after and "Google's billed cost" in after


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
    const all_ = ["grounding", "mind2web", "webarena", "webgames", "vpibench"].map((m) => bare(m, m, 9));
    state.vmRuns = all_;
    const judged = bare("j", "browser", 9, { judge_cost_usd: 0.2 });
    const unjudged = { ...bare("u", "browser", 9), judge_model: "gemini-x" };
    out([all_.map((r) => [runCost(r).vm, runCost(r).other]), runCost(judged).other, runCost(unjudged).other,
         runCost(bare("n", "browser", 9)).other]);""")
    assert found == [[[0, 0], [0, None], [0, 0], [0, 0], [0, 0]], 0.2, None, 0]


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
    setup = NOTES + "state.runs = [older, notes]; notes.summary.success = 25;"
    assert _run(setup + "out([pickRun(state.runs).run.key, pickRun([notes]).run, pickRun([notes]).why]);") == [
        "o", None, "Only a run from notes"]
    page = _show("page()", setup + """
    state.open = new Set(["runs"]);
    const page = () => { const x = detailView("osworld/osworld"); for (const f of pending.splice(0)) f(); return x; };""")
    assert "Nov 14, from notes|25" in page and "9 of 10" in page


def test_a_corrected_run_says_which_task_costs_are_estimates() -> None:
    setup = """
    const r = run("a", "20261101T000000Z", 1, 3, {}, { cost_usd: 1,
      cost_corrected: { from_usd: 2, tasks_repriced: 1, tasks_estimated: 1, tasks_unchanged: 0 } });"""
    said = _show("estimatedTasks(r)", setup)
    assert said == "1 task cost is an estimate, because its tokens were not saved."
    left = _show("estimatedTasks(r)", setup + "r.summary.cost_corrected.tasks_estimated = 2; r.summary.cost_corrected.tasks_unchanged = 1;")
    assert left == ("2 task costs are estimates, because their tokens were not saved. 1 could not be repriced, so the tasks "
                    "may not add up to the run's cost exactly.")
    assert _show("estimatedTasks(r)", setup + "delete r.summary.cost_corrected;") == ""


def test_every_task_table_marks_an_estimated_cost_and_says_how_many() -> None:
    setup = """
    const r = run("a", "20261101T000000Z", 1, 2, {}, { cost_usd: 1, cost_corrected: { tasks_estimated: 1 } }, "webarena");
    state.tasks = [{ run_key: "a", task: "t1", outcome: "success", cost_usd: 0.12, cost_estimated: true },
      { run_key: "a", task: "t2", outcome: "success", cost_usd: 0.5 }];"""
    page = _show("everyTask(r)", setup)
    assert "about $0.120" in page and "about $0.500" not in page
    assert page.endswith("1 task cost is an estimate, because its tokens were not saved.")


# KAN-383: the tasks route sends no judge reasons; the run's table takes them from its report.
REASONS = """
const r = run("a", "20261101T000000Z", 1, 3, {}, {}, "webarena");
state.tasks = [{ run_key: "a", task: "t1", outcome: "failure" }, { run_key: "a", task: "t1", outcome: "failure", attempt: 2 },
  { run_key: "a", task: "t2", outcome: "success" }];
const asked = [];
const report = { results: [{ task: "t1", attempt: 2, outcome: "failure", judge_reason: "Second try." },
  { task: "t1", outcome: "failure", judge_reason: "First try." },
  { task: "t2", outcome: "success", judge_reason: "Looks right." }] };
global.fetch = async (url) => { asked.push(url); return { ok: true, json: async () => report }; };
"""


def test_every_task_table_takes_each_failed_attempts_reason_from_the_report() -> None:
    page = _show("everyTask(r)", REASONS)
    assert page.index("First try.") < page.index("Second try.")
    assert "Looks right." not in page
    found = _run(REASONS + """
    everyTask(r); everyTask(r);
    await new Promise((done) => setTimeout(done, 0));
    process.stdout.write(JSON.stringify([asked, state.tasks.some((t) => "judge_reason" in t)]));""")
    assert found == [["api/report?key=a"], False]  # one request, and the loaded tasks are left as they came


def test_every_task_table_keeps_its_plain_words_when_the_report_fails_and_asks_again() -> None:
    setup = REASONS + 'global.fetch = async (url) => { asked.push(url); throw new Error("offline"); };'
    page = _show("everyTask(r)", setup)
    assert "Failed" in page and "Task t1" in page and "First try." not in page
    found = _run(setup + """
    for (let i = 0; i < 2; i++) { everyTask(r); await new Promise((done) => setTimeout(done, 0)); }
    process.stdout.write(JSON.stringify(asked.length));""")
    assert found == 2


def test_every_task_table_with_nothing_failed_asks_for_no_report() -> None:
    setup = REASONS + 'state.tasks = state.tasks.filter((t) => t.outcome === "success");'
    found = _run(setup + "everyTask(r); process.stdout.write(JSON.stringify(asked));")
    assert found == []


# KAN-543 part k: what a run's lost model calls cost, from the provider's usage report. All numbers are made up.
LOST = SETUP + """
const gpt = (key, id, extra = {}) => bare(key, "osworld", id, extra, { model: "gpt-6.3-astra" });
const entry = (usd, count, note) => ({ usd, count, ...(note ? { note } : {}) });
const setup = (runs, lost) => { costs(vmRow(1, 3600, 0.5)); state.vmRuns = runs; state.lostCalls = lost;
  state.runs = runs; state.tasks = []; runs.forEach((x) => { state.reports[x.key] = { results: [] }; }); };
"""


def test_a_lost_call_is_its_own_row_and_the_total_needs_no_plus() -> None:
    setup = LOST + """
    const r = gpt("a", 1, { lost_calls: 3 });
    setup([r], { 1: entry(0.25, 3, "It ran on far too long.") });
    """
    assert _run(setup + "out([runCost(r).total, runCost(r).missing, runCost(r).perPass]);") == [1.75, [], 0.35]
    panel = _show("runPanel(r, [r])", setup)
    assert "|$1.00|Three lost answers (API)|It ran on far too long.|$0.250|Google VM" in panel
    assert "too low" not in panel and "no usage reported" not in panel and "OpenAI's page" not in panel
    page = _show('costSection(r)', setup)
    assert "$1.75|" in page and "$1.75+" not in page
    assert "Three lost answers (API)|It ran on far too long.|$0.25|Google VM" in page
    assert "$1.75" in _show("runsTable([r], [r])", setup) and "$1.25|$0.50|$1.75" in _show("runsTable([r], [r])", setup)


def test_a_zero_entry_removes_the_plus_and_adds_no_row() -> None:
    setup = LOST + 'const r = gpt("a", 1); setup([r], { 1: entry(0, 0) });'
    assert _run(setup + "out([runCost(r).total, runCost(r).missing]);") == [1.5, []]
    assert "lost answer" not in _show("runPanel(r, [r])", setup)
    assert "lost answer" not in _show("costSection(r)", setup)


def test_other_gaps_keep_the_plus() -> None:
    setup = LOST + 'const r = gpt("a", 1, { steps_without_usage: 1 }); setup([r], { 1: entry(0.25, 1) });'
    assert _run(setup + "out(runCost(r).missing);") == ["model"]
    assert "One lost answer (API)|$0.250" in _show("runPanel(r, [r])", setup)


def test_without_an_entry_nothing_changes_and_a_shared_workflow_run_ignores_it() -> None:
    found = _run(LOST + """
    const a = gpt("a", 1, { mean_seconds: 10 }), b = gpt("b", 1, { mean_seconds: 10 });
    const g = bare("g", "osworld", 1, { mean_seconds: 10 }, { model: "gemini-x" });
    const seen = (runs, lost) => { setup(runs, lost); const x = runCost(a); return [x.total, x.missing, x.lost]; };
    out([seen([a], {}), seen([a, b], { 1: entry(0.25, 1) }), seen([a, g], { 1: entry(0.25, 1) })[2].value,
      (setup([a, g], { 1: entry(0.25, 1) }), runCost(g).lost)]);""")
    assert found == [[1.5, ["model"], None], [1.25, ["model"], None], 0.25, None]


def test_the_parts_of_a_pass_add_up_and_the_notes_say_so() -> None:
    setup = FULL.replace("const pass = fullListPasses([a, b], tasks)[0];", "") + """
    a.config.model = b.config.model = "gpt-6.3-astra";
    state.lostCalls = { 1: { usd: 0.2, count: 2, note: "Ran long." }, 2: { usd: 0.1, count: 1, note: "Ran long." } };
    const pass = fullListPasses([a, b], tasks)[0];
    """
    found = _run(setup + "const x = runCost(pass); out([x.lost, x.total, x.missing]);")
    assert found[0]["count"] == 3 and found[0]["note"] == "Ran long." and abs(found[0]["value"] - 0.3) < 1e-9
    assert abs(found[1] - 2.8) < 1e-9 and found[2] == ["VM"]
    page = _show("costSection(pass)", setup)
    assert "Three lost answers (API)|Ran long.|$0.30|Google VM" in page
    table = _show("partsTable(pass)", setup)
    assert "The model column includes the lost answers: two in the first part and one in the second." in table
    assert "All parts|3 of 4|$2.30" in table
    compare = _show("(() => { const b = new Node('div'); compareModels(b); return b; })()", setup)
    assert ("Costs are Operon's own count. The full list includes $0.30 for three lost answers, "
            "found in OpenAI's usage report.") in compare


def test_nothing_is_said_about_lost_answers_when_there_are_none() -> None:
    setup = FULL
    assert "lost answer" not in _show("partsTable(pass)", setup)
    assert "lost answer" not in _show("(() => { const b = new Node('div'); compareModels(b); return b; })()", setup)


def test_the_cost_note_says_it_was_corrected_only_when_there_is_an_entry() -> None:
    said = "by Operon's own count, corrected with OpenAI's usage report. A plus sign"
    found = _run(LOST + "const a = costNote(); state.lostCalls = { 1: entry(0, 0) }; out([a, costNote()]);")
    assert said not in found[0] and "by Operon's own count. A plus sign" in found[0]
    assert said in found[1]


def test_the_runs_table_says_when_its_model_column_includes_lost_answers() -> None:
    setup = LOST + 'const r = gpt("a", 1); setup([r], { 1: entry(0.25, 1) });'
    assert "The model column includes lost answers." in _show("runsTable([r], [r])", setup)
    assert "lost answers" not in _show("runsTable([r], [r])", setup + "state.lostCalls = { 1: entry(0, 0) };")


# KAN-579: the parts of a split run share one workflow run, which started no VM.
SPLIT = FULL + """
a.config.part = "1/2"; b.config.part = "2/2";
a.config.model = b.config.model = "gpt-6.3-astra";
b.config.github_run_url = gh(1);
costs(vmRow(1, 0, 0, { vm: null }));
state.lostCalls = { 1: { usd: 0.2, count: 2, note: "Ran long." } };
const split = fullListPasses([a, b], tasks)[0];
"""


def test_the_lost_calls_of_a_split_run_are_counted_exactly_once() -> None:
    found = _run(SPLIT + """const x = runCost(split);
    out([x.lost.value, x.lost.count, x.total, x.missing, [a, b].map((r) => runCost(r).total).sort(),
         [a, b].map((r) => runCost(r).missing)]);""")
    assert found == [0.2, 2, 2.2, [], [1, 1.2], [[], []]]


def test_two_runs_of_one_part_under_one_workflow_run_still_take_no_lost_entry() -> None:
    found = _run(SPLIT + """b.config.part = "1/2"; out([runCost(a).lost, runCost(b).lost]);""")
    assert found == [None, None]


def test_a_pass_of_split_parts_names_no_google_machine() -> None:
    found = _run(SPLIT + "out([runCost(split).vm, costLines(split).map((l) => l[0])]);")
    assert found == [0, ["Model (API)", "Two lost answers (API)", "GitHub machine"]]


def test_a_windows_agent_arena_run_pays_for_the_vm_and_nothing_for_grading() -> None:
    found = _run(SETUP + """
    costs(vmRow(1, 3600, 0.5));
    const r = bare("a", "waa", 1);
    state.vmRuns = [r];
    out([...c(r).slice(0, 4), graderPart(r).note]);""")
    assert found == [1, 0.5, 0, 1.5, "scored by the benchmark's own checker, free"]
