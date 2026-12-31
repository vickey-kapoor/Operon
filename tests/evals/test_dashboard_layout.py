"""KAN-543 (dashboard/): the results list, the compare tables and the benchmark pages. Run in Node like
test_dashboard_pages.py. All data but the served task list is made up."""

from __future__ import annotations

import json
from collections import Counter

from tests.evals.test_dashboard_brief import APP_JS
from tests.evals.test_dashboard_pages import _run, _show, needs_node

DATA = APP_JS.parent / "data-files"

SETUP = """
state.tasks = []; state.runCosts = new Map();
const gh = (id) => `https://github.com/o/r/actions/runs/${id}`;
const opened = (path) => { const v = detailView(path); fillPending(); return v; };
const ran = (key, mode, config = {}, extra = {}, success = 20, tasks = 25, at = "20261201T120000Z") =>
  run(key, at, success, tasks, { model: "gemini-3.5-flash", harness_profile: "thin", github_run_url: gh(5), ...config },
    { cost_usd: 1, ...extra }, mode);
const use = (...runs) => { state.runs = runs; state.vmRuns = runs; };
"""


@needs_node
def test_a_gpt_run_cost_is_said_to_be_higher_and_no_other_model_is() -> None:
    gpt = _show('opened("osworld/osworld")', SETUP + 'use(ran("g", "osworld", { model: "gpt-6.1-sol" }));')
    assert "OpenAI's page showed more than this count" in gpt and "Total|$1.00+" in gpt
    gemini = _show('opened("osworld/osworld")', SETUP + 'use(ran("g", "osworld"));')
    assert "OpenAI" not in gemini


@needs_node
def test_a_score_older_than_45_days_says_its_age_and_a_newer_one_does_not() -> None:
    marks = _run(SETUP + """
    const now = new Date("2026-12-26T12:00:00Z");
    const at = (stamp) => ageText(ran("a", "osworld", {}, {}, 20, 25, stamp), now);
    process.stdout.write(JSON.stringify([at("20261026T120000Z"), at("20261201T120000Z")]));""")
    assert marks == ["2 months old", ""]


@needs_node
def test_the_list_marks_a_sample_and_the_goal_and_says_a_breakdown() -> None:
    page = _show("resultsView()", SETUP + """
    use(ran("m", "mind2web", { flagged: "partial: 5 of 25 tasks" }, {}, 4, 5),
        ran("o", "osworld2", {}, { error: 1, cost_usd: 0.03 }, 0, 1));""")
    assert "4 of 5|sample|" in page and "goal 44.4%" in page
    assert "The one task tried broke down." in page and "No score yet" in page
    blocks = _run(SETUP + """const host = new Node("div"); host.append(blocks({ hit: 4, total: 5 }));
    process.stdout.write(JSON.stringify([all(host, (n) => n.tag === "i").length, all(host, (n) => n.tag === "i" && n.className === "on").length]));""")
    assert blocks == [5, 4]


@needs_node
def test_cost_lines_differ_between_a_vm_run_and_one_without_a_vm() -> None:
    vm = _show('opened("osworld/osworld")', SETUP + 'use(ran("o", "osworld"));')
    for line in ("Model (API)", "Google VM|", "Google network", "Google VM disk, 150 GB", "$15 a month", "GitHub machine"):
        assert line in vm, line
    none = _show('opened("grounding/grounding")', SETUP + """
    use(grounding("s", "20261201T000000Z", 70, 0, { model: "gemini-3.5-flash" }));""")
    assert "Google VM|Not used.|$0.00" in none
    assert "Google network" not in none and "VM disk" not in none
    assert "Every run" in none


def test_the_served_task_list_matches_the_full_list() -> None:
    source = json.loads((APP_JS.parent.parent / "evals" / "osworld_full.json").read_text(encoding="utf-8"))
    served = json.loads((DATA / "osworld-list.json").read_text(encoding="utf-8"))
    assert served[source["osworld_commit"]] == Counter(task["domain"] for task in source["tasks"])


# A pass over 10 tasks in two parts: t1..t9 have a result (t1..t7 passed), one VLC task has none.
PASS = SETUP + """
const part = (key, at, from, to, config = {}) => {
  const rows = Array.from({ length: to - from + 1 }, (_, i) => [`t${from + i}`, from + i <= 7 ? "success" : "failure"]);
  state.tasks.push(...rows.map(([task, outcome]) => ({ run_key: key, task, outcome, category: "chrome" })));
  return run(key, at, rows.filter(([, o]) => o === "success").length, rows.length, { harness_profile: "thin",
    model: "gemini-3.5-flash", task_list: "l1", osworld_commit: "c1", git_sha: key, github_run_url: gh(key === "a" ? 1 : 2),
    flagged: `partial: ${rows.length} of 10 tasks`, ...config }, { cost_usd: 1 }, "osworldfull");
};
const a = part("a", "20261201T120000Z", 1, 5);
const b = part("b", "20261202T120000Z", 6, 9);
state.osworldList = { c1: { chrome: 9, vlc: 1 } };
const told = (task, why = "It clicked the wrong button", more = {}) =>
  ({ task, kind: "misclick", why, note: `Note on ${task}.`, step: 3, sure: true, ...more });
const review = { reviewed: "2026-12-26", not_run_why: "the example limit was reached", tasks: [told("t8"), told("t9")] };
state.reviews = {};
use(a, b);
"""


@needs_node
def test_passes_by_app_count_every_listed_task_and_say_where_the_unscored_ones_sit() -> None:
    page = _show('opened("osworld/osworld")', PASS)
    assert "By app, out of all 10 tasks. The 1 with no score count as not passed: 1 in VLC." in page
    assert "Chrome|7 of 9|VLC|0 of 1" in page
    assert "What to fix first" not in page and "Tasks that failed|2" in page


@needs_node
def test_a_review_of_the_first_parts_is_kept_and_says_so_after_a_resume() -> None:
    both = _show('opened("osworld/osworld")', PASS + 'state.reviews = { "1,2": review };')
    assert "What to fix first|2 of 2|It clicked the wrong button|" in both
    assert "of the first" not in both
    later = _show('opened("osworld/osworld")', PASS + 'state.reviews = { "1": review };')
    assert "It clicked the wrong button|From the review of the first 1 part." in later
    other = _show('opened("osworld/osworld")', PASS + 'state.reviews = { "7": review };')
    assert "What to fix first" not in other


# The pass above with more failures (t3..t7 fail too), and both sections that the reasons sit in open.
FAILED = PASS + """
for (const t of state.tasks) if (Number(t.task.slice(1)) >= 3) t.outcome = "failure";
const guess = (task, why) => told(task, why, { kind: "can't tell", sure: false, step: null });
const openWhy = (...whys) => { state.open = new Set(["failed", ...whys.map((why) => `why-pass:a:${why}`)]); };
"""


def _page(script: str) -> str:
    return _show('opened("osworld/osworld")', FAILED + script)


@needs_node
def test_failed_tasks_are_grouped_by_reason_most_common_first_and_add_up() -> None:
    page = _page("""openWhy();
    state.reviews = { "1,2": { ...review, tasks: [guess("t3", "Unknown"), guess("t4", "Unknown"), told("t5", "Zed"),
      told("t6", "Zed"), told("t7", "Alone"), told("t1", "Passed now"), told("t99", "No such task")] } };""")
    assert "Tasks that failed|7|Zed|2|Unknown|2|Alone|1|Not reviewed yet|2|" in page
    assert "Passed now" not in page and "No such task" not in page
    # "Can't tell" comes after others of its size and is never what to fix first, even when it is the most common.
    assert "What to fix first|2 of 7|Zed|2 not reviewed yet.|" in page
    most = _page("""state.reviews = { "1,2": { ...review, tasks: [guess("t3", "Unknown"), guess("t4", "Unknown"),
      told("t5", "Zed")] } };""")
    assert "What to fix first|1 of 7|Zed|4 not reviewed yet." in most
    none = _page('state.reviews = { "1,2": { ...review, tasks: [guess("t3", "Unknown")] } };')
    assert "What to fix first" not in none


@needs_node
def test_open_reasons_fill_on_a_redraw_with_note_step_and_how_sure() -> None:
    page = _page("""openWhy("Unknown", "It clicked the wrong button", "");
    state.reviews = { "1,2": { ...review, tasks: [told("t8"), guess("t9", "Unknown")] } };""")
    assert "It clicked the wrong button|1|t8 · Chrome|Note on t8.|Step 3 · Sure|" in page
    assert "Unknown|1|t9 · Chrome|Note on t9.|Not sure|" in page
    assert "Not reviewed yet|5|t3 · Chrome|t4 · Chrome|t5 · Chrome|t6 · Chrome|t7 · Chrome|" in page
    assert "App|Failed|Task numbers" in page
    closed = _page('openWhy(); state.reviews = { "1,2": review };')
    assert "Note on t8." not in closed


@needs_node
def test_a_partial_review_leaves_the_later_failures_not_reviewed() -> None:
    page = _page("""openWhy("");
    state.reviews = { "1": { ...review, tasks: [told("t3"), told("t4"), told("t5")] } };""")
    assert "It clicked the wrong button|3|Not reviewed yet|4|t6 · Chrome|t7 · Chrome|t8 · Chrome|t9 · Chrome|" in page
    assert "|From the review of the first 1 part.|" in page
    assert "3 of 7|It clicked the wrong button|From the review of the first 1 part. 4 not reviewed yet." in page


@needs_node
def test_reasons_that_are_missing_loading_or_not_loaded_are_said_as_such() -> None:
    unreviewed = _page("openWhy();")
    assert "Tasks that failed|7|Not reviewed yet|7|" in unreviewed and "What to fix first" not in unreviewed
    loading = _page("openWhy(); state.reviews = null;")
    assert "Tasks that failed|7|Loading…|" in loading and "Not reviewed yet" not in loading
    failed = _page("openWhy(); state.reviews = null; state.reviewsFailed = true;")
    assert "Tasks that failed|7|The reasons could not be loaded.|" in failed and "Not reviewed yet" not in failed


@needs_node
def test_the_review_says_why_the_other_tasks_were_not_run() -> None:
    page = _page('state.open = new Set(["unscored"]); state.reviews = { "1,2": review };')
    assert "Not run, because the example limit was reached|1" in page


@needs_node
def test_an_azure_vm_run_is_named_so_and_has_no_google_lines() -> None:
    page = _show('opened("osworld/osworld")', SETUP + """
    use(ran("o", "osworld"));
    state.runCosts = new Map([["5", { run_id: "5", vm: "Azure VM", vm_seconds: 3600, vm_cost_usd: 0.096 }]]);""")
    assert "Azure VM|1.0 hours at list price.|$0.10|" in page
    assert "Google network" not in page and "Google VM" not in page


@needs_node
def test_a_stored_cost_note_shows_once_stopped_and_under_its_table() -> None:
    page = _show('opened("osworld/osworld")', SETUP + """
    const old = ran("n", "osworld", { from_notes: true }, { cost_note: "Noted as $3.11 at an old price; $1.50 is an estimate.",
      cost_may_be_low: true }, 21, 25, "20261115T120000Z");
    use(old, ran("g", "osworld"));
    state.open = new Set(["runs"]);""")
    assert "Noted as $3.11 at an old price; $1.50 is an estimate." in page and ".." not in page.split("Smaller runs")[1]
    main = _show('opened("osworld/osworld")', SETUP + """
    use(ran("n", "osworld", { from_notes: true }, { cost_note: "An estimate." }));""")
    assert "From notes, An estimate.|" in main and "estimate.." not in main


@needs_node
def test_the_repriced_line_shows_once_a_stored_gemini_cost_was_corrected() -> None:
    compare = "(() => { const b = new Node('div'); compareModels(b); return b; })()"
    said = "Gemini 3.5 Flash is priced at the 3.6 price"
    assert said not in _show(compare, SETUP + 'use(ran("g", "osworld"));')
    assert said in _show(compare, SETUP + 'use(ran("g", "osworld", {}, { cost_corrected: { from_usd: 2, set_usd: 1 } }));')


@needs_node
def test_a_broken_down_task_of_an_unscored_part_is_not_said_to_be_not_run() -> None:
    found = _run(PASS + """
    const c = part("c", "20261203T120000Z", 10, 10, { flagged: "no score: every task broke down before it could be scored" });
    use(a, b, c);
    const [pass] = fullListPasses(state.runs, state.tasks);
    process.stdout.write(JSON.stringify([pass.broke, pass.scored, pass.rows.length]));""")
    assert found == [1, 9, 9]
    page = _show('opened("osworld/osworld")', PASS + """
    state.open = new Set(["unscored"]);
    use(a, b, part("c", "20261203T120000Z", 10, 10, { flagged: "no score: every task broke down before it could be scored" }));""")
    assert "The task broke down before it was scored|1" in page and "Not run yet" not in page


CUT = SETUP + """
const r = ran("c", "webarena", { flagged: "partial: 2 of 25 tasks" }, {}, 1, 1);
state.tasks = [{ run_key: "c", task: "t1", outcome: "success", cost_usd: 0.1, category: "chrome" },
  { run_key: "c", task: "t2", outcome: "failure", cut_off: true, cost_usd: 0.2, category: "chrome" }];
use(r);
"""


@needs_node
def test_a_cut_off_task_is_neither_passed_nor_failed_on_the_page() -> None:
    page = _show('opened("webarena/webarena")', CUT + 'state.open = new Set(["failed"]);')
    assert "Tasks that failed" not in page and "Task t2|Cut off|" in page and "$0.200" in page
    found = _run(CUT + """
    const [first, second] = [ran("p", "webarena"), ran("q", "webarena")];
    state.tasks.push({ run_key: "p", task: "t2", outcome: "success" });
    const changes = runChanges(state.tasks.filter((t) => t.run_key === "p"), state.tasks.filter((t) => t.run_key === "c"));
    process.stdout.write(JSON.stringify([changes.broke.length, changes.still.length]));""")
    assert found == [0, 0]


@needs_node
def test_a_cut_off_row_of_a_part_counts_nowhere_in_the_pass() -> None:
    found = _run(PASS + """
    state.tasks.find((t) => t.run_key === "b" && t.task === "t9").cut_off = true;
    const [pass] = fullListPasses(state.runs, state.tasks);
    process.stdout.write(JSON.stringify([pass.rows.length, pass.broke, byApp(pass).apps.map((a) => [a.name, a.scored, a.failed.length])]));""")
    assert found == [8, 0, [["chrome", 8, 1], ["vlc", 0, 0]]]


@needs_node
def test_only_a_task_that_broke_down_is_said_to_have_broken_down() -> None:
    for flag, why in (("ungraded: no grader key; imported for its cost only", "was not graded"), ("tools on", "was flagged: tools on")):
        page = _show('opened("webarena/webarena")', SETUP + f"""
        state.tasks = [{{ run_key: "s", task: "t1", outcome: "failure", seconds: 9 }}];
        use(ran("s", "webarena", {{ flagged: "{flag}" }}, {{}}, 0, 1));""")
        assert why in page and "broke down" not in page and "nothing was tested" not in page
    broke = _show('opened("webarena/webarena")', SETUP + """
    state.tasks = [{ run_key: "s", task: "t1", outcome: "error", seconds: 9 }];
    use(ran("s", "webarena", {}, { error: 1 }, 0, 1));""")
    assert "The one task tried, t1, broke down after 9 seconds, so nothing was tested." in broke


@needs_node
def test_the_openai_computer_use_profile_is_a_gpt_run_and_says_why_it_has_a_plus() -> None:
    for config in ('{ model: "openai-computer-use" }', '{ model: undefined, model_profile: "openai-computer-use" }',
                   '{ model: undefined, profile: "openai-computer-use" }'):
        page = _show('opened("osworld/osworld")', SETUP + f'use(ran("g", "osworld", {config}));')
        assert "OpenAI's page showed more than this count" in page and "Total|$1.00+" in page, config


# The stored reports of the pass's parts: t8 has pictures of its reviewed step 3 and of step 1.
SHOTS = """
const shot = (step, when) => ({ step, when, url: `https://s.private.blob.vercel-storage.com/bench/k/t8/${step}-${when}.jpg` });
state.reports.b = { results: [{ task: "t8", outcome: "failure",
  step_screenshots: [shot(1, "before"), shot(3, "before"), shot(3, "after")] }] };
state.reviews = { "1,2": { ...review, tasks: [told("t8"), told("t9")] } };
"""


@needs_node
def test_the_pictures_of_the_reviewed_step_show_under_the_reason() -> None:
    page = _page('openWhy("It clicked the wrong button");' + SHOTS)
    assert "t8 · Chrome|Note on t8.|Step 3 · Sure|Step 3, before|Step 3, after|t9 · Chrome|Note on t9.|Step 3 · Sure|" in page
    assert "Step 1" not in page


@needs_node
def test_an_open_run_says_before_or_after_only_when_the_picture_does() -> None:
    page = _show("runPanel(r, [r])", """
    const shot = (step, when) => ({ step, when, url: `https://s.private.blob.vercel-storage.com/bench/k/t/${step}.jpg` });
    const r = run("r", "20261201T000000Z", 0, 1); state.tasks = [];
    state.reports.r = { results: [{ task: "t1", outcome: "failure",
      step_screenshots: [shot(1, "<b>"), shot(2), shot(3, "before"), shot(3, "after")] }] };""")
    assert "Step 1|Step 2|Step 3, before|Step 3, after" in page
