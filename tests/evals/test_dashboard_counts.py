"""KAN-543 (dashboard/): which rows count as scored, passed or failed, and what a page says when a run has no score.
Run in Node like test_dashboard_pages.py. All data is made up."""

from __future__ import annotations

import json
import re

import pytest

from evals import dashboard
from evals.failure_cause import judged_cause
from evals.osworld_full import is_score
from tests.evals.test_dashboard_brief import APP_JS
from tests.evals.test_dashboard_layout import PASS, SETUP
from tests.evals.test_dashboard_pages import _run, _show, needs_node

COMPARE = "(() => { const b = new Node('div'); compareModels(b); return b; })()"
OSWORLD = 'opened("osworld/osworld")'
NO_SCORE = "no score: every task broke down before it could be scored"
VM = 'state.runCosts = new Map([["5", { run_id: "5", vm: "operon-osworld", vm_seconds: 3600, vm_cost_usd: 0.2 }]]);'

# Every way a full-list row can end: (status, score, failure_cause, saved error).
ENDINGS = [("passed", 1.0, None, None), ("failed", 0.0, "wrong_result", None), ("failed", 0.0, "api_error", "model_error"),
           ("failed", 0.5, "api_error", "model_error"), ("failed", 0.0, "api_error", "candidate content was missing"),
           ("failed", 0.0, "perception_failed", "TimeoutError: page"), ("failed", 0.0, "perception_failed", "ValueError: bad reply"),
           ("failed", 0.0, "environment_error", None), ("failed", 0.0, "run_crashed", None), ("failed", 0.0, "cancelled", None),
           ("failed", 0.0, "interrupted", None), ("failed", None, "max_steps", None), ("timed_out", 0.0, "timeout", None),
           ("timed_out", None, None, None), ("error", None, "bench_error", "boom"), ("site_error", 0.0, "wrong_result", None)]


@needs_node
def test_the_page_scores_a_full_list_row_exactly_when_the_importer_does() -> None:
    rows, wanted = [], []
    for status, score, cause, error in ENDINGS:
        raw = {"passed": status == "passed", "status": status, "score": score, "failure_cause": cause, "error": error}
        wanted.append(is_score(raw))
        rows.append({"outcome": dashboard.result_outcome(raw), "status": status,
                     "score": None if score is None else str(score), "failure_cause": cause,
                     "judged_cause": judged_cause(cause, error)})
    assert _run(f"process.stdout.write(JSON.stringify({json.dumps(rows)}.map(isScored)));") == wanted


def test_the_tasks_route_sends_what_the_rule_reads() -> None:
    sql = (APP_JS.parent / "api" / "tasks.js").read_text(encoding="utf-8")
    for field in ("status", "score", "judged_cause", "failure_cause"):
        assert re.search(rf"result->>'{field}' AS {field}\b", sql), field


@needs_node
def test_a_full_list_task_that_ended_in_an_api_error_has_no_score_and_does_not_fail() -> None:
    setup = PASS + """
    Object.assign(state.tasks.find((t) => t.task === "t9"), { status: "failed", score: "0", judged_cause: "api_error" });
    b.config.flagged = "partial: 3 of 10 tasks"; state.open = new Set(["failed", "unscored"]);"""
    page = _show(OSWORLD, setup)
    assert "7 passed, 8 of 10 tasks have a score. A score needs 90% of the list." in page
    assert "Tasks that failed|1|" in page and "The task broke down before it was scored|1" in page
    found = _run(setup + """
    const [pass] = fullListPasses(state.runs, state.tasks);
    const failed = pass.rows.filter((t) => t.outcome !== "success").length;
    process.stdout.write(JSON.stringify([pass.summary.success, failed, pass.listed - pass.scored, pass.listed]));""")
    assert found == [7, 1, 2, 10]


@needs_node
def test_no_score_leaves_out_the_by_app_colon_when_no_app_is_open() -> None:
    page = _show(OSWORLD, PASS + "state.osworldList = { c1: { chrome: 9 } };")
    assert "The 1 with no score count as not passed." in page and "not passed: ." not in page


@pytest.mark.parametrize("flag", [NO_SCORE, "ungraded: no grader key; imported for its cost only"])
@needs_node
def test_a_run_with_no_score_or_no_grade_shows_no_failed_task(flag: str) -> None:
    setup = SETUP + f"""
    state.tasks = [{{ run_key: "u", task: "t1", outcome: "failure" }}];
    use(ran("u", "webarena", {{ flagged: "{flag}" }}, {{}}, 0, 1)); state.open = new Set(["failed", "details"]);"""
    page = _show('opened("webarena/webarena")', setup)
    assert "Tasks that failed" not in page
    words = _run(setup + 'process.stdout.write(JSON.stringify(rowOutcome(state.runs[0], state.tasks[0])));')
    assert words == ("no score" if flag == NO_SCORE else "not graded")


@needs_node
def test_unpriced_calls_beside_a_vm_cost_are_not_logged_and_not_no_model() -> None:
    page = _show(OSWORLD, SETUP + VM + """
    use(ran("u", "osworld", { flagged: "40 model calls had no price" }, { cost_usd: 0, unpriced_calls: 40 }, 0, 25));""")
    assert "no model was called" not in page and "count may be too low" not in page
    assert re.search(r"Model \(API\)\|[^|]*\|Not logged", page) and "Total|$0.20+" in page


@needs_node
def test_every_task_of_a_run_that_broke_down_is_counted_in_the_model_line() -> None:
    page = _show(OSWORLD, SETUP + f'use(ran("u", "osworld", {{ flagged: "{NO_SCORE}" }}, {{ cost_usd: 0, error: 25 }}, 0, 25));')
    assert "All 25 tasks broke down before the first call." in page and "The task broke down" not in page


@needs_node
def test_a_model_that_ran_and_has_no_score_is_not_said_to_be_not_run() -> None:
    page = _show(COMPARE, SETUP + """
    use(ran("a", "osworld"), ran("b", "osworld", { model: "gpt-6.3-astra", flagged: "stopped at the cost cap" }, {}, 15, 25));""")
    assert "No score yet: GPT-6.3 Astra." in page
    assert "Not run yet: GPT-6.1 Sol, Claude Sonnet 5.6, Claude Sonnet 5.5, Claude Opus 5.5, Gemini 3.5 Flash-Lite, Claude Haiku 5.5, GPT-6 Luna." in page


@needs_node
def test_the_older_openai_profile_is_gpt_6_1_sol_in_one_row() -> None:
    page = _show(COMPARE, SETUP + """
    use(ran("a", "osworld", { model: "openai-computer-use", model_profile: "openai-computer-use" }),
        ran("n", "osworld", { model: "gpt-6.1-sol", from_notes: true, github_run_url: gh(9) }, {}, 19, 25, "20261115T120000Z"),
        ran("p", "osworld", { model: undefined, model_profile: "openai-computer-use" }, {}, 18, 25, "20261114T120000Z"));""")
    assert "GPT-6.1 Sol ran twice more" in page and "GPT|" not in page
    assert "Not run yet: GPT-6.3 Astra, Claude Sonnet 5.6, Claude Sonnet 5.5" in page and "Not run yet: GPT-6.3 Astra, GPT-6.1" not in page


@needs_node
def test_compare_and_the_list_pick_the_same_run_newest_day_first_then_the_default_setup() -> None:
    hybrid_newer = SETUP + """
    use(ran("old", "osworld", {}, {}, 10, 25, "20261201T120000Z"),
        ran("new", "osworld", { harness_profile: "thin-hybrid" }, {}, 22, 25, "20261205T120000Z"));"""
    found = _run(hybrid_newer + """
    process.stdout.write(JSON.stringify([pickRun(state.runs).run.key, perModel(state.runs)[0].run.key]));""")
    assert found == ["new", "new"]
    page = _show(COMPARE, hybrid_newer)
    assert "Dec 5, hybrid|" in page and "22 of 25" in page
    for harness, word in (("thin-planner-claude-opus-5-5", "with a planner Claude Opus 5.5"), ("thin-donecheck", "with a done check")):
        setup = SETUP + f"""
        use(ran("a", "osworld"), ran("b", "osworld", {{ harness_profile: "{harness}" }}, {{}}, 19, 25, "20261201T130000Z"));"""
        page = _show(COMPARE, setup)
        assert "20 of 25" in page and f"ran once more: 19 on Dec 1 {word}." in page, harness
        assert "running plan" not in page


@needs_node
def test_a_hybrid_only_models_row_says_hybrid() -> None:
    page = _show(COMPARE, SETUP + 'use(ran("b", "osworld", { harness_profile: "thin-hybrid" }));')
    assert "Dec 1, hybrid|" in page


@needs_node
def test_a_failed_task_load_keeps_the_list_line() -> None:
    page = _show("resultsView()", SETUP + """state.tasksFailed = true;
    use(ran("a", "osworld"), run("p", "20261202T120000Z", 5, 5, { flagged: "part 1 of 2: 5 of 10 tasks",
      model: "gemini-3.5-flash" }, { cost_usd: 1 }, "osworldfull"));""")
    assert "Dec 1, Gemini 3.5 Flash" in page and "Full list: task results could not be loaded" in page
    only = _show("resultsView()", SETUP + """state.tasksFailed = true;
    use(run("p", "20261202T120000Z", 5, 5, { flagged: "part 1 of 2: 5 of 10 tasks", model: "gemini-3.5-flash" },
      { cost_usd: 1 }, "osworldfull"));""")
    assert "Dec 2, Gemini 3.5 Flash. Full list: task results could not be loaded." in only


@needs_node
def test_screenspot_names_the_listed_pictures_when_some_ended_in_errors() -> None:
    setup = SETUP + """const g = grounding("g", "20261203T120000Z", 70, 5, { model: "gpt-6.1-sol" });
    g.summary.cost_usd = 3; use(g);"""
    page = _show(COMPARE, setup)
    assert "ScreenSpot-Pro, 100 pictures" in page and "these 100 and 200 easier ones" in page
    assert "At least $0.010 for each of 300 pictures" in _show('opened("grounding/grounding")', setup)


RERUN = PASS + """
state.tasks.push({ run_key: "a", task: "t6", outcome: "error", category: "chrome" });
a.summary.tasks = 6; a.summary.error = 1; state.open = new Set(["parts-pass:a"]);
"""


@needs_node
def test_a_task_run_again_counts_once_in_all_parts() -> None:
    page = _show(OSWORLD, RERUN)
    assert "All parts|7 of 9" in page and "1 task ran again in a later part and counts once in All parts." in page
    assert "1 of the 10 tasks did not run." in page


@needs_node
def test_a_cut_off_full_list_task_was_stopped_midway() -> None:
    page = _show(OSWORLD, PASS + """
    state.tasks.push({ run_key: "b", task: "t10", outcome: "failure", cut_off: true, category: "vlc" });
    state.open = new Set(["unscored", "parts-pass:a"]);""")
    assert "Stopped midway|1" in page and "Not run yet|" not in page
    assert "did not run" not in page and "1 task was stopped midway." in page


@needs_node
def test_a_flagged_full_list_says_the_flag_not_the_90_percent_rule() -> None:
    page = _show(OSWORLD, PASS + "a.summary.steps_without_usage = 3;")
    assert "The full list was flagged: steps of a part have no readable usage file" in page
    assert "A score needs" not in page


@needs_node
def test_the_broken_down_row_is_named_not_the_cut_off_one() -> None:
    page = _show('opened("webarena/webarena")', SETUP + """
    state.tasks = [{ run_key: "m", task: "x", outcome: "error", cut_off: true, seconds: 300 },
      { run_key: "m", task: "y", outcome: "error", seconds: 7 }];
    use(ran("m", "webarena", {}, { error: 1 }, 0, 1));""")
    assert "The one task tried, y, broke down after 7 seconds" in page


@needs_node
def test_one_month_is_singular() -> None:
    found = _run(SETUP + """process.stdout.write(JSON.stringify(
      ageText(ran("a", "osworld", {}, {}, 1, 25, "20261101T120000Z"), new Date("2026-12-16T18:00:00Z"))));""")
    assert found == "1 month old"


@needs_node
def test_compare_says_the_tasks_are_loading_or_failed() -> None:
    assert "Loading" in _show(COMPARE, PASS + "state.tasks = null;")
    failed = _show(COMPARE, PASS + "state.tasksFailed = true;")
    assert "Task results could not be loaded, so the full list is not compared." in failed
    assert "No score to compare yet" not in failed


@needs_node
def test_a_parts_panel_counts_an_unscored_fail_as_no_score() -> None:
    setup = PASS + """
    Object.assign(state.tasks.find((t) => t.task === "t9"), { status: "failed", score: "0", judged_cause: "api_error" });
    b.summary.failure = 2; state.reports.b = { results: [] };"""
    page = _show("runPanel(b, [a, b])", setup)
    assert "2 of 4 passed · 1 fail · 1 no score" in page and "2 fail" not in page


@needs_node
def test_a_task_that_broke_down_in_three_parts_is_one_task_run_again() -> None:
    page = _show(OSWORLD, PASS + """
    const more = ["c", "d"].map((key, i) => part(key, `2026120${3 + i}T120000Z`, 10, 9));
    for (const [key, run] of [["b", b], ["c", more[0]], ["d", more[1]]]) {
      state.tasks.push({ run_key: key, task: "t10", outcome: "error", category: "vlc" });
      run.summary.tasks += 1; run.summary.error = 1;
    }
    use(a, b, ...more); state.open = new Set(["parts-pass:a"]);""")
    assert "1 task ran again in a later part and counts once in All parts." in page


@needs_node
def test_a_task_that_broke_down_does_not_also_say_the_checker_disagreed() -> None:
    page = _show('opened("mind2web/mind2web")', SETUP + """
    state.tasks = [{ run_key: "m", task: "x", outcome: "error", stop_reason: "task_completed" },
      { run_key: "m", task: "y", outcome: "success" }];
    use(ran("m", "mind2web", { flagged: "partial: 2 of 25 tasks" }, { error: 1 }, 1, 2));""")
    assert "Task x|Broke down|" in page and "checker did not agree" not in page


@needs_node
def test_shared_vm_time_is_said_to_be_split_only_when_it_was() -> None:
    setup = SETUP + """use(ran("a", "osworld"), ran("b", "osworld", { model: "gemini-4-carbon" }));
    state.open = new Set(["runs"]);"""
    said = "shared one VM, so its time is split between them"
    assert said not in _show(OSWORLD, setup)
    assert said not in _show(OSWORLD, setup + VM + "state.runs[0].summary.mean_seconds = null;")
    assert said in _show(OSWORLD, setup + VM)


@needs_node
def test_the_row_the_page_and_compare_show_the_same_full_list_pass() -> None:
    setup = PASS + """
    const h = part("h", "20261202T180000Z", 1, 10, { harness_profile: "thin-hybrid", flagged: undefined,
      github_run_url: gh(7) });
    state.tasks.push({ run_key: "a", task: "t10", outcome: "failure", category: "vlc" });
    a.summary.tasks = 6; a.config.flagged = "partial: 6 of 10 tasks"; use(a, b, h);"""
    found = _run(setup + """
    const row = benchmarkStates(state.runs, state.tasks)[0];
    const compared = perModel(row.passes.filter(passQualifies))[0].run;
    process.stdout.write(JSON.stringify([row.pass.key, compared.key, row.passes[0].key]));""")
    assert found == ["pass:a", "pass:a", "pass:h"]
    page = _show(OSWORLD, setup)
    assert "Gemini 3.5 Flash, Dec 1 to 2, run in two parts." in page


@needs_node
def test_a_sample_and_a_compare_row_are_picked_like_a_score() -> None:
    found = _run(SETUP + """
    const sample = (key, at, harness) => ran(key, "mind2web", { harness_profile: harness, flagged: "partial: 5 of 25 tasks" }, {}, 4, 5, at);
    const picked = pickRun([sample("p", "20261201T120000Z", "thin"), sample("h", "20261201T180000Z", "thin-hybrid")]);
    const real = ran("r", "osworld", { harness_profile: "thin-hybrid" }, {}, 18, 25, "20261115T120000Z");
    const noted = ran("n", "osworld", { from_notes: true, github_run_url: gh(9) }, {}, 21, 25, "20261201T120000Z");
    process.stdout.write(JSON.stringify([picked.sample.run.key, perModel([real, noted])[0].run.key, pickRun([real, noted]).run.key]));""")
    assert found == ["p", "r", "r"]
