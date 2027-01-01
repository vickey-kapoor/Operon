"""KAN-543 (dashboard/app.js): OSWorld-Verified scored from the full list, samples, older Claude runs and Chicago
dates. Run in Node like test_dashboard_pages.py. All data is made up."""

from __future__ import annotations

import pytest

from tests.evals.test_dashboard_pages import _run, _show, needs_node

pytestmark = needs_node

# A list of 10 tasks, t1..t10. `part` builds a run and its task rows: "p" passed, "f" failed, "e" broke down.
LIST = """
state.runCosts = new Map();
const opened = (path) => { const v = detailView(path); for (const f of pending.splice(0)) f(); return v; };
const tasks = [];
const part = (key, at, rows, config = {}, listed = 10, extra = {}) => {
  const all = Object.entries(rows);
  const scored = all.filter(([, o]) => o !== "e").length;
  for (const [name, o] of all) tasks.push({ run_key: key, task: name, category: "",
    outcome: { p: "success", f: "failure", e: "error" }[o] });
  return run(key, at, all.filter(([, o]) => o === "p").length, all.length,
    { harness_profile: "thin", model: "m1", task_list: "l1", osworld_commit: "c1", git_sha: key,
      flagged: scored < listed ? `partial: ${scored} of ${listed} tasks` : undefined, ...config },
    { error: all.length - scored, cost_usd: 1, ...extra }, "osworldfull");
};
const outcomes = (from, to, o) => Object.fromEntries(Array.from({ length: to - from + 1 }, (_, i) => [`t${from + i}`, o]));
const use = (...runs) => { state.runs = runs; state.tasks = tasks; };
const passes = (runs) => fullListPasses(runs, tasks).map((p) => [p.summary.success, p.scored, p.listed, p.parts.map((r) => r.key)]);
const osworld = () => benchmarkStates(state.runs, state.tasks, state.tasksFailed)[0];
const out = (v) => process.stdout.write(JSON.stringify(v));
"""
# Two parts of one pass: 8 passed and 1 failed of 10, t10 broke down.
ONE_PASS = LIST + """
const a = part("a", "20261225T160000Z", { ...outcomes(1, 4, "p"), t5: "f" }, { flagged: "part 1 of 2: 5 of 10 tasks" });
const b = part("b", "20261226T011154Z", { ...outcomes(6, 9, "p"), t10: "e" }, { flagged: "part 2 of 2: 4 of 10 tasks" });
const small = run("s", "20261227T120000Z", 22, 25, { harness_profile: "thin", model: "m1" });
use(a, b, small);
"""


def test_the_parts_of_one_pass_are_the_osworld_score() -> None:
    state = _run(ONE_PASS + """
    const s = osworld();
    out([s.score.hit, s.score.total, s.run.key, s.run.summary.cost_usd]);""")
    assert state == [8, 10, "pass:a", 2]
    page = _show("resultsView()", ONE_PASS)
    assert page.startswith("Benchmarks|Latest main run|Passed|Run cost|OSWorld-Verified|")
    assert "Full list, Dec 25, M1. 1 task not scored yet.|8 of 10|80%|$2.00+" in page
    assert "full list, in parts" not in page and "Older in-house" not in page


def test_a_pass_with_every_task_scored_says_nothing_about_missing_ones() -> None:
    page = _show("resultsView()", LIST + 'use(part("a", "20261225T160000Z", outcomes(1, 10, "p")));')
    assert "10 of 10|" in page and "not scored yet" not in page


def test_a_resume_on_a_newer_commit_joins_the_pass_and_a_repeat_starts_a_new_one() -> None:
    found = _run(LIST + """
    const a = part("a", "20261201T000000Z", { t1: "p", t2: "f" });
    const b = part("b", "20261202T000000Z", { t3: "p" });
    const again = part("c", "20261203T000000Z", { t2: "p" });
    out(passes([again, b, a]));""")
    assert found == [[1, 1, 10, ["c"]], [2, 3, 10, ["b", "a"]]]


@pytest.mark.parametrize("field", ["model", "harness_profile", "task_list", "osworld_commit", "model_profile", "backend"])
def test_runs_of_another_setup_never_join_a_pass(field: str) -> None:
    found = _run(LIST + f"""
    const a = part("a", "20261201T000000Z", {{ t1: "p" }});
    const b = part("b", "20261202T000000Z", {{ t2: "p" }}, {{ {field}: "other" }});
    out(passes([a, b]).length);""")
    assert found == 2


def test_an_older_part_with_no_profile_joins_a_profiled_part_of_the_same_model() -> None:
    found = _run(LIST + """
    const model = "claude-opus-5-5";
    const a = part("a", "20261201T000000Z", { t1: "p" }, { model, backend: "claude_computer_use" });
    const b = part("b", "20261202T000000Z", { t2: "p" }, { model, model_profile: model, backend: "model" });
    out(passes([a, b]));""")
    assert found == [[2, 2, 10, ["b", "a"]]]


@pytest.mark.parametrize("flag", ["partial: 1 of 10 tasks", "partial: 2 of 10 tasks"])
def test_a_repeated_failed_task_starts_a_new_pass_and_is_never_summed_twice(flag: str) -> None:
    # A "failure" row may be a breakdown, but it cannot be told apart from a real score.
    found = _run(LIST + f"""
    const a = part("a", "20261201T000000Z", {{ t1: "p", t2: "f" }}, {{ flagged: "{flag}" }});
    const b = part("b", "20261202T000000Z", {{ t2: "p" }});
    out(passes([a, b]));""")
    assert [(f[0], f[3]) for f in found] == [(1, ["b"]), (1, ["a"])]


def test_a_rerun_of_a_broken_down_task_joins_the_pass() -> None:
    found = _run(LIST + """
    const a = part("a", "20261201T000000Z", { t1: "p", t2: "e" });
    const b = part("b", "20261202T000000Z", { t2: "p" });
    out(passes([a, b]));""")
    assert found == [[2, 2, 10, ["b", "a"]]]


@pytest.mark.parametrize("flag", [
    "trust gate on: risky actions paused for approval, not comparable with gate-off runs",
    "tools on (all): not comparable with tools-off runs",
    "3 model calls had no price (m1): their cost counts as $0",
    "stopped at the $5 cost cap after 10 of 10 tasks",
])
def test_a_pass_with_a_flagged_part_is_no_score_and_says_why(flag: str) -> None:
    setup = LIST + f"""
    const a = part("a", "20261201T000000Z", outcomes(1, 9, "p"), {{ flagged: "partial: 9 of 10 tasks" }});
    const b = part("b", "20261202T000000Z", {{ t10: "p" }}, {{ flagged: "{flag}" }});
    const small = run("s", "20261101T000000Z", 22, 25, {{ harness_profile: "thin" }});
    use(a, b, small);"""
    assert _run(setup + "out([osworld().score.hit, osworld().score.total]);") == [22, 25]
    page = _show('detailView("osworld/osworld")', setup)
    assert "Score|22 of 25|" in page and f"was flagged: {flag}" in page
    alone = _show("resultsView()", setup + "state.runs = [a, b];")
    assert f"Full list: flagged: {flag}" in alone and "100%" not in alone


def test_a_part_whose_every_task_broke_down_does_not_split_the_pass() -> None:
    found = _run(LIST + """
    const a = part("a", "20261201T000000Z", outcomes(1, 9, "p"));
    const b = part("b", "20261202T000000Z", { t10: "f" },
      { flagged: "no score: every task broke down before it could be scored" });
    const c = part("c", "20261203T000000Z", { t10: "p" });
    out(passes([a, b, c]));""")
    assert found == [[10, 10, 10, ["c", "b", "a"]]]


@pytest.mark.parametrize(("config", "summary", "why"), [
    ("{}", "{ unpriced_calls: 3 }", "3 model calls of a part had no price"),
    ("{}", "{ steps_without_usage: 2 }", "no readable usage file"),
    ("{}", "{ unreadable_usage_files: 1 }", "no readable usage file"),
    ("{}", "{ incomplete: true }", "report is incomplete"),
    ('{ trust_gate: "on" }', "{}", "trust gate on"),
    ('{ tools: "files" }', "{}", "tools on (files)"),
])
def test_a_reason_hidden_behind_a_coverage_flag_still_makes_the_pass_no_score(config: str, summary: str, why: str) -> None:
    setup = LIST + f"""
    const a = part("a", "20261201T000000Z", outcomes(1, 9, "p"), {{ flagged: "partial: 9 of 10 tasks", ...{config} }});
    Object.assign(a.summary, {summary});
    use(a);"""
    page = _show("resultsView()", setup)
    assert why in page and "9 of 10|" not in page


def test_an_unknown_cost_of_a_part_is_not_summed_as_complete() -> None:
    found = _run(ONE_PASS + """
    delete b.summary.cost_usd;
    out([hasCost(fullListPasses([a, b], tasks)[0]), fullListPasses([a], tasks)[0].summary.cost_usd]);""")
    assert found == [False, 1]


def test_a_half_done_list_is_not_the_score_but_is_still_listed() -> None:
    setup = LIST + """
    const a = part("a", "20261225T160000Z", outcomes(1, 8, "p"));
    const small = run("s", "20261201T120000Z", 22, 25, { harness_profile: "thin" });
    use(a, small); state.open = new Set(["parts-pass:a"]);"""
    assert _run(setup + "out([osworld().score.hit, osworld().score.total]);") == [22, 25]
    page = _show('opened("osworld/osworld")', setup)
    assert "Score|22 of 25|" in page and "8 of 10 tasks have a score" in page
    assert "8 of 8" in page and "Smaller runs, 25 tasks each" in page
    alone = _show("resultsView()", LIST + 'use(part("a", "20261225T160000Z", outcomes(1, 8, "p")));')
    assert "8 of 10 tasks have a score" in alone


def test_the_score_needs_nine_tenths_of_the_list() -> None:
    setup = LIST + 'use(part("a", "20261225T160000Z", outcomes(1, 9, "p")));'
    assert _run(setup + "out(osworld().score.hit);") == 9


def test_while_the_task_results_load_no_25_task_score_is_flashed() -> None:
    page = _show("resultsView()", ONE_PASS + "state.tasks = null;")
    assert "full list is loading" in page and "22 of 25" not in page and "88%" not in page
    detail = _show('detailView("osworld/osworld")', ONE_PASS + "state.tasks = null;")
    assert "22 of 25" not in detail.split("The rest")[0]


@pytest.mark.parametrize("broken", ["state.tasks = []; state.tasksFailed = true;", "state.tasks = tasks.filter((t) => t.run_key !== 'b');"])
def test_without_every_parts_task_results_the_parts_are_not_added_up(broken: str) -> None:
    assert _run(ONE_PASS + broken + "out(osworld().score.total);") == 25
    page = _show('opened("osworld/osworld")', ONE_PASS + broken + 'state.open = new Set(["parts"]);')
    assert "Task results could not be loaded, so the parts are not added up." in page
    assert "8 of 10|" not in page and "4 of 4" in page
    alone = _show("resultsView()", ONE_PASS + broken + "state.runs = [a, b];")
    assert "Full list: task results could not be loaded" in alone and "OSWorld-Verified|No run yet" not in alone


def test_the_detail_page_shows_the_full_list_and_the_old_address_opens_it() -> None:
    setup = ONE_PASS + 'state.open = new Set(["parts-pass:a"]);'
    page = _show('opened("osworld/osworld")', setup)
    assert "OSWorld-Verified, full list" in page and "Score|8 of 10|" in page
    assert page.count("4 of 5|$1.00") == 2  # each part: passed of started
    assert "Smaller runs, 25 tasks each" in page and "Every run" not in page and "from last run" not in page
    assert _run('process.stdout.write(JSON.stringify(routeFor("#osworldfull/osworldfull", null).suite));') == "osworld/osworld"


def test_a_task_passed_in_an_earlier_part_is_not_a_miss() -> None:
    found = _run(LIST + """
    const a = part("a", "20261201T000000Z", { t1: "p", t2: "e" });
    const b = part("b", "20261202T000000Z", { t2: "f" });
    const [p] = fullListPasses([a, b], tasks);
    out(p.rows.map((r) => [r.task, r.outcome]));""")
    assert found == [["t1", "success"], ["t2", "failure"]]


SAMPLE = """
const w = run("w", "20261226T144956Z", 4, 5, { harness_profile: "thin", flagged: "partial: 5 of 25 tasks" }, {}, "webarena");
state.runs = [w]; state.tasks = [];
"""


def test_a_partial_run_is_shown_as_a_sample_and_never_as_a_score() -> None:
    page = _show("resultsView()", SAMPLE)
    assert "WebArena-Verified|Dec 26, Gemini|4 of 5|sample|" in page
    detail = _show('detailView("webarena/webarena")', SAMPLE)
    assert "Score|4 of 5|A sample of 5, too small to count as the benchmark's score." in detail and "%" not in detail
    assert _run(SAMPLE + "process.stdout.write(JSON.stringify([counts(w), perModel([w].filter(counts)).length]));") == [False, 0]


@pytest.mark.parametrize("flag", ["stopped at its cost cap", "ungraded: no grader key; imported for its cost only"])
def test_a_run_flagged_for_another_reason_is_no_sample(flag: str) -> None:
    page = _show("resultsView()", SAMPLE + f"w.config.flagged = '{flag}';")
    assert "|sample|" not in page


@pytest.mark.parametrize(("tasks", "flag", "text"), [
    (1, "'partial: 1 of 5 tasks'", "Dec 24 run: its only task broke down"),
    (5, "'no score: every task broke down before it could be scored'", "Dec 24 run: all 5 tasks broke down"),
    (5, "undefined", "Dec 24 run: all 5 tasks broke down"),
])
def test_a_run_in_which_every_task_broke_down_says_so(tasks: int, flag: str, text: str) -> None:
    why = _run(f"""const r = run("r", "20261224T181119Z", 0, {tasks}, {{ flagged: {flag} }}, {{ error: {tasks} }}, "osworld2");
    process.stdout.write(JSON.stringify([pickRun([r]).why, pickRun([r]).sample ?? null]));""")
    assert why == [text, None]


CLAUDE = """
const old = run("o", "20261201T000000Z", 1, 1, { backend: "claude_computer_use", model: "claude-opus-5-5", harness_profile: "thin" });
const now = run("n", "20261202T000000Z", 1, 1, { backend: "model", model: "claude-opus-5-5", model_profile: "claude-opus-5-5",
  harness_profile: "thin" });
"""


def test_an_older_claude_run_without_a_profile_is_shown_with_the_profiled_runs_label() -> None:
    found = _run(CLAUDE + """
    const unlisted = run("h", "20261203T000000Z", 1, 1, { backend: "claude_computer_use", model: "claude-opus-5" });
    process.stdout.write(JSON.stringify([isShownRun(old), isShownRun(unlisted), configLabel(old), configLabel(now),
      setupText(old), setupText({ ...old, mode: "grounding", config: { ...old.config, harness_profile: "grounding" } }),
      perModel([old, now]).map((m) => m.name)]));""")
    assert found[:2] == [True, False]
    assert found[2] == found[3] and found[2].startswith("Claude Opus 5.5")
    assert found[4:] == ["Claude Opus 5.5", "Claude Opus 5.5", ["Claude Opus 5.5"]]


def test_dates_are_shown_in_chicago_time() -> None:
    found = _run("""
    process.stdout.write(JSON.stringify([
      dateFmt.format(parseStamp("20261226T011154Z")),
      cityTime(parseStamp("20261226T011154Z")), cityTime(parseStamp("20260715T040000Z")), billMonthName("2026-12")]));""")
    assert found == ["Dec 25", "Dec 25, 7:11 PM Chicago", "Jul 14, 11:00 PM Chicago", "December 2026"]


def test_the_same_day_is_the_chicago_day() -> None:
    picked = _run("""
    const pixels = run("p", "20261225T200000Z", 19, 25, { harness_profile: "thin" });
    const hybrid = run("h", "20261226T010000Z", 18, 25, { harness_profile: "thin-hybrid" });
    process.stdout.write(JSON.stringify(pickRun([pixels, hybrid]).run.key));""")
    assert picked == "p"


def test_the_compare_section_has_one_table_per_benchmark_and_one_row_per_model() -> None:
    page = _show("(() => { const body = new Node('div'); compareModels(body); return body; })()", LIST + """
    state.runs = [run("a", "20261201T000000Z", 20, 25, { harness_profile: "thin", model: "gemini-3.5-flash" }),
      run("h", "20261201T010000Z", 24, 25, { harness_profile: "thin-hybrid", model: "gemini-3.5-flash" })];""")
    assert "OSWorld-Verified, smaller test of 25 tasks|Model|Passed|Run cost|Per pass|Gemini 3.5 Flash|Nov 30|20 of 25|" in page
    assert page.count("Gemini 3.5 Flash|") == 1 and "24 of 25" not in page.split("Not run yet")[0]
    assert ("Not run yet: GPT-6.3 Astra, GPT-6.1 Sol, Claude Sonnet 5.6, Claude Sonnet 5.5, Claude Opus 5.5, "
            "Gemini 3.5 Flash-Lite, Claude Haiku 5.5, GPT-6 Luna.") in page
    assert "Run plan" not in page and "Full harness" not in page


# A run of a chosen list (KAN-698): 95% of the list of 100, which would be the score as a part.
CHOSEN = LIST + """
const picked = part("pick", "20261228T160000Z", { ...outcomes(1, 14, "p"), ...outcomes(15, 95, "f") },
  { chosen_tasks: 95, flagged: "chosen list: 95 of 95 tasks" }, 100);
const few = part("few", "20261227T160000Z", { ...outcomes(1, 14, "p"), ...outcomes(15, 24, "f") },
  { chosen_tasks: 24, flagged: "chosen list: 24 of 24 tasks" });
"""


def test_a_chosen_list_never_joins_a_pass_and_is_never_the_score() -> None:
    found = _run(CHOSEN + """
    const a = part("a", "20261225T160000Z", outcomes(1, 9, "p"));
    use(a, few, picked);
    const s = osworld();
    out([s.run.key, s.score.total, passes([a, few, picked]), s.parts.map((r) => r.key), s.chosen.map((r) => r.key),
      listCount(few), scoreOf(few).why]);""")
    assert found == ["pass:a", 10, [[9, 9, 10, ["a"]]], ["a"], ["pick", "few"], {"scored": 24, "listed": 24},
                     "was a chosen list: 24 of 24 tasks"]
    alone = _run(CHOSEN + "use(picked); out([osworld().score, osworld().passes ?? null, mainRun(osworld())]);")
    assert alone == [None, None, None]


@pytest.mark.parametrize("extra", [
    "", 'state.runs.push(run("s", "20261201T120000Z", 22, 25, { harness_profile: "thin" }));',
    'state.tasks = []; state.tasksFailed = true; state.runs.push(part("a", "20261225T160000Z", outcomes(1, 9, "p")));',
    "state.tasks = null;",
])
def test_chosen_lists_are_listed_with_their_own_result(extra: str) -> None:
    setup = CHOSEN + f'use(few); {extra} state.open = new Set(["chosen"]); state.selected = "few";'
    page = _show('opened("osworld/osworld")', setup)
    assert "Chosen lists of tasks|1|" in page and "was a chosen list: 24 of 24 tasks|14 of 24|$1.00" in page
    assert "14 of 24 passed" in page  # the run's panel opens from it
    assert "OSWorld-Verified" in _show("resultsView()", setup)


def test_a_page_with_only_chosen_lists_says_there_is_no_score() -> None:
    assert "Only chosen lists of tasks" in _show("resultsView()", CHOSEN + "use(few, picked);")
    assert "Score|No score yet|" in _show('detailView("osworld/osworld")', CHOSEN + "use(few);")


def test_kan_708_the_pages_say_which_model_answered_some_calls() -> None:
    """The count of a pass is its parts' sum, and the words change no grouping or choice of run."""
    setup = LIST + """
    const other = (n) => ({ answered_by: { "claude-sonnet-5-5": n, "<b>": "9", x: -1 } });
    const model = "claude-sonnet-5-6";
    const a = part("a", "20261225T160000Z", outcomes(1, 5, "p"), { model }, 10, other(1));
    const b = part("b", "20261226T160000Z", outcomes(6, 10, "p"), { model }, 10, other(2));
    const small = run("s", "20261227T120000Z", 22, 25, { model }, other(1));
    use(a, b, small);
    """
    page = _show("resultsView()", setup)
    assert "Claude Sonnet 5.6, 3 calls answered by Claude Sonnet 5.5." in page
    assert "answered by <b>" not in page.lower() and "answered by X" not in page
    opened = _show('opened("osworld/osworld")', setup)
    assert "Claude Sonnet 5.6, 3 calls answered by Claude Sonnet 5.5, Dec" in opened
    listed = _show("runsTable([small], [small])", setup)
    assert "Claude Sonnet 5.6, 1 call answered by Claude Sonnet 5.5" in listed
    assert "1 call answered by Claude Sonnet 5.5" in _show("runPanel(small, [small])", setup)
    compared = _show("(() => { const body = el('div'); compareModels(body); return body; })()", setup)
    assert "3 calls answered by Claude Sonnet 5.5" in compared and "1 call answered by" in compared
    found = _run(setup + """
    out([passes([a, b]).length, configLabel(small) === configLabel(run("p", "20261201T000000Z", 1, 1, { model })),
      perModel([small, run("p", "20261201T000000Z", 1, 1, { model })]).length, setupExtras(small)]);""")
    assert found == [1, True, 1, []]
