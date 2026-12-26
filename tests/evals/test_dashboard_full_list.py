"""KAN-543 (dashboard/app.js): OSWorld-Verified scored from the full list, samples, older Claude runs and Chicago
dates. Run in Node like test_dashboard_pages.py. All data is made up."""

from __future__ import annotations

import pytest

from tests.evals.test_dashboard_pages import _run, _show, needs_node

pytestmark = needs_node

# A list of 10 tasks, t1..t10. `part` builds a run and its task rows: "p" passed, "f" failed, "e" broke down.
LIST = """
// el() sets `open` as an attribute, as a browser reflects it; the stand-in needs it read back to fill a fold.
Object.defineProperty(Node.prototype, "open", { get() { return "open" in this.attrs; } });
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
    assert "Operon passes 8 of 10 desktop tasks|OSWorld-Verified, December 25." in page
    assert "Dec 25, Gemini, pixels only, 8 of 10, 1 task has no score yet|80%" in page
    assert "full list, in parts" not in page and "Older in-house" not in page


def test_a_pass_with_every_task_scored_says_nothing_about_missing_ones() -> None:
    page = _show("resultsView()", LIST + 'use(part("a", "20261225T160000Z", outcomes(1, 10, "p")));')
    assert "10 of 10|" in page and "no score yet" not in page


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


@pytest.mark.parametrize(("suite", "judged"), [("browser", True), ("desktop", True), ("hybrid", True), ("webgames", False)])
def test_only_an_in_house_page_has_a_judge_check(suite: str, judged: bool) -> None:
    page = _show(f'detailView("{suite}/{suite}")', f"""
    state.runs = [run("a", "20261201T000000Z", 1, 1, {{}}, {{}}, "{suite}")]; state.tasks = [];""")
    assert ("Judge check" in page) is judged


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
    assert "OSWorld-Verified: 22 of 25" in page and f"was flagged: {flag}" in page
    alone = _show("resultsView()", setup + "state.runs = [a, b];")
    assert f"Full list: flagged: {flag}" in alone and "passes 10 of 10" not in alone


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
    page = _show('(() => { const v = detailView("osworld/osworld"); for (const f of pending.splice(0)) f(); return v; })()', setup)
    assert "OSWorld-Verified: 22 of 25" in page and "The full list" in page and "8 of 10 tasks have a score" in page
    assert "8 of 8" in page and "Earlier runs, 25 tasks each" in page
    alone = _show("resultsView()", LIST + 'use(part("a", "20261225T160000Z", outcomes(1, 8, "p")));')
    assert "8 of 10 tasks have a score" in alone


def test_the_score_needs_nine_tenths_of_the_list() -> None:
    setup = LIST + 'use(part("a", "20261225T160000Z", outcomes(1, 9, "p")));'
    assert _run(setup + "out(osworld().score.hit);") == 9


def test_while_the_task_results_load_no_25_task_score_is_flashed() -> None:
    page = _show("resultsView()", ONE_PASS + "state.tasks = null;")
    assert "full list is loading" in page and "22 of 25" not in page and "88%" not in page
    detail = _show('detailView("osworld/osworld")', ONE_PASS + "state.tasks = null;")
    assert "22 of 25 desktop" not in detail and "OSWorld-Verified: 22 of 25" not in detail


@pytest.mark.parametrize("broken", ["state.tasks = []; state.tasksFailed = true;", "state.tasks = tasks.filter((t) => t.run_key !== 'b');"])
def test_without_every_parts_task_results_the_parts_are_not_added_up(broken: str) -> None:
    assert _run(ONE_PASS + broken + "out(osworld().score.total);") == 25
    page = _show('detailView("osworld/osworld")', ONE_PASS + broken)
    assert "Task results could not be loaded, so the parts are not added up." in page
    assert "8 of 10" not in page and "4 of 4" in page
    alone = _show("resultsView()", ONE_PASS + broken + "state.runs = [a, b];")
    assert "Full list: task results could not be loaded" in alone and "No run yet|–|›" not in alone


def test_the_detail_page_shows_the_full_list_and_the_old_address_opens_it() -> None:
    setup = ONE_PASS + 'state.open = new Set(["parts-pass:a"]);'
    page = _show('(() => { const v = detailView("osworld/osworld"); for (const f of pending.splice(0)) f(); return v; })()', setup)
    assert "OSWorld-Verified: 8 of 10" in page and "The full list" in page
    assert "4 of 5" in page and "4 of 4" in page  # each part: passed of scored
    assert "Earlier runs, 25 tasks each" in page and "Every run" not in page and "from last run" not in page
    assert _run('process.stdout.write(JSON.stringify(routeFor("#osworldfull/osworldfull", null).suite));') == "osworld/osworld"


def test_tasks_to_fix_uses_the_pass_and_keeps_the_25_task_history() -> None:
    setup = ONE_PASS + """
    const older = run("o", "20261201T000000Z", 0, 2, { harness_profile: "thin", model: "m1" });
    tasks.push(task("o", "t1", "failure"), task("o", "t5", "success"));
    use(a, b, older);"""
    page = _show('detailView("osworld/osworld")', setup)
    fixes = page.split("Tasks to fix")[1]
    assert "t5" in fixes and "passed 1 of 2, flaky" in fixes
    # t1 was passed by the pass; t10 only broke down, so it has no score yet.
    assert "t1|" not in fixes and "t10" not in fixes


def test_a_newer_25_task_run_supersedes_the_pass_for_the_tasks_it_ran() -> None:
    setup = ONE_PASS + """
    const newer = run("n", "20261228T000000Z", 1, 2, { harness_profile: "thin", model: "m1" });
    tasks.push(task("n", "t1", "failure"), task("n", "t5", "success"));
    use(a, b, newer);"""
    fixes = _show('detailView("osworld/osworld")', setup).split("Tasks to fix")[1]
    assert "t5" not in fixes  # the pass failed it, the newer run passes it
    assert "t1|Failed|passed 1 of 2, flaky" in fixes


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
    assert "WebArena-Verified|Dec 26, Gemini|4 of 5 (sample)" in page
    assert "None of the five benchmarks" in page
    detail = _show('detailView("webarena/webarena")', SAMPLE)
    assert "WebArena-Verified: 4 of 5 (sample)" in detail and "4 of 5 (sample)" in detail.split("Every run")[1]
    assert _run(SAMPLE + "process.stdout.write(JSON.stringify([counts(w), latestByConfig([w]).length]));") == [False, 0]


@pytest.mark.parametrize("flag", ["stopped at its cost cap", "ungraded: no grader key; imported for its cost only"])
def test_a_run_flagged_for_another_reason_is_no_sample(flag: str) -> None:
    page = _show("resultsView()", SAMPLE + f"w.config.flagged = '{flag}';")
    assert "(sample)" not in page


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
    const haiku = run("h", "20261203T000000Z", 1, 1, { backend: "claude_computer_use", model: "claude-haiku-5-5" });
    process.stdout.write(JSON.stringify([isShownRun(old), isShownRun(haiku), configLabel(old), configLabel(now),
      modelLabel(old), modelLabel(now), setupText(old),
      setupText({ ...old, mode: "grounding", config: { ...old.config, harness_profile: "grounding" } })]));""")
    label = "Claude Opus 5.5 · thin"
    assert found[:2] == [True, False]
    assert found[2] == found[3] and found[2].startswith("Claude Opus 5.5")
    assert found[4] == found[5] and found[4].startswith(label.split(" · ")[0])
    assert found[6:] == ["Claude Opus 5.5, pixels only", "Claude Opus 5.5"]


def test_dates_are_shown_in_chicago_time() -> None:
    found = _run("""
    process.stdout.write(JSON.stringify([
      dateFmt.format(parseStamp("20261226T011154Z")), longDateFmt.format(parseStamp("20261226T011154Z")),
      timeFmt.format(parseStamp("20261226T011154Z")), timeFmt.format(parseStamp("20260715T040000Z")),
      monthKey(parseStamp("20261201T030000Z")), monthKey(parseStamp("20261201T060000Z")),
      new Intl.DateTimeFormat("en-US", { month: "long", timeZone: "UTC" }).format(monthStart("2026-12")),
      monthLongFmt.format(monthStart("2026-12")), billMonthName("2026-12")]));""")
    assert found == ["Dec 25", "December 25", "Dec 25, 7:11 PM CST", "Jul 14, 11:00 PM CDT",
                     "2026-11", "2026-12", "December", "December", "December 2026"]


def test_months_and_the_month_pace_are_chicago_months() -> None:
    found = _run("""
    const e = (at, agent) => ({ at: new Date(at), agent, judge: 0, gpu: 0, run: {} });
    const entries = [e("2026-11-01T04:30:00Z", 1), e("2026-12-01T03:00:00Z", 2)];
    process.stdout.write(JSON.stringify([
      monthTotals(entries, new Date("2026-12-01T05:00:00Z")).map((m) => [m.key, m.total]),
      monthBurn(entries, new Date("2026-11-11T06:00:00Z")).projected]));""")
    assert found[0] == [["2026-10", 1], ["2026-11", 2]]
    # $2 since Chicago's November 1: ten days and the autumn hour.
    assert found[1] == pytest.approx(2 / (10 + 1 / 24) * 30)


def test_the_same_day_is_the_chicago_day() -> None:
    picked = _run("""
    const pixels = run("p", "20261225T200000Z", 19, 25, { harness_profile: "thin" });
    const hybrid = run("h", "20261226T010000Z", 18, 25, { harness_profile: "thin-hybrid" });
    process.stdout.write(JSON.stringify(pickRun([pixels, hybrid]).run.key));""")
    assert picked == "p"


@pytest.mark.parametrize(("stamps", "days", "hours"), [
    (["2026-03-07T12:00:00Z", "2026-03-10T12:00:00Z"], ["Mar 8", "Mar 9", "Mar 10"], [23, 24]),  # clocks go forward
    (["2026-10-31T12:00:00Z", "2026-11-03T12:00:00Z"], ["Nov 1", "Nov 2", "Nov 3"], [25, 24]),  # clocks go back
])
def test_a_chart_day_starts_at_chicago_midnight_on_both_sides_of_a_clock_change(stamps: list, days: list, hours: list) -> None:
    labels, xs = _run(f"""
    const points = {stamps}.map((s) => ({{ x: new Date(s), y: 1, run: {{}} }}));
    const host = new Node("div"); host.clientWidth = 900;
    lineChart(host, new Node("div"), [{{ label: "a", color: "red", points }}], {{ fmt: String }});
    const ticks = all(host, (n) => n.tag === "text" && n.attrs["text-anchor"] === "middle");
    process.stdout.write(JSON.stringify([ticks.map(text), ticks.map((n) => +n.attrs.x)]));""")
    assert labels == days
    assert (xs[1] - xs[0]) / (xs[2] - xs[1]) == pytest.approx(hours[0] / hours[1])


def test_spend_per_day_is_per_chicago_day() -> None:
    found = _run("""
    const e = (at) => ({ at: new Date(at), judge: 1, run: null });
    const host = new Node("div"); host.clientWidth = 900;
    document.getElementById = (id) => (id === "ch-models" ? host : new Node("div"));
    renderByModel([e("2026-11-01T04:30:00Z"), e("2026-11-01T05:30:00Z"), e("2026-11-02T05:30:00Z"), e("2026-11-02T06:30:00Z")]);
    const xs = all(host, (n) => n.tag === "text" && n.attrs["text-anchor"] === "middle");
    process.stdout.write(JSON.stringify(xs.map(text)));""")
    assert found == ["Oct 31", "Nov 1", "Nov 2"]


def test_the_compare_section_has_no_run_plan_and_no_full_harness_column() -> None:
    page = _show("body", """
    state.runs = [run("a", "20261201T000000Z", 1, 1, {}, {}, "browser")];
    const body = new Node("div"); document.getElementById = () => new Node("div"); compareModels(body);""")
    assert "Run plan" not in page and "Full harness" not in page and "Configurations by suite" in page
