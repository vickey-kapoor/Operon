"""The Results tab (dashboard/app.js, KAN-518), run in Node: which run counts as a score, the headline, the
addresses and the three tabs. All runs here are made up."""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from tests.evals.test_dashboard_brief import APP_JS, _constant_source, _function_source

FUNCTIONS = ("parseStamp", "suiteParts", "suiteId", "suitePath", "byNewest", "scoreOf", "counts", "pickRun", "benchmarkStates", "headlineOf",
             "routeFor", "goodNight", "nightlyHeadline", "isUngraded", "hasNoScore", "passedText")
CONSTANTS = ("BENCHMARKS", "NUMBER_WORDS", "TABS", "OLD_TABS", "dateFmt", "longDateFmt", "GROUNDING_PER_SET")

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")


def _run(expression: str):
    source = APP_JS.read_text(encoding="utf-8")
    script = "\n".join(_constant_source(source, name) for name in CONSTANTS)
    script += "\n" + "\n".join(_function_source(source, name) for name in FUNCTIONS)
    script += (
        "\nconst run = (mode, at, success, tasks, config = {}, extra = {}) => ({ mode, suite: mode, started_at: at, config,"
        " summary: { success, tasks, error: 0, ...extra } });\n"
        "const pro = (at, hit) => run('grounding', at, 250, 300, {}, { grounding: { by_set: {"
        " pro: { hit, samples: 100, error: 0 }, 'v2-web': { hit: 99, samples: 100, error: 0 } } } });\n"
    )
    script += f"process.stdout.write(JSON.stringify({expression}));"
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(done.stdout)


@needs_node
def test_the_six_benchmarks_come_in_a_fixed_order() -> None:
    assert _run("benchmarkStates([]).map((s) => [s.name, s.why])") == [
        ["OSWorld-Verified", "No run yet"], ["ScreenSpot-Pro", "No run yet"], ["OSWorld 2.0", "No run yet"],
        ["Online-Mind2Web", "No run yet"], ["WebArena-Verified", "No run yet"], ["WebGames", "No run yet"],
    ]


@needs_node
def test_the_headline_comes_from_the_first_benchmark_with_a_score() -> None:
    headline = _run("""headlineOf(benchmarkStates([
        pro('20261101T000000Z', 41),
        run('webarena', '20261216T000000Z', 3, 25),
        run('osworld', '20261215T000000Z', 19, 25)]))""")
    assert headline == {"title": "Operon passes 19 of 25 desktop tasks",
                        "sub": "OSWorld-Verified, December 15. Three of the six benchmarks have a score so far."}
    nothing = _run("headlineOf(benchmarkStates([]))")
    assert nothing["title"] == "No benchmark score yet" and nothing["sub"].startswith("None of the six")


@needs_node
@pytest.mark.parametrize(("expression", "why"), [
    ("run('osworld2', '20261224T000000Z', 0, 1, { flagged: 'partial: 1 of 5 tasks' })",
     "Dec 24 run was partial: 1 of 5 tasks"),
    ("run('mind2web', '20261224T000000Z', 0, 25, { flagged: 'ungraded: no grader key; imported for its cost only' })",
     "Dec 24 run was not graded: no grader key"),
    ("run('osworld2', '20261224T000000Z', 0, 1, { flagged: 'no score: every task broke down before it could be scored' })",
     "Dec 24 run had no score: every task broke down before it could be scored"),
    ("run('osworld', '20261224T000000Z', 3, 90, { flagged: 'part 1 of 4: 90 of 360 tasks' })",
     "Dec 24 run was part 1 of 4: 90 of 360 tasks"),
    ("run('osworld', '20261224T000000Z', 3, 25, { flagged: 'stopped at its cost cap' })",
     "Dec 24 run was flagged: stopped at its cost cap"),
    ("run('webarena', '20261224T000000Z', 0, 25, {}, { error: 25 })", "Dec 24 run ended in errors only"),
    ("run('osworld', '20261224T000000Z', 0, 0)", "Dec 24 run had no tasks"),
    ("run('grounding', '20261224T000000Z', 5, 10)", "Dec 24 run had no ScreenSpot-Pro samples"),
])
def test_a_flagged_partial_or_failed_run_is_never_a_score_and_says_why(expression: str, why: str) -> None:
    picked = _run(f"pickRun([{expression}])")
    assert picked["score"] is None and picked["run"] is None
    assert picked["why"] == why


@needs_node
@pytest.mark.parametrize(("flagged", "text"), [
    ("no score: every task broke down before it could be scored", "no score"),
    ("ungraded: no grader key; imported for its cost only", "not graded"),
    ("partial: 1 of 5 tasks", "0/1 passed"),
])
def test_kan_515_a_run_with_no_score_is_not_called_0_passed(flagged: str, text: str) -> None:
    assert _run(f"passedText(run('osworld2', '20261224T000000Z', 0, 1, {{ flagged: '{flagged}' }}))") == text


@needs_node
def test_an_older_good_run_beats_a_newer_flagged_one() -> None:
    picked = _run("""pickRun([
        run('osworld', '20261220T000000Z', 1, 1, { flagged: 'partial: 1 of 25 tasks' }),
        run('osworld', '20261215T000000Z', 19, 25)])""")
    assert (picked["score"]["hit"], picked["score"]["total"]) == (19, 25)


@needs_node
def test_on_one_day_the_pixels_run_is_shown_before_the_hybrid_one() -> None:
    picked = _run("""pickRun([
        run('osworld', '20261215T090000Z', 19, 25, { harness_profile: 'thin-own' }),
        run('osworld', '20261215T110000Z', 18, 25, { harness_profile: 'thin-hybrid' })])""")
    assert picked["score"]["hit"] == 19


@needs_node
@pytest.mark.parametrize("harness", ["thin-plan", "thin-planner-claude-opus", "thin-hybrid-plan"])
def test_on_one_day_the_default_run_is_shown_before_one_with_a_plan(harness: str) -> None:
    picked = _run(f"""pickRun([
        run('osworld', '20261215T090000Z', 19, 25, {{ harness_profile: 'thin' }}),
        run('osworld', '20261215T110000Z', 22, 25, {{ harness_profile: '{harness}' }})])""")
    assert picked["score"]["hit"] == 19


@needs_node
@pytest.mark.parametrize(("harness", "text"), [
    ("thin", "M, pixels only"),
    ("thin-hybrid-plan", "M, hybrid, running plan"),
    ("thin-planner-known-donecheck", "M, pixels only, planner Known model, done check"),
    ("thin-plan-planner-other-40steps-2usd", "M, pixels only, running plan, planner other, 40 steps, $2 a task"),
])
def test_a_plan_or_planner_is_named_in_how_a_run_was_set_up(harness: str, text: str) -> None:
    source = _function_source(APP_JS.read_text(encoding="utf-8"), "setupText")
    script = (
        "const PROFILE_NAMES = { known: 'Known model' }, state = { multiModel: new Set() };\n"
        "const familyName = () => 'M', baseLabel = () => 'M', configLabel = () => 'M';\n"
        f"{source}\nprocess.stdout.write(setupText({{ mode: 'osworld', config: {{ harness_profile: {json.dumps(harness)} }} }}));"
    )
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True, encoding="utf-8", check=True)
    assert done.stdout == text


@needs_node
def test_a_full_list_part_says_how_it_saw_the_screen_and_is_never_a_score() -> None:
    part = ("run('osworldfull', '20261224T000000Z', 19, 25, { flagged: 'part 1 of 4: 90 of 360 tasks',"
            " harness_profile: 'thin' })")
    assert _run(f"pickRun([{part}])")["score"] is None
    source = _function_source(APP_JS.read_text(encoding="utf-8"), "setupText")
    script = ("const PROFILE_NAMES = {}, state = { multiModel: new Set() };\n"
              "const familyName = () => 'M', baseLabel = () => 'M', configLabel = () => 'M';\n"
              f"{source}\nprocess.stdout.write(setupText({{ mode: 'osworldfull', config: {{ harness_profile: 'thin' }} }}));")
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True, encoding="utf-8", check=True)
    assert done.stdout == "M, pixels only"


@needs_node
def test_full_list_parts_have_their_own_section_and_no_judge_check() -> None:
    source = APP_JS.read_text(encoding="utf-8")
    names = ("resultsView", "olderSuites", "finerViews")
    script = "\n".join(_constant_source(source, name) for name in CONSTANTS)
    script += "\n" + "\n".join(_function_source(source, name) for name in FUNCTIONS + names)
    script += """
const state = { tasks: [] };
const el = (tag, attrs, ...children) => null, head = () => [], fold = (id, title) => [id, title];
const summaryRow = () => null, compareModels = () => null, suiteLabel = (id) => id, setupText = () => "";
const run = (mode, at, flagged) => ({ mode, suite: mode, started_at: at, config: { flagged },
  summary: { success: 1, tasks: 1, error: 0 } });
state.runs = [run("browser", "20261101T000000Z"), run("osworldfull", "20261223T000000Z", "part 1 of 4: 1 of 360 tasks"),
  run("osworldfull", "20261224T000000Z", "part 2 of 4: 1 of 360 tasks")];
const folds = resultsView().filter(Array.isArray);
const judge = (id, mode) => finerViews({ id }, [run(mode, "20261224T000000Z")]).filter(Boolean).map((v) => v[0]);
process.stdout.write(JSON.stringify([folds, judge("osworldfull/osworldfull", "osworldfull"), judge("browser/browser", "browser")]));
"""
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True, encoding="utf-8", check=True)
    folds, full, in_house = json.loads(done.stdout)
    assert folds[:2] == [["older", "Older in-house tests (1)"], ["full-list", "OSWorld full list, in parts (2)"]]
    assert "judge" not in full and "judge" in in_house


@needs_node
def test_grounding_is_scored_on_the_screenspot_pro_set_only() -> None:
    assert _run("scoreOf(pro('20261027T000000Z', 41))") == {"hit": 41, "total": 100, "rate": 0.41}


@needs_node
def test_old_tab_names_and_unknown_addresses_land_on_a_real_page() -> None:
    routes = _run("""[['#evals'], ['#leaderboard'], ['#bill'], ['#free'], ['#nightly'], ['', 'bill'], ['', 'free'],
        ['', 'evals'], ['#nonsense', 'cost'], [''], ['#osworld/osworld', 'cost']]
        .map(([hash, stored]) => routeFor(hash, stored))""")
    assert [r["tab"] for r in routes] == [
        "results", "results", "cost", "nightly", "nightly", "cost", "nightly", "results", "results", "results", "results",
    ]
    assert [r["suite"] for r in routes][-1] == "osworld/osworld"
    assert routes[-3]["suite"] is None


@needs_node
def test_the_nightly_headline_counts_good_nights_or_says_what_changed() -> None:
    night = ("((at, passed, verdict = 'same') => ({ created_at: `2026-12-${at}T06:00:00Z`, verdict,"
             " scorecard: { scenarios: { passed, total: 18 } } }))")
    now = "new Date('2026-12-22T12:00:00Z')"
    assert _run(f"nightlyHeadline([{night}(20, 17), {night}(21, 18), {night}(22, 18)], {now})") == "All good for two nights in a row"
    assert _run(f"nightlyHeadline([{night}(21, 18), {night}(22, 15)], {now})") == "3 of 18 scripted tasks failed last night"
    assert _run(f"nightlyHeadline([{night}(22, 18, 'worse')], {now})") == "Last night was worse than before"


@needs_node
def test_nights_in_a_row_are_calendar_dates_that_follow_each_other() -> None:
    night = ("((at) => ({ created_at: `2026-12-${at}T06:00:00Z`, scorecard: { scenarios: { passed: 18, total: 18 } } }))")
    now = "new Date('2026-12-22T12:00:00Z')"
    assert _run(f"nightlyHeadline([{night}(18), {night}(19), {night}(21), {night}(22)], {now})") == "All good for two nights in a row"
    assert _run(f"nightlyHeadline([{night}(21), {night}(22), {night}(22)], {now})") == "All good for two nights in a row"


@needs_node
def test_an_old_result_is_named_by_its_date_not_last_night() -> None:
    night = ("((at, passed) => ({ created_at: `2026-12-${at}T06:00:00Z`, scorecard: { scenarios: { passed, total: 18 } } }))")
    now = "new Date('2026-12-24T12:00:00Z')"
    assert _run(f"nightlyHeadline([{night}(20, 18)], {now})") == "All good on Dec 20"
    assert _run(f"nightlyHeadline([{night}(19, 18), {night}(20, 18)], {now})") == "All good for two nights in a row, up to Dec 20"
    assert _run(f"nightlyHeadline([{night}(20, 15)], {now})") == "3 of 18 scripted tasks failed on Dec 20"


def test_the_page_has_three_tabs() -> None:
    html = (APP_JS.parent / "index.html").read_text(encoding="utf-8")
    nav = html.split("<nav")[1].split("</nav>")[0]
    assert [part.split(">")[1].split("<")[0] for part in nav.split("<a ")[1:]] == ["Results", "Cost", "Nightly check"]
    assert all(f'href="#{tab}"' in nav for tab in ("results", "cost", "nightly"))
