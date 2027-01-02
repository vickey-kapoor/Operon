"""The Results tab (dashboard/app.js, KAN-518), run in Node: which run counts as a score, the
addresses and the two tabs. All runs here are made up."""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from tests.evals.test_dashboard_brief import APP_JS, _constant_source, _function_source

FUNCTIONS = ("chicagoDay", "sampleOf", "withFullList", "parseStamp", "suitePath", "byNewest", "scoreOf", "counts", "mainOf", "pickRun", "benchmarkStates",
             "routeFor", "isUngraded", "hasNoScore", "passedCell")
CONSTANTS = ("chicagoFmt", "BENCHMARKS", "TABS", "OLD_TABS", "COST_PAGES", "dateFmt", "GROUNDING_PER_SET", "isDefaultSetup")

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")


def _setup_source() -> str:
    source = APP_JS.read_text(encoding="utf-8")
    return "\n".join(_function_source(source, name) for name in ("prettyModel", "modelName", "setupText", "setupExtras"))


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
def test_the_seven_benchmarks_come_in_a_fixed_order() -> None:
    assert _run("benchmarkStates([]).map((s) => [s.name, s.why])") == [
        ["OSWorld-Verified", "No run yet"], ["ScreenSpot-Pro", "No run yet"], ["Online-Mind2Web", "No run yet"],
        ["WebArena-Verified", "No run yet"], ["VPI-Bench", "No run yet"], ["OSWorld 2.0", "No run yet"],
        ["Windows Agent Arena", "No run yet"],
    ]


@needs_node
@pytest.mark.parametrize(("expression", "why"), [
    ("run('osworld2', '20261224T180000Z', 0, 1, { flagged: 'partial: 1 of 5 tasks' })",
     "Dec 24 run was partial: 1 of 5 tasks"),
    ("run('mind2web', '20261224T180000Z', 0, 25, { flagged: 'ungraded: no grader key; imported for its cost only' })",
     "Dec 24 run was not graded: no grader key"),
    ("run('osworld2', '20261224T180000Z', 0, 1, { flagged: 'no score: every task broke down before it could be scored' })",
     "Dec 24 run had no score: every task broke down before it could be scored"),
    ("run('osworld', '20261224T180000Z', 3, 90, { flagged: 'part 1 of 4: 90 of 360 tasks' })",
     "Dec 24 run was part 1 of 4: 90 of 360 tasks"),
    ("run('osworld', '20261224T180000Z', 3, 25, { flagged: 'stopped at its cost cap' })",
     "Dec 24 run was flagged: stopped at its cost cap"),
    ("run('webarena', '20261224T180000Z', 0, 25, {}, { error: 25 })", "Dec 24 run: all 25 tasks broke down"),
    ("run('osworld', '20261224T180000Z', 0, 0)", "Dec 24 run had no tasks"),
    ("run('grounding', '20261224T180000Z', 5, 10)", "Dec 24 run had no ScreenSpot-Pro samples"),
])
def test_a_flagged_partial_or_failed_run_is_never_a_score_and_says_why(expression: str, why: str) -> None:
    picked = _run(f"pickRun([{expression}])")
    assert picked["score"] is None and picked["run"] is None
    assert picked["why"] == why


@needs_node
@pytest.mark.parametrize(("flagged", "text"), [
    ("no score: every task broke down before it could be scored", "no score"),
    ("ungraded: no grader key; imported for its cost only", "not graded"),
    ("partial: 1 of 5 tasks", "0 of 1"),
])
def test_kan_515_a_run_with_no_score_is_not_called_0_passed(flagged: str, text: str) -> None:
    assert _run(f"passedCell(run('osworld2', '20261224T000000Z', 0, 1, {{ flagged: '{flagged}' }}))") == text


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
@pytest.mark.parametrize("harness", ["thin-plan", "thin-planner-claude-opus", "thin-hybrid-plan", "thin-doneproof",
                                     "thin-password-hybrid", "thin-exacttask"])
def test_on_one_day_the_default_run_is_shown_before_one_with_a_plan(harness: str) -> None:
    picked = _run(f"""pickRun([
        run('osworld', '20261215T090000Z', 19, 25, {{ harness_profile: 'thin' }}),
        run('osworld', '20261215T110000Z', 22, 25, {{ harness_profile: '{harness}' }})])""")
    assert picked["score"]["hit"] == 19


@needs_node
def test_kan_540_a_password_line_run_counts_as_the_default_setup() -> None:
    picked = _run("""pickRun([
        run('osworld', '20261215T090000Z', 19, 25, { harness_profile: 'thin-password' }),
        run('osworld', '20261215T110000Z', 22, 25, { harness_profile: 'thin-password-hybrid' })])""")
    assert picked["score"]["hit"] == 19


@needs_node
@pytest.mark.parametrize(("harness", "text"), [
    ("thin", "M"),
    ("thin-password", "M, password line"),
    ("thin-password-hybrid", "M, password line, hybrid"),
    ("thin-hybrid-plan", "M, hybrid, running plan"),
    ("thin-planner-known-donecheck", "M, planner Known model, done check"),
    ("thin-plan-planner-other-40steps-2usd", "M, running plan, planner other, 40 steps, $2 a task"),
    ("thin-doneproof", "M, done proof"),
    ("thin-planner-known-exacttask", "M, planner Known model, exact task"),
    ("thin-exacttask-doneproof", "M, exact task, done proof"),
    ("thin-planner-known-doneproof", "M, planner Known model, done proof"),
    ("thin-planner-known-doneproof-donecheck", "M, planner Known model, done proof, done check"),
])
def test_a_plan_or_planner_is_named_in_how_a_run_was_set_up(harness: str, text: str) -> None:
    source = _setup_source()
    script = (
        "const PROFILE_NAMES = { known: 'Known model' };\n"
        "const familyName = () => 'M';\n"
        f"{source}\nprocess.stdout.write(setupText({{ mode: 'osworld', config: {{ harness_profile: {json.dumps(harness)} }} }}));"
    )
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True, encoding="utf-8", check=True)
    assert done.stdout == text


@needs_node
def test_a_full_list_part_is_never_a_score_and_says_how_it_ran() -> None:
    part = ("run('osworldfull', '20261224T000000Z', 19, 25, { flagged: 'part 1 of 4: 90 of 360 tasks',"
            " harness_profile: 'thin' })")
    assert _run(f"pickRun([{part}])")["score"] is None
    script = ("const PROFILE_NAMES = {};\nconst familyName = () => 'M';\n"
              f"{_setup_source()}\nprocess.stdout.write(setupText({{ mode: 'osworldfull', config: {{ harness_profile: 'thin-hybrid' }} }}));")
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True, encoding="utf-8", check=True)
    assert done.stdout == "M, hybrid"


@needs_node
def test_grounding_is_scored_on_the_screenspot_pro_set_only() -> None:
    assert _run("scoreOf(pro('20261027T000000Z', 41))") == {"hit": 41, "total": 100, "rate": 0.41}


@needs_node
def test_old_tab_names_and_unknown_addresses_land_on_a_real_page() -> None:
    routes = _run("""[['#evals'], ['#leaderboard'], ['#bill'], ['#free'], ['#nightly'], ['', 'bill'], ['', 'free'],
        ['', 'evals'], ['#nonsense', 'cost'], [''], ['#osworld/osworld', 'cost']]
        .map(([hash, stored]) => routeFor(hash, stored))""")
    assert [r["tab"] for r in routes] == [
        "results", "results", "cost", "results", "results", "cost", "results", "results", "results", "results", "results",
    ]
    assert [r["suite"] for r in routes][-1] == "osworld/osworld"
    assert routes[-3]["suite"] is None


def test_the_page_has_two_tabs() -> None:
    html = (APP_JS.parent / "index.html").read_text(encoding="utf-8")
    nav = html.split("<nav")[1].split("</nav>")[0]
    assert [part.split(">")[1].split("<")[0] for part in nav.split("<a ")[1:]] == ["Results", "Cost"]
    assert all(f'href="#{tab}"' in nav for tab in ("results", "cost"))
