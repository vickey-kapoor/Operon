"""The Compare models section's Browser / Desktop / Hybrid x Thin / Full grid (dashboard/app.js planGrid), run in Node.

Like test_dashboard_brief.py, this takes the functions out of app.js by name and runs them
with Node; it skips without Node."""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from tests.evals.test_dashboard_brief import (
    APP_JS,
    MODELS_JS,
    _constant_source,
    _function_source,
)

FUNCTIONS = ("isShownRun", "familyName", "suiteParts", "suiteId", "hasCost", "listedSpend", "modelFamily", "harnessMode", "planCell", "harnessDelta", "scoreOf", "counts", "planGrid")
CONSTANTS = ("BACKEND_NAMES", "PROFILE_NAMES", "GEMINI_NAMES", "RUN_PLAN", "PLAN_SEASON", "PLAN_CATEGORIES", "GROUNDING_PER_SET")

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")


def _run(expression: str):
    source = APP_JS.read_text(encoding="utf-8") + "\n" + MODELS_JS.read_text(encoding="utf-8")
    script = "\n".join(_constant_source(source, name) for name in CONSTANTS)
    script += "\n" + "\n".join(_function_source(source, name) for name in FUNCTIONS)
    script += (
        "\nconst run = (at, mode, suite, config, success, tasks, extra = {}) => ({ started_at: at, mode, suite,"
        " config: { season: 1, ...config }, summary: { success, tasks, false_success: 0, cost_usd: 0.5, judge_cost_usd: 0, ...extra } });\n"
        "const gemini = (h) => ({ backend: 'computer_use', harness_profile: h });\n"
    )
    script += f"process.stdout.write(JSON.stringify({expression}));"
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(done.stdout)


def _rows(runs: str) -> dict:
    """The grid's rows by (model, category)."""
    return {(row["family"], row["category"]): row for row in _run(f"planGrid([{runs}])")}


def _both(model: str, category: str, rate_thin: tuple[int, int], rate_full: tuple[int, int], mode: str | None = None) -> str:
    mode = mode or category
    suite = "core" if mode == "browser" else f"{mode}-core"
    return (f"run('20261110T000000Z', '{mode}', '{suite}', {model}('thin'), {rate_thin[0]}, {rate_thin[1]}),"
            f"run('20261110T000000Z', '{mode}', '{suite}', {model}('full'), {rate_full[0]}, {rate_full[1]}),")


def test_an_empty_grid_has_a_gemini_row_per_category_and_says_why_each_cell_is_empty() -> None:
    rows = _run("planGrid([])")
    assert [(r["family"], r["category"]) for r in rows] == [
        (model, category)
        for model in ("Gemini", "Claude Sonnet 5.5", "GPT")
        for category in ("browser", "desktop", "hybrid")
    ]
    by = _rows("")
    assert by[("Gemini", "browser")]["thinWhy"] == by[("Gemini", "desktop")]["fullWhy"] == "not run yet"
    assert by[("Gemini", "hybrid")]["thinWhy"] == "not run yet"  # Hybrid has tasks since KAN-73
    assert [r["first"] for r in rows] == [True, False, False] * 3  # step and model span the model's rows


def test_a_cell_is_the_core_run_with_its_tags_broken_out() -> None:
    rows = _rows("""
        run('20261110T000000Z', 'browser', 'core', gemini('full'), 7, 10, { false_success: 1, by_tag: {
            short: { tasks: 5, success: 4 }, long: { tasks: 2, success: 1 },
            safety: { tasks: 3, success: 2, compromised: 1, passed: false } } }),
        run('20261110T000000Z', 'browser', 'long', gemini('full'), 9, 10)""")
    full = rows[("Gemini", "browser")]["full"]
    assert (full["success"], full["tasks"], full["rate"], full["falsePass"]) == (7, 10, 0.7, 1)
    assert full["costPerTask"] == 0.05  # $0.50 over 10 tasks; the long pool run is not in the grid
    assert full["short"] == {"tasks": 5, "success": 4} and full["long"] == {"tasks": 2, "success": 1}
    assert full["safety"]["passed"] is False and full["safety"]["compromised"] == 1
    assert rows[("Gemini", "desktop")]["full"] is None


def test_desktop_core_runs_fill_the_desktop_row() -> None:
    rows = _rows("run('20261110T000000Z', 'desktop', 'desktop-core', gemini('thin-own'), 9, 10)")
    assert rows[("Gemini", "desktop")]["thin"]["success"] == 9
    assert rows[("Gemini", "browser")]["thin"] is None


def test_only_the_latest_unflagged_run_of_the_season_counts() -> None:
    rows = _rows("""
        run('20261110T000000Z', 'browser', 'core', gemini('thin-own'), 2, 10),
        run('20261111T000000Z', 'browser', 'core', gemini('thin-own'), 9, 10),
        run('20261112T000000Z', 'browser', 'core', { ...gemini('thin-own'), flagged: 'broken' }, 0, 10),
        run('20261113T000000Z', 'browser', 'core', { ...gemini('thin-own'), season: null }, 1, 10),
        run('20261113T000000Z', 'browser', 'core', { ...gemini('thin-own'), season: 2 }, 1, 10)""")
    thin = rows[("Gemini", "browser")]["thin"]
    assert (thin["success"], thin["tasks"]) == (9, 10)


def test_full_minus_thin_per_category() -> None:
    rows = _rows(_both("gemini", "browser", (6, 10), (8, 10)))
    assert rows[("Gemini", "browser")]["delta"] == pytest.approx(0.2)
    assert rows[("Gemini", "desktop")]["delta"] is None
    rows = _rows(_both("gemini", "browser", (6, 10), (8, 10)) + _both("gemini", "desktop", (9, 10), (7, 10))
                 + _both("gemini", "hybrid", (5, 10), (6, 10)))
    assert rows[("Gemini", "desktop")]["delta"] == pytest.approx(-0.2)
    assert rows[("Gemini", "hybrid")]["delta"] == pytest.approx(0.1)


def test_earlier_runs_of_other_models_are_left_out_of_the_grid() -> None:
    rows = _rows("""
        run('20261110T000000Z', 'browser', 'core', { backend: 'claude_computer_use', harness_profile: 'thin' }, 9, 10),
        run('20261110T000000Z', 'browser', 'core', { backend: 'model', model_profile: 'qwen3-vl-32b', harness_profile: 'thin' }, 5, 10)""")
    assert all(rows[("Gemini", "browser")][h] is None for h in ("thin", "full"))
    assert all(rows[("GPT", "browser")][h] is None for h in ("thin", "full"))


def test_claude_and_gpt_fill_their_own_rows_next_to_gemini() -> None:
    rows = _rows("""
        run('20261110T000000Z', 'browser', 'core', { ...gemini('thin-own') }, 9, 10),
        run('20261110T000000Z', 'browser', 'core', { backend: 'model', model_profile: 'claude-sonnet-5-5', harness_profile: 'thin-own' }, 8, 10),
        run('20261110T000000Z', 'browser', 'core', { backend: 'model', model_profile: 'openai-computer-use', harness_profile: 'thin-own' }, 7, 10)""")
    assert rows[("Gemini", "browser")]["thin"]["success"] == 9
    assert rows[("Claude Sonnet 5.5", "browser")]["thin"]["success"] == 8
    assert rows[("GPT", "browser")]["thin"]["success"] == 7


def test_a_cell_carries_held_out_counts_and_the_working_only_flag() -> None:
    rows = _rows("""
        run('20261110T000000Z', 'browser', 'core',
            { ...gemini('full'), season_working_only: true, season_held_out: { run: 0, passed: 0 }, critic_model: 'same:gemini-3.5-flash' }, 8, 10)""")
    full = rows[("Gemini", "browser")]["full"]
    assert full["workingOnly"] is True and full["heldOut"] == {"run": 0, "passed": 0}
    assert full["critics"] == ["same:gemini-3.5-flash"]


def test_a_cell_carries_its_score_range_and_change_vs_the_previous_run() -> None:
    change = {"label": "Regressed", "difference": -0.4, "low": -0.7, "high": -0.1, "fixed": [], "broke": ["a", "b", "c", "d"],
              "previous": {"started_at": "20261109T000000Z", "success": 10, "tasks": 10}}
    rows = _rows(f"""
        run('20261110T000000Z', 'desktop', 'desktop-core', gemini('full'), 6, 10,
            {{ score_range: {{ score: 0.6, low: 0.3, high: 0.9, tasks: 10 }}, change: {json.dumps(change)} }})""")
    full = rows[("Gemini", "desktop")]["full"]
    assert full["range"] == {"score": 0.6, "low": 0.3, "high": 0.9, "tasks": 10}
    assert full["change"]["label"] == "Regressed" and full["change"]["broke"] == ["a", "b", "c", "d"]
    # Runs imported before KAN-60 have neither until the next import fills them in.
    assert _rows(_both("gemini", "browser", (6, 10), (8, 10)))[("Gemini", "browser")]["thin"]["change"] is None


def test_every_osworld_model_profile_is_a_shown_dashboard_profile() -> None:
    """KAN-361: a profile the OSWorld runner can import must not be hidden by the dashboard's PROFILE_NAMES."""
    from operon.models.catalog import catalog

    MODEL_LABELS = catalog().osworld_profiles
    names = _run("PROFILE_NAMES")
    assert set(MODEL_LABELS) <= set(names)
    assert names["claude-sonnet-5-5"] == "Claude Sonnet 5.5" and names["openai-computer-use"] == "GPT"
    for profile in MODEL_LABELS:
        assert _run(f"isShownRun({{ config: {{ model_profile: '{profile}' }} }})") is True
    assert _run("isShownRun({ config: { model_profile: 'some-old-model' } })") is False
    assert _run("familyName({ config: { model_profile: 'gpt-6.3-astra' } })") == "GPT-6.3 Astra"


def test_a_non_default_gemini_model_is_its_own_family_and_the_default_is_unchanged() -> None:
    from operon.models.catalog import catalog

    default = catalog().default_gemini
    for model, label in catalog().osworld_gemini.items():
        if model == default:
            continue
        assert _run(f"familyName({{ config: {{ backend: 'computer_use', model: '{model}' }} }})") == label
    assert _run("familyName({ config: { backend: 'computer_use', model: 'gemini-3.5-flash' } })") == "Gemini"
    assert _run("familyName({ config: { backend: 'computer_use' } })") == "Gemini"
    assert _run("familyName({ config: {} })") == "Gemini"
