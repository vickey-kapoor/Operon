"""The Cost tab's month and budget math (dashboard/app.js), run in Node.

The page is plain browser JavaScript with no build step, so these tests take the
functions out of app.js by name and run them with Node; they skip without Node."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

APP_JS = Path(__file__).resolve().parents[2] / "dashboard" / "app.js"
FUNCTIONS = ("monthKey", "monthStart", "entrySpend", "monthTotals", "monthBurn")

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")


def _function_source(source: str, name: str) -> str:
    start = re.search(rf"^function {name}\(", source, re.M)
    assert start, f"{name} not found in app.js"
    depth, i = 0, source.index("{", start.start())
    while True:
        depth += {"{": 1, "}": -1}.get(source[i], 0)
        i += 1
        if depth == 0:
            return source[start.start():i]


def _run(expression: str):
    source = APP_JS.read_text(encoding="utf-8")
    script = "\n".join(_function_source(source, name) for name in FUNCTIONS)
    script += "\nconst state = { budget: null };\n"
    script += "const e = (at, agent, judge = 0, gpu = 0, run = {}) => ({ at: new Date(at), agent, judge, gpu, run });\n"
    script += f"process.stdout.write(JSON.stringify({expression}));"
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(done.stdout)


def test_month_totals_use_utc_months_and_keep_empty_months() -> None:
    months = _run("""monthTotals([
        e("2026-09-30T23:30:00Z", 1),
        e("2026-11-01T00:30:00Z", 2, 0.5, 0.25),
        e("2026-11-05T12:00:00Z", 0, 0.1, 0, null),
    ], new Date("2026-11-08T12:00:00Z"))""")
    assert [m["key"] for m in months] == ["2026-09", "2026-10", "2026-11"]
    sep, octo, nov = months
    assert sep["total"] == 1 and sep["runs"] == 1
    assert octo["total"] == 0 and octo["runs"] == 0  # no spend, still listed
    assert nov["agent"] == 2 and nov["gpu"] == 0.25 and nov["runs"] == 1 and nov["checks"] == 1
    assert nov["total"] == pytest.approx(2.85)


def test_month_totals_are_empty_without_spend() -> None:
    assert _run("monthTotals([], new Date('2026-11-08T00:00:00Z'))") == []


def test_month_burn_counts_this_utc_month_against_the_budget() -> None:
    burn = _run("""monthBurn([
        e("2026-10-31T23:59:00Z", 50),
        e("2026-11-01T00:01:00Z", 3, 1, 1),
        e("2026-11-03T00:00:00Z", 0, 5, 0, null),
    ], new Date("2026-11-11T00:00:00Z"), 100)""")
    assert burn["key"] == "2026-11"
    assert burn["spent"] == 10  # October's run is left out; judge check and GPU count
    assert burn["used"] == pytest.approx(0.10)
    assert burn["left"] == 90
    assert burn["perDay"] == pytest.approx(1.0)  # 10 days into November
    assert burn["projected"] == pytest.approx(30.0)
    assert burn["allowedPerDay"] == pytest.approx(90 / 20)


def test_month_burn_without_a_budget_has_no_budget_figures() -> None:
    burn = _run("monthBurn([e('2026-11-02T00:00:00Z', 4)], new Date('2026-11-03T00:00:00Z'), 0)")
    assert burn["spent"] == 4 and burn["budget"] is None and burn["used"] is None and burn["left"] is None


def test_picking_osworld_shows_the_osworld_suite_and_leaving_it_resets() -> None:
    source = APP_JS.read_text(encoding="utf-8")
    script = _function_source(source, "pickFilter")
    script += """
    process.stdout.write(JSON.stringify([
      pickFilter("browser", "full", "f-mode", "osworld"),
      pickFilter("osworld", "osworld", "f-mode", "desktop"),
      pickFilter("browser", "full", "f-suite", "osworld"),
      pickFilter("osworld", "osworld", "f-suite", "smoke"),
      pickFilter("browser", "full", "f-mode", "mind2web"),
      pickFilter("mind2web", "mind2web", "f-mode", "desktop"),
      pickFilter("browser", "full", "f-suite", "mind2web"),
      pickFilter("mind2web", "mind2web", "f-suite", "smoke"),
      pickFilter("browser", "full", "f-mode", "webgames"),
      pickFilter("webgames", "webgames", "f-suite", "smoke"),
      pickFilter("osworld", "osworld", "f-mode", "osworld2"),
      pickFilter("browser", "full", "f-suite", "osworld2"),
      pickFilter("osworld2", "osworld2", "f-mode", "browser"),
      pickFilter("browser", "full", "f-mode", "webarena"),
      pickFilter("webarena", "webarena", "f-suite", "smoke"),
    ]));"""
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True, encoding="utf-8", check=True)
    assert json.loads(done.stdout) == [
        {"mode": "osworld", "suite": "osworld"}, {"mode": "desktop", "suite": "full"},
        {"mode": "osworld", "suite": "osworld"}, {"mode": "browser", "suite": "smoke"},
        {"mode": "mind2web", "suite": "mind2web"}, {"mode": "desktop", "suite": "full"},
        {"mode": "mind2web", "suite": "mind2web"}, {"mode": "browser", "suite": "smoke"},
        {"mode": "webgames", "suite": "webgames"}, {"mode": "browser", "suite": "smoke"},
        {"mode": "osworld2", "suite": "osworld2"}, {"mode": "osworld2", "suite": "osworld2"},
        {"mode": "browser", "suite": "full"},
        {"mode": "webarena", "suite": "webarena"}, {"mode": "browser", "suite": "smoke"},
    ]
    html = (APP_JS.parent / "index.html").read_text(encoding="utf-8")
    assert 'data-v="osworld"' in html and html.count('data-v="mind2web"') == 2
    assert html.count('data-v="webarena"') == 2
    assert html.count('data-v="osworld2"') == 2
    assert html.count('data-v="webgames"') == 2
    assert 'webgames: "WebGames"' in source and '"webgames|webgames"' in source


def test_an_osworld_leaderboard_row_is_not_called_judged_by_operons_check() -> None:
    source = APP_JS.read_text(encoding="utf-8")
    script = _function_source(source, "checkNote")
    script += """
    const row = (mode, ownDone = false) => ({ ownDone, bySuite: new Map([["s", { mode }]]) });
    process.stdout.write(JSON.stringify([checkNote(row("osworld")), checkNote(row("browser")), checkNote(row("browser", true)), checkNote(row("mind2web")), checkNote(row("webarena")), checkNote(row("webgames"))]));"""
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True, encoding="utf-8", check=True)
    osworld, browser, own, mind2web, webarena, webgames = json.loads(done.stdout)
    assert osworld == "Scored by OSWorld's own checker" and browser.startswith("Judged by Operon") and own is None
    assert mind2web == "Graded by Online-Mind2Web's official grader (WebJudge)"
    assert webarena.startswith("Graded by WebArena-Verified's official checker.")
    assert "One site (shop admin) only: compares only roughly with published scores over all 812 tasks." in webarena
    assert webgames == "Scored by WebGames' own password: solved or not"


def test_every_suite_colour_slot_is_defined() -> None:
    source = APP_JS.read_text(encoding="utf-8")
    slots = re.search(r"const SUITE_SLOTS = \[(.*?)\];", source, re.S)
    assert slots
    names = re.findall(r'"([^"]+)"', slots.group(1))
    assert "webarena|webarena" in names and "osworld2|osworld2" in names and "webgames|webgames" in names
    style = (APP_JS.parent / "style.css").read_text(encoding="utf-8")
    assert style.count(f"--series-{len(names)}:") == 3  # light, system dark and forced dark
