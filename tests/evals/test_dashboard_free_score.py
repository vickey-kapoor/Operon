"""The Nightly check tab's helpers (dashboard/app.js, KAN-248), run in Node.

Like test_dashboard_brief.py, these take the functions out of app.js by name and run them with Node;
they skip without Node."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

APP_JS = Path(__file__).resolve().parents[2] / "dashboard" / "app.js"
FUNCTIONS = ("freeScoreSeries", "mergePrs", "mergeMarkers")
CONSTANTS = ("fmtPct", "FREE_METRICS")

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


def _constant_source(source: str, name: str) -> str:
    start = re.search(rf"^const {name} = ", source, re.M)
    assert start, f"{name} not found in app.js"
    return source[start.start():source.index(";\n", start.start()) + 1]


def _run(expression: str):
    source = APP_JS.read_text(encoding="utf-8")
    script = "\n".join(_constant_source(source, n) for n in CONSTANTS)
    script += "\n" + "\n".join(_function_source(source, n) for n in FUNCTIONS)
    script += (
        "\nconst row = (at, scenarios, replays, merges) => ({ created_at: at, git_sha: 'abc1234', verdict: 'ok',"
        " merges: merges || [], scorecard: { scenarios, replays } });\n"
    )
    script += f"process.stdout.write(JSON.stringify({expression}));"
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(done.stdout)


def test_series_picks_one_number_per_night_oldest_first() -> None:
    points = _run("""freeScoreSeries([
        row('2026-12-02T03:00:00Z', { passed: 9, steps: 40 }),
        row('2026-12-01T03:00:00Z', { passed: 8, steps: 44 })], 'passed')""")
    assert [p["y"] for p in points] == [8, 9]
    assert points[0]["x"] < points[1]["x"]


def test_series_skips_nights_where_the_number_is_missing() -> None:
    points = _run("""freeScoreSeries([
        row('2026-12-01T03:00:00Z', { passed: 8 }),
        row('2026-12-02T03:00:00Z', { steps: 3 }),
        row('2026-12-03T03:00:00Z', null),
        row('2026-12-04T03:00:00Z', { passed: 7 })], 'passed')""")
    assert [p["y"] for p in points] == [8, 7]


def test_derived_metrics_are_a_ratio_and_kilobytes() -> None:
    same = _run("freeScoreSeries([row('2026-12-01T03:00:00Z', {}, { total: 4, same: 3 })], 'replays_same')")
    assert same[0]["y"] == 0.75
    assert _run("freeScoreSeries([row('2026-12-01T03:00:00Z', {}, { total: 0, same: 0 })], 'replays_same')") == []
    kb = _run("freeScoreSeries([row('2026-12-01T03:00:00Z', { image_bytes_per_call: 2048 })], 'image_kb')")
    assert kb[0]["y"] == 2


def test_unknown_metric_is_empty() -> None:
    assert _run("freeScoreSeries([row('2026-12-01T03:00:00Z', { passed: 1 })], 'nope')") == []


def test_merge_markers_sit_between_nights_and_list_the_prs() -> None:
    markers = _run("""mergeMarkers([
        row('2026-12-01T00:00:00Z', {}, {}, []),
        row('2026-12-02T00:00:00Z', {}, {}, [{ number: 12 }, '#15', 20])])""")
    assert len(markers) == 1
    assert markers[0]["prs"] == [12, 15, 20]
    assert markers[0]["label"] == "Merged: #12, #15, #20"
    # Halfway between 2026-12-01 and 2026-12-02 UTC (noon on the 1st).
    assert markers[0]["x"] == _run("Date.parse('2026-12-01T12:00:00Z')")


def test_merge_markers_ignore_nights_with_no_merges_and_bad_entries() -> None:
    assert _run("mergeMarkers([row('2026-12-01T00:00:00Z', {}, {}, []), row('2026-12-02T00:00:00Z', {}, {}, null)])") == []
    assert _run("mergePrs([null, 'x', {}, { pr: 7 }])") == [7]
