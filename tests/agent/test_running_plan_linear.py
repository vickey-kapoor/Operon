"""KAN-388: the plan parser takes linear time on long whitespace runs (Fable on #540)."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

_CODE = (
    "import sys, time\n"
    "from operon.agent.running_plan import parse_plan_block, strip_plan_block\n"
    "pad = sys.argv[1].replace('N', chr(10)) * (200_000 // len(sys.argv[1]))\n"
    "forms = [\n"
    "    'PLAN: [x] a' + pad + 'b',\n"
    "    'PLAN:' + chr(10) + '[x] a' + pad + 'b',\n"
    "    'PLAN: [x] a [>]' + pad + 'b ANSWER:' + pad + 'c',\n"
    "    'words' + pad + 'PLAN: [>] b' + pad,\n"
    "    'ANSWER:' + pad + 'x',\n"
    "]\n"
    "start = time.perf_counter()\n"
    "for text in forms:\n"
    "    strip_plan_block(text)\n"
    "    parse_plan_block(text)\n"
    "print(time.perf_counter() - start)\n"
)


@pytest.mark.parametrize("pad", [" ", "\t", " \tN ", "\u00a0 ", "\x0b\x0c "])
def test_plan_parsing_runs_in_linear_time_on_a_long_whitespace_run(pad: str) -> None:
    env = {**os.environ, "OPERON_RUNNING_PLAN": "on", "GEMINI_API_KEY": "fake-test-key", "PYTHONIOENCODING": "utf-8"}
    try:
        done = subprocess.run(
            [sys.executable, "-c", _CODE, pad], capture_output=True, text=True, timeout=30, env=env, encoding="utf-8"
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"parsing a plan line padded with 200 KB of {pad!r} took over 30 s")
    assert done.returncode == 0, done.stderr
    assert float(done.stdout.strip()) < 3.0, (pad, done.stdout)


def test_a_normal_plan_is_unchanged_by_the_gap_bound(monkeypatch) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", "on")
    from operon.agent.running_plan import parse_plan_block, strip_plan_block

    text = "Click.  Save\n\nPLAN:\n[x]   a  b\n[>] c"
    plan = parse_plan_block(text)
    assert plan is not None and [s.text for s in plan.steps] == ["a  b", "c"]
    assert strip_plan_block(text) == "Click.  Save"
