"""KAN-388: every plan pattern takes linear time on adversarial text (Fable on #540, the verifier on e3045be).

Each shape is 100 KB (200 KB for the shapes in _FULL_SIZE) of one repeated unit, put in the places a plan reads: a
bare line, inside a step, after the header, before a late header, after ANSWER. Every public reader runs on it in a
child process with a hard timeout, with the flag off and on. The bar is half a second of process CPU time for the
slowest single call (one second at 200 KB): the old patterns took 1.5 s on 20 KB of "*" and 37 s on 100 KB with the
flag off, and the slowest call at 200 KB takes about 0.4 s. Wall time is the wrong clock once CI runs the suite in
parallel: on fb7e842 the same call took 1.047 s of wall time on Linux and 1.426 s on Windows. Measured here, that
call used 0.30 s of CPU time."""

from __future__ import annotations

import os
import subprocess
import sys
from unittest.mock import Mock

import pytest

_CODE = (
    "import sys, time\n"
    "from operon.agent import running_plan as rp\n"
    "unit = sys.argv[1].encode('ascii').decode('unicode_escape')\n"
    "pad = unit * (int(sys.argv[2]) // len(unit))\n"
    "forms = [\n"
    "    pad,\n"
    "    'PLAN: [x] a' + pad + 'b',\n"
    "    'PLAN:' + chr(10) + '[x] a' + chr(10) + pad + 'ANSWER',\n"
    "    'PLAN: [x] a [>]' + pad + 'b ANSWER:' + pad + 'c',\n"
    "    'words' + pad + ' PLAN: [>] b' + pad,\n"
    "    'ANSWER:' + pad + 'x',\n"
    "    pad + 'PLAN:' + chr(10) + '[x] a',\n"
    "]\n"
    "worst = 0.0\n"
    "for text in forms:\n"
    "    for call in (\n"
    "        rp.parse_plan_block, rp.strip_plan_block, rp.visible_words, rp.saved_words, rp.is_plan_only, rp.plan_ends_task,\n"
    "        lambda t: rp.cut_keeping_plan(t, 1000),\n"
    "    ):\n"
    "        start = time.process_time()\n"
    "        call(text)\n"
    "        worst = max(worst, time.process_time() - start)\n"
    "print(worst)\n"
)

def _escaped(unit: str) -> str:
    """The unit as ASCII escapes for the child's command line. An earlier "N" for newline also turned the N in
    "PLAN:" and "ANSWER:" into a line break, so those shapes were never tested as written (KAN-413)."""
    return unit.encode("unicode_escape").decode("ascii")


# One unit per way a quantifier could share characters with its neighbour.
_SHAPES = [
    "*", "-", "#", ">", "[", "]", ":", "x", " ", "\t", "\u00a0",
    "*-#>[]:", "** ", "- * ", "[ ]", "[x] ", "ANSWER:", "PLAN:", ". ", ".  A", " Tool call:", "\x0b\x0c",
    " " * 60 + "[", " " * 64 + "[ ]", " " * 63 + "x", " " * 65 + "[",
    "aANSWER:", "a ANSWER:", "[ ] ", "a[ ",
]
# Kept at 200 KB and 1 s: the old code (PR #540, e8b118a and e3045be) takes only 0.3 to 0.8 s of CPU on 100 KB of
# this one. Every other shape that failed there takes over 2 s on 100 KB, four times the 0.5 s bar.
_FULL_SIZE = {" " * 63 + "x"}


@pytest.mark.parametrize("flag", ["off", "on"])
@pytest.mark.parametrize("unit", _SHAPES, ids=[repr(u) for u in _SHAPES])
def test_every_reader_runs_in_linear_time_on_a_long_repeated_unit(unit: str, flag: str) -> None:
    env = {**os.environ, "OPERON_RUNNING_PLAN": flag, "GEMINI_API_KEY": "fake-test-key", "PYTHONIOENCODING": "utf-8"}
    arg = _escaped(unit)
    size, bar = (200_000, 1.0) if unit in _FULL_SIZE else (100_000, 0.5)
    try:
        done = subprocess.run(
            [sys.executable, "-c", _CODE, arg, str(size)], capture_output=True, text=True, timeout=60, env=env, encoding="utf-8"
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"readers on {size // 1000} KB of {unit!r} (flag {flag}) took over 60 s")
    assert done.returncode == 0, done.stderr
    assert float(done.stdout.strip()) < bar, (unit, flag, done.stdout)  # the slowest single call


@pytest.mark.parametrize("unit", ["PLAN:\n", "PLAN:\n\n", "Plan:\nwords\n"], ids=repr)
def test_many_bare_headers_stay_linear_for_parse_and_strip(unit: str) -> None:
    """KAN-413 (Codex on #551): 240 KB of "PLAN:\\n" took 3.2 s CPU and 480 KB 14.5 s when each candidate header copied
    the rest of the lines. Now each reads by index.
    The slowest single call here (cut_keeping_plan on the form with the padding twice) took 0.37 s on Linux and
    1.11 s on Windows CI (run 50736387114) at 480 KB. The input is now 240 KB and the bar 1.5 s, half of both, so the
    margin over that sample is the same (about 0.55 s against 1.5 s). On 55b3153 (the old code) at 240 KB the slowest
    call took 6.4 s to 20.9 s of CPU per shape."""
    env = {**os.environ, "OPERON_RUNNING_PLAN": "on", "GEMINI_API_KEY": "fake-test-key", "PYTHONIOENCODING": "utf-8"}
    try:
        done = subprocess.run(
            [sys.executable, "-c", _CODE, _escaped(unit), "240000"],
            capture_output=True, text=True, timeout=60, env=env, encoding="utf-8",
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"readers on 240 KB of {unit!r} took over 60 s")
    assert done.returncode == 0, done.stderr
    assert float(done.stdout.strip()) < 1.5, (unit, done.stdout)


def test_empty_lines_keep_their_place_without_inline_header_scans(monkeypatch) -> None:
    from operon.agent import running_plan as rp

    header = Mock(wraps=rp._INLINE_HEADER)
    monkeypatch.setattr(rp, "_INLINE_HEADER", header)
    text = "before\x0b\x0cPLAN:\n[x] save\x0b\x0cafter"
    assert rp.strip_plan_block(text) == "before\n\n\nafter"
    assert all(call.args[0] for call in header.match.call_args_list)


def test_a_normal_plan_is_unchanged_by_the_gap_bound(monkeypatch) -> None:
    monkeypatch.setenv("OPERON_RUNNING_PLAN", "on")
    from operon.agent.running_plan import parse_plan_block, strip_plan_block

    text = "Click.  Save\n\nPLAN:\n[x]   a  b\n[>] c"
    plan = parse_plan_block(text)
    assert plan is not None and [s.text for s in plan.steps] == ["a  b", "c"]
    assert strip_plan_block(text) == "Click.  Save"


def test_text_without_the_word_plan_is_returned_as_it_was() -> None:
    from operon.agent.running_plan import saved_words

    text = "  [x] a\n\nANSWER: b  "
    assert saved_words(text) == text
