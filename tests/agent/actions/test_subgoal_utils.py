"""Length cap for the subgoal helper used at the memory-schema boundary."""

from __future__ import annotations

from operon.agent.actions.subgoal_utils import SUBGOAL_MAX_CHARS, truncate_subgoal


def test_truncate_subgoal_passes_short_strings_through():
    assert truncate_subgoal("short subgoal") == "short subgoal"


def test_truncate_subgoal_passes_none_through():
    assert truncate_subgoal(None) is None


def test_truncate_subgoal_truncates_at_max_chars():
    long = "x" * 500
    out = truncate_subgoal(long)
    assert len(out) <= SUBGOAL_MAX_CHARS
    assert out.endswith("…")


def test_truncate_subgoal_passes_at_exactly_max_chars():
    """Boundary: at exactly max chars, leave alone — no ellipsis added."""
    exact = "x" * SUBGOAL_MAX_CHARS
    assert truncate_subgoal(exact) == exact
