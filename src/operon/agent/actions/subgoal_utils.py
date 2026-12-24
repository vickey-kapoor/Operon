"""Subgoal length cap at the memory-schema boundary.

`MemoryRecord.subgoal` is capped at 200 characters. `truncate_subgoal` is the
defensive cut used right before a memory write.
"""

from __future__ import annotations

from operon.core.secret_text import mask_then_cut

# Mirrors MemoryRecord.subgoal's max_length=200.
SUBGOAL_MAX_CHARS = 200


def truncate_subgoal(value: str | None) -> str | None:
    """Defensive truncation at the schema boundary.

    Use right before passing a subgoal to a strict-validated model
    (e.g. MemoryRecord).
    """
    if value is None:
        return None
    if len(value) <= SUBGOAL_MAX_CHARS:
        return value
    return mask_then_cut(value, SUBGOAL_MAX_CHARS - 1) + "…"  # the cut is only saved (KAN-440)
