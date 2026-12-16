"""One place that words and records how a batch stopped (KAN-344).

Every executor that runs a BATCH (browser, Windows and Linux desktop, tool runner, OSWorld, remote
guest) builds its failure through ``batch_failure_fields`` and a dialog stop through
``batch_stop_fields``. The human text and the typed fields come out of the same call, so the done
check (``agent/done_proof.py``) reads the fields and the wording lives here only.
"""

from __future__ import annotations

from typing import Any

from operon.models.execution import ExecutedAction


def _is_batch(child: Any) -> bool:
    return getattr(getattr(child, "action_type", None), "value", None) == "batch"


def batch_blocked_fields(child: Any, reason: str, index: int) -> dict[str, Any]:
    """The detail and batch fields of a batch whose child number ``index`` was refused before it ran."""
    return {
        "detail": f"Batch stopped before {child.action_type.value}: {reason}",
        "batch_failed_index": index,
    }


def batch_failure_fields(child: Any, result: ExecutedAction, index: int) -> dict[str, Any]:
    """The detail and batch fields of a batch that failed on its child number ``index``.

    ``child`` is the failed child action, ``result`` what it returned. Pass the dict as keyword
    arguments to ``ExecutedAction``.
    """
    detail = f"Batch failed on {child.action_type.value}: {result.detail}"
    inner: list[int] | None = None
    if _is_batch(child) and result.batch_failed_index is not None:
        detail += f"; inner batch failed at {result.batch_failed_index}"
        inner = [*(result.inner_failed_indexes or []), result.batch_failed_index]
    return {
        "detail": detail,
        "batch_failed_index": index,
        "inner_failed_indexes": inner,
        "typed_prefix_chars": result.typed_prefix_chars,
        "stopped_before_typing": result.stopped_before_typing,
    }


def batch_stop_fields(child: Any, result: ExecutedAction, index: int, completed: list[str]) -> dict[str, Any]:
    """The detail and batch fields of a batch a page dialog stopped after its child number ``index``.

    The batch itself succeeded so far: the person's answer replays from ``index``.
    """
    child_detail = result.detail if isinstance(result.detail, str) else ""
    before_typing = result.stopped_before_typing is True or "stopped before typing" in child_detail.lower()
    detail = f"Batch stopped after {child.action_type.value}: the page asked a question"
    if before_typing:
        detail += f"; {child_detail}"
    stopped: list[int] | None = None
    if _is_batch(child) and result.batch_failed_index is not None:
        # A nested batch stops at its own child. The typed field keeps every deeper index, then
        # this one. The text leaves the deeper marks out when the child detail already holds them
        # (it says the type never started), so the legacy text reader sees each mark once.
        deeper = list(result.inner_stopped_indexes or [])
        stopped = [*deeper, result.batch_failed_index]
        shown = [result.batch_failed_index] if before_typing else stopped
        detail += "".join(f"; inner batch stopped at {mark}" for mark in shown)
    detail += f" ({', '.join(completed)})"
    return {
        "detail": detail,
        "batch_failed_index": index,
        "inner_stopped_indexes": stopped,
        "stopped_before_typing": True if before_typing else None,
    }
