"""One way to show a run's running plan (KAN-388) in every view (front door report and status, observer)."""

from __future__ import annotations

from typing import Any

from operon.agent.running_plan import MAX_ANSWER_CHARS, MAX_LINE_CHARS, clip_plan_text
from operon.core.answer_text import safe_to_unmark
from operon.core.secret_text import clean_text, default_masker
from operon.core.vault import SecretError


def _shown(text: str, needles: Any, limit: int) -> str:
    """Mask the whole plan line, then shorten it for the view."""
    return clip_plan_text(clean_text(text, needles), limit)


def plan_field(record) -> dict[str, Any] | None:
    """The model's running plan for a view: its own words, with secrets masked, or None."""
    plan = getattr(record, "running_plan", None)
    if plan is None:
        return None
    try:
        needles = default_masker().needles()
    except SecretError:
        # An unreadable stored secret: withhold every text, as the run log and the step feed do (KAN-376).
        return {"steps": [{"text": "", "status": s.status} for s in plan.steps], "answer": None}
    return {
        "steps": [{"text": _shown(s.text, needles, MAX_LINE_CHARS), "status": s.status} for s in plan.steps],
        "answer": safe_to_unmark(_shown(safe_to_unmark(plan.answer), needles, MAX_ANSWER_CHARS)) if plan.answer else None,
    }
