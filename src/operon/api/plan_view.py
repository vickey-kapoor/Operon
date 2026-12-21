"""One way to show a run's running plan (KAN-388) in every view (front door report and status, observer)."""

from __future__ import annotations

from typing import Any

from operon.agent.running_plan import MAX_ANSWER_CHARS, MAX_LINE_CHARS, clip_plan_text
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
        "answer": _shown(plan.answer, needles, MAX_ANSWER_CHARS) if plan.answer else None,
    }


def with_plan_answer(said: str | None, plan_answer: str | None) -> str | None:
    """The model's words plus the plan's ANSWER line, once (KAN-388): the report's last message and the
    Run room's stop answer share this rule. None when there is no answer to add or the words hold it."""
    if not plan_answer or plan_answer in (said or ""):
        return None
    return f"{said} {plan_answer}" if said else plan_answer
