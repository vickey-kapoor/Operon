"""One way to show a run's running plan (KAN-388) in every view (front door report and status, observer)."""

from __future__ import annotations

from typing import Any

from operon.core.secret_text import clean_text, default_masker


def plan_field(record) -> dict[str, Any] | None:
    """The model's running plan for a view: its own words, with secrets masked, or None."""
    plan = getattr(record, "running_plan", None)
    if plan is None:
        return None
    needles = default_masker().needles(strict=False)
    return {
        "steps": [{"text": clean_text(s.text, needles), "status": s.status} for s in plan.steps],
        "answer": clean_text(plan.answer, needles) if plan.answer else None,
    }


def with_plan_answer(said: str | None, plan_answer: str | None) -> str | None:
    """The model's words plus the plan's ANSWER line, once (KAN-388): the report's last message and the
    Run room's stop answer share this rule. None when there is no answer to add or the words hold it."""
    if not plan_answer or plan_answer in (said or ""):
        return None
    return f"{said} {plan_answer}" if said else plan_answer
