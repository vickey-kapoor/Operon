"""The model's running plan as saved data (KAN-388, OPERON_RUNNING_PLAN)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from operon.models.common import StrictModel

PlanStatus = Literal["done", "now", "todo"]


class PlanStep(StrictModel):
    text: str
    status: PlanStatus = "todo"


class RunningPlan(StrictModel):
    steps: list[PlanStep] = Field(default_factory=list)
    answer: str | None = None
