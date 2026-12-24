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


class SubtaskReport(StrictModel):
    """What the screen model said about one subtask of the planner model (KAN-396)."""

    subtask: str
    report: str


class SubtaskPlannerState(StrictModel):
    """The planner model's place in a run (KAN-396, OPERON_SUBTASK_PLANNER). The plan is ``running_plan``."""

    calls: int = Field(default=0, ge=0)
    failures: int = Field(default=0, ge=0)  # in a row
    # The planner is gone for good (too many failures or calls): the screen model has the whole task.
    solo: bool = False
    # The last answer: "" (none yet), "continue", "done" or "impossible", and why for "impossible".
    verdict: str = ""
    reason: str = ""
    subtask: str | None = None
    subtask_step: int = 0  # the step the subtask was given at
    reports: list[SubtaskReport] = Field(default_factory=list)
    decisions: list[str] = Field(default_factory=list)
