"""A fingerprint of the instruction texts the model is sent, saved with each run (KAN-578).

It tells runs with the same prompts from runs with changed ones. The rule: hash all wording that tells the model
how to act (system prompts, templates, tool declarations, helper prompts, feature instructions and notes,
headings); leave out reports of what happened (action outcomes, errors, pause, resume and control hints, change
notes). Nothing about one run goes in (task, step, hints, screenshot), so two runs with the same code and settings
get the same value: a note that holds run data is built here with fixed placeholders. New wording of that kind
joins ``helper_texts`` or a backend's ``prompt_texts``.
"""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace
from typing import Any

from operon.core.settings import get_settings


def tool_text(declarations: Any) -> str:
    """Tool or function declarations as one order-stable text."""
    return json.dumps(declarations, sort_keys=True, ensure_ascii=False)


def helper_texts() -> dict[str, str]:
    """The wording every backend can be sent beside its own: the prompts of the other model calls (planners, checks,
    zoom) and the feature notes, flags on or off (the task-file notes are empty with their setting off)."""
    # Imported here: the backends import this module, and some of these modules import the backends.
    from operon.agent import (
        done_check,
        done_proof,
        follow_up,
        hitl,
        intent_check,
        lessons,
        loop_flag,
        planner,
        running_plan,
        short_context,
        subtask_planner,
        task_files,
    )
    from operon.agent.actions import zoom
    from operon.agent.perception.expect_check import EXPECT_INSTRUCTION
    from operon.agent.perception.smart_capture import LABEL as SMART_CAPTURE_LABEL
    from operon.clients.gemini import _VERTEX_SYSTEM_INSTRUCTION
    from operon.core import vault
    from operon.models.plan import PlanStep, RunningPlan, SubtaskReport

    plan = RunningPlan(steps=[PlanStep(text="{step}", status="now")])
    given = SimpleNamespace(task_files=["{file}"], work_folder=None)
    folder = SimpleNamespace(task_files=[], work_folder="{folder}")
    findings = [
        done_proof.DoneFinding(kind, "{detail}") for kind in ("admitted_gap", "unlogged_action", "step_failed")
    ]
    subtask_request = subtask_planner.build_prompt(
        "{task}", plan=plan, reports=[SubtaskReport(subtask="{subtask}", report="{report}")], progress="{progress}",
        instructions=["{instruction}"], decisions=["{decision}"], why="{why}", step=1, max_steps=1, files_given=True,
    )
    subtask_request_empty = subtask_planner.build_prompt(
        "{task}", plan=None, reports=[], progress="", instructions=None, decisions=[], why="{why}", step=1,
        max_steps=1,
    )
    texts = {
        "helper.plan": planner.PLAN_PROMPT,
        "helper.subtask_planner": subtask_planner.SUBTASK_PLANNER_PROMPT,
        "helper.done_check": done_check.DONE_CHECK_PROMPT,
        "helper.intent_check": intent_check.INTENT_CHECK_PROMPT,
        "helper.hitl_context": hitl._CONTEXT_PROMPT,
        "helper.zoom": zoom.ZOOM_PROMPT,
        "helper.expect": EXPECT_INSTRUCTION,
        "helper.intent_later": intent_check._later_block(["{instruction}"]),
        "helper.lesson": lessons.LESSON_PROMPT,
        "note.lessons": lessons.LESSONS_PREFACE,
        "helper.subtask_request": subtask_request,
        "helper.subtask_request_empty": subtask_request_empty,
        "note.subtask": subtask_planner.subtask_note("{subtask}"),
        "note.subtask_done": subtask_planner.done_note(),
        "note.subtask_impossible": subtask_planner.impossible_note("{reason}") + subtask_planner.impossible_note(""),
        "note.subtask_solo": subtask_planner.solo_note(plan),
        "note.smart_capture": SMART_CAPTURE_LABEL,
        "note.task_files": task_files.task_files_note(given) + task_files.task_files_note(folder),
        "note.given": task_files.given_line(given) + task_files.given_line(folder),
        "note.earlier_task": follow_up.earlier_task_note(SimpleNamespace(earlier_task="{record}")),
        "note.earlier_requests": follow_up.earlier_requests_line(SimpleNamespace(earlier_requests=["{request}"])),
        "note.plan_reminder": running_plan.plan_reminder(plan),
        "note.secrets": vault.secrets_hint(["{name}"]),
        "note.plan_hint": planner.plan_hint(["{step}"]),
        "note.loop": loop_flag.loop_note(1, "{pattern}") + loop_flag.loop_note(2, "{pattern}"),
        "note.done_rejected": done_check.rejection_note("{reason}") + done_check.rejection_note(""),
        "note.unproven_done": done_proof.unproven_note(findings),
        "note.done_steps": done_proof.steps_hint({1: True}, 2) + done_proof.steps_hint({}, 1),
        "note.person_heading": short_context.NOTES_HEADING,
        "note.kept_advice": short_context.kept_advice([("{note}", "")]),
        "note.condensed": short_context.render_summary([], [short_context.PersonNote("{words}")]),
    }
    if get_settings().use_vertex:
        texts["helper.vertex_system"] = _VERTEX_SYSTEM_INSTRUCTION
    return texts


def prompt_fingerprint(backend: Any) -> str | None:
    """16 hex characters over the backend's and the helpers' texts; None when the backend reports none."""
    own = backend.prompt_texts()
    if not own:
        return None
    canonical = json.dumps({**helper_texts(), **own}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8", errors="replace")).hexdigest()[:16]
