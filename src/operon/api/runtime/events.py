"""WebSocket events for a completed agent step.

Shared by the ``/step`` route and the background auto-run loop, so a run
streams the same step, HITL and completion events however it is driven.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from operon.agent.done_proof import step_outcome
from operon.agent.failure_cause import (
    append_run_end,
    cause_of_error,
    error_text,
    note_failure,
)
from operon.agent.loop import AgentLoop, RunStartFailed
from operon.agent.running_plan import saved_words
from operon.api import ws_stream as _ws_stream
from operon.core.paths import safe_run_dir
from operon.core.run_logging import run_scope_for_store
from operon.core.runtime import current_runtime
from operon.core.secret_text import intent_for_api, mask_for_api
from operon.models.common import (
    FailureCategory,
    RunFailureCause,
    RunResponse,
    RunStatus,
)
from operon.models.state import AgentState
from operon.store.background_writer import bg_writer

logger = logging.getLogger(__name__)

_TERMINAL = {RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELLED}


def _masked(value):
    """A saved text as a viewer may see it (KAN-420): through the one masker, and empty when a stored secret cannot be
    read. Called before a text is shortened. Anything that is not text stays as it was."""
    return mask_for_api(value) if isinstance(value, str) else value


def _masked_action(action: dict) -> dict:
    """``action`` with its free-text fields masked; the action type is one of Operon's own names."""
    return {key: value if key == "action_type" else _masked(value) for key, value in action.items()}


def _action_target(action: dict) -> tuple[str, str | None]:
    action_type = action.get("action_type", "")
    if action_type == "navigate":
        target = (action.get("url") or "").replace("https://", "").replace("http://", "").split("?")[0][:70]
        return target, None
    if action_type in ("type", "select"):
        return action.get("selector") or action.get("target_element_id") or "", action.get("text")
    if action_type in ("press_key", "hotkey"):
        return action.get("key") or "", None
    if action_type in ("launch_app", "tool"):
        return action.get("text") or "", None
    if action_type == "scroll":
        amount = action.get("scroll_amount", 0) or 0
        # A positive amount is up, or right when horizontal (as in step_feed).
        if action.get("horizontal"):
            return ("right" if amount > 0 else "left"), None
        return ("up" if amount > 0 else "down"), None
    return action.get("selector") or action.get("target_element_id") or "", None


def _perception_summary(perception: object) -> str | None:
    """One line on the screen the step saw, from the row's ``ScreenPerception``."""
    if not isinstance(perception, dict):
        return None
    page_hint = _masked(perception.get("page_hint", ""))
    elements = perception.get("visible_elements") or []
    focused_id = perception.get("focused_element_id")
    focused = next((e for e in elements if isinstance(e, dict) and focused_id and e.get("element_id") == focused_id), None)
    focused_text = _masked(str(focused.get("text") or focused.get("primary_name") or ""))[:40] if focused else ""
    parts: list[str] = []
    if page_hint:
        parts.append(page_hint)
    if focused_text:
        parts.append(f"focus: {focused_text}")
    elif elements:
        parts.append(f"{len(elements)} elements")
    return " . ".join(parts) if parts else None


def _shown(rationale):
    """A saved rationale, masked, without its PLAN block (whatever the flag is now: the run may have been saved with it on);
    anything that is not text (a stored None) as it was."""
    return saved_words(_masked(rationale)) if isinstance(rationale, str) else rationale


def _read_row(root_dir: str | Path, run_id: str, step: int) -> dict | None:
    """The last step row run.jsonl holds for ``step``, or None. The loop saves the decision, what ran and the
    perception there for every backend (KAN-468); no step file holds the decision under one name."""
    text = (safe_run_dir(root_dir, run_id) / "run.jsonl").read_text(encoding="utf-8", errors="replace")
    for line in reversed(text.split("\n")):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("record_type") is None and row.get("step_index") == step:
            return row
    return None


def _screenshot_size(row: dict | None) -> tuple[int, int] | None:
    """The size of the screenshot the model saw, or None when it cannot be read."""
    from operon.api.observer import artifact_path_for_request

    try:
        with Image.open(artifact_path_for_request(str((row or {})["before_artifact_path"]))) as image:
            return image.size
    except (KeyError, OSError, ValueError):
        return None


async def _saved_step(loop, response: RunResponse) -> tuple[dict | None, tuple[int, int] | None]:
    """The step's row and the size its coordinates refer to. A failed read costs the details, never the event."""
    try:
        await bg_writer.flush()  # the step's row may still be queued
        row = await asyncio.to_thread(_read_row, loop.run_store.root_dir, response.run_id, response.step_count)
        # The UI maps x/y onto its mirror by this size, so it must be the executor's real viewport
        # (BROWSER_WIDTH/HEIGHT or a constructor override). A desktop executor has none: its screenshot's size.
        size = getattr(loop.executor, "viewport_size", None) or await asyncio.to_thread(_screenshot_size, row)
        return row, size
    except Exception as exc:
        logger.warning("could not read what step %s of %s did: %s", response.step_count, response.run_id, exc)
        return None, None


def _build_step_event(response: RunResponse, row: dict | None, frame_size: tuple[int, int] | None = None) -> dict:
    """The step event of the saved ``row`` (KAN-454, KAN-468); a bare one with no row. Also publishes ``action_intent``
    for an action with a point on screen."""
    event: dict = {
        "type": "step",
        "run_id": response.run_id,
        "step": response.step_count,
        "status": response.status.value,
    }
    if row is None:
        return event
    if isinstance(executed := row.get("executed_action"), dict):
        event.update(step_outcome(executed))
    decision = row.get("policy_decision")
    if not isinstance(decision, dict) or not isinstance(decision.get("action"), dict):
        return event

    action = _masked_action(decision["action"])
    subgoal = _masked(decision.get("active_subgoal"))
    # KAN-388: a row saved with the running plan on may hold its PLAN block; the plan itself is shown by the observer.
    rationale = _shown(decision.get("rationale"))
    target, value = _action_target(action)
    event.update({
        "confidence": decision.get("confidence"),
        "subgoal": subgoal,
        "action_type": action.get("action_type"),
        "rule_name": decision.get("rule_name"),
        "rationale": rationale,
        "action_expected_change": _masked(decision.get("expected_change")),
        "action_target": target,
    })
    if value is not None:
        event["action_value"] = value

    saved_perception = row.get("perception")
    if perception := _perception_summary(saved_perception):
        event["perception"] = perception

    if action.get("x") is not None and action.get("y") is not None:
        # The row's point is on the whole virtual desktop; the client draws it on the one monitor it is shown.
        origin = saved_perception.get("monitor_origin") if isinstance(saved_perception, dict) else None
        left, top = origin or (0, 0)
        viewport_w, viewport_h = frame_size or (1920, 1080)
        _ws_stream.publish_event({
            "type": "action_intent",
            "action_type": action.get("action_type", "unknown"),
            "x": action["x"] - left,
            "y": action["y"] - top,
            "viewport_w": viewport_w,
            "viewport_h": viewport_h,
            "confidence": decision.get("confidence", 0.0),
            "rule_name": decision.get("rule_name"),
            "subgoal": subgoal,
            "rationale": rationale,
        })
    return event


def publish_run_completed(run_id: str, run_status: RunStatus) -> None:
    _ws_stream.publish_event({
        "type": "run_completed",
        "run_id": run_id,
        "status": run_status.value,
    })
    _ws_stream.run_ended(run_id)  # after the event: the screen may go to another run


@dataclass
class StepStart:
    """The run as one step call found it: pass ``note`` to ``AgentLoop.step_run`` as ``on_begin``."""

    steps: int = 0
    live: bool = False  # the run could still step, so a pause or ending after it is this call's to announce

    def note(self, record: AgentState) -> None:
        # Copied now: the step changes this same record.
        self.steps = record.step_count
        self.live = record.status in {RunStatus.PENDING, RunStatus.RUNNING}


async def publish_step_outcome(loop: AgentLoop, response: RunResponse, start: StepStart) -> None:
    """Publish the step event, plus HITL or completion events when the run paused or ended.

    ``start`` is the run before this step. A step that ended early (a perception failure, a stop, the step limit)
    leaves the count as it was: its event is bare, never the earlier step's action again. A call that found the run
    already paused or ended sends no pause or completion event. A cancelled run is never announced here: a step
    never cancels a run, the stop that did announces it (``tasks.stop_run``)."""
    saved = await _saved_step(loop, response) if response.step_count > start.steps else (None, None)
    step_event = _build_step_event(response, *saved)
    _ws_stream.publish_event(step_event)

    if start.live and response.status is RunStatus.WAITING_FOR_USER:
        hitl_state = await loop.run_store.get_run(response.run_id)
        _ws_stream.publish_event({
            "type": "hitl_required",
            "run_id": response.run_id,
            "message": _masked(hitl_state.hitl_message) if hitl_state else None,
            "confidence": step_event.get("confidence"),
            "threshold": _ws_stream.get_confidence_threshold(),
            "pending_action": step_event.get("action_type"),
            "subgoal": step_event.get("subgoal"),
            "rationale": step_event.get("rationale"),
        })

    if start.live and response.status in {RunStatus.SUCCEEDED, RunStatus.FAILED}:
        start.live = False  # a crash inside the call below must not announce it again
        publish_run_completed(response.run_id, response.status)


async def mark_run_failed(
    loop: AgentLoop, run_id: str, error: BaseException | None = None, *, start: StepStart | None = None,
) -> RunResponse | None:
    """Mark a run FAILED after an unhandled step error; None if it is already terminal or gone.

    KAN-676: ``start`` is the crashed step call's. A run that step itself ended (succeeded or failed) and then
    crashed before announcing is announced here; nothing about it is written again.

    KAN-175: records the cause (``api_error`` for a model API error, ``environment_error`` when the environment's own server failed,
    ``model_blocked`` for a provider block, else ``run_crashed``),
    the error text, and a ``run_end`` row in run.jsonl.
    """
    try:
        state = await loop.run_store.get_run(run_id)
        if state is None:
            return None
        if state.status in _TERMINAL:
            # A cancelled run is announced by the stop that cancelled it.
            if state.status is not RunStatus.CANCELLED and start is not None and start.live:
                publish_run_completed(run_id, state.status)
            return None
        detail = error_text(error) if error is not None else "The step crashed."
        try:
            # Labelling must never stop the run from being marked failed.
            note_failure(state, cause=cause_of_error(error) if error is not None else RunFailureCause.RUN_CRASHED,
                         detail=detail, error=error)
            append_run_end(
                loop._run_log_path(run_id),
                state,
                status=RunStatus.FAILED,
                category=FailureCategory.EXECUTION_ERROR,
                message=detail,
            )
        except Exception as exc:
            logger.warning("could not record the failure cause of %s: %s", run_id, exc)
        updated = await loop.run_store.set_status(run_id, RunStatus.FAILED)
    except Exception as exc:
        logger.warning("could not mark run %s failed: %s", run_id, exc)
        return None
    publish_run_completed(run_id, updated.status)
    return RunResponse(
        run_id=updated.run_id,
        status=updated.status,
        intent=intent_for_api(updated.intent),
        step_count=updated.step_count,
    )


async def fail_started_run(loop: AgentLoop, exc: RunStartFailed) -> str:
    """Mark a run whose start crashed after its record was saved FAILED with its cause (KAN-358).

    Returns the error text for the 500 answer."""
    return await fail_saved_run(loop, exc.run_id, exc.__cause__ or exc)


async def fail_saved_run(loop: AgentLoop, run_id: str, crash: BaseException) -> str:
    """Fail a saved run whose start crashed, and close what the start opened (KAN-358).

    The stop path cleans up (``_cleanup_completed_run``, ``finish_run``); so does this, or the
    run's browser context or recording would stay open (KAN-193). Cleanup never raises."""
    with run_scope_for_store(loop.run_store, run_id):  # KAN-257: the line explaining the failure lands in its operon.log
        logger.error("unhandled exception starting run %s: %s", run_id, crash, exc_info=crash)
    await mark_run_failed(loop, run_id, crash)
    current_runtime().finish_run(run_id)
    try:
        await loop._cleanup_completed_run(run_id)
    except Exception as cleanup_exc:
        logger.warning("cleanup after a failed start of %s failed: %s", run_id, cleanup_exc)
    return error_text(crash)
