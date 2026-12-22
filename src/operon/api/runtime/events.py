"""WebSocket events for a completed agent step.

Shared by the ``/step`` route and the background auto-run loop, so a run
streams the same step, HITL and completion events however it is driven.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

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


def _read_perception_summary(perception_path: Path) -> str | None:
    if not perception_path.exists():
        return None
    try:
        perception = json.loads(perception_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(perception, dict):
        return None
    if isinstance(perception.get("perception"), dict):
        perception = perception["perception"]  # {"perception": ..., "decision": ...}
    page_hint = _masked(perception.get("page_hint", ""))
    # ScreenPerception's keys (visible_elements, focused_element_id), or the older
    # elements / focused_element shape.
    elements = perception.get("visible_elements") or perception.get("elements") or []
    element_count = len(elements)
    focused = perception.get("focused_element")
    if not isinstance(focused, dict):
        focused_id = perception.get("focused_element_id")
        focused = next((e for e in elements if isinstance(e, dict) and focused_id and e.get("element_id") == focused_id), None)
    focused_text = _masked(str(focused.get("text") or focused.get("primary_name") or ""))[:40] if focused else ""
    parts: list[str] = []
    if page_hint:
        parts.append(page_hint)
    if focused_text:
        parts.append(f"focus: {focused_text}")
    elif element_count:
        parts.append(f"{element_count} elements")
    return " . ".join(parts) if parts else None


def _shown(rationale):
    """A saved rationale, masked, without its PLAN block (whatever the flag is now: the run may have been saved with it on);
    anything that is not text (a stored None) as it was."""
    return saved_words(_masked(rationale)) if isinstance(rationale, str) else rationale


def _read_executed(root_dir: str | Path, run_id: str, step: int) -> dict | None:
    """The ``executed_action`` of the last step row run.jsonl holds for ``step``, or None."""
    text = (safe_run_dir(root_dir, run_id) / "run.jsonl").read_text(encoding="utf-8", errors="replace")
    for line in reversed(text.split("\n")):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict) or row.get("record_type") is not None or row.get("step_index") != step:
            continue
        executed = row.get("executed_action")
        return executed if isinstance(executed, dict) else None
    return None


async def _saved_executed(loop, response: RunResponse) -> dict | None:
    """What the step's executor reported (KAN-454). A failed read costs the outcome, never the event."""
    try:
        await bg_writer.flush()  # the step's row may still be queued
        return await asyncio.to_thread(_read_executed, loop.run_store.root_dir, response.run_id, response.step_count)
    except Exception as exc:
        logger.warning("could not read what step %s of %s did: %s", response.step_count, response.run_id, exc)
        return None


def _build_step_event(loop, response: RunResponse, executed: dict | None = None) -> dict:
    event: dict = {
        "type": "step",
        "run_id": response.run_id,
        "step": response.step_count,
        "status": response.status.value,
    }
    if executed is not None:
        # KAN-454: how far the step got, from its log row, so it is sent with or without a policy file.
        event.update(step_outcome(executed))
    policy_path = (
        Path(loop.run_store.root_dir)
        / response.run_id
        / f"step_{response.step_count}"
        / "policy_decision.json"
    )
    if not policy_path.exists():
        return event
    try:
        policy_decision = json.loads(policy_path.read_text(encoding="utf-8"))
    except Exception:
        return event

    action = _masked_action(policy_decision.get("action", {}))
    subgoal = _masked(policy_decision.get("active_subgoal"))
    target, value = _action_target(action)
    event.update({
        "confidence": policy_decision.get("confidence"),
        "subgoal": subgoal,
        "action_type": action.get("action_type"),
        "rule_name": policy_decision.get("rule_name"),
        # KAN-388: the file is the backend's own saved reply; with the running plan on, the PLAN block stays off the
        # ws step, action_intent and hitl_required events (the plan itself is shown by the observer).
        "rationale": _shown(policy_decision.get("rationale")),
        "action_expected_change": _masked(policy_decision.get("expected_change")),
        "action_target": target,
    })
    if value is not None:
        event["action_value"] = value

    # Each backend saves its parsed perception under its own name.
    perception = next(
        (
            summary
            for name in ("perception_parsed.json", "computer_use_parsed.json", "combined_parsed.json")
            if (summary := _read_perception_summary(policy_path.parent / name)) is not None
        ),
        None,
    )
    if perception:
        event["perception"] = perception

    if action.get("x") is not None and action.get("y") is not None:
        # The UI maps x/y onto its mirror by this size, so it must be the executor's
        # real viewport (BROWSER_WIDTH/HEIGHT or a constructor override), not a constant.
        viewport_w, viewport_h = getattr(loop.executor, "viewport_size", (1920, 1080))
        _ws_stream.publish_event({
            "type": "action_intent",
            "action_type": action.get("action_type", "unknown"),
            "x": action["x"],
            "y": action["y"],
            "viewport_w": viewport_w,
            "viewport_h": viewport_h,
            "confidence": policy_decision.get("confidence", 0.0),
            "rule_name": policy_decision.get("rule_name"),
            "subgoal": subgoal,
            "rationale": _shown(policy_decision.get("rationale", "")),
        })
    return event


def publish_run_completed(run_id: str, run_status: RunStatus) -> None:
    _ws_stream.set_active_run(None)
    _ws_stream.publish_event({
        "type": "run_completed",
        "run_id": run_id,
        "status": run_status.value,
    })


async def publish_step_outcome(loop: AgentLoop, response: RunResponse) -> None:
    """Publish the step event, plus HITL or completion events when the run paused or ended."""
    step_event = _build_step_event(loop, response, await _saved_executed(loop, response))
    _ws_stream.publish_event(step_event)

    if response.status is RunStatus.WAITING_FOR_USER:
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

    if response.status in _TERMINAL:
        publish_run_completed(response.run_id, response.status)


async def mark_run_failed(loop: AgentLoop, run_id: str, error: BaseException | None = None) -> RunResponse | None:
    """Mark a run FAILED after an unhandled step error; None if it is already terminal or gone.

    KAN-175: records the cause (``api_error`` for a model API error, ``environment_error`` when the environment's own server failed,
    ``model_blocked`` for a provider block, else ``run_crashed``),
    the error text, and a ``run_end`` row in run.jsonl.
    """
    try:
        state = await loop.run_store.get_run(run_id)
        if state is None or state.status in _TERMINAL:
            return None
        detail = error_text(error) if error is not None else "The step crashed."
        try:
            # Labelling must never stop the run from being marked failed.
            note_failure(state, cause=cause_of_error(error) if error is not None else RunFailureCause.RUN_CRASHED, detail=detail)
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
