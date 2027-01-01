"""Helpers for the local real-time debug observer UI."""

from __future__ import annotations

import json
import os
from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

from operon.agent.done_proof import step_outcome
from operon.agent.failure_cause import note_failure
from operon.agent.loop_flag import loop_flag_text
from operon.api.legacy_rationale import said_summary, shown_rationale
from operon.api.plan_view import plan_field
from operon.api.run_export import (
    MANIFEST_NAME,
    artifact_is_withheld,
    clean_artifact_bytes,
    clean_entries,
    effective_secret_steps,
    manifest_bytes,
    run_holds_secret,
    screenshot_is_secret,
    stays_on_this_computer,
    without_file_digests,
)
from operon.api.run_outcome import done_fields
from operon.api.run_usage import (
    latest_step_dir,
    load_state_from_path,
    summarize_run_usage,
)
from operon.core.paths import (
    browser_artifacts_dir,
    desktop_artifacts_dir,
    runs_dir,
    safe_run_dir,
)
from operon.core.secret_text import clean_json_text, default_masker, mask_for_api
from operon.core.vault import SecretError
from operon.models.common import RunFailureCause, RunStatus, StopReason
from operon.models.logs import ModelDebugArtifacts, PreStepFailureLog, StepLog
from operon.models.progress import ProgressState
from operon.models.state import AgentState
from operon.models.usage import ModelUsage
from operon.store.approval_audit import read_events
from operon.store.cleanup import ENDED_STATUSES
from operon.store.masked import state_json
from operon.store.replay import load_run_replay
from operon.store.run_lifecycle import record_run_end


def runs_root() -> Path:
    """Return the root directory used for local run artifacts."""
    return runs_dir().resolve()


def browser_artifacts_root() -> Path:
    """Return the root directory used for browser session recordings."""
    return browser_artifacts_dir().resolve()


def list_runs(limit: int = 20) -> list[dict[str, Any]]:
    """Return recent runs ordered by state file timestamp."""
    root = runs_root()
    if not root.exists():
        return []

    runs: list[dict[str, Any]] = []
    for run_dir in sorted((path for path in root.iterdir() if path.is_dir()), key=lambda path: path.stat().st_mtime, reverse=True):
        try:
            checked_dir = safe_run_dir(root, run_dir.name)
        except ValueError:
            continue  # not a plain name, or a folder linked out of the root: skip it, do not fail the whole list
        state_path = checked_dir / "state.json"
        if not state_path.exists():
            continue
        try:
            state = load_state_from_path(state_path)
        except Exception:
            continue
        if state.run_id != run_dir.name:
            continue  # a state copied or hand-edited under another folder name
        runs.append(
            {
                "run_id": state.run_id,
                "intent": mask_for_api(state.intent),
                "status": state.status.value,
                **done_fields(state),
                "action_channels": dict(state.action_channels),
                "structure_problems": dict(state.structure_problems),
                **({"loop_flag": text} if (text := loop_flag_text(state.loop_flag)) else {}),
                **({"running_plan": plan} if (plan := plan_field(state)) else {}),
                "step_count": state.step_count,
                "stop_reason": state.stop_reason.value if state.stop_reason is not None else None,
                "failure_cause": state.failure_cause.value if state.failure_cause is not None else None,
                "updated_at": state_path.stat().st_mtime,
                "usage": summarize_run_usage(state.run_id).model_dump(mode="json"),
            }
        )
        if len(runs) >= limit:
            break
    return runs


def load_run_snapshot(run_id: str) -> dict[str, Any]:
    """Load one run plus current and historical step observer data."""
    root = runs_root()
    state_path = safe_run_dir(root, run_id) / "state.json"
    if not state_path.exists():
        raise FileNotFoundError(f"Run state not found: {state_path}")

    state = load_state_from_path(state_path)
    if state.run_id != run_id:
        # A state copied or hand-edited under another folder name is no run, as in the lists and get_run.
        raise FileNotFoundError(f"Run state not found: {state_path}")
    try:
        entries = load_run_replay(run_id, root_dir=root)
    except FileNotFoundError:
        entries = []
    run_dir = safe_run_dir(root, run_id)
    completed_steps = [entry for entry in entries if isinstance(entry, StepLog)]
    pre_step_failures = [entry for entry in entries if isinstance(entry, PreStepFailureLog)]
    steps = [_step_payload(entry) for entry in completed_steps]
    partial_current_step = _latest_partial_step_payload(run_dir)
    latest_completed_step = steps[-1] if steps else None
    partial_is_newer = partial_current_step is not None and (
        latest_completed_step is None or partial_current_step["step_index"] > latest_completed_step["step_index"]
    )
    current_step = (
        partial_current_step
        if partial_is_newer
        else (latest_completed_step or (_pre_step_payload(pre_step_failures[-1]) if pre_step_failures else None))
    )
    phase = _current_phase(state, current_step, pre_step_failures[-1] if pre_step_failures else None)
    event_log = _build_event_log(state, completed_steps, pre_step_failures, partial_current_step)
    approval_audit = read_events(run_dir / "approval_audit.jsonl")
    if partial_current_step is not None and partial_is_newer:
        steps.append(partial_current_step)
        steps.sort(key=lambda item: item["step_index"])
    snapshot = {
        "run": {
            "run_id": state.run_id,
            "intent": state.intent,
            "status": state.status.value,
            **done_fields(state),
            "action_channels": dict(state.action_channels),
            "structure_problems": dict(state.structure_problems),
            **({"loop_flag": text} if (text := loop_flag_text(state.loop_flag)) else {}),
            **({"running_plan": plan} if (plan := plan_field(state)) else {}),
            "step_count": state.step_count,
            "headless": state.headless,
            "stop_reason": state.stop_reason.value if state.stop_reason is not None else None,
            "failure_cause": state.failure_cause.value if state.failure_cause is not None else None,
            "failure_detail": state.failure_detail,
            "current_subgoal": state.current_subgoal,
            "current_task_id": state.benchmark or "ad_hoc_run",
            "current_phase": phase,
            "session_video_path": _session_video_path(state),
        },
        "usage": summarize_run_usage(run_id).model_dump(mode="json"),
        "progress_state": state.progress_state.model_dump(mode="json"),
        "current_step": current_step,
        "steps": steps,
        "pre_step_failures": [_pre_step_payload(entry) for entry in pre_step_failures],
        "event_log": event_log,
        "approval_audit": approval_audit,
    }
    return _public_snapshot(snapshot, run_dir)


_STEP_PARTS = ("steps", "pre_step_failures", "event_log", "approval_audit")


# The run fields that hold no free text: ids, enums, counters and flags. An allow-list, so a field added to the
# snapshot later is withheld here until someone decides it is safe (KAN-409).
_SAFE_RUN_KEYS = (
    "run_id", "status", "outcome", "done_checked", "action_channels", "structure_problems", "step_count",
    "headless", "stop_reason", "failure_cause", "current_phase",
)


def _withheld_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    """The snapshot when a stored secret cannot be read, so no text can be checked: only the structural run
    fields and the usage numbers stay, every free text, step part and recording path is left out."""
    run = snapshot["run"]
    return {
        "run": {**{key: run.get(key) for key in _SAFE_RUN_KEYS}, "session_video_path": None},
        "usage": snapshot["usage"],
        "progress_state": ProgressState().model_dump(mode="json"),
        "current_step": None,
        **{key: [] for key in _STEP_PARTS},
    }


def _public_snapshot(snapshot: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    """The snapshot as the export would share it (KAN-409): every text through the one masker, and the
    image paths of a secret step left out (``run_export``'s rule). Fails closed: an unreadable stored
    secret withholds the step parts, and steps whose secret status cannot be told show no images."""
    try:
        secret: set[int] | None = effective_secret_steps(run_dir)
    except (OSError, SecretError):
        secret = None
    if run_holds_secret(run_dir):
        snapshot["run"]["session_video_path"] = None  # the export drops the recording of such a run

    def hide(step_index: Any, is_before: bool) -> bool:
        return secret is None or not isinstance(step_index, int) or screenshot_is_secret(step_index, is_before, secret)

    def hide_images(step: dict[str, Any] | None) -> None:
        if not step:
            return
        index = step.get("step_index")
        for key, is_before in (("before_artifact_path", True), ("after_artifact_path", False)):
            if step.get(key) and hide(index, is_before):
                step[key] = None

    for step in (*snapshot["steps"], *snapshot["pre_step_failures"]):
        hide_images(step)
    hide_images(snapshot["current_step"])
    for event in snapshot["event_log"]:
        if event.get("event") == "screenshot_captured" and hide(event.get("step_index"), True):
            event["detail"] = None
    try:
        needles = default_masker().needles()
    except SecretError:
        return _withheld_snapshot(snapshot)
    # Mask after parsing the JSON, so a secret with quotes or non-ASCII characters is found however it is escaped.
    cleaned: dict[str, Any] = json.loads(clean_json_text(json.dumps(snapshot, default=str), needles))
    return cleaned


def _run_judging(artifact_path: Path) -> tuple[Path, Path] | None:
    """``(run folder, path inside it)`` of the run whose rules judge ``artifact_path``, or None when no run does."""
    root = os.path.realpath(runs_root())
    resolved = os.path.realpath(artifact_path)
    prefix = root.rstrip(os.sep) + os.sep
    if not resolved.startswith(prefix):
        # The browser artifact folder holds ``<run_id>/session_video/...``: judge it by that run's own folder.
        browser_prefix = os.path.realpath(browser_artifacts_root()).rstrip(os.sep) + os.sep
        if not resolved.startswith(browser_prefix):
            return None  # the desktop artifact folder holds no run.jsonl to judge by
        parts = Path(resolved[len(browser_prefix):]).parts
        if len(parts) < 2:
            return None
        return Path(prefix) / parts[0], Path(*parts[1:])
    relative = Path(resolved[len(prefix):])
    if len(relative.parts) < 2:
        return None
    return Path(prefix) / relative.parts[0], Path(*relative.parts[1:])


def artifact_is_secret(artifact_path: Path) -> bool:
    """True when ``artifact_path`` is a file of a run that the cleaned export would drop for a secret (KAN-409)."""
    judged = _run_judging(artifact_path)
    return judged is not None and artifact_is_withheld(*judged)


def cleaned_artifact(artifact_path: Path) -> bytes | None:
    """The bytes of a text or other non-image, non-media artifact as the cleaned export would hold it (KAN-422):
    masked, or None to refuse it (a binary the export drops in a run with a secret, or a secret that cannot be read)."""
    judged = _run_judging(artifact_path)
    return clean_artifact_bytes(None if judged is None else judged[0], artifact_path)

def artifact_path_for_request(path_value: str) -> Path:
    """Resolve and validate an artifact path for local observer access."""
    allowed_roots = [
        os.path.realpath(root) for root in (runs_root(), browser_artifacts_root(), desktop_artifacts_dir())
    ]
    resolved = os.path.realpath(os.path.join(os.getcwd(), path_value))  # an absolute value wins the join
    if resolved in allowed_roots:
        # A root itself is a folder, never an artifact: not found, as before.
        raise FileNotFoundError(f"Artifact not found: {resolved}")
    # A plain startswith check in an if, not inside any(): the form CodeQL reads as a path guard. The trailing
    # separator is stripped first, so a filesystem root still gives one separator.
    prefix = next((r.rstrip(os.sep) + os.sep for r in allowed_roots if resolved.startswith(r.rstrip(os.sep) + os.sep)), "")
    if not prefix or not resolved.startswith(prefix):
        raise ValueError("Artifact path is outside the allowed artifact roots")
    if not os.path.isfile(resolved):
        # A directory (or nothing) is not an artifact to serve.
        raise FileNotFoundError(f"Artifact not found: {resolved}")
    return Path(resolved)


def build_run_bundle(run_id: str, *, raw: bool = False) -> bytes:
    """Package a run's artifacts into an in-memory zip bundle.

    The default is cleaned (KAN-103): secrets are masked, risky screenshots and recordings are
    dropped, and ``export_manifest.json`` lists what was dropped. ``raw=True`` zips everything except the
    owner file (KAN-558).
    """
    while True:
        status, bundle = _zip_run(run_id, raw=raw)
        # KAN-643: a run that ended while its files were read is zipped again, so an ending state never
        # comes without the last step. The saved ending is written after the step's rows; a run ends once.
        if status in ENDED_STATUSES:
            return bundle
        if load_state_from_path(safe_run_dir(runs_root(), run_id) / "state.json").status not in ENDED_STATUSES:
            return bundle


def _zip_run(run_id: str, *, raw: bool) -> tuple[RunStatus, bytes]:
    """One pass over the run's files: the status the run had before them, and the zip."""
    run_dir = safe_run_dir(runs_root(), run_id)
    if not run_dir.exists():
        raise FileNotFoundError(f"Run not found: {run_id}")
    state = load_state_from_path(run_dir / "state.json")  # a missing state is a FileNotFoundError, as before
    if state.run_id != run_id:
        # A state copied or hand-edited under another folder name is no run, as in the lists and get_run.
        raise FileNotFoundError(f"Run not found: {run_id}")

    # (name in the zip, file, path inside the run folder or None for a file from elsewhere). Names use "/" on every
    # OS, so the manifest lists the same names as the zip (KAN-103; Windows CI caught backslashes)
    entries: list[tuple[str, Path, Path | None]] = []
    for path in run_dir.rglob("*"):
        if path.is_file() and not path.is_symlink():
            relative = path.relative_to(run_dir)
            entries.append(((Path("runs") / run_id / relative).as_posix(), path, relative))

    session_video = _session_video_path(state)
    if session_video:
        try:
            video_path = artifact_path_for_request(session_video)
        except (FileNotFoundError, ValueError):
            video_path = None
        if video_path is not None:
            entries.append(((Path("browser-artifacts") / run_id / video_path.parent.name / video_path.name).as_posix(), video_path, None))

    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as bundle:
        if raw:
            for arcname, source, inside in entries:
                if stays_on_this_computer(inside):
                    continue
                if inside == Path("state.json"):
                    bundle.writestr(arcname, without_file_digests(source, source.read_bytes()))
                else:
                    bundle.write(source, arcname=arcname)
        else:
            kept, dropped = clean_entries(run_dir, entries)
            for arcname, data in kept:
                bundle.writestr(arcname, data)
            bundle.writestr(MANIFEST_NAME, manifest_bytes(dropped, run_dir))

    return state.status, buffer.getvalue()


def saved_as_running(run_id: str) -> bool:
    """Whether the run's state.json says it is running. False for a missing or refused folder or file."""
    try:
        state_path = safe_run_dir(runs_root(), run_id) / "state.json"
    except FileNotFoundError:
        return False
    if not state_path.exists():
        return False
    state = load_state_from_path(state_path)
    return state.run_id == run_id and state.status is RunStatus.RUNNING


def reconcile_orphaned_browser_run(run_id: str, *, has_live_session: bool) -> AgentState | None:
    """Mark stale running browser runs as failed when no live session remains."""
    try:
        state_path = safe_run_dir(runs_root(), run_id) / "state.json"
    except FileNotFoundError:
        return None  # a refused run folder: nothing to reconcile, the snapshot then answers 404
    if not state_path.exists():
        return None
    state = load_state_from_path(state_path)
    if state.run_id != run_id:
        return None  # a state copied under another folder name is no run: never rewrite it (the snapshot answers 404)
    if state.status is not RunStatus.RUNNING:
        return state
    if has_live_session or not _looks_like_browser_run(state):
        return state
    state.status = RunStatus.FAILED
    if state.stop_reason is None:
        state.stop_reason = StopReason.EXECUTION_NO_PROGRESS
    note_failure(state, cause=RunFailureCause.INTERRUPTED, detail="the run's browser session is gone (server restarted or browser closed)")
    record_run_end(state_path.parent / "run.jsonl", state, "interrupted", status=RunStatus.FAILED, critical=True)  # KAN-257
    state_path.write_text(state_json(state, indent=2), encoding="utf-8")
    return state


def _session_video_path(state) -> str | None:
    for artifact_path in reversed(state.artifact_paths):
        lowered = artifact_path.lower()
        if "session_video" in lowered and lowered.endswith((".webm", ".mp4")):
            return artifact_path
    return None


def _looks_like_browser_run(state: AgentState) -> bool:
    if state.start_url:
        return True
    intent = state.intent.lower()
    return any(token in intent for token in ("chrome", "browser", "website", "http", "www."))


def _step_payload(entry: StepLog) -> dict[str, Any]:
    before_dimensions = _image_dimensions(entry.before_artifact_path)
    perception_diagnostics = _load_json(_perception_debug(entry).diagnostics_artifact_path)
    return {
        "step_id": entry.step_id,
        "step_index": entry.step_index,
        "before_artifact_path": entry.before_artifact_path,
        "after_artifact_path": entry.after_artifact_path,
        "before_dimensions": before_dimensions,
        "page_hint": entry.perception.page_hint.value,
        "perception": {
            "summary": said_summary(entry.perception.summary),
            "focused_element_id": entry.perception.focused_element_id,
            "confidence": entry.perception.confidence,
            "usage": _usage_dump(_perception_debug(entry).usage),
            "metrics": _perception_metrics(entry),
            "elements": [element.model_dump(mode="json") for element in entry.perception.visible_elements],
            "retry_log": _read_text(_perception_debug(entry).retry_log_artifact_path),
            "diagnostics": perception_diagnostics,
        },
        "selector": {
            "intent": None,
            "candidate_count": None,
            "top_candidates": [],
            "selected_candidate": None,
            "score_margin": None,
            "recovery_attempted": False,
            "recovery_strategy_used": None,
            "final_decision": None,
            "failure_reason": None,
            "trace": _selector_trace_payload(entry.policy_debug.selector_trace_artifact_path),
        },
        "execution": {
            "action": entry.executed_action.action.model_dump(mode="json"),
            "detail": entry.executed_action.detail,
            "failure_category": entry.executed_action.failure_category.value if entry.executed_action.failure_category is not None else None,
            "trace": _load_json(entry.executed_action.execution_trace_artifact_path),
            # KAN-454: ``action`` is what was asked for; this is how far it got.
            **step_outcome(entry.executed_action),
        },
        "verification": entry.verification_result.model_dump(mode="json"),
        "usage": {
            "perception": _usage_dump(_perception_debug(entry).usage),
            "policy": entry.policy_debug.usage.model_dump(mode="json") if entry.policy_debug.usage is not None else None,
            "verification": entry.verification_debug.usage.model_dump(mode="json") if entry.verification_debug is not None and entry.verification_debug.usage is not None else None,
        },
        "recovery": entry.recovery_decision.model_dump(mode="json"),
        "plan": {
            "rationale": shown_rationale(entry.policy_decision.rationale),
            "confidence": entry.policy_decision.confidence,
            "active_subgoal": entry.policy_decision.active_subgoal,
            "rule_name": entry.policy_decision.rule_name,
            "proposed_action": entry.policy_decision.action.model_dump(mode="json"),
            "usage": entry.policy_debug.usage.model_dump(mode="json") if entry.policy_debug.usage is not None else None,
        },
        "progress": {
            "state": entry.progress_state.model_dump(mode="json") if entry.progress_state is not None else None,
            "trace": _load_json(entry.progress_trace_artifact_path),
        },
        "failure": entry.failure.model_dump(mode="json") if entry.failure is not None else None,
        "is_partial": False,
    }


def _pre_step_payload(entry: PreStepFailureLog) -> dict[str, Any]:
    diagnostics = _load_json(_perception_debug(entry).diagnostics_artifact_path) or {}
    parsed_perception = _saved_perception(_load_json(_perception_debug(entry).parsed_artifact_path)) or {}
    visible_elements = parsed_perception.get("visible_elements", [])
    return {
        "step_id": entry.step_id,
        "step_index": entry.step_index,
        "before_artifact_path": entry.before_artifact_path,
        "before_dimensions": _image_dimensions(entry.before_artifact_path),
        "phase": entry.failure.stage.value,
        "error_message": entry.error_message,
        "failure": entry.failure.model_dump(mode="json"),
        "perception_retry_log": _read_text(_perception_debug(entry).retry_log_artifact_path),
        "perception": {
            "summary": said_summary(diagnostics.get("summary") or parsed_perception.get("summary")),
            "focused_element_id": diagnostics.get("normalized_raw_perception_summary", {}).get("focused_element_id")
            if isinstance(diagnostics.get("normalized_raw_perception_summary"), dict)
            else parsed_perception.get("focused_element_id"),
            "confidence": parsed_perception.get("confidence"),
            "usage": _usage_dump(_perception_debug(entry).usage),
            "metrics": _pre_step_perception_metrics(diagnostics),
            "elements": visible_elements,
            "retry_log": _read_text(_perception_debug(entry).retry_log_artifact_path),
            "diagnostics": diagnostics or None,
        },
        "selector": {"trace": None},
        "execution": {"trace": None},
        "progress": {"state": None, "trace": None},
        "is_partial": False,
    }


def _latest_partial_step_payload(run_dir: Path) -> dict[str, Any] | None:
    step_dir = latest_step_dir(run_dir)
    if step_dir is None:
        return None
    return _partial_step_payload(step_dir)


def _partial_step_payload(step_dir: Path) -> dict[str, Any] | None:
    step_index = int(step_dir.name.split("_", 1)[1])
    before_artifact_path = _existing_path(step_dir / "before.png")
    if before_artifact_path is None:
        return None

    perception = _partial_perception_payload(step_dir, before_artifact_path)
    selector_trace = _selector_trace_payload(_existing_path(step_dir / "selector_trace.json"))
    execution_trace = _load_json(_existing_path(step_dir / "execution_trace.json"))
    progress_trace_path = _existing_path(step_dir / "progress_trace.json")
    progress_trace = _load_json(progress_trace_path)
    return {
        "step_id": f"step_{step_index}",
        "step_index": step_index,
        "before_artifact_path": before_artifact_path,
        "after_artifact_path": _existing_path(step_dir / "after.png"),
        "before_dimensions": _image_dimensions(before_artifact_path),
        "page_hint": (perception or {}).get("metrics", {}).get("page_hint"),
        "phase": _partial_step_phase(step_dir),
        "perception": perception,
        "selector": {
            "intent": None,
            "candidate_count": None,
            "top_candidates": [],
            "selected_candidate": None,
            "score_margin": None,
            "recovery_attempted": False,
            "recovery_strategy_used": None,
            "final_decision": None,
            "failure_reason": None,
            "trace": selector_trace,
        },
        "execution": _partial_execution_payload(execution_trace, _saved_action(step_dir)),
        "verification": None,
        "recovery": None,
        "plan": None,
        "progress": {
            "state": None,
            "trace": progress_trace,
        },
        "failure": None,
        "is_partial": True,
    }


# What a step's model call saves, by backend (KAN-478): the Gemini and Claude backends, then the model adapter and
# OpenAI backends. No backend writes the last name of each today; runs saved by older versions hold it.
_PROMPT_FILES = ("computer_use_prompt.txt", "model_prompt.json", "perception_prompt.txt")
_PARSED_FILES = ("computer_use_parsed.json", "model_parsed.json", "perception_parsed.json")
_USAGE_FILES = ("computer_use_usage.json", "model_usage.json", "perception_usage.json")


def _first_existing(step_dir: Path, names: tuple[str, ...]) -> str | None:
    return next((path for name in names if (path := _existing_path(step_dir / name)) is not None), None)


def _saved_perception(parsed: Any) -> dict[str, Any] | None:
    """What the model saw, from any backend's parsed file; None when the file says nothing about it (a withheld one).

    Gemini and Claude save it under ``perception``. The model adapter and OpenAI save only the decision, so its words
    (or else the calls it made) are the summary. Older runs saved the perception as the whole file."""
    if not isinstance(parsed, dict):
        return None
    if isinstance(perception := parsed.get("perception"), dict):
        return perception
    if isinstance(decision := parsed.get("decision"), dict):
        words = decision.get("words_only") or shown_rationale(decision.get("rationale") or "")
        return {"summary": words or decision.get("active_subgoal")}
    return parsed if "summary" in parsed or "visible_elements" in parsed else None


def _partial_perception_payload(step_dir: Path, before_artifact_path: str) -> dict[str, Any] | None:
    parsed_perception = _saved_perception(_load_json(_first_existing(step_dir, _PARSED_FILES)))
    diagnostics = _load_json(_existing_path(step_dir / "perception_diagnostics.json"))
    retry_log = _read_text(_existing_path(step_dir / "perception_retry_log.txt"))
    usage = _load_json(_first_existing(step_dir, _USAGE_FILES))
    if parsed_perception is None and diagnostics is None and retry_log is None:
        return None

    if parsed_perception is not None:
        elements = parsed_perception.get("visible_elements", [])
        summary = said_summary(parsed_perception.get("summary"))
        focused_element_id = parsed_perception.get("focused_element_id")
        confidence = parsed_perception.get("confidence")
        metrics = _perception_metrics_from_elements(elements, parsed_perception.get("page_hint"), retry_log)
    else:
        elements = []
        summary = said_summary(diagnostics.get("summary")) if isinstance(diagnostics, dict) else ""
        focused_element_id = None
        confidence = None
        metrics = _pre_step_perception_metrics(diagnostics or {})

    if isinstance(diagnostics, dict):
        metrics = {**metrics, **{k: v for k, v in _pre_step_perception_metrics(diagnostics).items() if v is not None}}

    return {
        "summary": summary,
        "focused_element_id": focused_element_id,
        "confidence": confidence,
        "usage": usage,
        "metrics": metrics,
        "elements": elements,
        "retry_log": retry_log,
        "diagnostics": diagnostics,
        "capture_artifact_path": before_artifact_path,
    }


def _saved_action(step_dir: Path) -> dict[str, Any] | None:
    """The action a backend saved before it ran; None for an older run's file, which holds no decision."""
    parsed = _load_json(_first_existing(step_dir, _PARSED_FILES))
    decision = parsed.get("decision") if isinstance(parsed, dict) else None
    return decision.get("action") if isinstance(decision, dict) else None


def _partial_execution_payload(execution_trace: Any, saved_action: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(execution_trace, dict):
        return {"action": None, "detail": None, "failure_category": None, "trace": execution_trace}
    return {
        # The trace names no action and calls its failure ``final_failure_category`` (KAN-478); older ones did not.
        "action": execution_trace.get("action") or saved_action,
        "detail": execution_trace.get("final_outcome"),
        "failure_category": execution_trace.get("final_failure_category") or execution_trace.get("failure_category"),
        "trace": execution_trace,
    }


def _perception_metrics(entry: StepLog) -> dict[str, Any]:
    elements = entry.perception.visible_elements
    retry_log = _read_text(_perception_debug(entry).retry_log_artifact_path) or ""
    return _perception_metrics_from_elements(
        [element.model_dump(mode="json") for element in elements],
        entry.perception.page_hint.value,
        retry_log,
    )


def _perception_metrics_from_elements(elements: list[dict[str, Any]], page_hint: Any, retry_log: str | None) -> dict[str, Any]:
    total = len(elements)
    unlabeled = sum(1 for element in elements if bool(element.get("is_unlabeled")))
    usable = sum(1 for element in elements if bool(element.get("usable_for_targeting")))
    interactive = sum(
        1
        for element in elements
        if bool(element.get("is_interactable")) and element.get("element_type") in {"input", "button", "link"}
    )
    text_count = sum(1 for element in elements if element.get("element_type") == "text")
    labeled_interactive_count = sum(
        1
        for element in elements
        if bool(element.get("is_interactable"))
        and element.get("element_type") in {"input", "button", "link"}
        and not bool(element.get("is_unlabeled"))
    )
    return {
        "total_elements": total,
        "labeled_elements": total - unlabeled,
        "unlabeled_elements": unlabeled,
        "usable_elements": usable,
        "interactive_count": interactive,
        "text_count": text_count,
        "labeled_interactive_count": labeled_interactive_count,
        "unlabeled_interactive_count": max(interactive - labeled_interactive_count, 0),
        "page_hint": page_hint,
        "perception_retry_occurred": "attempt=" in (retry_log or ""),
        "salvage_mode_triggered": "salvage_mode=true" in (retry_log or ""),
    }


def _pre_step_perception_metrics(diagnostics: dict[str, Any]) -> dict[str, Any]:
    quality_metrics = diagnostics.get("quality_metrics", {}) if isinstance(diagnostics, dict) else {}
    salvage_result = diagnostics.get("salvage_result", {}) if isinstance(diagnostics, dict) else {}
    salvage_metrics = salvage_result.get("quality_metrics", {}) if isinstance(salvage_result, dict) else {}
    active_metrics = salvage_metrics or quality_metrics
    return {
        "total_elements": active_metrics.get("total_elements"),
        "labeled_elements": active_metrics.get("labeled_elements"),
        "unlabeled_elements": active_metrics.get("unlabeled_elements"),
        "usable_elements": active_metrics.get("usable_count"),
        "interactive_count": active_metrics.get("interactive_count"),
        "text_count": active_metrics.get("text_count"),
        "labeled_interactive_count": active_metrics.get("labeled_interactive_count"),
        "unlabeled_interactive_count": active_metrics.get("unlabeled_interactive_count"),
        "candidate_count": active_metrics.get("candidate_count"),
        "page_hint": diagnostics.get("page_hint"),
        "perception_retry_occurred": bool(diagnostics.get("quality_gate_reason")),
        "salvage_mode_triggered": bool(diagnostics.get("salvage_attempted")),
        "quality_gate_failure_reason": diagnostics.get("salvage_reason") or diagnostics.get("quality_gate_reason"),
        "raw_response_artifact_path": diagnostics.get("raw_response_artifact_path"),
        "final_decision": diagnostics.get("final_decision"),
    }


def _selector_trace_payload(path_value: str | None) -> dict[str, Any] | None:
    payload = _load_json(path_value)
    if payload is None:
        return None
    traces = payload if isinstance(payload, list) else [payload]
    if not traces:
        return None
    current = traces[-1]
    top_candidates = current.get("top_candidates", [])
    return {
        "intent": current.get("intent"),
        "candidate_count": current.get("candidate_count"),
        "top_candidates": top_candidates[:3],
        "selected_candidate": current.get("selected_element_id"),
        "score_margin": current.get("score_margin"),
        "recovery_attempted": current.get("recovery_attempted", False),
        "recovery_strategy_used": current.get("recovery_strategy_used"),
        "final_decision": current.get("final_decision"),
        "failure_reason": current.get("rejection_reason") or current.get("initial_failure_reason"),
    }


def _build_event_log(
    state,
    completed_steps: list[StepLog],
    pre_step_failures: list[PreStepFailureLog],
    partial_current_step: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = [
        {"step_index": 0, "event": "run_started", "detail": state.intent},
    ]
    for entry in completed_steps:
        _variance_str = f" | variance={entry.visual_variance:.1f}" if entry.visual_variance is not None else ""
        _action_detail = entry.policy_decision.action.action_type.value + _variance_str
        events.extend(
            [
                {"step_index": entry.step_index, "event": "screenshot_captured", "detail": entry.before_artifact_path},
                {"step_index": entry.step_index, "event": "perception_requested", "detail": said_summary(entry.perception.summary)},
                {"step_index": entry.step_index, "event": entry.decision_source or "action_decided", "detail": _action_detail},
            ]
        )
        retry_log = _read_text(_perception_debug(entry).retry_log_artifact_path) or ""
        if retry_log:
            for line in retry_log.splitlines():
                if line.strip():
                    events.append({"step_index": entry.step_index, "event": "perception_retry", "detail": line})
        if entry.policy_debug.selector_trace_artifact_path:
            events.append({"step_index": entry.step_index, "event": "selector_trace_written", "detail": entry.policy_debug.selector_trace_artifact_path})
        selector = _selector_trace_payload(entry.policy_debug.selector_trace_artifact_path)
        if selector and selector["recovery_attempted"]:
            events.append(
                {
                    "step_index": entry.step_index,
                    "event": "selector_recovery_used" if selector["final_decision"] == "success" else "selector_recovery_failed",
                    "detail": selector["recovery_strategy_used"],
                }
            )
        if entry.executed_action.execution_trace is not None and entry.executed_action.execution_trace.retry_attempted:
            events.append(
                {
                    "step_index": entry.step_index,
                    "event": "execution_retry",
                    "detail": entry.executed_action.execution_trace.retry_reason.value if entry.executed_action.execution_trace.retry_reason is not None else "unknown",
                }
            )
        progress_trace = _load_json(entry.progress_trace_artifact_path) or {}
        if progress_trace.get("blocked_as_redundant"):
            events.append(
                {
                    "step_index": entry.step_index,
                    "event": "progress_blocked_action",
                    "detail": progress_trace.get("redundancy_reason"),
                }
            )
    for failure in pre_step_failures:
        events.append({"step_index": failure.step_index, "event": "screenshot_captured", "detail": failure.before_artifact_path})
        events.append({"step_index": failure.step_index, "event": "perception_requested", "detail": failure.error_message})
        retry_log = _read_text(_perception_debug(failure).retry_log_artifact_path) or ""
        if retry_log:
            for line in retry_log.splitlines():
                if line.strip():
                    events.append({"step_index": failure.step_index, "event": "perception_retry", "detail": line})
        # A step that failed before it ran: a step event, not the run's end, so no run outcome here.
        events.append({"step_index": failure.step_index, "event": "run_aborted", "detail": failure.error_message})
    if partial_current_step is not None:
        events.extend(_partial_step_events(partial_current_step))
    if state.status.value == "succeeded":
        detail = state.stop_reason.value if state.stop_reason else "succeeded"
        done = done_fields(state)
        if done["done_checked"] is False:
            # KAN-237: nothing checked the model's "done", so say so on the event too.
            detail = f"{done['outcome']} ({detail})"
        events.append({"step_index": state.step_count, "event": "run_succeeded", "detail": detail, "outcome": done["outcome"]})
    elif state.status.value == "failed":
        events.append({"step_index": state.step_count, "event": "run_aborted", "detail": state.stop_reason.value if state.stop_reason else "failed", "outcome": done_fields(state)["outcome"]})
    return sorted(events, key=lambda item: item["step_index"])


def _current_phase(state, current_step: dict[str, Any] | None, pre_step_failure: PreStepFailureLog | None) -> str:
    if state.status.value in {"succeeded", "failed"}:
        if pre_step_failure is not None:
            return pre_step_failure.failure.stage.value
        if current_step and current_step.get("is_partial"):
            return current_step.get("phase") or "capture"
        if current_step and current_step.get("recovery"):
            recovery = current_step["recovery"]
            if recovery.get("strategy") == "stop":
                return "recover"
        return "complete"
    if state.step_count == 0:
        return (current_step.get("phase") if current_step is not None else None) or "capture"
    if current_step and current_step.get("is_partial"):
        return current_step.get("phase") or "capture"
    return "recover" if current_step is not None else "capture"




def _artifact_file(path_value: str | None) -> Path | None:
    """A file a run's log names, only if it sits inside the artifact roots (KAN-410).

    run.jsonl is data: a copied, shared or edited run folder can name any path, and the observer turns what it reads
    into a page. So a path outside the roots the observer serves files from is treated as missing.
    """
    if not path_value:
        return None
    try:
        return artifact_path_for_request(path_value)
    except (FileNotFoundError, ValueError):
        return None


def _read_text(path_value: str | None) -> str | None:
    path = _artifact_file(path_value)
    if path is None:
        return None
    return path.read_text(encoding="utf-8")


# A pre-step failure whose backend failed before it reported its files logs no perception_debug.
_NO_PERCEPTION_DEBUG = ModelDebugArtifacts.model_construct(
    prompt_artifact_path=None, raw_response_artifact_path=None, parsed_artifact_path=None
)


def _usage_dump(usage: ModelUsage | None) -> dict[str, Any] | None:
    return usage.model_dump(mode="json") if usage is not None else None


def _perception_debug(entry: StepLog | PreStepFailureLog) -> ModelDebugArtifacts:
    return entry.perception_debug or _NO_PERCEPTION_DEBUG


def _load_json(path_value: str | None) -> Any:
    path = _artifact_file(path_value)
    if path is None:
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _existing_path(path: Path) -> str | None:
    return str(path) if path.exists() else None


def _partial_step_phase(step_dir: Path) -> str:
    if (step_dir / "progress_trace.json").exists():
        return "recover"
    if (step_dir / "execution_trace.json").exists():
        return "verify"
    if any((step_dir / name).exists() for name in ("computer_use_parsed.json", "model_parsed.json", "selector_trace.json")):
        return "execute"  # one model call sees and decides, so its saved answer means the action is next (KAN-478)
    if (step_dir / "policy_decision.json").exists():
        return "choose"
    if (step_dir / "perception_parsed.json").exists() or (step_dir / "perception_diagnostics.json").exists():
        return "choose"
    if (step_dir / "perception_raw.txt").exists() or _first_existing(step_dir, _PROMPT_FILES) is not None:
        return "perceive"
    if (step_dir / "before.png").exists():
        return "capture"
    return "capture"


def _partial_step_events(step: dict[str, Any]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    step_index = step["step_index"]
    if step.get("before_artifact_path"):
        events.append({"step_index": step_index, "event": "screenshot_captured", "detail": step["before_artifact_path"]})
    perception = step.get("perception") or {}
    if perception:
        events.append({"step_index": step_index, "event": "perception_requested", "detail": said_summary(perception.get("summary")) or "perception available"})
        retry_log = perception.get("retry_log") or ""
        for line in retry_log.splitlines():
            if line.strip():
                events.append({"step_index": step_index, "event": "perception_retry", "detail": line})
    selector = (step.get("selector") or {}).get("trace")
    if selector is not None:
        events.append({"step_index": step_index, "event": "selector_trace_written", "detail": f"step_{step_index}/selector_trace.json"})
        if selector.get("recovery_attempted"):
            events.append(
                {
                    "step_index": step_index,
                    "event": "selector_recovery_used" if selector.get("final_decision") == "success" else "selector_recovery_failed",
                    "detail": selector.get("recovery_strategy_used"),
                }
            )
    execution = step.get("execution") or {}
    trace = execution.get("trace") if isinstance(execution, dict) else None
    if trace is not None and trace.get("retry_attempted"):
        events.append({"step_index": step_index, "event": "execution_retry", "detail": trace.get("retry_reason") or "unknown"})
    progress = (step.get("progress") or {}).get("trace")
    if isinstance(progress, dict) and progress.get("blocked_as_redundant"):
        events.append({"step_index": step_index, "event": "progress_blocked_action", "detail": progress.get("redundancy_reason")})
    return events


def _image_dimensions(path_value: str | None) -> dict[str, int] | None:
    path = _artifact_file(path_value)
    if path is None:
        return None
    try:
        from PIL import Image

        with Image.open(path) as image:
            return {"width": image.width, "height": image.height}
    except Exception:
        return None
