"""Run cost and token totals, summed from a run's per-step usage files.

Gated separately from the observer view in scripts/pr_gate.py (KAN-319).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from operon.api.run_outcome import done_fields
from operon.core.paths import runs_dir, safe_run_dir
from operon.core.secret_text import mask_for_api
from operon.models.logs import PreStepFailureLog, StepLog
from operon.models.state import AgentState
from operon.models.usage import ModelUsage, UsageAggregate, step_missing_usage
from operon.store.replay import load_run_replay


def _runs_root() -> Path:
    return runs_dir().resolve()


# These two stay here, not in run_outcome.py: summarize_run_usage and usage_dashboard read cost through them.
def load_state_from_path(path: Path) -> AgentState:
    return AgentState.model_validate_json(path.read_text(encoding="utf-8"))


def latest_step_dir(run_dir: Path) -> Path | None:
    candidates: list[tuple[int, Path]] = []
    for child in run_dir.iterdir():
        if not child.is_dir():
            continue
        match = re.fullmatch(r"step_(\d+)", child.name)
        if match is None:
            continue
        candidates.append((int(match.group(1)), child))
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def summarize_run_usage(run_id: str) -> UsageAggregate:
    root = _runs_root()
    run_dir = safe_run_dir(root, run_id)
    aggregate = UsageAggregate()
    try:
        entries = load_run_replay(run_id, root_dir=root)
    except FileNotFoundError:
        entries = []
    latest_logged_step_index = 0
    for entry in entries:
        if not isinstance(entry, (StepLog, PreStepFailureLog)):
            continue  # KAN-175: a run_end row carries no model usage
        latest_logged_step_index = max(latest_logged_step_index, entry.step_index)
        for usage in _entry_usages(entry):
            _merge_usage(aggregate, usage)
    # The one-shot planner's call belongs to no step (KAN-112).
    planner_usage = _usage_from_path(run_dir / "planner_usage.json") if run_dir.exists() else None
    if planner_usage is not None:
        _merge_usage(aggregate, planner_usage)
    if run_dir.exists():
        for step in sorted(run_dir.glob("step_*")):
            if step_missing_usage(step):
                aggregate.steps_without_usage += 1
        for path in run_dir.glob("step_*/*_usage.json"):
            if _usage_from_path(path) is None:
                aggregate.unreadable_usage_files += 1
        # The intent check's call (KAN-407) sits in the gate stage, in no step log's debug fields.
        for path in run_dir.glob("step_*/intent_check_usage.json"):
            check_usage = _usage_from_path(path)
            if check_usage is not None:
                _merge_usage(aggregate, check_usage)
        # The planner model's calls (KAN-396) are in no step log either.
        for path in run_dir.glob("step_*/subtask_planner_*_usage.json"):
            planner_call_usage = _usage_from_path(path)
            if planner_call_usage is not None:
                _merge_usage(aggregate, planner_call_usage)
    step_dir = latest_step_dir(run_dir) if run_dir.exists() else None
    if step_dir is not None:
        step_index = int(step_dir.name.split("_", 1)[1])
        if step_index <= latest_logged_step_index:
            return aggregate
        for filename in ("combined_usage.json", "computer_use_usage.json", "model_usage.json", "perception_usage.json", "policy_usage.json", "verification_usage.json", "final_check_usage.json"):
            step_usage = _usage_from_path(step_dir / filename)
            if step_usage is not None:
                _merge_usage(aggregate, step_usage)
    return aggregate


def usage_dashboard(limit: int = 50) -> dict[str, Any]:
    root = _runs_root()
    overall = UsageAggregate()
    runs: list[dict[str, Any]] = []
    if not root.exists():
        return {"summary": overall.model_dump(mode="json"), "runs": runs}
    candidates = sorted((path for path in root.iterdir() if path.is_dir()), key=lambda path: path.stat().st_mtime, reverse=True)
    for run_dir in candidates[:limit]:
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
        usage = summarize_run_usage(state.run_id)
        _merge_aggregate(overall, usage)
        runs.append(
            {
                "run_id": state.run_id,
                "intent": mask_for_api(state.intent),
                "status": state.status.value,
                **done_fields(state),
                "step_count": state.step_count,
                "updated_at": state_path.stat().st_mtime,
                "usage": usage.model_dump(mode="json"),
            }
        )
    return {"summary": overall.model_dump(mode="json"), "runs": runs}


def _entry_usages(entry: StepLog | PreStepFailureLog) -> list[ModelUsage]:
    usages: list[ModelUsage] = []
    seen_keys: set[str] = set()
    entry_debug = entry.perception_debug
    if entry_debug is not None and entry_debug.usage is not None:
        key = entry_debug.usage_artifact_path or f"{entry_debug.usage.provider}:{entry_debug.usage.model}:{entry_debug.usage.request_kind}:{entry_debug.usage.total_tokens}"
        seen_keys.add(key)
        usages.append(entry_debug.usage)
    if isinstance(entry, StepLog):
        for debug in [entry.policy_debug, entry.verification_debug]:
            if debug is None or debug.usage is None:
                continue
            key = debug.usage_artifact_path or f"{debug.usage.provider}:{debug.usage.model}:{debug.usage.request_kind}:{debug.usage.total_tokens}"
            if key not in seen_keys:
                seen_keys.add(key)
                usages.append(debug.usage)
    return usages


def _usage_from_path(path: Path) -> ModelUsage | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    try:
        return ModelUsage.model_validate(payload)
    except Exception:
        return None


def _add_tracked(first: int | None, second: int | None) -> int | None:
    """The sum of the counts that were tracked; None when neither was (KAN-543)."""
    return first if second is None else second if first is None else first + second


def _merge_usage(aggregate: UsageAggregate, usage: ModelUsage) -> None:
    for bucket in (aggregate, aggregate.by_model.setdefault(usage.model, UsageAggregate())):
        bucket.request_count += usage.request_count
        bucket.lost_calls = _add_tracked(bucket.lost_calls, usage.lost_calls)
        bucket.input_tokens += usage.input_tokens or 0
        bucket.output_tokens += usage.output_tokens or 0
        bucket.total_tokens += usage.total_tokens or 0
        bucket.cache_creation_input_tokens += usage.cache_creation_input_tokens or 0
        bucket.cache_read_input_tokens += usage.cache_read_input_tokens or 0
        bucket.estimated_cost_usd = round(bucket.estimated_cost_usd + (usage.estimated_cost_usd or 0.0), 8)


def _merge_aggregate(target: UsageAggregate, source: UsageAggregate) -> None:
    pairs = [(target, source)] + [
        (target.by_model.setdefault(model, UsageAggregate()), bucket) for model, bucket in source.by_model.items()
    ]
    for into, src in pairs:
        into.request_count += src.request_count
        into.lost_calls = _add_tracked(into.lost_calls, src.lost_calls)
        into.input_tokens += src.input_tokens
        into.output_tokens += src.output_tokens
        into.total_tokens += src.total_tokens
        into.cache_creation_input_tokens += src.cache_creation_input_tokens
        into.cache_read_input_tokens += src.cache_read_input_tokens
        into.estimated_cost_usd = round(into.estimated_cost_usd + src.estimated_cost_usd, 8)
        into.steps_without_usage += src.steps_without_usage
        into.unreadable_usage_files += src.unreadable_usage_files
