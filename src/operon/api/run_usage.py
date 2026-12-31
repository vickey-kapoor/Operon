"""Run cost and token totals, summed from a run's per-step usage files.

Gated separately from the observer view in scripts/pr_gate.py (KAN-319).
"""

from __future__ import annotations

import json
import re
from pathlib import Path, PureWindowsPath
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


# What a step's own model calls save, by backend; a logged step's record holds the same usage.
_STEP_USAGE_FILES = (
    "combined_usage.json", "computer_use_usage.json", "model_usage.json", "perception_usage.json", "policy_usage.json",
    "verification_usage.json", "done_check_usage.json", "final_check_usage.json",
)


def usage_by_step(run_id: str, entries: list[Any] | None = None) -> dict[int | None, UsageAggregate]:
    """The run's model usage per step (KAN-576). Key None holds the calls that belong to no step."""
    root = _runs_root()
    run_dir = safe_run_dir(root, run_id)
    parts: dict[int | None, UsageAggregate] = {}

    def part(step: int | None) -> UsageAggregate:
        return parts.setdefault(step, UsageAggregate())

    def add(step: int | None, path: Path) -> None:
        usage = _usage_from_path(path)
        if usage is not None:
            _merge_usage(part(step), usage)

    logged_steps: set[int] = set()
    checked_steps: set[int] = set()  # steps whose own record holds their done check's usage
    for entry in load_entries(run_id) if entries is None else entries:
        if not isinstance(entry, (StepLog, PreStepFailureLog)):
            continue  # KAN-175: a run_end row carries no model usage
        logged_steps.add(entry.step_index)
        debug = entry.verification_debug if isinstance(entry, StepLog) else None
        if debug is not None and debug.usage is not None and debug.usage_artifact_path:
            # PureWindowsPath splits on both separators: the path may have been recorded on Windows.
            if PureWindowsPath(debug.usage_artifact_path).name == "done_check_usage.json":
                checked_steps.add(entry.step_index)
        for usage in _entry_usages(entry):
            _merge_usage(part(entry.step_index), usage)
    if not run_dir.exists():
        return parts
    # Runs saved by the removed one-time planner (KAN-568): its call belongs to no step.
    add(None, run_dir / "planner_usage.json")
    for step in sorted(run_dir.glob("step_*")):
        if step_missing_usage(step):
            part(_step_number(step)).steps_without_usage += 1
    for path in run_dir.glob("step_*/*_usage.json"):
        if _usage_from_path(path) is None:
            part(_step_number(path.parent)).unreadable_usage_files += 1
    # The intent check's call (KAN-407) sits in the gate stage, in no step log's debug fields,
    # and the planner model's calls (KAN-396) are in no step log either, nor is a lesson's (KAN-572).
    for pattern in (
        "step_*/intent_check_usage.json", "step_*/subtask_planner_*_usage.json", "step_*/lesson_usage.json"
    ):
        for path in run_dir.glob(pattern):
            add(_step_number(path.parent), path)
    for step_dir in run_dir.glob("step_*"):
        number = _step_number(step_dir)
        if number is None:
            continue
        if number not in logged_steps:
            # Not only the newest: a step stopped after its model turn gets no record, and a resume goes on
            # with the next one (KAN-650).
            for filename in _STEP_USAGE_FILES:
                add(number, step_dir / filename)
        elif number not in checked_steps:
            # A done check that was stopped, in a step that then did not check again, is in no record (KAN-646).
            add(number, step_dir / "done_check_usage.json")
    return parts


def total_usage(parts: dict[int | None, UsageAggregate]) -> UsageAggregate:
    aggregate = UsageAggregate()
    for part in parts.values():
        _merge_aggregate(aggregate, part)
    return aggregate


def summarize_run_usage(run_id: str) -> UsageAggregate:
    return total_usage(usage_by_step(run_id))


def known_cost(usage: UsageAggregate, places: int) -> float | None:
    """The cost, or None when a call's cost is missing: the sum would read as less than it was (KAN-177, KAN-597)."""
    if usage.steps_without_usage or usage.unreadable_usage_files or usage.lost_calls or usage.unpriced_calls:
        return None
    return round(usage.estimated_cost_usd, places)


def step_timing(
    run_id: str, parts: dict[int | None, UsageAggregate] | None = None, entries: list[Any] | None = None
) -> dict[int | None, dict[str, Any]]:
    """Seconds, cost, models and calls per step (KAN-576); key None is the calls of no step."""
    entries = load_entries(run_id) if entries is None else entries
    parts = usage_by_step(run_id, entries) if parts is None else parts
    spent: dict[int | None, list[float | None]] = {}
    for entry in entries:
        if isinstance(entry, StepLog):
            spent.setdefault(entry.step_index, []).append(_step_seconds(entry))
        elif isinstance(entry, PreStepFailureLog):
            spent.setdefault(entry.step_index, [])
    timing: dict[int | None, dict[str, Any]] = {}
    for step in set(spent) | set(parts):
        times = spent.get(step, [])
        known = [seconds for seconds in times if seconds is not None]
        usage = parts.get(step, UsageAggregate())
        timing[step] = {
            "seconds": round(sum(known), 3) if known and len(known) == len(times) else None,
            "cost_usd": known_cost(usage, 8),
            "models": sorted(usage.by_model),
            "calls": usage.request_count,
        }
    return timing


def load_entries(run_id: str) -> list[Any]:
    """The run.jsonl rows, or none when the run has no log."""
    try:
        return load_run_replay(run_id, root_dir=_runs_root())
    except FileNotFoundError:
        return []


def _step_number(step_dir: Path) -> int | None:
    match = re.fullmatch(r"step_(\d+)", step_dir.name)
    return int(match.group(1)) if match else None


def _step_seconds(entry: StepLog) -> float | None:
    if entry.step_latency_ms is not None:
        return entry.step_latency_ms / 1000
    if entry.started_at is not None and entry.finished_at is not None:
        return max(0.0, (entry.finished_at - entry.started_at).total_seconds())
    return None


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
        if usage.estimated_cost_usd is None:
            bucket.unpriced_calls += usage.request_count  # no known price is a gap, not $0 (KAN-597)
        else:
            bucket.estimated_cost_usd = round(bucket.estimated_cost_usd + usage.estimated_cost_usd, 8)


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
        into.unpriced_calls += src.unpriced_calls
