"""Local run replay loader and CLI for run.jsonl inspection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pydantic import ValidationError

from operon.agent.done_proof import step_outcome
from operon.core.paths import runs_dir, safe_run_dir
from operon.models.logs import (
    PreStepFailureLog,
    RunEndLog,
    RunLogEntry,
    RunStartLog,
    StepLog,
)


def _outcome_line(entry: StepLog) -> str:
    """How far the step's action got (KAN-454)."""
    outcome = step_outcome(entry.executed_action)
    ok, ran, total = outcome["action_ok"], outcome["actions_ran"], outcome["actions_total"]
    parts = ["waiting for the person" if ok is None else "ok" if ok else "failed"]
    if ok is not None and (total > 1 or ran != total):
        parts.append(f"ran {ran} of {total}")
    if outcome["stopped_before_typing"]:
        parts.append("stopped before typing")
    if outcome["failed_on"]:
        parts.append(f"failed on {outcome['failed_on']}")
    return f"  outcome: {' | '.join(parts)}"


def load_run_replay(run_id: str, root_dir: str | Path | None = None) -> list[RunLogEntry]:
    """Load all step logs for a run from the local JSONL file."""
    log_path = safe_run_dir(root_dir if root_dir is not None else runs_dir(), run_id) / "run.jsonl"
    if not log_path.exists():
        raise FileNotFoundError(f"Run log not found: {log_path}")

    entries: list[RunLogEntry] = []
    # not splitlines(): it also breaks a row at characters such as U+2028, which JSON keeps as they are
    for line in log_path.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            entries.append(_parse_run_log_entry(line))
    return entries


def render_run_replay(run_id: str, root_dir: str | Path | None = None) -> str:
    """Render a simple CLI-friendly replay summary for one run."""
    entries = load_run_replay(run_id, root_dir=root_dir)
    completed_steps = [entry for entry in entries if isinstance(entry, StepLog)]
    pre_step_failures = [entry for entry in entries if isinstance(entry, PreStepFailureLog)]
    run_ends = [entry for entry in entries if isinstance(entry, RunEndLog)]
    lines = [f"Run: {run_id}", f"Steps: {len(completed_steps)}"]
    if pre_step_failures:
        lines.append(f"Pre-step failures: {len(pre_step_failures)}")

    for entry in completed_steps:
        lines.extend(
            [
                "",
                f"Step {entry.step_index}: {entry.step_id}",
                f"  before: {entry.before_artifact_path}",
                f"  after: {entry.after_artifact_path or 'none'}",
                f"  perception_prompt: {(entry.perception_debug.prompt_artifact_path or 'none')}",
                f"  perception_raw: {(entry.perception_debug.raw_response_artifact_path or 'none')}",
                f"  perception_parsed: {(entry.perception_debug.parsed_artifact_path or 'none')}",
                f"  perception_retry_log: {(entry.perception_debug.retry_log_artifact_path or 'none')}",
                f"  perception_selector_trace: {(entry.perception_debug.selector_trace_artifact_path or 'none')}",
                f"  policy_prompt: {(entry.policy_debug.prompt_artifact_path or 'none')}",
                f"  policy_raw: {(entry.policy_debug.raw_response_artifact_path or 'none')}",
                f"  policy_decision: {(entry.policy_debug.parsed_artifact_path or 'none')}",
                f"  policy_selector_trace: {(entry.policy_debug.selector_trace_artifact_path or 'none')}",
                f"  action: {entry.executed_action.action.action_type.value}",
                _outcome_line(entry),
                f"  execution_trace: {(entry.executed_action.execution_trace_artifact_path or 'none')}",
                f"  progress_trace: {(entry.progress_trace_artifact_path or 'none')}",
                f"  progress_no_progress_streak: {(entry.progress_state.no_progress_streak if entry.progress_state is not None else 'none')}",
                f"  progress_loop_detected: {(entry.progress_state.loop_detected if entry.progress_state is not None else 'none')}",
                f"  verification: {entry.verification_result.status.value} | {entry.verification_result.reason}",
                f"  verification_stop_reason: {(entry.verification_result.stop_reason.value if entry.verification_result.stop_reason is not None else 'none')}",
                f"  recovery: {entry.recovery_decision.strategy.value} | {entry.recovery_decision.message}",
                f"  recovery_stop_reason: {(entry.recovery_decision.stop_reason.value if entry.recovery_decision.stop_reason is not None else 'none')}",
            ]
        )

        if entry.failure is not None:
            lines.append(
                f"  failure: {entry.failure.category.value} | stop_reason={(entry.failure.stop_reason.value if entry.failure.stop_reason is not None else 'none')}"
            )

    for pre_failure in pre_step_failures:
        lines.extend(
            [
                "",
                f"Pre-step failure {pre_failure.step_index}: {pre_failure.step_id}",
                f"  before: {pre_failure.before_artifact_path}",
                *(
                    [
                        f"  perception_prompt: {(debug.prompt_artifact_path or 'none')}",
                        f"  perception_raw: {(debug.raw_response_artifact_path or 'none')}",
                        f"  perception_parsed: {(debug.parsed_artifact_path or 'none')}",
                        f"  perception_retry_log: {(debug.retry_log_artifact_path or 'none')}",
                        f"  perception_selector_trace: {(debug.selector_trace_artifact_path or 'none')}",
                    ]
                    if (debug := pre_failure.perception_debug) is not None
                    else ["  perception: none (the backend failed before it reported its files)"]
                ),
                f"  failure_stage: {pre_failure.failure.stage.value}",
                f"  failure_category: {pre_failure.failure.category.value}",
                f"  failure_stop_reason: {(pre_failure.failure.stop_reason.value if pre_failure.failure.stop_reason is not None else 'none')}",
                f"  error: {pre_failure.error_message}",
            ]
        )

    for run_end in run_ends:
        cause = run_end.failure_cause.value if run_end.failure_cause is not None else "none"
        how = f" | {run_end.outcome}" if run_end.outcome and run_end.outcome != run_end.status.value else ""
        took = f" | {run_end.duration_s:.1f}s" if run_end.duration_s is not None else ""
        lines.extend(["", f"Run ended: {run_end.status.value}{how} | cause={cause}{took} | {run_end.message}"])

    return "\n".join(lines)


def _parse_run_log_entry(payload: str) -> RunLogEntry:
    record_type = _record_type(payload)
    if record_type == "run_end":
        return RunEndLog.model_validate_json(payload)
    if record_type == "run_start":
        return RunStartLog.model_validate_json(payload)
    if record_type == "pre_step_failure":
        return PreStepFailureLog.model_validate_json(payload)
    try:
        return StepLog.model_validate_json(payload)
    except ValidationError:
        return PreStepFailureLog.model_validate_json(payload)


def _record_type(payload: str) -> str | None:
    try:
        data = json.loads(payload)
    except ValueError:
        return None
    value = data.get("record_type") if isinstance(data, dict) else None
    return value if isinstance(value, str) else None


def main() -> None:
    """Replay one stored run to stdout."""
    parser = argparse.ArgumentParser(description="Inspect a local run replay from run.jsonl")
    parser.add_argument("run_id", help="Run identifier under runs/<run_id>/run.jsonl")
    parser.add_argument("--root-dir", default=None, help="Root directory containing run logs (default: OPERON_RUNS_ROOT)")
    args = parser.parse_args()
    print(render_run_replay(args.run_id, root_dir=args.root_dir))


if __name__ == "__main__":
    main()
