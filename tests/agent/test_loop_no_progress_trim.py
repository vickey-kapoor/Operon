"""The loop no longer merges unused no-progress traces after execute."""

from __future__ import annotations

import inspect
from pathlib import Path

from operon.agent.loop import AgentLoop
from operon.models.execution import ExecutionAttemptTrace


def test_agent_loop_has_no_no_progress_merge_wrapper() -> None:
    assert not hasattr(AgentLoop, "_apply_no_progress_detection")


def test_loop_source_does_not_call_apply_no_progress_detection() -> None:
    source = Path(inspect.getfile(AgentLoop)).read_text(encoding="utf-8")
    assert "apply_no_progress_detection" not in source
    assert "_apply_no_progress_detection" not in source


def test_old_execution_traces_still_load_no_progress_detected() -> None:
    attempt = ExecutionAttemptTrace(
        attempt_index=1,
        revalidation_result="ok",
        verification_result="ok",
        no_progress_detected=True,
    )
    assert attempt.no_progress_detected is True
    loaded = ExecutionAttemptTrace.model_validate(
        {
            "attempt_index": 1,
            "revalidation_result": "ok",
            "verification_result": "ok",
            "no_progress_detected": True,
        }
    )
    assert loaded.no_progress_detected is True
