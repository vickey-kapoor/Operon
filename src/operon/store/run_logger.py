"""Helpers for writing per-run JSONL step logs."""

from __future__ import annotations

from pathlib import Path

from operon.core.run_logging import append_lock
from operon.models.logs import RunLogEntry
from operon.store.background_writer import bg_writer
from operon.store.masked import run_row_json


def append_step_log(log_path: str | Path, entry: RunLogEntry) -> None:
    """Append one run-log entry to a JSONL file (non-blocking)."""
    path = Path(log_path)
    bg_writer.append(path, run_row_json(entry) + "\n")


def append_step_log_critical(log_path: str | Path, entry: RunLogEntry) -> None:
    """Append a critical log entry synchronously with immediate flush.

    Use for terminal_failure and perception_low_quality signals so external
    watchers see the entry in <1s without waiting for the thread pool.
    """
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = run_row_json(entry) + "\n"
    with append_lock, path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
