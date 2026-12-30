"""Read run.jsonl without the lifecycle rows (KAN-257): a run_start row first and a run_end last."""

from __future__ import annotations

import json
from pathlib import Path

LIFECYCLE_ROWS = frozenset({"run_start", "run_end"})


def step_rows(path: Path) -> list[dict]:
    """The rows of a run.jsonl that are steps (or pre-step failures), not the start or end row."""
    # not splitlines(): it also breaks a row at characters such as U+2028, which JSON keeps as they are
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]
    return [row for row in rows if row.get("record_type") not in LIFECYCLE_ROWS]


def only_step_row(path: Path) -> dict:
    rows = step_rows(path)
    assert len(rows) == 1, rows
    return rows[0]
