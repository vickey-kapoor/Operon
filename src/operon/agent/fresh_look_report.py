"""What watch mode (``OPERON_FRESH_LOOK=watch``, KAN-537) recorded in a run folder.

Each checked action leaves ``step_N/fresh_look.json``, and one that would have been skipped two small
pictures beside it. This reads the records back. ``evals/bench_runner.py`` imports no operon and keeps
its own copy; ``tests/agent/test_fresh_look_watch.py`` holds the two to the same answer.
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median
from typing import Any

RECORD_NAME = "fresh_look.json"
# The square the model saw, then the fresh one. Neither is named after.png, so a secret step hides and
# deletes them as it does before.png (store/private_screens.py).
PICTURE_NAMES = ("fresh_look_before.png", "fresh_look_now.png")


def _read(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def fresh_look_summary(run_dir: Path) -> dict[str, Any] | None:
    """The counts of a run that used watch mode, or None for any other run."""
    records = [r for path in run_dir.glob(f"step_*/{RECORD_NAME}") if (r := _read(path)) is not None]
    if not records and (_read(run_dir / "settings.json") or {}).get("OPERON_FRESH_LOOK") != "watch":
        return None
    answered = [r for r in records if _number(r.get("changed"))]
    times = [r["look_ms"] for r in records if _number(r.get("look_ms"))]
    return {
        "mode": "watch",
        "checked": len(answered),
        "would_skip": sum(r.get("would_skip") is True for r in answered),
        "no_answer": len(records) - len(answered),
        "typical_ms": median(times) if times else None,
        "slowest_ms": max(times) if times else None,
    }
