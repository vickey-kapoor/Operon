"""What a watch-mode run leaves for one checked action (KAN-537), for the benchmark runners' fake runs."""

from __future__ import annotations

import json
from pathlib import Path

COUNTS = {"mode": "watch", "checked": 1, "would_skip": 1, "no_answer": 0, "typical_ms": 210.0, "slowest_ms": 210.0}


def write_fresh_look(run_dir: Path) -> None:
    (run_dir / "step_1").mkdir(parents=True, exist_ok=True)
    record = {"mode": "watch", "changed": 0.5, "would_skip": True, "look_ms": 210.0}
    (run_dir / "step_1" / "fresh_look.json").write_text(json.dumps(record), encoding="utf-8")
