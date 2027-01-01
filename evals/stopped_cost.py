"""Keep the cost of the task a killed benchmark run was on (KAN-543).

    python3 -m evals.stopped_cost --bench-dir .var/bench

A SIGKILL, or a SIGTERM with no handler (a cancel, a job's time limit), runs no code of the runner, so
``bench_runner.record_stopped_task`` cannot add the running task's row. It leaves a note beside the run folders
instead; this adds the row from that note to the run's saved report. A workflow runs it after the task step, also
when that step was cancelled. It does nothing when the task has its row (a finished run, or one stopped by Ctrl+C),
so it is safe to run again, and it never fails the job: what it cannot do it says in a warning.

Plain ``python3``, standard library only: the OSWorld VM and the report job have no Operon install.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from evals.bench_runner import (
    STOPPED_NOTE,
    _run_folders,
    add_answered,
    answered_summary,
    cost_text,
    error_text,
    is_unpriced,
    print_saved,
    run_prices,
    shown_if_unsaved,
    stopped_row,
    utc_text,
    write_atomically,
)


def add_to_summary(summary: dict[str, Any], results: list[dict[str, Any]], row: dict[str, Any]) -> None:
    """Add the cut-off ``row`` to a runner's ``summary`` as its own ``summarize`` would: a cut-off task changes no
    count, only the spend and the usage gaps, and leaves a run with no finished task without a rate or a mean. Each
    runner has its own ``summarize``, and most of them need Operon, so this does not call one."""
    summary["cost_usd"] = round((summary.get("cost_usd") or 0.0) + row["cost_usd"], 4)
    for gap in ("steps_without_usage", "unreadable_usage_files"):
        summary[gap] = (summary.get(gap) or 0) + row[gap]
    if "lost_calls" in row:
        summary["lost_calls"] = (summary.get("lost_calls") or 0) + row["lost_calls"]
    if found := answered_summary([row]):
        summary["answered_by"] = add_answered(dict(summary.get("answered_by") or {}), found["answered_by"])
        summary["tasks_with_other_model"] = (summary.get("tasks_with_other_model") or 0) + 1
    if is_unpriced(row):
        summary["tasks_without_cost"] = (summary.get("tasks_without_cost") or 0) + 1
    if all(r.get("cut_off") for r in results):
        for rate in ("success_rate", "mean_seconds", "mean_score", "mean_steps"):
            if rate in summary:
                summary[rate] = None


def keep_cost(note: Path) -> str | None:
    """Add the row of the task in ``note`` to its report; the line to print, or None when there is nothing to add."""
    data = json.loads(note.read_text(encoding="utf-8"))
    runs_root = note.parent
    target = runs_root.parent / Path(data["report"]).name
    report = json.loads(target.read_text(encoding="utf-8"))
    results = report["results"]
    if len(results) > data["rows"]:  # the task has its row
        return None
    new = sorted(_run_folders(str(runs_root)) - set(data["before"]))
    if not new:  # no model call was saved
        return None
    row = stopped_row(str(runs_root), new, data["row"], max(0, round(time.time() - data["started"])),
                      data["started"])
    results.append(row)
    add_to_summary(report["summary"], results, row)
    report["prices"] = run_prices(results, report["started_at"])
    report["complete"] = False
    report["finished_at"] = utc_text()
    with shown_if_unsaved(lambda: print_saved([row], {})):  # KAN-685: a paid row is printed if it cannot be saved
        write_atomically(target, json.dumps(report, indent=1))
    return f"Added a task that was cut off to {target.name}: {cost_text(row, 4)}."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evals.stopped_cost", description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--bench-dir", required=True, help="the folder the run saved its report under")
    args = parser.parse_args(argv)
    for note in sorted(Path(args.bench_dir).rglob(STOPPED_NOTE)):
        try:
            line = keep_cost(note)
        except Exception as exc:  # this must never fail the job: the report is uploaded next
            print(f"::warning::The cost of a task that was cut off could not be added: {error_text(exc, sys.maxsize)}")
            continue
        if line:
            print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
