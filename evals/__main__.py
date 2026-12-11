"""Print the offline eval report: ``python -m evals [--json]``.

Exits 1 on a false success, a crash, or an unlabelled miss; a labelled known issue is allowed.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from dataclasses import asdict

from evals.harness import RunResult, run_scenario
from evals.scenarios import SCENARIOS


async def _run_all() -> list[tuple[object, RunResult]]:
    results = []
    for factory in SCENARIOS:
        scenario = factory()
        results.append((scenario, await run_scenario(scenario)))
    return results


def waste_cell(efficiency: dict | None) -> str:
    """The ``waste`` column: wasted steps / total steps (KAN-85), ``-`` when not scored."""
    if not efficiency or efficiency.get("wasted_steps") is None:
        return "-"
    return f"{efficiency['wasted_steps']}/{efficiency['total_steps']}"


def exit_code(results: list[tuple[object, RunResult]]) -> int:
    """1 on a false success, a crash, or a miss that is not a labelled known issue; else 0."""
    for scenario, result in results:
        if result.outcome in ("false_success", "crash"):
            return 1
        if not scenario.accepts(result.outcome) and not scenario.known_issue:  # type: ignore[attr-defined]
            return 1
    return 0


def main(argv: list[str]) -> int:
    os.environ.setdefault("GEMINI_API_KEY", "offline-eval")
    # KAN-158: a bug at one of the loop's recovery sites crashes the scenario instead
    # of passing as a recovery.
    os.environ.setdefault("OPERON_STRICT_ERRORS", "true")
    logging.disable(logging.WARNING)
    results = asyncio.run(_run_all())
    if "--json" in argv:
        rows = [
            {**{k: v for k, v in asdict(r).items() if k != "model_requests"}, "ok": s.accepts(r.outcome), "known_issue": s.known_issue}
            for s, r in results
        ]
        print(json.dumps(rows, indent=2))
        return exit_code(results)

    print(f"{'scenario':30} {'outcome':14} {'ok':4} {'steps':>5} {'waste':>6} {'pauses':>6} {'model':>5}  note")
    for scenario, result in results:
        ok = "yes" if scenario.accepts(result.outcome) else "NO"
        note = f"known: {scenario.known_issue[:60]}..." if scenario.known_issue else ""
        if result.recovered_errors:
            note = f"recovered x{sum(result.recovered_errors.values())} " + note
        if result.action_channels.get("structure") or result.structure_problems:
            note = (
                f"structure x{result.action_channels.get('structure', 0)}"
                f" (problems {sum(result.structure_problems.values())}) " + note
            )
        print(
            f"{result.scenario:30} {result.outcome:14} {ok:4} {result.steps:>5} {waste_cell(result.efficiency):>6} {result.pauses:>6} "
            f"{result.model_calls:>5}  {note}"
        )
    total = len(results)
    correct = sum(s.accepts(r.outcome) for s, r in results)
    false_success = sum(r.outcome == "false_success" for _, r in results)
    crashes = sum(r.outcome == "crash" for _, r in results)
    print(f"\n{correct}/{total} correct · {false_success} false success · {crashes} crash")
    return exit_code(results)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
