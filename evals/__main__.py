"""Print the offline eval report: ``python -m evals [--json] [--scorecard PATH]``.

``--scorecard PATH`` also replays the committed recordings and writes the nightly free scorecard (KAN-246).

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


def scenario_row(scenario: object, result: RunResult) -> dict:
    """One scenario's line of the free scorecard (KAN-246)."""
    from evals.scorecard import request_sizes

    eff = result.efficiency or {}
    return {
        "name": result.scenario,
        "outcome": result.outcome,
        "ok": scenario.accepts(result.outcome),  # type: ignore[attr-defined]
        "known_issue": bool(scenario.known_issue),  # type: ignore[attr-defined]
        "steps": result.steps,
        "wasted_steps": eff.get("wasted_steps") or 0,
        "model_calls": result.model_calls,
        "seconds_per_step": eff.get("seconds_per_step"),
        **request_sizes(result.model_requests),
    }


def replay_rows() -> list[dict]:
    """Replay every committed recording (KAN-250 fields) for the scorecard; a recording that cannot replay is a failed row."""
    from evals import replay as rp
    from evals.scorecard import model_view_label

    rows = []
    for path in rp.recording_paths():
        recording = json.loads(path.read_text(encoding="utf-8"))
        task = recording.get("task") or path.stem
        try:
            res = asyncio.run(rp.replay(recording))
            rows.append({"task": task, "ok": res.ok, "matched_steps": res.matched_steps,
                         "total_steps": res.total_steps, "model_view": model_view_label(res.model_view_changes)})
        except Exception:  # noqa: BLE001 - a recording that cannot replay is a failed row, not a crashed scorecard
            rows.append({"task": task, "ok": False, "matched_steps": 0, "total_steps": len(recording.get("steps") or []),
                         "model_view": "not recorded"})
    return rows


def write_scorecard(results: list[tuple[object, RunResult]], path: str) -> None:
    """Write ``free-scorecard.json`` (KAN-246): the scenarios above plus the replays, with the run's CI facts."""
    from evals import scorecard
    from evals.harness import SCREEN_SIZE
    from operon.agent.tools import enabled_tools, function_declarations

    meta = {
        **scorecard.ci_meta(),
        "tools_chars": len(json.dumps(function_declarations(enabled_tools()))),
        "screenshot_px": list(SCREEN_SIZE),
    }
    card = scorecard.build([scenario_row(s, r) for s, r in results], replay_rows(), meta)
    with open(path, "w", encoding="utf-8") as out:
        json.dump(card, out, indent=2)
        out.write("\n")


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
    if "--scorecard" in argv and argv.index("--scorecard") + 1 >= len(argv):
        print("--scorecard needs a file path", file=sys.stderr)
        return 2
    logging.disable(logging.WARNING)
    results = asyncio.run(_run_all())
    if "--scorecard" in argv:
        write_scorecard(results, argv[argv.index("--scorecard") + 1])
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
