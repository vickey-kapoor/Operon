"""KAN-85: the loop flag a run saved shows in the run list and in the benchmark result rows."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from evals import bench_runner
from evals.harness import run_scenario
from evals.scenarios import cu_relaunch_runaway
from operon.agent.loop_flag import loop_flag_text
from operon.models.common import RunStatus
from operon.models.state import AgentState

FLAG = {"first_step": 3, "pattern": "same_click", "count": 2}


def test_the_harness_result_copies_the_loop_flag(tmp_path: Path, monkeypatch) -> None:
    from operon.agent.loop import AgentLoop
    from operon.agent.loop_flag import record_loop_flag

    # The scenario does not repeat one action, so flag its second step the way the tracker would.
    def flag_step_two(self, ctx, progress_trace) -> None:
        if ctx.step_index == 2:
            record_loop_flag(ctx.state, ctx.step_index, "same_click")

    monkeypatch.setattr(AgentLoop, "_flag_loop", flag_step_two)
    flagged = asyncio.run(run_scenario(cu_relaunch_runaway(), root=tmp_path / "on"))
    assert flagged.loop_flag and flagged.loop_flag["pattern"] == "same_click"
    monkeypatch.undo()
    plain = asyncio.run(run_scenario(cu_relaunch_runaway(), root=tmp_path / "off"))
    assert plain.loop_flag is None


def test_an_osworld_row_reads_the_loop_flag_from_state_json(tmp_path: Path) -> None:
    run = tmp_path / "r1"
    run.mkdir()
    (run / "state.json").write_text(json.dumps({"loop_flag": FLAG}), "utf-8")
    assert bench_runner.run_loop_flag("r1", tmp_path) == FLAG
    (run / "state.json").write_text(json.dumps({"loop_flag": {"pattern": "x"}}), "utf-8")
    assert bench_runner.run_loop_flag("r1", tmp_path) is None
    assert bench_runner.run_loop_flag("missing", tmp_path) is None and bench_runner.run_loop_flag(None, tmp_path) is None


def test_the_run_list_carries_the_loop_flag(tmp_path: Path, monkeypatch) -> None:
    from operon.api.observer import list_runs

    for run_id, flag in (("flagged", FLAG), ("plain", None)):
        run_dir = tmp_path / "runs" / run_id
        run_dir.mkdir(parents=True)
        state = AgentState(run_id=run_id, intent="x", status=RunStatus.RUNNING, loop_flag=flag)
        (run_dir / "state.json").write_text(state.model_dump_json(), encoding="utf-8")
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path / "runs"))
    rows = {r["run_id"]: r for r in list_runs()}
    assert rows["flagged"]["loop_flag"] == loop_flag_text(FLAG)
    assert "loop_flag" not in rows["plain"]
