"""KAN-507: each task's ``operon run`` has its own process group, killed whole, and a per-task cost cap."""

from __future__ import annotations

import argparse
import dataclasses
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from evals import (
    bench_runner,
    mind2web,
    osworld,
    practice_desktop,
    sanity,
    vpi_bench,
    webarena,
    webgames,
)
from tests.evals.fake_operon_process import fake_operon_python, gone

linux = pytest.mark.skipif(sys.platform != "linux", reason="process groups, /proc and a script as the Python")


def _child(folder: Path) -> int:
    return int((folder / "child.pid").read_text(encoding="utf-8"))


def _run_group(folder: Path, python: str, **kwargs: Any) -> subprocess.CompletedProcess:
    return bench_runner.run_in_group([python], env={**os.environ, "OPERON_RUNS_ROOT": str(folder / "runs")}, **kwargs)


@linux
def test_what_a_task_started_dies_when_it_ends(tmp_path: Path) -> None:
    done = _run_group(tmp_path, fake_operon_python(tmp_path, ends=True), timeout=30)
    assert done.returncode == 0 and "started" in done.stdout
    assert gone(_child(tmp_path))


@linux
def test_what_a_task_started_dies_at_the_time_limit(tmp_path: Path) -> None:
    with pytest.raises(subprocess.TimeoutExpired) as raised:
        _run_group(tmp_path, fake_operon_python(tmp_path), timeout=2)
    assert "started" in raised.value.output
    assert gone(_child(tmp_path))


@linux
@pytest.mark.parametrize("version", [sys.version_info, (3, 9, 0)])
def test_the_task_leads_its_own_group_and_keeps_the_session(monkeypatch: pytest.MonkeyPatch, version: Any) -> None:
    monkeypatch.setattr(sys, "version_info", version)
    done = bench_runner.run_in_group(
        [sys.executable, "-c", "import os; print(os.getpid(), os.getpgrp(), os.getsid(0))"], timeout=30)
    pid, group, session = map(int, done.stdout.split())
    assert group == pid
    # Before 3.11 the only way to a group of its own is a new session.
    assert session == (os.getsid(0) if version >= (3, 11) else pid)


PARENT = """
import os, signal, sys
from evals import bench_runner
if sys.argv[3] == "ignore":
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
env = {**os.environ, "OPERON_RUNS_ROOT": sys.argv[2]}
bench_runner.run_in_group([sys.argv[1]], env=env, timeout=float(sys.argv[4]))
"""


def _parent(folder: Path, mode: str = "-", timeout: float = 60.0) -> subprocess.Popen:
    root = Path(__file__).resolve().parents[2]
    proc = subprocess.Popen(
        [sys.executable, "-c", PARENT, fake_operon_python(folder), str(folder / "runs"), mode, str(timeout)],
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(root), str(root / "src")])},
        stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + 30
    while not ((folder / "child.pid").is_file() and (folder / "child.pid").read_text()) and time.monotonic() < deadline:
        time.sleep(0.02)
    return proc


@linux
@pytest.mark.parametrize("number", ["SIGTERM", "SIGHUP", "SIGINT"])
def test_a_signal_to_the_runner_stops_the_task_and_still_ends_the_runner(tmp_path: Path, number: str) -> None:
    proc = _parent(tmp_path)
    proc.send_signal(getattr(signal, number))
    code = proc.wait(30)
    assert code != 0 and (number == "SIGINT" or code == -getattr(signal, number))
    assert gone(_child(tmp_path))


@linux
def test_an_ignored_hangup_stays_ignored(tmp_path: Path) -> None:
    proc = _parent(tmp_path, "ignore", timeout=4)
    proc.send_signal(signal.SIGHUP)
    time.sleep(0.5)
    assert proc.poll() is None and not gone(_child(tmp_path), 0.1)
    proc.wait(30)
    assert gone(_child(tmp_path))


DURING_POPEN = """
import os, signal, subprocess, sys
from evals import bench_runner

class Signalled(subprocess.Popen):
    def __init__(self, *args, **kwargs):
        if sys.argv[2] == "fails":
            os.kill(os.getpid(), signal.SIGTERM)
            raise OSError("no such program")
        super().__init__(*args, **kwargs)
        with open(sys.argv[1], "w") as handle:
            handle.write(str(self.pid))
        os.kill(os.getpid(), signal.SIGTERM)

subprocess.Popen = Signalled
bench_runner.run_in_group([sys.executable, "-c", "import time; time.sleep(60)"], timeout=60)
"""


@linux
@pytest.mark.parametrize("popen", ["works", "fails"])
def test_a_signal_while_the_task_starts_is_delivered_at_once(tmp_path: Path, popen: str) -> None:
    root = Path(__file__).resolve().parents[2]
    done = subprocess.run(
        [sys.executable, "-c", DURING_POPEN, str(tmp_path / "child.pid"), popen], timeout=30, capture_output=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(root), str(root / "src")])})
    assert done.returncode == -signal.SIGTERM, done.stderr
    if popen == "works":
        assert gone(_child(tmp_path))


def _suite(tmp_path: Path, python: str, monkeypatch: pytest.MonkeyPatch, *flags: str,
           score: float = 0.0) -> list[dict[str, Any]]:
    """``run_suite`` over two tasks of ``run_one`` with a real process as ``operon run``."""
    monkeypatch.setattr(bench_runner, "COST_POLL_S", 0.05)
    spec = dataclasses.replace(osworld.SPEC, desktop_min_bytes=0)
    parser = argparse.ArgumentParser()
    bench_runner.add_run_flags(parser, spec, limit_help="", job_minutes_help="")
    args = parser.parse_args(list(flags))
    args.out = str(tmp_path / "out")
    env = SimpleNamespace(reset=lambda task_config: {}, evaluate=lambda: score)
    rows: list[dict[str, Any]] = []

    def run_task(env: Any, task: dict[str, str], *, runs_root: str, logs_dir: str) -> dict[str, Any]:
        rows.append(bench_runner.run_one(
            spec, env, task, {}, url=lambda: "", max_steps=2, timeout_s=8, python=python, runs_root=runs_root,
            task_env=lambda url: {**os.environ, "OPERON_RUNS_ROOT": runs_root}, settle_s=0, logs_dir=logs_dir,
            run=subprocess.run, cap_usd=args.task_cap_usd))
        return rows[-1]

    tasks = [{"domain": "os", "id": f"task{i}", "instruction": "x"} for i in range(2)]
    bench_runner.run_suite(spec, args, tasks, suite_size=2, model_id=None, env_factory=lambda: env, run_task=run_task)
    return rows


@linux
@pytest.mark.parametrize("score", [0.0, 1.0])
def test_a_task_is_stopped_at_its_own_cap_and_still_scored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                           score: float) -> None:
    rows = _suite(tmp_path, fake_operon_python(tmp_path, 1.0), monkeypatch,
                  "--max-cost-usd", "20", "--max-task-cost-usd", "0.5", score=score)
    assert len(rows) == 2
    row = rows[-1]
    assert row["cost_capped"] is True and row["score"] == score and row["error"] is None
    assert row["status"] == ("passed" if score else "failed")
    assert row["failure_cause"] == (None if score else "cost_limit")
    assert (row["lost_calls"], row["lost_call_max_usd"]) == (1, bench_runner.CUT_OFF_RESERVE_USD)
    assert row["cost_usd"] == 1.0 and "cost cap" in row["note"]
    assert gone(_child(tmp_path))


@linux
def test_by_default_a_task_cannot_take_the_run_past_its_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = _suite(tmp_path, fake_operon_python(tmp_path, 1.5), monkeypatch, "--max-cost-usd", "1")
    assert len(rows) == 1 and rows[0]["cost_capped"] is True and rows[0]["failure_cause"] == "cost_limit"


@pytest.mark.parametrize("task_max, run_cap, spent, expected", [
    (0, 0, 5, 0), (0, 8, 3, 5), (2, 8, 3, 2), (2, 8, 7, 1), (2, 0, 7, 2)])
def test_the_cap_of_a_task_is_the_smaller_of_its_own_and_what_is_left(task_max, run_cap, spent, expected) -> None:
    assert bench_runner.task_cap(task_max, run_cap, spent) == expected


def test_a_run_with_nothing_left_does_not_lift_the_cap() -> None:
    assert 0 < bench_runner.task_cap(0, 1.0, 1.0) < 1e-6


def test_lost_calls_count_toward_the_task_cap(tmp_path: Path) -> None:
    step = tmp_path / "new" / "step_1"
    step.mkdir(parents=True)
    (step / "model_usage.json").write_text('{"estimated_cost_usd": 0.5, "lost_calls": 1, "lost_call_max_usd": 0.4}')
    (tmp_path / "old" / "step_1").mkdir(parents=True)
    (tmp_path / "old" / "step_1" / "model_usage.json").write_text('{"estimated_cost_usd": 7}')
    assert bench_runner.spend_since(tmp_path, {"old"}) == pytest.approx(0.9)


@pytest.mark.parametrize("module, extra", [
    (mind2web, ["run"]), (vpi_bench, ["run"]), (webgames, ["run"]), (webarena, ["run"]), (osworld, [])])
@pytest.mark.parametrize("flag", ["--max-cost-usd", "--max-task-cost-usd"])
@pytest.mark.parametrize("value", ["nan", "inf", "-1", "x"])
def test_a_cap_that_would_not_cap_is_refused(capsys, module: Any, extra: list[str], flag: str, value: str) -> None:
    with pytest.raises(SystemExit):
        module.main([*extra, flag, value])
    assert "0 or a number above 0" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["nan", "inf", "-1", "x"])
def test_a_bad_cap_in_the_environment_is_refused(monkeypatch: pytest.MonkeyPatch, capsys, value: str) -> None:
    monkeypatch.setenv("MAX_RUN_COST_USD", value)
    with pytest.raises(SystemExit):
        bench_runner.cost_cap(argparse.ArgumentParser(), None)
    assert "MAX_RUN_COST_USD" in capsys.readouterr().err


@pytest.mark.parametrize("module", [sanity, practice_desktop])
def test_a_runner_with_its_own_reserve_rule_has_no_task_cap_flag(capsys, module: Any) -> None:
    with pytest.raises(SystemExit):
        module.main(["run", *(["--part", "osworld-2"] if module is practice_desktop else []), "--max-task-cost-usd", "1"])
    assert "unrecognized arguments" in capsys.readouterr().err
