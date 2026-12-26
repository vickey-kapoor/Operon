"""KAN-543: the VM cost of past runs and the OSWorld runs known only from notes. Offline: every job list is made up."""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
import yaml

from evals import dashboard
from evals.run_costs import run_cost_record

ROOT = Path(__file__).resolve().parents[2]
REPO_URL = "https://github.com/vickey-kapoor/Operon/actions/runs/"
AZURE = "ran on the older Azure VM, whose price is not recorded"


def _time(seconds: int) -> str:
    return f"2026-11-15T{10 + seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}Z"


def _job(name: str, begin: int, end: int, labels=("ubuntu-latest",), steps=(), conclusion="success") -> dict:
    return {"name": name, "conclusion": conclusion, "status": "completed", "labels": list(labels),
            "started_at": _time(begin), "completed_at": _time(end),
            "steps": [{"name": s, "conclusion": "success", "started_at": _time(begin)} for s in (steps or ("Set up job",))]}


def _record(jobs: list[dict]) -> dict:
    record = run_cost_record({"id": 7, "status": "completed", "conclusion": "success"}, jobs)
    assert record is not None
    return record


@pytest.mark.parametrize(("seconds", "usd"), [(28039, 1.5125), (25658, 1.3841), (806, 0.0435)])
def test_a_google_vm_run_still_costs_its_time_at_list_price(seconds: int, usd: float) -> None:
    record = _record([
        _job("Start the Google Cloud VM", 0, 1, steps=("Start the VM",)),
        _job("Run one part of the OSWorld full list", 1, seconds, labels=("operon-osworld-7-1-x",)),
        _job("Stop the Google Cloud VM", 1, seconds, steps=("Stop the VM",)),
    ])
    assert (record["vm_seconds"], record["vm_cost_usd"]) == (seconds, usd)


@pytest.mark.parametrize("jobs", [
    [_job("Start the Azure VM", 0, 30), _job("OSWorld subset", 40, 4000, labels=("self-hosted", "linux", "operon-osworld")),
     _job("Deallocate the Azure VM", 4000, 4050)],
    [_job("Start the Azure VM", 0, 30), _job("Run the OSWorld tasks", 40, 4000, labels=("operon-osworld-9",)),
     _job("Stop the Azure VM", 4000, 4050)],
    [_job("OSWorld subset", 40, 4000, labels=("self-hosted", "linux"))],
])
def test_a_run_on_another_vm_is_unknown_and_never_zero(jobs: list[dict]) -> None:
    record = _record(jobs)
    assert record["vm_cost_usd"] is None and record["vm_seconds"] is None and record["vm_usd_per_hour"] is None
    assert record["vm"] and record["vm"] != dashboard_vm_name()
    assert "price is not recorded" in record["detail"]
    if any("Azure" in j["name"] for j in jobs):
        assert record["vm"] == "Azure VM" and record["detail"] == AZURE


def dashboard_vm_name() -> str:
    from evals.run_costs import VM_NAME

    return VM_NAME


def test_a_skipped_azure_start_is_no_vm_at_all() -> None:
    record = _record([_job("Start the Azure VM", 0, 0, conclusion="skipped"), _job("Run the puzzles", 1, 60)])
    assert (record["vm"], record["vm_seconds"], record["vm_cost_usd"]) == (None, 0, 0.0)


class _Conn:
    """A database that keeps what it is told and answers the queries of fill-history by their start."""

    def __init__(self, bench=(), costs=(), stale=()) -> None:
        self.calls: list[tuple[str, object]] = []
        self.answers = {"SELECT DISTINCT github_run_url": [(u,) for u in bench], "SELECT run_id FROM run_costs WHERE": [(i,) for i in stale],
                        "SELECT run_id FROM run_costs": [(i,) for i in costs], "SELECT 1 FROM bench_runs": []}
        self.real: set[str] = set()

    def execute(self, sql, params=None):
        self.calls.append((sql, params))
        sql = sql.strip()
        rows = next((r for start, r in self.answers.items() if sql.startswith(start)), [])
        if sql.startswith("SELECT 1 FROM bench_runs"):
            rows = [(1,)] if params[0] in self.real else []
        return types.SimpleNamespace(fetchall=lambda: rows, fetchone=lambda: rows[0] if rows else None)

    def commit(self) -> None:
        pass

    def transaction(self):
        return contextlib.nullcontext()

    def cursor(self):
        return contextlib.nullcontext(types.SimpleNamespace(executemany=lambda sql, rows: None))

    def stored(self) -> list[dict]:
        return [p for sql, p in self.calls if sql.startswith("INSERT INTO bench_runs")]


def _jsonb(monkeypatch) -> None:
    module = types.ModuleType("psycopg.types.json")
    module.Jsonb = lambda value: value
    monkeypatch.setitem(sys.modules, "psycopg.types.json", module)


def test_the_noted_runs_are_stored_like_osworld_runs_with_no_invented_numbers(monkeypatch) -> None:
    _jsonb(monkeypatch)
    conn = _Conn()
    assert len(dashboard.write_noted_runs(conn)) == 3
    rows = {r["github_run_url"].rsplit("/", 1)[1]: r for r in conn.stored()}
    assert set(rows) == {"43772106772", "45637806011", "46549354139"}
    gemini, claude, gpt = rows["43772106772"], rows["45637806011"], rows["46549354139"]
    for row in rows.values():
        assert (row["mode"], row["suite"], row["backend"], row["harness_profile"]) == ("osworld", "osworld", "computer_use", "thin")
        assert row["config"]["from_notes"] is True and row["config"]["source"]
        # gpt's $1.42 was counted before cache writes were priced; gemini's $1.50 is an estimate at Google's price.
        extra = {"cost_may_be_low"} if row is gpt else {"cost_may_be_low", "cost_note"} if row is gemini else set()
        assert set(row["summary"]) == {"tasks", "passed", "success", "success_rate", "cost_usd"} | extra
        assert row["summary"]["tasks"] == 25
    assert (gemini["model"], gemini["model_profile"], gemini["summary"]["success"], gemini["summary"]["cost_usd"]) == (
        "gemini-3.5-flash", None, 21, 1.5)
    assert "$3.11" in gemini["summary"]["cost_note"] and "estimate" in gemini["summary"]["cost_note"]
    assert (claude["model"], claude["model_profile"], claude["summary"]["success"]) == ("claude-sonnet-5-5", "claude-sonnet-5-5", 20)
    assert (gpt["model"], gpt["model_profile"], gpt["summary"]["cost_usd"]) == ("gpt-6.1-sol", "openai-computer-use", 1.42)
    assert gemini["git_sha"] == "2b4831981c4caafd3f0428f48159685b8b6ffffd"
    assert gemini["started_at"].isoformat() == "2026-11-15T22:58:15+00:00"
    again = _Conn()
    dashboard.write_noted_runs(again)
    assert [r["key"] for r in again.stored()] == [r["key"] for r in conn.stored()]
    assert not [sql for sql, _ in conn.calls if sql.startswith("DELETE FROM bench_runs")]


def test_a_noted_run_is_not_written_over_a_real_report_of_its_workflow_run(monkeypatch) -> None:
    _jsonb(monkeypatch)
    conn = _Conn()
    conn.real = {REPO_URL + "43772106772"}
    dashboard.write_noted_runs(conn)
    assert len(conn.stored()) == 2
    assert REPO_URL + "43772106772" not in [r["github_run_url"] for r in conn.stored()]


def test_a_report_cannot_call_itself_noted() -> None:
    report = {"suite": "core", "started_at": "20261101T000000Z", "summary": {}, "results": [], "config": {"from_notes": True}}
    assert "from_notes" not in dashboard.prepare(report, {})["config"]


def test_the_missing_runs_are_this_repos_without_a_record_plus_the_noted_ones() -> None:
    conn = _Conn(
        bench=[REPO_URL + "11", REPO_URL + "12", "https://github.com/other/repo/actions/runs/13",
               REPO_URL + "14/attempts/2", "http://x/15", None],
        costs=[12, 46549354139], stale=[16],
    )
    assert dashboard.missing_run_ids(conn) == [11, 16, 43772106772, 45637806011, 46549354139]


def test_the_noted_runs_are_no_baseline_of_any_comparison(monkeypatch) -> None:
    _jsonb(monkeypatch)
    assert "NOT (config ? 'from_notes')" in dashboard._CELL_SQL
    conn = _Conn()
    dashboard.fill_changes(conn)
    assert "NOT (config ? 'from_notes')" in conn.calls[0][0]


def test_the_noted_runs_are_no_comparable_run_for_an_alert() -> None:
    seen: list[str] = []
    conn = types.SimpleNamespace(execute=lambda sql, params: seen.append(sql) or types.SimpleNamespace(fetchone=lambda: None))
    run = {"mode": "osworld", "suite": "osworld", "backend": "computer_use", "harness_profile": "thin", "model": "m",
           "started_at": "x", "key": "k"}
    assert dashboard.previous_comparable(conn, run) is None
    assert "NOT (config ? 'from_notes')" in seen[0]


def test_the_model_cost_of_a_noted_run_is_marked_as_from_notes() -> None:
    record = {"run_url": REPO_URL + "43772106772", "grader_ran": False, "conclusion": "success", "paid_cells": 1}
    rows = [("notes-43772106772", "osworld", {"cost_usd": 3.11, "from_notes": True})]
    conn = types.SimpleNamespace(execute=lambda *a: types.SimpleNamespace(fetchall=lambda: rows))
    assert dashboard.imported_reports(conn, record) == (["notes-43772106772"], 3.11, ["from_notes"])
    rows.append(("real", "osworld", {"cost_usd": 3.0}))
    assert dashboard.imported_reports(conn, record) == (["real"], 3.0, [])


WORKFLOW = yaml.safe_load((ROOT / ".github" / "workflows" / "dashboard-data.yml").read_text(encoding="utf-8"))


def _step() -> dict:
    return next(s for s in WORKFLOW["jobs"]["import"]["steps"] if s.get("name") == "Fill in past runs")


def test_filling_in_past_runs_is_by_hand_only_and_off_by_default() -> None:
    wanted = WORKFLOW[True]["workflow_dispatch"]["inputs"]["fill_history"]
    assert (wanted["type"], wanted["default"]) == ("boolean", False)
    step = _step()
    assert step["if"] == "github.event_name == 'workflow_dispatch' && inputs.fill_history"
    assert "${{" not in step["run"]
    names = [s.get("name") for s in WORKFLOW["jobs"]["import"]["steps"]]
    assert names.index("Fill in past runs") > names.index("Save what the run cost")


@pytest.mark.skipif(sys.platform == "win32", reason="runs the workflow step in bash")
@pytest.mark.parametrize(("bad", "code"), [("", 0), ("1", 0), ("1 2", 1)])
def test_one_run_that_fails_warns_and_all_failing_fails_the_step(tmp_path: Path, bad: str, code: int) -> None:
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "gh").write_text(
        '#!/usr/bin/env bash\nfor x in $BAD; do case "$2" in */runs/$x|*/runs/$x/*) exit 1;; esac; done\necho "{}"\n', encoding="utf-8")
    (tools / "python3").write_text(
        '#!/usr/bin/env bash\necho "$*" >> "$CALLS"\ncase "$*" in *--list-missing*) echo 1; echo 2;; esac\n', encoding="utf-8")
    for tool in tools.iterdir():
        tool.chmod(0o755)
    calls = tmp_path / "calls.txt"
    env = {"PATH": f"{tools}{os.pathsep}{os.environ['PATH']}", "RUNNER_TEMP": str(tmp_path), "BAD": bad,
           "GITHUB_REPOSITORY": "o/r", "CALLS": str(calls)}
    done = subprocess.run(["bash", "-eo", "pipefail", "-c", _step()["run"]], env=env, cwd=tmp_path,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == code, done.stdout + done.stderr
    ran = calls.read_text(encoding="utf-8").splitlines()
    assert ran[:2] == ["-m evals.dashboard fill-history", "-m evals.dashboard fill-history --list-missing"]
    assert sum("import-run-cost" in line for line in ran) == 2 - len(bad.split())
    assert done.stdout.count("::warning::") == len(bad.split())


def test_the_data_file_holds_only_what_was_noted() -> None:
    runs = json.loads((ROOT / "evals" / "osworld_from_notes.json").read_text(encoding="utf-8"))["runs"]
    assert {r["run_id"] for r in runs} == {43772106772, 45637806011, 46549354139}
    assert all(r["source"] and r["tasks"] == 25 for r in runs)
