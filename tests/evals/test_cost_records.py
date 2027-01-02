"""KAN-521: every cost number of a benchmark run is kept. Offline: run folders and API answers are made up."""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest
import yaml

from evals import bench_runner as br
from evals import osworld, osworld_v2
from evals.dashboard import (
    add_usage,
    import_run_cost,
    prepare,
    to_rows,
    write_report,
    write_run_cost,
)

ROOT = Path(__file__).resolve().parents[2]


def _usage_file(path: Path, **fields) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"provider": "gemini", "model": "gemini-3.6-flash", **fields}), encoding="utf-8")


def _run_folder(root: Path) -> Path:
    run = root / "abc12345"
    _usage_file(run / "step_1" / "computer_use_usage.json", input_tokens=1000, output_tokens=50, thoughts_tokens=30,
                estimated_cost_usd=0.002)
    _usage_file(run / "step_1" / "intent_check_usage.json", input_tokens=200, output_tokens=5, estimated_cost_usd=0.0001)
    _usage_file(run / "step_2" / "done_check_usage.json", estimated_cost_usd=None)  # no token data at all
    _usage_file(run / "step_2" / "subtask_planner_1_usage.json", model="claude-opus-5-5", input_tokens=10,
                estimated_cost_usd=None)  # used tokens, no price
    _usage_file(run / "planner_usage.json", input_tokens=40, output_tokens=4, estimated_cost_usd=0.0002)
    (run / "step_2" / "model_usage.json").write_text("{broken", encoding="utf-8")
    return run


def test_run_usage_keeps_every_number_apart_and_matches_run_cost(tmp_path) -> None:
    _run_folder(tmp_path)
    usage = br.run_usage("abc12345", tmp_path)

    assert usage["cost_usd"] == pytest.approx(br.run_cost("abc12345", tmp_path))
    assert (usage["calls"], usage["unpriced_calls"], usage["calls_without_tokens"]) == (5, 1, 1)
    assert (usage["input_tokens"], usage["output_tokens"], usage["thoughts_tokens"]) == (1250, 59, 30)
    assert usage["cache_read_tokens"] is None and usage["cache_write_tokens"] is None  # never reported: unknown, not 0
    assert {k: v["calls"] for k, v in usage["by_kind"].items()} == {
        "acting": 1, "intent_check": 1, "done_check": 1, "planner": 2}
    assert usage["by_kind"]["done_check"]["input_tokens"] is None
    assert usage["by_model"]["claude-opus-5-5"]["output_tokens"] is None
    assert br.clean_usage(usage) == usage


def test_run_usage_is_unknown_without_a_run(tmp_path) -> None:
    assert br.run_usage(None, tmp_path) is None
    assert br.run_usage("abc12345", None) is None
    assert br.run_usage("abc12345", tmp_path) is None
    assert br.error_result({"domain": "d", "id": "i"}, "n", "e")["usage"] is None


def test_a_crafted_usage_is_rebuilt_from_known_keys_and_plain_names() -> None:
    crafted = {"calls": 2, "input_tokens": float("nan"), "output_tokens": -5, "thoughts_tokens": "many",
               "cost_usd": float("inf"), "secret": "typed text",
               "by_model": {"rm -rf / secret words": {"calls": 1, "input_tokens": 7, "extra": "x"},
                            **{f"model-{i}": {"calls": 1} for i in range(40)}},
               "by_kind": {"acting": {"calls": 1}, "typed text": {"calls": 1}, "planner": "not a bucket"}}
    clean = br.clean_usage(crafted)

    assert "secret" not in json.dumps(clean) and "typed text" not in json.dumps(clean)
    assert clean["input_tokens"] is None and clean["output_tokens"] is None and clean["cost_usd"] is None
    assert len(clean["by_model"]) <= br.MAX_USAGE_MODELS + 1
    assert clean["by_model"]["other"]["input_tokens"] == 7
    assert set(clean["by_kind"]) == {"acting", "other"}
    assert br.clean_usage({"input_tokens": 1}) is None and br.clean_usage("x") is None


def test_the_v2_public_row_allows_only_the_usage_it_knows() -> None:
    row = {"id": "001", "status": "passed", "score": 1.0,
           "usage": {"calls": 1, "task_text": "secret task", "by_model": {"the secret task text": {"calls": 1}}}}
    safe = osworld_v2.public_row(row, ["001"])

    assert "secret" not in json.dumps(safe) and safe["usage"]["by_model"] == {"other": safe["usage"]["by_model"]["other"]}
    assert osworld_v2.public_row(safe, ["001"]) == safe
    assert "usage" not in osworld_v2.public_row({"id": "001", "status": "passed", "score": 1.0}, ["001"])


def test_a_v2_task_with_several_run_folders_merges_them(tmp_path) -> None:
    for name in ("abc12345", "def67890"):
        _usage_file(tmp_path / name / "step_1" / "computer_use_usage.json", input_tokens=10, estimated_cost_usd=0.001)
    usage = osworld_v2.task_usage(tmp_path)
    assert (usage["calls"], usage["input_tokens"], usage["by_kind"]["acting"]["calls"]) == (2, 20, 2)
    assert usage["output_tokens"] is None and usage["cost_usd"] == pytest.approx(osworld_v2.task_spend(tmp_path))


def test_prices_are_the_list_prices_of_the_start_date(tmp_path, monkeypatch) -> None:
    prices = tmp_path / "prices.json"
    prices.write_text(json.dumps({"models": {"m-1": {"input": 1.0, "output": 2.0, "cache_read": 0.1, "later": {
        "from": "2027-01-01", "input": 3.0, "output": 4.0, "cache_read": 0.3}}}}), encoding="utf-8")
    monkeypatch.setattr(br, "PRICES_FILE", prices)
    results = [{"usage": {"by_model": {"m-1": {}, "unknown-model": {}, "other": {}}}}, {"usage": None}]

    assert br.run_prices(results, "20261231T235959Z") == {
        "m-1": {"input": 1.0, "output": 2.0, "cache_read": 0.1, "cache_write": None, "on": "2026-12-31"},
        "unknown-model": None}
    assert br.run_prices(results, "20270101T000000Z")["m-1"]["input"] == 3.0


def test_the_price_file_is_generated_from_the_catalog() -> None:
    from operon.models.catalog import catalog, model_prices_json_text

    text = (ROOT / "evals" / "model_prices.json").read_text(encoding="utf-8")
    assert text == model_prices_json_text()
    models = json.loads(text)["models"]
    assert set(catalog().gemini_prices) <= set(models) and "gpt-6.2-sol" in models
    for model in ("gemini-3.6-flash", "gemini-3.8-flash"):
        assert models[model]["later"]["from"] == "2027-01-01"


def _report(*results) -> dict:
    return {"benchmark": "osworld-verified-subset", "started_at": "20261220T010203Z",
            "prices": {"gemini-3.6-flash": {"input": 0.75, "output": 3.75, "cache_read": 0.075, "on": "2026-12-20"}},
            "summary": {"tasks": len(results), "cost_usd": 0.01}, "results": list(results)}


def _result(task_id: str, **extra) -> dict:
    return {"domain": "d", "id": task_id, "passed": True, "cost_usd": 0.005, "seconds": 1, **extra}


class _Conn:
    """A database that keeps what it is told; ``reports`` answers the run_costs lookup of bench_runs."""

    def __init__(self, reports: list[tuple] | None = None) -> None:
        self.calls: list[tuple[str, object]] = []
        self.rows: list[dict] = []
        self.reports = reports or []

    def execute(self, sql, params=None):
        self.calls.append((sql, params))
        rows = self.reports if sql.startswith("SELECT key, mode") else []
        return types.SimpleNamespace(fetchall=lambda: rows)

    def commit(self) -> None:
        pass

    def transaction(self):
        return contextlib.nullcontext()

    def cursor(self):
        cursor = types.SimpleNamespace(executemany=lambda sql, rows: self.rows.extend(rows))
        return contextlib.nullcontext(cursor)


def _jsonb(monkeypatch) -> None:
    module = types.ModuleType("psycopg.types.json")
    module.Jsonb = lambda value: value
    monkeypatch.setitem(sys.modules, "psycopg.types.json", module)


def test_the_import_fills_the_token_columns_and_sums_the_run(tmp_path, monkeypatch) -> None:
    _run_folder(tmp_path)
    usage = br.run_usage("abc12345", tmp_path)
    report = prepare(_report(_result("a", usage=usage), _result("b", usage=None)), {})

    summary = report["summary"]
    assert (summary["input_tokens"], summary["output_tokens"], summary["thoughts_tokens"]) == (1250, 89, 30)
    assert summary["cache_read_tokens"] is None and summary["calls"] == 5 and summary["tasks_without_usage"] == 1
    assert summary["by_model"]["gemini-3.6-flash"]["requests"] == 4
    assert summary["by_model"]["gemini-3.6-flash"]["output_tokens"] == 89
    assert summary["by_kind"]["planner"]["requests"] == 2
    assert summary["prices"]["gemini-3.6-flash"]["input"] == 0.75

    _jsonb(monkeypatch)
    conn = _Conn()
    write_report(conn, report)
    a, b = conn.rows
    assert (a["input_tokens"], a["output_tokens"], a["cache_read_tokens"]) == (1250, 89, None)
    assert a["usage"]["thoughts_tokens"] == 30 and "usage" not in a["result"]
    assert b["usage"] is None and b["input_tokens"] is None


def test_the_schema_adds_the_usage_column() -> None:
    from evals.dashboard import SCHEMA

    assert "ADD COLUMN IF NOT EXISTS usage jsonb" in SCHEMA


def test_a_token_count_too_big_for_the_column_stays_in_the_json() -> None:
    report = prepare(_report(_result("a", usage={"calls": 1, "input_tokens": 2**40})), {})
    _, tasks = to_rows(report)
    assert tasks[0]["input_tokens"] is None and tasks[0]["usage"]["input_tokens"] == 2**40
    assert report["summary"]["input_tokens"] == 2**40


def test_a_report_without_usage_imports_as_before() -> None:
    report = prepare(_report(_result("a")), {})
    _, tasks = to_rows(report)
    assert "by_model" not in report["summary"] and "tasks_without_usage" not in report["summary"]
    assert tasks[0]["usage"] is None and tasks[0]["input_tokens"] is None


def test_a_cost_only_mind2web_report_keeps_its_usage() -> None:
    report = {"benchmark": "online-mind2web-subset", "started_at": "20261220T010203Z", "graded": False,
              "summary": {"tasks": 1, "cost_usd": 0.01},
              "results": [{"task_id": "t1", "status": "ran", "cost_usd": 0.01, "usage": {"calls": 3, "input_tokens": 9}}]}
    prepared = prepare(report, {})
    assert prepared["summary"]["input_tokens"] == 9 and prepared["summary"]["calls"] == 3
    assert to_rows(prepared)[1][0]["input_tokens"] == 9


def test_a_task_runner_saves_usage_and_the_report_saves_prices(tmp_path) -> None:
    from evals import mind2web

    runs = tmp_path / "out" / "runs"

    def run(cmd, **kwargs):
        _run_folder(runs)
        return types.SimpleNamespace(stdout="Run abc12345 started", stderr="", returncode=0)

    task = {"task_id": "t1", "level": "easy", "website": "https://example.com", "confirmed_task": "x"}
    result = mind2web.run_one(task, max_steps=1, timeout_s=1, out=tmp_path / "out", run=run)
    assert result["usage"]["calls"] == 5 and result["usage"]["cost_usd"] == pytest.approx(0.0023)


# -- run_costs ------------------------------------------------------------------------------------------------


def _job(name, start, end, *, steps=(), conclusion="success", attempt=1, labels=("ubuntu-latest",), status="completed"):
    def stamp(value):
        return f"2026-12-20T{value}Z" if value else None

    return {"name": name, "conclusion": conclusion, "status": status, "run_attempt": attempt, "labels": list(labels),
            "started_at": stamp(start), "completed_at": stamp(end),
            "steps": [{"name": n, "conclusion": c, "started_at": stamp(start)} for n, c in steps]}


def _start(start="10:00:00", end="10:02:00", name="Start the Google Cloud VM", step="success", **kw):
    return _job(name, start, end, steps=[("Set up job", "success"), ("Start the VM", step)], **kw)


def _stop(start="11:00:00", end="11:00:00", name="Stop the Google Cloud VM", step="success", **kw):
    return _job(name, start, end, steps=[("Set up job", "success"), ("Stop the VM", step)], **kw)


def _run(**over):
    return {"id": 77, "name": "Run OSWorld test tasks (own VM)", "display_title": "title", "event": "workflow_dispatch",
            "status": "completed", "conclusion": "success", "run_attempt": 1, "head_sha": "a" * 40,
            "html_url": "https://github.example/runs/77", "created_at": "2026-12-20T08:00:00Z", **over}


def _record(jobs, **run):
    from evals.run_costs import run_cost_record

    return run_cost_record(_run(**run), jobs)


def test_vm_time_runs_from_the_start_job_to_the_end_of_the_stop_job() -> None:
    bench = _job("Run the OSWorld tasks", "10:03:00", "10:59:00", labels=["operon-osworld-77-1-x"])
    record = _record([_start(), bench, _stop()])

    assert record["vm_seconds"] == 3600 and record["vm_usd_per_hour"] == 0.1942 and record["vm_cost_usd"] == 0.1942
    assert record["vm"].startswith("operon-osworld")
    assert record["runner_seconds"] == 120  # the two hosted jobs, not the one on the VM
    assert record["first_job_at"].hour == 10  # not created_at: waiting for Approve is no VM time
    assert record["detail"] is None and [j["seconds"] for j in record["jobs"]] == [120, 3360, 0]


def test_the_shared_start_and_stop_jobs_and_batch_cells_are_paired() -> None:
    jobs = [_start(name="Start the Google Cloud VM / Start the Google Cloud VM"),
            _stop(name="Stop the Google Cloud VM / Stop the Google Cloud VM")]
    assert _record(jobs)["vm_seconds"] == 3600
    cells = [_start(name="cell A / Start the Google Cloud VM"), _stop(name="cell A / Stop the Google Cloud VM"),
             _start("12:00:00", name="cell B / Start the Google Cloud VM"),
             _stop("12:30:00", "12:30:00", name="cell B / Stop the Google Cloud VM")]
    assert _record(cells)["vm_seconds"] == 3600 + 1800


@pytest.mark.parametrize("stop", [None, _stop(conclusion="failure", step="failure"), _stop(step="skipped"),
                                  _stop(name="other cell / Stop the Google Cloud VM")])
def test_a_start_with_no_completed_stop_is_unknown_not_zero(stop) -> None:
    record = _record([_start(), *([stop] if stop else [])])
    assert record["vm_seconds"] is None and record["vm_cost_usd"] is None
    assert "no job completed its stop" in record["detail"]


def _failed_start(caller: str = "", stop_step: str = "success") -> dict:
    """A start job that failed at 10:02 and ran its own stop of the VM (KAN-471)."""
    job = _job(f"{caller}Start the Google Cloud VM", "10:00:00", "10:02:00", conclusion="failure",
               steps=[("Start the VM", "success"), ("Stop the VM when the start did not finish", stop_step)])
    job["steps"][-1]["completed_at"] = "2026-12-20T10:01:30Z"
    return job


@pytest.mark.parametrize("stop_job", [False, True])
def test_a_failed_start_that_stopped_the_vm_itself_ends_its_time_there(stop_job: bool) -> None:
    # KAN-471: in a batch the stop job waits for the queued job, so it can run a day later, with the VM long off.
    late = [_stop("23:00:00", "23:01:00", name="cell A / Stop the Google Cloud VM")] if stop_job else []
    record = _record([_failed_start("cell A / "), *late])
    assert record["vm_seconds"] == 90 and record["detail"] is None
    assert record["jobs"][0]["stopped_vm_at"] == "2026-12-20T10:01:30Z"
    assert all("stopped_vm_at" not in job for job in record["jobs"][1:])


def test_a_failed_start_and_the_next_cell_are_each_counted_once() -> None:
    record = _record([_failed_start("cell A / "), _stop("12:40:00", "12:40:00", name="cell A / Stop the Google Cloud VM"),
                      _start("12:00:00", name="cell B / Start the Google Cloud VM"),
                      _stop("12:30:00", "12:30:00", name="cell B / Stop the Google Cloud VM")])
    assert record["vm_seconds"] == 90 + 1800


@pytest.mark.parametrize("outcome", ["failure", "skipped"])
def test_a_start_whose_own_stop_did_not_succeed_waits_for_the_stop_job(outcome: str) -> None:
    assert _record([_failed_start(stop_step=outcome)])["vm_seconds"] is None
    assert _record([_failed_start(stop_step=outcome), _stop()])["vm_seconds"] == 3600


def test_a_vm_that_never_started_is_zero_and_a_run_of_skipped_jobs_has_no_record() -> None:
    dry = _record([_start(step="skipped")])
    refused = _record([_job("Start the Google Cloud VM", "09:00:00", "10:00:00", conclusion="failure")])
    web = _record([_job("Run the web tasks", "10:00:00", "10:10:00")])
    assert (dry["vm_seconds"], refused["vm_seconds"], web["vm_seconds"]) == (0, 0, 0)
    assert dry["vm"] is None and refused["runner_seconds"] == 0 and refused["first_job_at"] is None
    assert web["vm"] is None and web["vm_usd_per_hour"] is None and web["runner_seconds"] == 600
    # A job name from an old /bench comment run: cost records still have to read those.
    assert _record([_job("Read the /bench comment", "10:00:00", "10:00:00", conclusion="skipped")]) is None


def test_every_attempt_counts_once_and_a_bench_comment_has_no_commit() -> None:
    jobs = [_start(), _stop(),
            _start(attempt=2), _stop(attempt=2),  # copies of attempt 1's jobs
            _start("13:00:00", "13:01:00", attempt=2), _stop("13:10:00", "13:10:00", attempt=2)]
    record = _record(jobs, run_attempt=2, event="issue_comment")
    assert record["vm_seconds"] == 3600 + 600 and record["git_sha"] is None and record["attempt"] == 2
    assert _record([_start()], status="in_progress", conclusion=None)["vm_seconds"] is None


def test_a_paid_job_that_ran_again_in_a_later_attempt_expects_its_own_report() -> None:
    first = _job("Run the web tasks", "10:00:00", "10:10:00")
    listed = _job("Run the web tasks", "10:00:00", "10:10:00", attempt=2)  # the same execution, listed again
    again = _job("Run the web tasks", "13:00:00", "13:10:00", attempt=2)
    assert _gaps([first, listed], [_stored("k")], run_attempt=2) == []
    assert _gaps([first, again], [_stored("k")], run_attempt=2) == ["cells_without_report"]
    assert _gaps([first, again], [_stored("k1"), _stored("k2")], run_attempt=2) == []

def test_a_full_list_run_owes_a_report_only_when_its_paid_job_ran() -> None:
    jobs = _workflow("osworld-full-bench.yml")["jobs"]
    bench = _job(jobs["bench"]["name"], "10:03:00", "10:59:00", labels=["operon-osworld-77-1-x"])
    record = _record([_start(), bench, _stop()])
    assert record["vm_seconds"] == 3600 and record["paid_cells"] == 1
    assert _gaps([_start(), bench, _stop()]) == ["no_report"]
    assert _gaps([_start(), bench, _stop()], [_stored("k", "osworldfull")]) == []  # a resumed part is one report too
    skipped = _job(jobs["bench"]["name"], "10:00:00", "10:00:00", conclusion="skipped")
    dry = [_start(step="skipped"), skipped, _stop(step="skipped")]
    assert _record(dry)["vm_seconds"] == 0 and _gaps(dry) == ["no_paid_task_ran"]


def test_each_split_part_of_the_full_list_owes_its_own_report() -> None:
    """KAN-579: GitHub names each matrix job after its values, and hosted parts start no VM."""
    name = _workflow("osworld-full-bench.yml")["jobs"]["split"]["name"]
    parts = [_job(f"{name} ({k}, {k}/2, 1, 0.50)", "10:00:00", "10:30:00", labels=["ubuntu-latest"]) for k in (1, 2)]
    record = _record(parts)
    assert record["paid_cells"] == 2 and record["vm"] is None and record["runner_seconds"] == 3600
    assert _gaps(parts, [_stored("a", "osworldfull")]) == ["cells_without_report"]
    assert _gaps(parts, [_stored("a", "osworldfull"), _stored("b", "osworldfull")]) == []


@pytest.mark.parametrize("runner, owed", [("GitHub Actions 2", 2), ("", 1), (None, 1)])
def test_a_split_part_that_lost_its_runner_still_owes_a_report(runner, owed) -> None:
    """KAN-579: it lists no steps but was given a runner, and may have paid, as the workflow's `earlier` job holds. One
    that never got a runner (its Approve was refused) did not."""
    name = _workflow("osworld-full-bench.yml")["jobs"]["split"]["name"]
    ran = _job(f"{name} (1, 1/2)", "10:00:00", "10:30:00", steps=[("Run the tasks", "success")])
    lost = {**_job(f"{name} (2, 2/2)", "10:00:00", "10:30:00", conclusion="failure"), "runner_name": runner}
    assert _record([ran, lost])["paid_cells"] == owed
    assert _gaps([ran, lost], [_stored("a", "osworldfull")]) == (["cells_without_report"] if owed == 2 else [])


@pytest.mark.parametrize("name", ["Run the web tasks", "Run the sanity tasks", "Run the OSWorld tasks"])
def test_any_paid_job_that_lost_its_runner_still_owes_a_report(name) -> None:
    """KAN-713: like a split part. One refused at Approve was given no runner and counts 0."""
    lost = {**_job(name, "10:00:00", "10:30:00", conclusion="failure"), "runner_name": "GitHub Actions 2"}
    assert _record([lost])["paid_cells"] == 1
    assert _gaps([lost]) == ["no_report"]
    refused = {**lost, "runner_name": ""}
    setup = _job("Check the limits", "09:00:00", "09:01:00", steps=[("Check", "success")])
    assert _record([setup, refused])["paid_cells"] == 0
    assert _gaps([setup, refused]) == ["no_paid_task_ran"]


def test_a_lost_vm_or_grader_job_reads_as_unknown_never_as_none() -> None:
    def lost(name: str, **more) -> dict:
        return {**_job(name, "10:00:00", "10:30:00", conclusion="failure"), "runner_name": "x", **more}

    record = _record([lost("Start the Google Cloud VM")])
    assert (record["vm_seconds"], record["vm_cost_usd"]) == (None, None)
    assert _record([lost("Run the web tasks", labels=["self-hosted"])])["vm_cost_usd"] is None
    assert _record([lost("Grade with the official grader")])["grader_ran"]


def test_a_run_without_a_report_is_saved_and_the_cost_of_reports_is_summed(tmp_path) -> None:
    run_file, jobs_file = tmp_path / "run.json", tmp_path / "jobs.json"
    run_file.write_text(json.dumps(_run()), encoding="utf-8")
    jobs_file.write_text("\n".join(json.dumps(j) for j in (_start(), _stop())) + "\n", encoding="utf-8")

    conn = _Conn()
    assert import_run_cost(run_file, jobs_file, conn) == 77
    sql, row = conn.calls[-1]
    assert "INSERT INTO run_costs" in sql and row["model_cost_usd"] is None and row["report_keys"] is None
    assert row["vm_seconds"] == 3600 and json.loads(row["jobs"])[0]["name"] == "Start the Google Cloud VM"

    conn = _Conn(reports=[_stored("k1", cost_usd=1.25), _stored("k2", cost_usd=0.5)])
    import_run_cost(run_file, jobs_file, conn)
    assert conn.calls[-1][1]["model_cost_usd"] == 1.75 and json.loads(conn.calls[-1][1]["report_keys"]) == ["k1", "k2"]
    assert conn.calls[-1][1]["model_cost_gaps"] == "[]"  # complete: an empty list, not NULL
    conn = _Conn(reports=[_stored("k1", cost_usd=1.25), _stored("k2", cost_usd=None)])
    import_run_cost(run_file, jobs_file, conn)
    assert conn.calls[-1][1]["model_cost_usd"] is None
    assert json.loads(conn.calls[-1][1]["model_cost_gaps"]) == ["report_without_cost"]


def _stored(key: str, mode: str = "osworld", **summary) -> tuple:
    return key, mode, {"cost_usd": 1.0, **summary}


def _gaps(jobs, reports=(), **run) -> list[str]:
    conn = _Conn(reports=list(reports))
    write_run_cost(conn, _record(jobs, **run))
    return json.loads(conn.calls[-1][1]["model_cost_gaps"])


def test_a_model_cost_that_lacks_something_says_so() -> None:
    web = _job("Run the web tasks", "10:00:00", "10:10:00")
    assert _gaps([web]) == ["no_report"]
    start = _job("Start the Google Cloud VM", "10:00:00", "10:05:00")
    assert _gaps([start]) == ["no_paid_task_ran"]  # nothing paid ran, so no report was lost
    conn = _Conn()
    write_run_cost(conn, _record([start]))
    assert conn.calls[-1][1]["model_cost_usd"] is None
    assert _gaps([web], [_stored("k", tasks_without_usage=0, unpriced_calls=0, calls_without_tokens=0)]) == []
    assert _gaps([web], [_stored("k", "mind2web")]) == ["grader_cost_unknown"]
    assert _gaps([web, _job("Grade with the official grader", "10:10:00", "10:20:00")], [_stored("k")]) == [
        "grader_cost_unknown"]
    grade = _job("Grade with the official grader", "10:10:00", "10:20:00")
    recorded = _stored("k", "mind2web", judge_cost_usd=0.01)
    assert _gaps([web, grade], [recorded]) == []
    assert _gaps([web, grade], [_stored("k", "mind2web", judge_cost_usd=None)]) == ["grader_cost_unknown"]
    assert _gaps([web, grade], [recorded, _stored("l", "mind2web")]) == ["grader_cost_unknown"]
    assert _gaps([web], [_stored("k", tasks_without_usage=1, unpriced_calls=2, calls_without_tokens=1,
                                 steps_without_usage=1, incomplete=True)]) == [
        "calls_without_price", "calls_without_tokens", "incomplete_report", "steps_without_usage",
        "tasks_without_usage"]
    cells = [_job(f"cell {n} / Run the OSWorld tasks", "10:00:00", "10:10:00") for n in "AB"]
    assert _gaps(cells, [_stored("k")]) == ["cells_without_report"]
    assert _gaps([web], [_stored("k")], status="in_progress", conclusion=None) == ["run_not_finished"]


def test_the_paid_job_names_the_gaps_read_are_the_workflows_own() -> None:
    from evals import run_costs

    # every workflow the import follows, read from its own trigger list, so a new benchmark cannot be left out
    importer = _workflow("dashboard-data.yml")
    followed = set(importer.get("on", importer.get(True))["workflow_run"]["workflows"])
    files = [p.name for p in (ROOT / ".github" / "workflows").glob("*.yml") if _workflow(p.name).get("name") in followed]
    assert len(files) == len(followed)
    jobs = [j for f in files for j in _workflow(f)["jobs"].values()]
    known = set(run_costs.PAID_JOBS) | set(run_costs.GRADER_JOBS)
    assert known <= {j.get("name") for j in jobs}
    # and every task job behind the paid Approve is one of them, or its missing report raises no gap
    assert {j["name"] for j in jobs if j.get("environment") == "paid-runs" and j["name"].startswith("Run ")} <= known


def test_a_newer_answer_replaces_the_row_whole_and_an_older_attempt_never_does() -> None:
    conn = _Conn()
    write_run_cost(conn, _record([_start()]))
    sql = conn.calls[-1][0]
    assert "COALESCE(EXCLUDED.vm_seconds" not in sql
    for column in ("vm_seconds", "vm_cost_usd", "detail", "runner_seconds", "jobs", "report_keys", "model_cost_usd",
                   "model_cost_gaps", "attempt"):
        assert f"{column} = EXCLUDED.{column}" in sql
    assert "WHERE COALESCE(EXCLUDED.attempt, 1) >= COALESCE(run_costs.attempt, 1)" in sql
    assert "(EXCLUDED.conclusion IS NOT NULL OR run_costs.conclusion IS NULL)" in sql


def test_the_run_costs_table_grants_select_only_when_the_role_exists() -> None:
    from evals.dashboard import RUN_COSTS_SCHEMA

    guard = RUN_COSTS_SCHEMA.index("IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'dashboard_ro')")
    grant = RUN_COSTS_SCHEMA.index("GRANT SELECT ON run_costs TO dashboard_ro")
    assert RUN_COSTS_SCHEMA.index("DO $$") < guard < grant < RUN_COSTS_SCHEMA.index("END IF")


def _workflow(name: str) -> dict:
    return yaml.safe_load((ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8"))


def test_the_job_and_step_names_the_vm_time_reads_are_the_workflows_own() -> None:
    from evals import run_costs

    parts = (("osworld-vm-start.yml", run_costs.VM_START_JOB, run_costs.VM_START_STEP),
             ("osworld-vm-stop.yml", run_costs.VM_STOP_JOB, run_costs.VM_STOP_STEP))
    for file, job, step in parts:
        steps = next(j for j in _workflow(file)["jobs"].values() if j.get("name") == job)["steps"]
        assert step in [s.get("name") for s in steps], (file, step)
    start = _workflow("osworld-vm-start.yml")["jobs"]["start-vm"]["steps"]
    assert run_costs.VM_START_STOP_STEP in [s.get("name") for s in start]
    for engine in ("osworld-bench.yml", "osworld-full-bench.yml", "osworld-v2-bench.yml", "waa-bench.yml"):
        for file, job, _ in parts:  # the job that calls the shared part has the same name, so the record finds it
            caller = next(j for j in _workflow(engine)["jobs"].values() if str(j.get("uses", "")).endswith(file))
            assert caller["name"] == job, (engine, file)


def test_the_import_workflow_saves_every_runs_cost_and_only_warns() -> None:
    steps = _workflow("dashboard-data.yml")["jobs"]["import"]["steps"]
    step = next(s for s in steps if s.get("name") == "Save what the run cost")
    assert step["if"].startswith("always() && ")
    assert "filter=all" in step["run"] and "--paginate" in step["run"] and "::warning::" in step["run"]
    assert "${{" not in step["run"] and "[0-9]+" in step["run"]
    names = [s.get("name") for s in steps]
    assert names.index("Save what the run cost") > names.index("Import the requested runs")


def test_the_import_flags_calls_that_had_no_price(tmp_path) -> None:
    _run_folder(tmp_path)
    raw = {**_report(_result("a", usage=br.run_usage("abc12345", tmp_path))), "suite_size": 1}
    report = prepare(raw, {})
    summary = report["summary"]
    assert (summary["unpriced_calls"], summary["unpriced_models"]) == (1, ["claude-opus-5-5"])
    assert summary["calls_without_tokens"] == 1
    assert report["config"]["flagged"].startswith("1 model calls had no price (claude-opus-5-5)")


def test_a_bucket_whose_every_call_is_unpriced_has_no_cost(tmp_path) -> None:
    run = tmp_path / "abc12345"
    _usage_file(run / "step_1" / "computer_use_usage.json", model="m-x", input_tokens=10, estimated_cost_usd=None)
    _usage_file(run / "step_2" / "done_check_usage.json", estimated_cost_usd=None)
    usage = br.run_usage("abc12345", tmp_path)
    assert usage["cost_usd"] is None and usage["by_model"]["m-x"]["cost_usd"] is None
    assert usage["by_kind"]["done_check"]["cost_usd"] is None
    nothing_called = {"calls": 0, "cost_usd": 0.0, "by_model": {}, "by_kind": {}}
    assert br.merge_usage([br.clean_usage(nothing_called), usage])["cost_usd"] is None
    _usage_file(run / "step_3" / "computer_use_usage.json", input_tokens=10, estimated_cost_usd=0.5)
    partly = br.run_usage("abc12345", tmp_path)
    assert partly["cost_usd"] == 0.5 and partly["unpriced_calls"] == 1


def test_a_webgames_import_fills_the_token_columns_and_the_run_sums(tmp_path) -> None:
    _run_folder(tmp_path)
    usage = br.run_usage("abc12345", tmp_path)
    row = {"task_id": "one", "title": "One", "skill": "click", "run_id": "abc12345", "passed": True, "status": "passed",
           "cost_usd": 0.0023, "seconds": 5, "steps": 2, "usage": usage}
    report = prepare({"benchmark": "webgames-base", "started_at": "20261220T010203Z", "complete": True,
                      "budget_stop": False, "summary": {"tasks": 1, "cost_usd": 0.0023}, "results": [row],
                      "prices": br.run_prices([row], "20261220T010203Z")}, {})
    _, [task] = to_rows(report)
    assert task["usage"] == usage and task["input_tokens"] == usage["input_tokens"] and "usage" not in task["result"]
    summary = report["summary"]
    assert summary["calls"] == usage["calls"] and summary["by_model"] and summary["by_kind"]
    assert summary["prices"] and summary["tasks_without_usage"] == 0


def test_grounding_saves_unknown_tokens_as_unknown_and_the_prices(tmp_path) -> None:
    from evals import grounding

    def sample(**usage) -> grounding.SampleResult:
        record = types.SimpleNamespace(model="gemini-3.6-flash", **usage)
        return grounding.SampleResult(
            id="s", set="v2-web", data_type="t", source="x", instruction="i", outcome="hit", x=1, y=1,
            bbox=[0, 0, 2, 2], distance_px=0.0, image_width=2, image_height=2, seconds=1.0,
            cost_usd=record.estimated_cost_usd or 0.0, input_tokens=record.input_tokens, output_tokens=None,
            cache_read_tokens=None, cache_write_tokens=None, detail="", usage=br.call_usage(record))

    summary = grounding.summarize([
        sample(input_tokens=10, output_tokens=3, thoughts_tokens=2, estimated_cost_usd=0.001),
        sample(input_tokens=None, estimated_cost_usd=None)])
    assert summary["cache_read_tokens"] is None and summary["input_tokens"] == 10
    report = {"kind": "grounding", "started_at": "20261220T010203Z", "model": "gemini-3.6-flash", "samples": [],
              "summary": summary, "prices": br.run_prices([{"usage": summary["usage"]}], "20261220T010203Z")}
    stored = prepare(report, {})["summary"]
    assert (stored["output_tokens"], stored["thoughts_tokens"], stored["cache_read_tokens"]) == (5, 2, None)
    assert (stored["calls"], stored["calls_without_tokens"]) == (2, 1)
    assert stored["by_model"]["gemini-3.6-flash"]["input_tokens"] == 10
    assert stored["by_kind"]["acting"]["requests"] == 2
    assert stored["prices"]["gemini-3.6-flash"]["input"] > 0


def test_a_grounding_sample_keeps_unknown_tokens_null(tmp_path) -> None:
    import asyncio
    import io

    from PIL import Image

    from evals import grounding

    image = io.BytesIO()
    Image.new("RGB", (4, 4)).save(image, "PNG")

    def broken(sample):
        raise RuntimeError("no backend")

    sample = grounding.Sample(id="s", set="v2-web", data_type="t", source="x", instruction="i", bbox=(0, 0, 2, 2),
                              image="s.png")
    result = asyncio.run(grounding.run_sample(sample, image.getvalue(), broken, tmp_path))
    assert result.input_tokens is None and result.output_tokens is None
    assert result.usage["calls_without_tokens"] == 1 and result.usage["cost_usd"] is None


def test_the_price_file_prices_cache_writes_where_the_provider_bills_them() -> None:
    from operon.models.usage import _ANTHROPIC_CACHE_WRITE_MULTIPLIER as multiplier

    models = json.loads((ROOT / "evals" / "model_prices.json").read_text(encoding="utf-8"))["models"]
    claude = models["claude-opus-5-5"]
    assert claude["cache_write"] == pytest.approx(claude["input"] * multiplier)
    assert models["gemini-3.6-flash"]["cache_write"] is None
    for name in ("gpt-6.1-sol", "gpt-6.2-sol", "gpt-6.3-astra"):
        assert models[name]["cache_write"] == pytest.approx(models[name]["input"] * 1.25), name
    priced = br.run_prices([{"usage": {"by_model": {"claude-opus-5-5": {}}}}], "20261220T000000Z")
    assert br.clean_prices(priced)["claude-opus-5-5"]["cache_write"] == claude["cache_write"]


@pytest.mark.parametrize("benchmark", ["osworld", "mind2web"])
def test_a_task_cut_off_by_ctrl_c_still_leaves_a_row_with_its_spend(tmp_path, benchmark) -> None:
    runs, results = tmp_path / "runs", []
    _usage_file(runs / "old00000" / "step_1" / "computer_use_usage.json", estimated_cost_usd=9.0)

    def row(run_id: str) -> dict:
        if benchmark == "osworld":
            return br.error_result({"domain": "d", "id": "i"}, "stopped", "stopped", run_id=run_id)
        from evals import mind2web

        task = {"task_id": "t1", "level": "easy", "website": "https://example.com", "confirmed_task": "x"}
        return mind2web.stopped_result(task, run_id)

    with pytest.raises(KeyboardInterrupt), br.record_stopped_task(str(runs), results, row):
        _run_folder(runs)
        (runs / "001").mkdir()  # a folder that is no run (OSWorld 2.0's task folders) adds nothing
        raise KeyboardInterrupt
    [stopped] = results
    assert (stopped["run_id"], stopped["status"], stopped["error"]) == ("abc12345", "error", "stopped")
    assert stopped["cost_usd"] == 0.0023 and stopped["usage"]["calls"] == 5
    assert stopped["unreadable_usage_files"] == 1


@pytest.mark.parametrize("benchmark", ["osworld", "mind2web", "webarena", "webgames", "vpibench"])
def test_a_cut_off_row_counts_the_step_folders_its_runs_made(tmp_path, benchmark) -> None:
    from evals import mind2web, vpi_bench, webgames
    from evals import webarena as w

    def row(run_id: str) -> dict:
        if benchmark == "osworld":
            return br.error_result({"domain": "d", "id": "i"}, "stopped", "stopped", run_id=run_id)
        if benchmark == "mind2web":
            return mind2web.stopped_result(
                {"task_id": "t1", "level": "easy", "website": "https://example.com", "confirmed_task": "x"}, run_id)
        if benchmark == "vpibench":
            return vpi_bench.stopped_result(vpi_bench.CASES[0], run_id)
        if benchmark == "webgames":
            return webgames.stopped_result({"task_id": "one", "title": "One", "skill": "click"}, run_id)
        return w.stopped_result({"task_id": 1, "task_type": "retrieve", "intent": "x",
                                 "start_urls": ["__SHOPPING_ADMIN__"]}, run_id)

    runs, results = tmp_path / "runs", []
    (runs / "old00000" / "step_1").mkdir(parents=True)  # an earlier task's run adds nothing
    with pytest.raises(KeyboardInterrupt), br.record_stopped_task(str(runs), results, row):
        for step in ("abc12345/step_1", "abc12345/step_2", "def67890/step_1"):
            (runs / step).mkdir(parents=True)
        raise KeyboardInterrupt
    assert results[0]["steps"] == 3


def test_a_suite_stopped_mid_task_saves_the_row_and_stays_incomplete(tmp_path) -> None:
    spec = types.SimpleNamespace(prog="osworld", benchmark="osworld-verified-subset", title="OSWorld", hybrid=False, client_password="",
                                 planning=False, exact_task=False)
    args = types.SimpleNamespace(done_check="off", out=str(tmp_path), max_cost_usd=0, model="", gemini_model="")

    def run_task(env, task, *, runs_root, logs_dir):
        _run_folder(Path(runs_root))
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        br.run_suite(spec, args, [{"domain": "d", "id": "i"}], suite_size=1, model_id=None, env_factory=object,
                     run_task=run_task)
    report = json.loads(next(tmp_path.glob("osworld-*.json")).read_text(encoding="utf-8"))
    assert report["complete"] is False and report["results"][0]["cost_usd"] == 0.0023
    assert (report["summary"]["tasks"], report["summary"]["success_rate"]) == (0, None)


@pytest.mark.parametrize("finished, shown", [(0, (None, 0, None)), (1, (1, 1, 1.0))])
def test_an_osworld_task_cut_off_mid_run_is_not_counted_in_the_rate(finished, shown) -> None:
    ok = {**_result("a"), "status": "passed", "score": 1.0}
    cut = {**_result("b"), "passed": False, "status": "error", "score": 0.0, "cut_off": True}
    rows = [ok] * finished + [cut]
    summary = br.summarize(rows)
    report = prepare({**_report(*rows), "summary": summary, "complete": False}, {})
    stored = report["summary"]
    assert (stored["passed"], stored["tasks"], stored["success_rate"]) == shown
    assert stored["error"] == 0 and stored["cost_usd"] == 0.005 * len(rows)  # the spend still counts
    assert report["config"]["flagged"].startswith("incomplete" if finished else "no score")


@pytest.mark.parametrize("finished, means", [(0, (None, None, None)), (1, (1.0, 1.0, 6.0))])
def test_a_cut_off_osworld_2_task_is_marked_and_left_out_of_every_mean(tmp_path, finished, means) -> None:
    numbers = ["001", "002"]
    # OSWorld 2.0's own layout: the runs sit one level deeper, in a folder per task.
    _run_folder(tmp_path / "raw" / f"{osworld_v2.SPEC.prog}-runs" / "002")
    done = [osworld_v2.public_row({"id": "001", "status": "passed", "score": 1.0, "steps": 6, "cost_usd": 0.5},
                                  numbers)] * finished
    [cut] = osworld_v2.unfinished_rows(tmp_path, numbers, done)  # 001 never started: no row for it
    assert cut["id"] == "002" and cut["cut_off"] is True and cut["cost_usd"] == 0.0023
    assert osworld_v2.public_row(cut, numbers) == cut
    assert "cut_off" not in osworld_v2.public_row({**cut, "cut_off": "yes"}, numbers)
    report = osworld_v2.public_report({}, done + [cut], osworld_v2.build_parser().parse_args([]), planned=2,
                                      suite_size=2, complete=False, started_at="20261201T101500Z")
    summary = report["summary"]
    assert (summary["success_rate"], summary["mean_score"], summary["mean_steps"]) == means
    assert summary["cost_usd"] == round(0.0023 + 0.5 * finished, 4)
    run = prepare(report, {})
    assert run["summary"]["tasks"] == run["summary"]["success"] == finished and run["summary"]["error"] == 0


def test_a_cut_off_task_gets_no_recording_and_its_video_is_not_a_fail(tmp_path) -> None:
    (tmp_path / "osworld-runs" / "r1").mkdir(parents=True)
    cut = {"domain": "d", "id": "abcd1234-ffff", "run_id": "r1", "passed": False, "score": 0.0, "cut_off": True}
    calls: list[list[str]] = []

    def run(cmd, **kw):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="{}", stderr="")

    assert osworld.save_recordings([cut], tmp_path, "py", run=run) == 0 and calls == []
    assert osworld.save_task_videos([cut], tmp_path, "py", run=run) == 1
    [cmd] = calls
    assert cmd[cmd.index("--verdict") + 1] == "cut-off" and cmd[cmd.index("--out") + 1].endswith("abcd1234-cut-off.mp4")


def test_a_merged_usage_files_requests_are_all_counted(tmp_path) -> None:
    """From the step file to the dashboard's summary: a file holding a zoom or a retry is several calls. A file
    without ``request_count`` (an older Operon) is at least one, and says its count is not known."""
    run = tmp_path / "abc12345"
    _usage_file(run / "step_1" / "computer_use_usage.json", request_count=3, input_tokens=10, estimated_cost_usd=0.5)
    _usage_file(run / "step_2" / "computer_use_usage.json", request_count=2, input_tokens=10, estimated_cost_usd=None)
    _usage_file(run / "step_3" / "computer_use_usage.json", input_tokens=10, estimated_cost_usd=0.25)
    usage = br.run_usage("abc12345", tmp_path)

    assert (usage["calls"], usage["unpriced_calls"], usage["calls_without_count"]) == (6, 2, 1)
    assert (usage["input_tokens"], usage["cost_usd"]) == (30, 0.75)
    assert usage["by_model"]["gemini-3.6-flash"]["calls"] == usage["by_kind"]["acting"]["calls"] == 6
    assert br.clean_usage(usage) == usage

    report = {"summary": {}, "results": [{"usage": usage}]}
    add_usage(report, None)
    assert (report["summary"]["calls"], report["summary"]["calls_without_count"]) == (6, 1)
    assert report["summary"]["by_model"]["gemini-3.6-flash"]["requests"] == 6


def test_a_grounding_records_requests_are_all_counted() -> None:
    record = types.SimpleNamespace(model="gemini-3.6-flash", request_count=2, input_tokens=10, estimated_cost_usd=0.1)
    usage = br.call_usage(record)
    assert (usage["calls"], usage["calls_without_count"]) == (2, 0)
    assert (br.call_usage(None)["calls"], br.call_usage(None)["calls_without_count"]) == (1, 1)


def test_a_machine_that_died_with_nothing_uploaded_costs_an_unknown_amount_on_models_never_zero() -> None:
    """KAN-543: the run_costs row keeps the VM's cost; the model cost is unknown, with the reason."""
    conn = _Conn()
    write_run_cost(conn, _record([_start(), _job("Run the OSWorld tasks", "10:03:00", "10:59:00", conclusion="failure",
                                                 steps=[("Run the tasks", "failure")],
                                                 labels=["operon-osworld-77-1-x"]), _stop()]))
    row = conn.calls[-1][1]
    assert row["vm_cost_usd"] > 0 and row["model_cost_usd"] is None
    assert json.loads(row["model_cost_gaps"]) == ["no_report"]
