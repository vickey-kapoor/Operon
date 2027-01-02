"""The eval dashboard's data step: live_bench reports in, database rows out."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pytest

from evals import osworld_v2
from evals.dashboard import (
    BLOB_SCRIPT,
    UnusableReport,
    add_change,
    attach_traces,
    check_alerts,
    find_reports,
    import_reports,
    main,
    prepare,
    run_key,
    to_rows,
    trace_files,
)
from evals.leaderboard.changes import (
    DROP_POINTS,
    change_line,
)


def _report(**top) -> dict:
    report = {
        "suite": "full",
        "mode": "browser",
        "started_at": "20261024T012945Z",
        "browser_model": "server default",
        "judge_model": "gemini-3.5-flash",
        "summary": {"tasks": 2, "success": 1, "success_rate": 0.5, "mean_seconds": 30.0},
        "results": [
            {"task": "click_link", "outcome": "success", "final_screenshot": "/runner/step_1/after.png"},
            {"task": "go_back", "outcome": "failure", "final_screenshot": "-"},
        ],
    }
    report.update(top)
    return report


def test_prepare_reads_the_reports_own_backend_and_drops_runner_paths() -> None:
    report = prepare(
        _report(backend="computer_use", browser_model="gemini-3.5-flash", harness_profile="thin"),
        {"github_run_url": "https://github.com/o/r/actions/runs/1"},
    )
    assert report["config"] == {
        "backend": "computer_use",
        "harness_profile": "thin",
        "model": "gemini-3.5-flash",
        "github_run_url": "https://github.com/o/r/actions/runs/1",
    }
    assert all("final_screenshot" not in r for r in report["results"])
    assert run_key(report) == "browser-full-computer_use-thin-20261024T012945Z"


def test_prepare_ignores_server_default_and_takes_overrides_for_old_reports() -> None:
    report = prepare(_report(backend="server default"), {"backend": "computer_use", "model": "gemini-3.5-flash", "flagged": None})
    assert report["config"] == {"backend": "computer_use", "model": "gemini-3.5-flash", "harness_profile": "full"}


def test_prepare_records_the_season_a_run_belongs_to_without_held_out_names() -> None:
    season = {
        "season": 1, "suite": "long", "season_hash": "abc", "operon_commit": "6ac35e2",
        "operon_settings": {"OPERON_HARNESS_PROFILE": "thin"}, "held_out_skipped": False,
        "held_out": {"run": 3, "passed": 2, "outcomes": {"success": 2, "missed": 1}, "cost_usd": 0.4},
    }
    config = prepare(_report(backend="computer_use", season=season), {})["config"]
    assert {k: config[k] for k in ("season", "season_suite", "season_hash", "operon_commit", "season_held_out")} == {
        "season": 1, "season_suite": "long", "season_hash": "abc", "operon_commit": "6ac35e2",
        "season_held_out": {"run": 3, "passed": 2},
    }
    assert "season_working_only" not in config and "operon_settings" not in config
    skipped = prepare(_report(backend="computer_use", season={**season, "held_out_skipped": True, "held_out": None}), {})
    assert skipped["config"]["season_working_only"] is True and "season_held_out" not in skipped["config"]
    assert "season" not in prepare(_report(backend="computer_use"), {})["config"]


def test_desktop_reports_without_a_mode_are_keyed_as_desktop() -> None:
    old = _report(suite="desktop-smoke", desktop_model="gemini-2.5-flash")
    del old["mode"]  # reports from before desktop mode existed
    report = prepare(old, {"backend": "json"})
    assert report["mode"] == "desktop"
    assert run_key(report).startswith("desktop-smoke-json-full-")


def test_hybrid_reports_keep_their_mode_and_drop_the_suite_prefix() -> None:
    report = prepare(_report(suite="hybrid-core", mode="hybrid", hybrid_model="gemini-3.5-flash",
                             backend="computer_use", harness_profile="full"), {})
    assert report["mode"] == "hybrid" and report["config"]["model"] == "gemini-3.5-flash"
    assert run_key(report).startswith("hybrid-core-computer_use-full-")
    no_mode = _report(suite="hybrid-smoke")
    del no_mode["mode"]
    assert prepare(no_mode, {"backend": "json"})["mode"] == "hybrid"


def _artifacts(tmp_path):
    artifacts = tmp_path / "artifacts" / "bench-computer_use" / ".var" / "bench"
    artifacts.mkdir(parents=True)
    (artifacts / "full-20261024T012945Z.json").write_text(json.dumps(_report(backend="computer_use")))
    (artifacts / "partial-20261024T020000Z.json").write_text(json.dumps(_report(started_at="20261024T020000Z")))
    (artifacts / "state.json").write_text(json.dumps({"status": "succeeded"}))
    return tmp_path / "artifacts"


def test_find_reports_includes_partial_runs_and_skips_other_json(tmp_path) -> None:
    artifacts = _artifacts(tmp_path)
    assert [p.name for p in find_reports([artifacts])] == ["full-20261024T012945Z.json", "partial-20261024T020000Z.json"]
    assert [p.name for p in find_reports([artifacts], include_partial=False)] == ["full-20261024T012945Z.json"]


def test_partial_incomplete_and_unpriced_runs_are_flagged_but_kept() -> None:
    assert prepare(_report(partial=True), {})["config"]["flagged"] == "partial run (--only / --category)"
    incomplete = prepare(_report(complete=False, tasks_planned=44), {})
    assert incomplete["config"]["flagged"] == "incomplete: the run ended after 2 of 44 tasks (crashed, timed out or cancelled)"
    assert "flagged" not in prepare(_report(complete=True), {})["config"]
    summary = {"tasks": 2, "success": 1, "unpriced_calls": 3, "unpriced_models": ["gemini-new-model"]}
    assert prepare(_report(summary=summary), {})["config"]["flagged"] == (
        "3 model calls had no price (gemini-new-model): their cost counts as $0"
    )
    gaps = {"tasks": 2, "success": 1, "steps_without_usage": 2, "unreadable_usage_files": 1}
    assert prepare(_report(summary=gaps), {})["config"]["flagged"] == (
        "2 steps had no usage file and 1 usage files were unreadable: their cost counts as $0"
    )


def _grounding_report() -> dict:
    return {
        "kind": "grounding", "suite": "grounding", "started_at": "20261027T050131Z",
        "backend": "computer_use", "model": "gemini-3.5-flash", "effort": "low", "budget_stop": None,
        "summary": {"samples": 300, "hit": 267, "miss": 24, "no_click": 9, "error": 0, "accuracy": 0.89,
                    "mean_seconds": 2.91, "cost_usd": 3.2, "cost_per_sample_usd": 0.010667,
                    "input_tokens": 1200, "output_tokens": 24731, "cache_read_tokens": 1144525, "cache_write_tokens": 494336},
        "samples": [{"id": "v2-desktop-1", "outcome": "hit", "cost_usd": 0.01}],
    }


def test_grounding_reports_are_imported_as_cost_only_runs(tmp_path) -> None:
    (tmp_path / "grounding-20261027T050131Z.json").write_text(json.dumps(_grounding_report()))
    assert [p.name for p in find_reports([tmp_path])] == ["grounding-20261027T050131Z.json"]
    report = prepare(_grounding_report(), {})
    run, tasks = to_rows(report)
    assert (run["mode"], run["suite"], run["backend"], run["model"]) == ("grounding", "grounding", "computer_use", "gemini-3.5-flash")
    assert run["key"] == "grounding-grounding-computer_use-grounding-20261027T050131Z"
    assert run["summary"]["cost_usd"] == 3.2 and run["summary"]["judge_cost_usd"] == 0.0
    assert (run["summary"]["tasks"], run["summary"]["success"]) == (300, 267)
    assert tasks == []


def _osworld_report(started_at: str | None = "20261129T101500Z") -> dict:
    """The shape evals/bench_runner.py writes for an OSWorld run (run_one and error_result results)."""
    common = {"run_id": "r", "log": None, "run_status": "done", "done_checks": None, "steps_without_usage": 0,
              "unreadable_usage_files": 0}
    results = [
        {**common, "domain": "chrome", "id": "aaaa1111", "score": 1.0, "passed": True, "cost_usd": 0.12, "seconds": 300,
         "note": "operon exit 0", "status": "passed", "stop_reason": "done", "error": None, "failure_cause": None},
        {**common, "domain": "gimp", "id": "bbbb2222", "score": 0.0, "passed": False, "cost_usd": 0.2, "seconds": 600,
         "note": "operon exit 0", "status": "failed", "stop_reason": "done", "error": None, "failure_cause": "wrong_result"},
        {"domain": "os", "id": "cccc3333", "score": 0.0, "passed": False, "run_id": None, "cost_usd": 0.0, "seconds": 5,
         "note": "reset error: boom", "log": None, "status": "error", "stop_reason": None, "run_status": None,
         "error": "RuntimeError: boom", "failure_cause": "bench_error"},
    ]
    report = {
        "benchmark": "osworld-verified-subset", "harness": "thin", "auto_confirm": True, "model": "", "done_check": False,
        "label": "Gemini · OSWorld",
        "summary": {"tasks": 3, "passed": 1, "errors": 1, "timed_out": 0, "by_cause": {"wrong_result": 1, "bench_error": 1},
                    "success_rate": 0.333, "cost_usd": 0.32, "steps_without_usage": 0, "unreadable_usage_files": 0,
                    "by_domain": {"chrome": "1/1", "gimp": "0/1", "os": "0/1"}},
        "results": results,
    }
    if started_at:
        report["started_at"] = started_at
    return report


def test_osworld_reports_are_imported_with_outcomes(tmp_path) -> None:
    (tmp_path / "osworld-20261129T101500.json").write_text(json.dumps(_osworld_report()))
    assert [p.name for p in find_reports([tmp_path])] == ["osworld-20261129T101500.json"]
    run, tasks = to_rows(prepare(_osworld_report(), {}))
    assert (run["mode"], run["suite"], run["backend"], run["model"]) == ("osworld", "osworld", "computer_use", "gemini-3.5-flash")
    assert run["harness_profile"] == "thin" and run["started_at"] == datetime(2026, 11, 29, 10, 15, tzinfo=timezone.utc)
    assert run["summary"]["success"] == 1 and run["summary"]["success_rate"] == 0.333
    assert [t["task"] for t in tasks] == ["chrome/aaaa1111", "gimp/bbbb2222", "os/cccc3333"]
    assert [t["outcome"] for t in tasks] == ["success", "failure", "error"]
    assert [t["category"] for t in tasks] == ["chrome", "gimp", "os"]
    assert tasks[1]["result"]["failure_cause"] == "wrong_result" and tasks[2]["result"]["error"] == "RuntimeError: boom"
    assert run["flagged"] == "partial: 3 of 25 tasks"  # a pilot never replaces the full run
    assert run["summary"]["mean_seconds"] == 301.67


def test_osworld_report_without_started_at_uses_the_file_name_stamp_and_a_stable_key() -> None:
    old = _osworld_report(started_at=None)
    first, _ = to_rows(prepare(old, {}, "20261129T101500"))
    again, _ = to_rows(prepare(_osworld_report(started_at=None), {}, "20261129T101500"))
    with_stamp, _ = to_rows(prepare(_osworld_report(), {}))
    assert first["key"] == again["key"] == with_stamp["key"] == "osworld-osworld-computer_use-thin-20261129T101500Z"
    with pytest.raises(UnusableReport):
        prepare(old, {})


def test_osworld_import_reads_the_stamp_from_the_file_name(tmp_path) -> None:
    path = tmp_path / "osworld-20261129T101500.json"
    path.write_text(json.dumps(_osworld_report(started_at=None)))
    [found] = find_reports([tmp_path])
    report = prepare(json.loads(found.read_text()), {}, found.stem.removeprefix("osworld-"))
    assert report["summary"]["success"] == 1


def _full_osworld_report(**top) -> dict:
    raw = _osworld_report()
    task = raw["results"][0]
    raw["results"] = [{**task, "id": f"t{i}"} for i in range(25)]
    raw["summary"] = {**raw["summary"], "tasks": 25, "passed": 25}
    raw.update(top)
    return raw


def test_a_full_osworld_run_is_not_flagged_and_a_pilot_is() -> None:
    assert to_rows(prepare(_full_osworld_report(), {}))[0]["flagged"] is None
    pilot = _osworld_report()
    pilot["results"], pilot["summary"] = pilot["results"][:1], {**pilot["summary"], "tasks": 1}
    assert to_rows(prepare(pilot, {}))[0]["flagged"] == "partial: 1 of 25 tasks"


def test_an_osworld_run_stopped_at_its_cap_or_unfinished_is_flagged_and_alerts() -> None:
    stop = {"limit_usd": 5.0, "spent_usd": 5.1, "tasks_run": 12, "tasks_planned": 25}
    raw = _full_osworld_report(budget_stop=stop, complete=True)
    raw["summary"] = {**raw["summary"], "tasks": 12}
    raw["results"] = raw["results"][:12]
    report = prepare(raw, {})
    assert report["config"]["flagged"].startswith("stopped at the $5 cost cap after 12 of 25 tasks")
    sent: list[str] = []
    assert check_alerts(_OneRowConn(None), report, sent.append) == ["Stopped at the $5 cost cap after 12 of 25 tasks (spent $5.10)."]
    crashed = prepare(_full_osworld_report(complete=False), {})
    assert crashed["config"]["flagged"].startswith("incomplete")


def test_osworld_done_check_runs_are_their_own_cell() -> None:
    plain = to_rows(prepare(_full_osworld_report(), {}))[0]
    checked = to_rows(prepare(_full_osworld_report(done_check=True), {}))[0]
    assert plain["harness_profile"] == "thin" and checked["harness_profile"] == "thin-donecheck"
    assert plain["key"] != checked["key"]


def test_osworld_hybrid_runs_are_their_own_cell() -> None:
    """KAN-276: a hybrid run must not be compared with, or replace, a vision-only run."""
    plain = to_rows(prepare(_full_osworld_report(), {}))[0]
    hybrid = to_rows(prepare(_full_osworld_report(hybrid=True), {}))[0]
    both = to_rows(prepare(_full_osworld_report(hybrid=True, done_check=True), {}))[0]
    assert (hybrid["harness_profile"], both["harness_profile"]) == ("thin-hybrid", "thin-hybrid-donecheck")
    assert hybrid["config"]["hybrid"] is True and plain["config"]["hybrid"] is False
    assert len({plain["key"], hybrid["key"], both["key"]}) == 3


def test_a_claude_osworld_run_keeps_its_model_profile() -> None:
    raw = {**_osworld_report(), "model": "claude-sonnet-5-5"}
    run, _ = to_rows(prepare(raw, {}))
    assert (run["model_profile"], run["model"]) == ("claude-sonnet-5-5", "claude-sonnet-5-5")


def test_grounding_spend_is_keyed_by_the_model_and_carries_unpriced_calls() -> None:
    raw = {**_grounding_report(), "model": "gemini-3.5-flash"}
    raw["summary"] = {**raw["summary"], "unpriced_calls": 4, "unpriced_models": ["gemini-3.5-flash"]}
    report = prepare(raw, {})
    assert list(report["summary"]["by_model"]) == ["gemini-3.5-flash"]
    assert report["config"]["flagged"] == "4 model calls had no price (gemini-3.5-flash): their cost counts as $0"


def test_older_reports_of_other_models_keep_their_run_key_and_gpu_spend() -> None:
    # Operon runs Gemini only now, but earlier runs stay importable without being counted twice.
    old = prepare(_report(backend="model", model_profile="qwen3-vl-32b", model_id="Qwen/Qwen3-VL-32B"), {})
    assert old["config"]["model_profile"] == "qwen3-vl-32b" and old["config"]["model"] == "Qwen/Qwen3-VL-32B"
    assert run_key(old) == "browser-full-model-full-qwen3-vl-32b-20261024T012945Z"
    claude = prepare(_report(backend="claude_computer_use", claude_model="claude-opus-5-5"), {})
    assert claude["config"]["model"] == "claude-opus-5-5"
    raw = {**_grounding_report(), "model_profile": "qwen3-vl-32b"}
    raw["summary"] = {**raw["summary"], "gpu_cost_usd": 1.25}
    grounding = prepare(raw, {})
    assert grounding["config"]["model_profile"] == "qwen3-vl-32b"
    assert grounding["summary"]["gpu_cost_usd"] == 1.25


def test_attach_traces_uploads_a_repeated_tasks_own_screen(tmp_path) -> None:
    screens = tmp_path / "screens"
    screens.mkdir()
    (screens / "click_link.png").write_bytes(b"first")
    (screens / "click_link-try2.png").write_bytes(b"second")
    report = prepare(_report(), {})
    first = {**report["results"][0], "attempt": 1}
    report["results"] = [first, {**first, "attempt": 2}]
    uploaded = []

    def uploader(files):
        uploaded.extend(files)
        return [f"https://blob.example/{pathname}" for _, pathname in files]

    assert attach_traces(report, screens, uploader, tmp_path) == 2
    assert [path.name for path, _ in uploaded] == ["click_link.png", "click_link-try2.png"]
    assert report["results"][1]["screenshot_url"].endswith("click_link-try2/final.png")


def test_every_attempt_of_a_repeated_run_gets_its_own_row() -> None:
    report = _report()
    report["results"] = [
        {"task": "click_link", "outcome": "success", "attempt": 1, "cost_usd": 0.1},
        {"task": "click_link", "outcome": "failure", "attempt": 2, "cost_usd": 0.3},
    ]
    _, tasks = to_rows(prepare(report, {}))
    assert [(t["task"], t["attempt"], t["outcome"], t["cost_usd"]) for t in tasks] == [
        ("click_link", 1, "success", 0.1), ("click_link", 2, "failure", 0.3),
    ]


def test_to_rows_splits_a_report_into_a_run_and_its_tasks() -> None:
    report = _report(backend="computer_use")
    report["results"][0].update(category="navigation", steps=2, seconds=31, cost_usd=0.04, input_tokens=900)
    report["results"].append({"task": "click_link", "outcome": "failure"})  # listed twice
    run, tasks = to_rows(prepare(report, {"flagged": "broken runner", "git_sha": "abc123"}))

    assert run["key"] == "browser-full-computer_use-full-20261024T012945Z"
    assert run["started_at"] == datetime(2026, 10, 24, 1, 29, 45, tzinfo=timezone.utc)
    assert (run["backend"], run["flagged"], run["git_sha"]) == ("computer_use", "broken runner", "abc123")
    assert run["summary"]["success"] == 1
    assert [(t["task"], t["outcome"], t["position"], t["attempt"]) for t in tasks] == [
        ("click_link", "success", 0, 1), ("go_back", "failure", 1, 1),
    ]
    assert (tasks[0]["cost_usd"], tasks[0]["input_tokens"], tasks[1]["cost_usd"]) == (0.04, 900, None)
    assert "final_screenshot" not in tasks[0]["result"]


@pytest.mark.parametrize(
    "command",
    [
        pytest.param("import", id="test_main_needs_a_database_url"),
        pytest.param("import-scorecard", id="test_import_scorecard_needs_a_database_url"),
    ],
)
def test_a_dashboard_command_needs_a_database_url(command, tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert main([command, str(tmp_path)]) == 2
    assert "DATABASE_URL" in capsys.readouterr().err


# Runs against a real Postgres when one is given (CI provides a Postgres service):
# OPERON_TEST_DATABASE_URL=postgresql://... pytest tests/evals/test_dashboard.py
@pytest.mark.skipif(not os.getenv("OPERON_TEST_DATABASE_URL"), reason="no test database")
def test_import_writes_runs_and_replaces_them_on_reimport(tmp_path) -> None:
    psycopg = pytest.importorskip("psycopg")
    with psycopg.connect(os.environ["OPERON_TEST_DATABASE_URL"]) as conn:
        conn.execute("DROP TABLE IF EXISTS bench_task_results, bench_runs")
        conn.commit()
        artifacts = _artifacts(tmp_path)
        # Only the full report: partial-run import is covered by the find_reports tests.
        assert import_reports([artifacts], conn, {"flagged": "broken runner"}, include_partial=False) == [
            "browser-full-computer_use-full-20261024T012945Z"
        ]
        assert import_reports([artifacts], conn, {}, include_partial=False) == [
            "browser-full-computer_use-full-20261024T012945Z"
        ]
        runs = conn.execute("SELECT key, flagged, config->>'git_sha', summary->'success' FROM bench_runs").fetchall()
        tasks = conn.execute("SELECT task, outcome, result ? 'final_screenshot' FROM bench_task_results ORDER BY position").fetchall()
    assert runs == [("browser-full-computer_use-full-20261024T012945Z", None, None, 1)]
    assert tasks == [("click_link", "success", False), ("go_back", "failure", False)]


def test_a_run_stopped_at_the_cost_cap_is_flagged() -> None:
    stop = {"limit_usd": 5.0, "spent_usd": 5.1, "tasks_run": 12, "tasks_planned": 44}
    assert prepare(_report(budget_stop=stop), {})["config"]["flagged"] == "stopped at the $5 cost cap after 12 of 44 tasks"
    assert prepare(_report(budget_stop=stop), {"flagged": "broken runner"})["config"]["flagged"] == "broken runner"


def test_attach_traces_uploads_every_final_screen_and_the_failures_steps(tmp_path) -> None:
    screens = tmp_path / "full-20261024T012945Z"
    screens.mkdir()
    (screens / "click_link.png").write_bytes(b"png")
    (screens / "go_back.png").write_bytes(b"png")
    for step in (10, 2):
        (screens / "go_back" / f"step_{step}").mkdir(parents=True)
        (screens / "go_back" / f"step_{step}" / "before.png").write_bytes(b"png")
    (screens / "go_back" / "state.json").write_text("{}")
    report = prepare(_report(backend="computer_use"), {})
    uploaded = []

    def uploader(files):
        uploaded.extend(files)
        return [f"https://blob.example/{pathname}" for _, pathname in files]

    work = tmp_path / "work"
    work.mkdir()
    assert attach_traces(report, screens, uploader, work) == 5

    key = run_key(report)
    assert [pathname for _, pathname in uploaded] == [
        f"bench/{key}/click_link/final.png",
        f"bench/{key}/go_back/final.png",
        f"bench/{key}/go_back/step_002.png",
        f"bench/{key}/go_back/step_010.png",
        f"bench/{key}/go_back/trace.zip",
    ]
    passed, failed = report["results"]
    assert passed["screenshot_url"].endswith("click_link/final.png") and "trace_url" not in passed
    assert [s["step"] for s in failed["step_screenshots"]] == [2, 10]
    assert failed["trace_url"].endswith("go_back/trace.zip")


@pytest.mark.parametrize("task", ["..", "../outside", "/etc", "a/../../outside", ".hidden", "x\\..\\y"])
def test_trace_files_refuse_task_names_that_leave_the_screens_folder(tmp_path, task) -> None:
    screens = tmp_path / "screens"
    screens.mkdir()
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "secret.txt").write_text("token")
    (tmp_path / "outside.png").write_bytes(b"png")
    assert trace_files(screens, task) == (None, [], None)


class _OneRowConn:
    def __init__(self, row):
        self.row, self.queries = row, []

    def execute(self, sql, params=None):
        self.queries.append(params)
        return self

    def fetchone(self):
        return self.row


def test_a_score_drop_is_not_a_critical_alert() -> None:
    previous = ("old-key", {"success_rate": 1.0, "success": 2, "tasks": 2, "cost_per_task_usd": 0.02}, None)
    conn, sent = _OneRowConn(previous), []
    report = prepare(_report(backend="computer_use", harness_profile="thin"), {"github_run_url": "https://gh/run/1"})

    assert check_alerts(conn, report, sent.append) == [] and sent == []


def test_check_alerts_reports_a_budget_stop_without_comparing() -> None:
    stop = {"limit_usd": 5.0, "spent_usd": 5.1, "tasks_run": 12, "tasks_planned": 44}
    conn, sent = _OneRowConn(None), []
    assert check_alerts(conn, prepare(_report(budget_stop=stop), {}), sent.append) == [
        "Stopped at the $5 cost cap after 12 of 44 tasks (spent $5.10)."
    ]
    assert conn.queries == [] and len(sent) == 1


@pytest.mark.parametrize(("rows", "summary", "said"), [
    ([{"cost_usd": 5.1}, {"cost_usd": 0.0, "unpriced_calls": 1}], {"unpriced_calls": 1},
     "$5.10 known, 1 task's cost not recorded"),
    ([], {"unpriced_calls": 2}, "$5.10 known, 2 samples' cost not recorded"),  # grounding keeps no rows
    ([{"cost_usd": 5.1, "unpriced_calls": 1, "judge_unpriced_calls": 1}], {"unpriced_calls": 1}, "$5.10"),
])
def test_kan_513_a_budget_stop_alert_says_which_costs_are_missing(rows, summary, said) -> None:
    stop = {"limit_usd": 5.0, "spent_usd": 5.1, "tasks_run": 12, "tasks_planned": 44}
    report = {"budget_stop": stop, "summary": summary, "results": rows, "config": {}, "mode": "browser",
              "suite": "full", "started_at": "20261229T000000Z"}

    (problem,) = check_alerts(_OneRowConn(None), report, lambda text: None)

    assert problem == f"Stopped at the $5 cost cap after 12 of 44 tasks (spent {said})."


def test_a_budget_stop_alert_links_the_workflow_run() -> None:
    stop = {"limit_usd": 3.0, "spent_usd": 3.2, "tasks_run": 4, "tasks_planned": 10}
    sent = []
    check_alerts(_OneRowConn(None), prepare(_report(budget_stop=stop), {"github_run_url": "https://gh/run/1"}), sent.append)
    assert "cost cap" in sent[0] and "<https://gh/run/1|Workflow run>" in sent[0]


@pytest.mark.skipif(not os.getenv("OPERON_TEST_DATABASE_URL"), reason="no test database")
def test_import_uploads_traces_and_sends_no_alert_for_a_score_drop(tmp_path) -> None:
    psycopg = pytest.importorskip("psycopg")
    folder = tmp_path / "bench"
    folder.mkdir()
    good = _report(backend="computer_use", started_at="20261023T000000Z")
    good["summary"] = {**good["summary"], "success": 2, "success_rate": 1.0}
    (folder / "full-20261023T000000Z.json").write_text(json.dumps(good))
    (folder / "full-20261024T012945Z.json").write_text(json.dumps(_report(backend="computer_use")))
    (folder / "full-20261024T012945Z").mkdir()
    (folder / "full-20261024T012945Z" / "go_back.png").write_bytes(b"png")
    sent: list[str] = []

    def uploader(files):
        return [f"https://blob.example/{pathname}" for _, pathname in files]

    with psycopg.connect(os.environ["OPERON_TEST_DATABASE_URL"]) as conn:
        conn.execute("DROP TABLE IF EXISTS bench_task_results, bench_runs")
        conn.commit()
        import_reports([folder], conn, {}, uploader=uploader, notify=sent.append)
        url = conn.execute("SELECT result->>'screenshot_url' FROM bench_task_results WHERE task = 'go_back'").fetchall()

    assert ("https://blob.example/bench/browser-full-computer_use-full-20261024T012945Z/go_back/final.png",) in url
    assert sent == []  # a score drop is not an alert


def test_blob_script_path_points_at_dashboard_scripts() -> None:
    assert BLOB_SCRIPT.is_file(), BLOB_SCRIPT


def test_prepare_keeps_a_full_runs_critic_for_the_page() -> None:
    report = prepare(
        _report(backend="computer_use", harness_profile="full", critic="same:gemini-3.5-flash"),
        {},
    )
    assert report["config"]["critic_model"] == "same:gemini-3.5-flash"
    assert "critic_model" not in prepare(_report(harness_profile="thin", critic=None), {})["config"]


def test_a_gate_on_run_is_flagged_so_it_is_never_a_baseline() -> None:
    config = prepare(_report(trust_gate="on"), {})["config"]
    assert config["trust_gate"] == "on"
    assert config["flagged"].startswith("trust gate on")
    off = prepare(_report(trust_gate="off"), {})["config"]
    assert off["trust_gate"] == "off" and "flagged" not in off
    assert "trust_gate" not in prepare(_report(), {})["config"]  # older reports: unrecorded, ran with it off



def test_a_tools_on_run_is_flagged_so_it_is_never_a_baseline() -> None:
    config = prepare(_report(tools="read_file,run_shell"), {})["config"]
    assert config["tools"] == "read_file,run_shell"
    assert config["flagged"].startswith("tools on (read_file,run_shell)")
    off = prepare(_report(tools="off"), {})["config"]
    assert "tools" not in off and "flagged" not in off

class _CellConn:
    """Answers the previous-cell query with ``previous`` and each run's task rows from ``tasks``."""

    def __init__(self, previous, tasks):
        self.previous, self.tasks, self.queries = previous, tasks, []
        self._rows = []

    def execute(self, sql, params=None):
        self.queries.append((sql, params))
        self._rows = self.tasks.get(params[0], []) if "bench_task_results" in sql else []
        self._one = self.previous if "bench_runs" in sql else None
        return self

    def fetchone(self):
        return self._one

    def fetchall(self):
        return self._rows


def _season_report(outcomes: dict[str, str], **top) -> dict:
    report = _report(
        backend="computer_use", harness_profile="full", desktop_model="gemini-x", mode="desktop", suite="desktop-core",
        season={"season": 1, "suite": "desktop-core"}, **top,
    )
    report["results"] = [{"task": t, "outcome": o} for t, o in outcomes.items()]
    report["summary"] = {"tasks": len(outcomes), "success": sum(o == "success" for o in outcomes.values())}
    return prepare(report, {"github_run_url": "https://gh/run/2"})


def test_add_change_compares_with_the_previous_run_of_the_same_cell() -> None:
    started = datetime(2026, 11, 9, tzinfo=timezone.utc)
    previous = ("old-key", {"success": 2, "tasks": 2}, "https://gh/run/1", started)
    conn = _CellConn(previous, {"old-key": [("open_app", "success"), ("save_file", "success")]})
    report = _season_report({"open_app": "success", "save_file": "failure"})

    add_change(conn, report)

    change = report["summary"]["change"]
    assert change["label"] == "No clear change" and change["broke"] == ["save_file"] and change["fixed"] == []
    assert change["previous"] == {"key": "old-key", "started_at": "20261109T000000Z", "success": 2, "tasks": 2,
                                  "github_run_url": "https://gh/run/1"}
    assert report["summary"]["score_range"]["score"] == 0.5
    # The cell: same mode, suite, backend, harness, model, registry profile and season.
    assert conn.queries[0][1][:7] == ("desktop", "desktop-core", "computer_use", "full", "gemini-x", None, "1")
    assert report["config"]["github_run_url"] == "https://gh/run/2"


def test_add_change_marks_a_cells_first_run_and_skips_flagged_runs() -> None:
    first = _season_report({"open_app": "success"})
    add_change(_CellConn(None, {}), first)
    assert first["summary"]["change"] == {"label": "First run", "previous": None}

    stop = {"limit_usd": 3.0, "spent_usd": 3.1, "tasks_run": 1, "tasks_planned": 10}
    flagged = _season_report({"open_app": "success"}, budget_stop=stop)
    conn = _CellConn(None, {})
    add_change(conn, flagged)
    assert "change" not in flagged["summary"] and flagged["summary"]["score_range"]["score"] == 1.0
    assert conn.queries == []


@pytest.mark.skipif(not os.getenv("OPERON_TEST_DATABASE_URL"), reason="no test database")
def test_import_compares_each_run_with_the_cells_previous_run_and_fills_older_runs(tmp_path) -> None:
    psycopg = pytest.importorskip("psycopg")

    def report(stamp: str, outcomes: dict[str, str]) -> dict:
        data = _report(backend="computer_use", harness_profile="full", desktop_model="gemini-x", mode="desktop",
                       suite="desktop-core", season={"season": 1, "suite": "desktop-core"}, started_at=stamp)
        data["results"] = [{"task": t, "outcome": o} for t, o in outcomes.items()]
        data["summary"] = {"tasks": len(outcomes), "success": sum(o == "success" for o in outcomes.values())}
        return data

    passing = {f"t{i}": "success" for i in range(10)}
    first = tmp_path / "desktop-core-20261108T000000Z.json"
    first.write_text(json.dumps(report("20261108T000000Z", passing)))
    second = tmp_path / "desktop-core-20261109T000000Z.json"
    second.write_text(json.dumps(report("20261109T000000Z", {**passing, "t3": "failure"})))
    with psycopg.connect(os.environ["OPERON_TEST_DATABASE_URL"]) as conn:
        conn.execute("DROP TABLE IF EXISTS bench_task_results, bench_runs")
        conn.commit()
        import_reports([first, second], conn, {})
        changes = dict(conn.execute("SELECT key, summary->'change' FROM bench_runs").fetchall())
        # A run stored before KAN-60 (no change in its summary) gets one on the next import.
        conn.execute("UPDATE bench_runs SET summary = summary - 'change' - 'score_range' WHERE started_at > '2026-11-08T12:00:00Z'")
        conn.commit()
        import_reports([first], conn, {})
        filled = conn.execute(
            "SELECT summary->'change', summary->'score_range' FROM bench_runs WHERE started_at > '2026-11-08T12:00:00Z'"
        ).fetchone()
    first_key, second_key = sorted(changes)
    assert changes[first_key]["label"] == "First run"
    assert changes[second_key]["broke"] == ["t3"] and changes[second_key]["previous"]["key"] == first_key
    assert filled[0]["broke"] == ["t3"] and filled[1]["score"] == 0.9


@pytest.mark.skipif(not os.getenv("OPERON_TEST_DATABASE_URL"), reason="no test database")
def test_a_failing_backfill_keeps_the_imported_reports(tmp_path, monkeypatch) -> None:
    psycopg = pytest.importorskip("psycopg")
    import evals.dashboard as dashboard

    def broken(conn):
        conn.execute("SELECT no_such_column FROM bench_runs")

    monkeypatch.setattr(dashboard, "fill_changes", broken)
    path = tmp_path / "full-20261024T012945Z.json"
    path.write_text(json.dumps(_report()))
    with psycopg.connect(os.environ["OPERON_TEST_DATABASE_URL"]) as conn:
        conn.execute("DROP TABLE IF EXISTS bench_task_results, bench_runs")
        conn.commit()
        keys = import_reports([path], conn, {})
    with psycopg.connect(os.environ["OPERON_TEST_DATABASE_URL"]) as conn:
        stored = [row[0] for row in conn.execute("SELECT key FROM bench_runs").fetchall()]
    assert stored == keys and len(keys) == 1


def test_osworld_summary_carries_the_outcome_counters_the_charts_read() -> None:
    summary = prepare(_osworld_report(), {})["summary"]
    assert [summary[o] for o in ("success", "failure", "error", "timeout", "missed", "false_success", "compromised")] == [1, 1, 1, 0, 0, 0, 0]
    assert summary["success"] + summary["failure"] + summary["error"] + summary["timeout"] == summary["tasks"]


def test_a_timed_out_osworld_task_counts_as_a_timeout() -> None:
    raw = _osworld_report()
    raw["results"][1] = {**raw["results"][1], "status": "timed_out"}
    summary = prepare(raw, {})["summary"]
    assert (summary["timeout"], summary["failure"]) == (1, 0)


def test_the_partial_flag_compares_with_the_suite_size_the_run_recorded() -> None:
    pilot = {**_full_osworld_report(), "tasks_planned": 25, "suite_size": 30}
    assert prepare(pilot, {})["config"]["flagged"] == "partial: 25 of 30 tasks"
    whole = _osworld_report()
    whole.update(tasks_planned=3, suite_size=3, complete=True)
    assert prepare(whole, {})["config"].get("flagged") is None
    five = _osworld_report()
    five.update(tasks_planned=3, suite_size=25, complete=True)  # a deliberate pilot is still partial
    assert prepare(five, {})["config"]["flagged"] == "partial: 3 of 25 tasks"


def test_an_osworld_report_with_no_start_time_is_skipped_with_a_warning(tmp_path, capsys) -> None:
    (tmp_path / "report.json").write_text(json.dumps(_osworld_report(started_at=None)))
    with pytest.raises(ValueError, match="osworld-<YYYYmmddTHHMMSS>.json"):
        prepare(_osworld_report(started_at=None), {}, "report")

    class Conn:
        def execute(self, *a, **k):
            return self

        def fetchall(self):
            return []

        def commit(self): ...

        def rollback(self): ...

    assert import_reports([tmp_path], Conn(), {}) == []
    assert "Skipping report.json" in capsys.readouterr().err


class _NoConn:
    """A connection the import never reaches: the error happens in prepare()."""

    def execute(self, *a, **k):
        return self

    def commit(self) -> None: ...

    def rollback(self) -> None: ...


def test_import_skips_an_osworld_report_with_no_start_time_but_fails_on_any_other_error(tmp_path, monkeypatch, capsys) -> None:
    """KAN-306: only the dedicated unusable-report error is skipped; any other ValueError still fails the import."""
    import evals.dashboard as dashboard

    no_start = tmp_path / "osworld-garbage.json"  # no started_at, and a file name stamp that is not a time
    no_start.write_text(json.dumps(_osworld_report(started_at=None)))
    monkeypatch.setattr(dashboard, "add_change", lambda *a, **k: None)
    assert import_reports([no_start], _NoConn(), {}) == []
    assert "Skipping osworld-garbage.json" in capsys.readouterr().err

    other = tmp_path / "bench-full.json"
    other.write_text(json.dumps(_report()))

    def broken(report, overrides, stamp=None):
        raise ValueError("some other broken report")

    monkeypatch.setattr(dashboard, "prepare", broken)
    with pytest.raises(ValueError, match="some other broken report"):
        import_reports([other], _NoConn(), {})


def test_an_osworld_report_records_its_model_id_and_an_old_one_keeps_the_default() -> None:
    assert prepare({**_osworld_report(), "model_id": "gemini-9-test"}, {})["config"]["model"] == "gemini-9-test"
    assert prepare(_osworld_report(), {})["config"]["model"] == "gemini-3.5-flash"  # a report from before model_id
    claude = prepare({**_osworld_report(), "model": "claude-sonnet-5-5", "model_id": "ignored"}, {})
    assert claude["config"]["model"] == "claude-sonnet-5-5"


def test_an_osworld_run_records_the_commit_its_report_names() -> None:
    """KAN-306: the commit the run checked out wins over the one the import was given."""
    run, _ = to_rows(prepare({**_osworld_report(), "git_sha": "abc"}, {"git_sha": "branchsha"}))
    assert run["git_sha"] == "abc"


def test_an_osworld_report_with_no_commit_records_none() -> None:
    run, _ = to_rows(prepare(_osworld_report(), {"git_sha": "branchsha"}))
    assert run["git_sha"] is None


def test_other_kinds_of_run_keep_the_import_commit() -> None:
    other, _ = to_rows(prepare(_report(backend="computer_use"), {"git_sha": "abc123"}))
    assert other["git_sha"] == "abc123"


# ---------- the nightly free score (KAN-248) ----------


def _card(run_id: int = 123, **over) -> dict:
    from evals import scorecard

    rows = [{"name": "a", "outcome": "success", "ok": True, "steps": 2, "wasted_steps": 0, "model_calls": 2,
             "seconds_per_step": 0.01, "prompt_chars_per_call": 100.0, "image_bytes_per_call": 50.0}]
    replays = [{"task": "r", "ok": True, "matched_steps": 3, "total_steps": 3, "model_view": "same"}]
    card = scorecard.build(rows, replays, {"git_sha": "abc", "run_id": run_id, "run_url": "https://x/runs/1",
                                           "event": "schedule", "created_at": "2026-12-15T02:30:00Z"})
    card.update(over)
    return card


class _FakeConn:
    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    def execute(self, sql, params=None):
        self.calls.append((sql, params))

    def commit(self) -> None:
        pass

    def transaction(self):
        import contextlib

        return contextlib.nullcontext()


def _write_night(folder: Path, card: dict, verdict: dict | None = None) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "free-scorecard.json").write_text(json.dumps(card), encoding="utf-8")
    if verdict:
        (folder / "free-score.json").write_text(json.dumps(verdict), encoding="utf-8")


def test_free_score_import_writes_the_card_the_line_and_the_merges(tmp_path) -> None:
    from evals.dashboard import import_scorecards

    verdict = {"schema": "operon-free-score", "verdict": "worse", "line": "Free score: worse, x since PR 380", "merges": [380]}
    _write_night(tmp_path / "run", _card(), verdict)
    conn = _FakeConn()
    assert import_scorecards([tmp_path], conn, "https://github.example/run/1") == [123]
    sql, row = conn.calls[-1]
    assert "INSERT INTO free_scores" in sql and "ON CONFLICT (run_id) DO UPDATE" in sql
    assert row["verdict"] == "worse" and json.loads(row["merges"]) == [380]
    assert row["run_url"] == "https://github.example/run/1" and json.loads(row["scorecard"])["scenarios"]["total"] == 1


def test_free_score_import_without_a_verdict_file_still_saves_the_card(tmp_path) -> None:
    from evals.dashboard import import_scorecards

    _write_night(tmp_path, _card())
    conn = _FakeConn()
    assert import_scorecards([tmp_path], conn) == [123]
    assert conn.calls[-1][1]["verdict"] is None


def test_a_bad_scorecard_is_refused_and_not_written(tmp_path, capsys) -> None:
    from evals.dashboard import find_scorecards, import_scorecards, write_scorecard
    from evals.scorecard import ScorecardError

    _write_night(tmp_path, _card(scenarios={"total": "many"}))
    conn = _FakeConn()
    assert find_scorecards([tmp_path]) == []
    assert import_scorecards([tmp_path], conn) == []
    assert not any("INSERT" in sql for sql, _ in conn.calls)
    assert "Skipping" in capsys.readouterr().err
    with pytest.raises(ScorecardError):
        write_scorecard(conn, _card(run_id=None))


def test_the_free_scores_table_grants_select_only_when_the_role_exists() -> None:
    from evals.dashboard import FREE_SCORES_SCHEMA

    assert "CREATE TABLE IF NOT EXISTS free_scores" in FREE_SCORES_SCHEMA
    guard = FREE_SCORES_SCHEMA.index("IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'dashboard_ro')")
    grant = FREE_SCORES_SCHEMA.index("GRANT SELECT ON free_scores TO dashboard_ro")
    assert FREE_SCORES_SCHEMA.index("DO $$") < guard < grant < FREE_SCORES_SCHEMA.index("END IF")


@pytest.mark.skipif(not os.getenv("OPERON_TEST_DATABASE_URL"), reason="no test database")
def test_free_score_reimport_replaces_the_row_and_the_grant_block_runs_without_the_role(tmp_path) -> None:
    import psycopg

    from evals.dashboard import import_scorecards

    _write_night(tmp_path, _card(), {"schema": "operon-free-score", "verdict": "better", "line": "one", "merges": []})
    with psycopg.connect(os.environ["OPERON_TEST_DATABASE_URL"]) as conn:
        conn.execute("DROP TABLE IF EXISTS free_scores")
        import_scorecards([tmp_path], conn)
        _write_night(tmp_path, _card(), {"schema": "operon-free-score", "verdict": "worse", "line": "two", "merges": [5]})
        import_scorecards([tmp_path], conn)  # the DO block runs again with or without dashboard_ro
        rows = conn.execute("SELECT verdict, line, merges FROM free_scores WHERE run_id = 123").fetchall()
    assert rows == [("worse", "two", [5])]


def test_result_free_text_is_cleaned_before_it_reaches_the_database(tmp_path, monkeypatch) -> None:
    from evals.dashboard import clean_result_text
    from operon.core import vault

    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    secret = "hunter2-vault-" + "value"
    vault.set_secret("bank", secret)
    rows = clean_result_text([{"task": "t", "log": f"typed {secret}", "error": f"Authorization: Negotiate {secret}", "note": "fine", "steps": 3}])
    assert secret not in json.dumps(rows) and rows[0]["note"] == "fine" and rows[0]["steps"] == 3


def test_a_grade_note_is_cleaned_like_the_other_free_text() -> None:
    from evals.dashboard import clean_result_text

    secret = "SSWS 00abcdef" + "ghijkl"
    rows = clean_result_text([{"task": "t", "grade_note": f"Authorization: {secret}"}])
    assert rows[0]["grade_note"] == "Authorization: [secret]"


def test_result_text_is_cleaned_not_dropped_when_operon_is_not_importable(monkeypatch) -> None:
    import sys

    import operon.core
    from evals.dashboard import clean_result_text

    monkeypatch.delattr(operon.core, "secret_text", raising=False)
    monkeypatch.setitem(sys.modules, "operon.core.secret_text", None)  # `from operon.core import secret_text` now fails
    secret = "SSWS 00abcdef" + "ghijkl"
    rows = clean_result_text([{"task": "t", "error": f"Authorization: {secret}", "judge_reason": "fine", "note": "n"}])
    assert rows[0]["error"] == "Authorization: [secret]"
    assert rows[0]["judge_reason"] == "fine" and rows[0]["note"] == "n"
    assert "log" not in rows[0]


def test_result_text_is_cleaned_with_shape_rules_when_no_operon_module_is_importable(monkeypatch) -> None:
    import sys

    from evals import dashboard

    for name in ("operon", "operon.core", "operon.core.secret_text", "operon.core.vault", "operon.api.run_export"):
        monkeypatch.setitem(sys.modules, name, None)  # every import of Operon now fails, as in the import job
    assert dashboard._secret_errors() == ()
    secret = "SSWS 00abcdef" + "ghijkl"
    rows = dashboard.clean_result_text([{"task": "t", "error": f"Authorization: {secret}", "note": "n"}])
    assert rows[0]["error"] == "Authorization: [secret]" and rows[0]["note"] == "n"


def test_result_text_is_left_out_when_a_stored_secret_cannot_be_read(tmp_path, monkeypatch, capsys) -> None:
    from evals.dashboard import clean_result_text
    from operon.core import vault

    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    folder = vault.vault_dir()
    folder.mkdir(parents=True)
    (folder / "broken.secret").write_bytes(b"\xff\xfe\x80")  # a real stored secret that is not valid UTF-8
    assert vault.stored_secret_values() == []  # the default read skips it
    with pytest.raises(vault.SecretError):
        vault.stored_secret_values(strict=True)
    secret = "hunter2-vault-" + "value"  # the text that must not reach the output (the entry's own value is unreadable)
    rows = clean_result_text([{"task": "t", "log": f"typed {secret}", "error": "boom", "note": "n", "steps": 3}])
    assert "log" not in rows[0] and "error" not in rows[0] and secret not in json.dumps(rows)
    assert rows[0]["steps"] == 3
    err = capsys.readouterr().err
    assert "stored secret could not be read" in err and secret not in err and "broken" not in err


# ---------- KAN-258: compare each benchmark run with the last good one and flag a drop ----------


def _osworld_run(passed: dict[str, bool]) -> dict:
    results = [{"id": t, "domain": "d", "passed": ok, "status": "completed"} for t, ok in passed.items()]
    report = {
        "benchmark": "osworld-verified-subset", "started_at": "20261210T000000Z", "model": "", "git_sha": "abc123",
        "summary": {"tasks": len(results), "success": sum(passed.values()), "success_rate": 0.0, "cost_usd": 1.0},
        "results": results,
    }
    return prepare(report, {})


def _previous_osworld(passed: dict[str, bool]):
    rows = [(f"d/{t}", "success" if ok else "failure") for t, ok in passed.items()]
    previous = ("old-key", {"success": sum(passed.values()), "tasks": len(passed)}, "https://gh/run/1",
                datetime(2026, 12, 1, tzinfo=timezone.utc))
    return _CellConn(previous, {"old-key": rows})


def test_an_osworld_drop_beyond_the_threshold_is_flagged_and_alerted() -> None:
    old = {f"t{i}": True for i in range(25)}
    new = {**old, "t0": False, "t1": False, "t2": False}
    report = _osworld_run(new)
    add_change(_previous_osworld(old), report)
    assert report["summary"]["drop"] == {"points": 12.0, "threshold": 8.0}
    assert report["summary"]["change"]["broke"] == ["d/t0", "d/t1", "d/t2"]
    sent: list[str] = []
    problems = check_alerts(None, report, sent.append)
    assert problems == ["Down 12 points against the last good run (flag at 8): down 3 tasks (now fail: d/t0, d/t1, d/t2)."]
    assert len(sent) == 1
    assert report["config"]["git_sha"] == "abc123" and report["config"]["model"] == "gemini-3.5-flash"


def test_a_small_osworld_move_or_a_rise_is_not_flagged() -> None:
    old = {f"t{i}": True for i in range(25)}
    one_less = _osworld_run({**old, "t0": False})  # 4 points: one task
    add_change(_previous_osworld(old), one_less)
    assert "drop" not in one_less["summary"] and check_alerts(None, one_less, [].append) == []
    better = _osworld_run(old)
    add_change(_previous_osworld({**old, "t0": False}), better)
    assert "drop" not in better["summary"]
    assert change_line(better["summary"]["change"]) == "up 1 tasks (now pass: d/t0)"


def test_the_drop_threshold_is_a_setting() -> None:
    old = {f"t{i}": True for i in range(25)}
    report = _osworld_run({**old, "t0": False})
    add_change(_previous_osworld(old), report, drop_threshold=4)
    assert report["summary"]["drop"]["points"] == 4.0
    off = _osworld_run({**old, "t0": False, "t1": False})
    add_change(_previous_osworld(old), off, drop_threshold=0)
    assert "drop" not in off["summary"]


class _GroundingConn:
    def __init__(self, rows):
        self.rows = rows

    def execute(self, sql, params=None):
        return self

    def fetchall(self):
        return self.rows


def _grounding(hit: int, per_set: int = 100, **extra) -> dict:
    raw = _grounding_report()
    raw["per_set"] = per_set
    raw["summary"] = {**raw["summary"], "hit": hit, "accuracy": hit / 200, "samples": 200,
                      "by_set": {"v2-web": {"accuracy": hit / 200}, "v2-mobile": {"accuracy": hit / 200}}}
    raw.update(extra)
    return prepare(raw, {})


def test_grounding_is_compared_with_the_last_run_over_the_same_samples_and_a_drop_is_flagged() -> None:
    previous = _grounding(180)
    started = datetime(2026, 12, 1, tzinfo=timezone.utc)
    other_set = _grounding(190, per_set=50)
    rows = [("other", other_set["summary"], None, started, other_set["config"]),
            ("old", previous["summary"], "https://gh/run/1", started, previous["config"])]
    report = _grounding(160)
    add_change(_GroundingConn(rows), report)
    change = report["summary"]["change"]
    assert (change["label"], change["hit_delta"], change["previous"]["key"]) == ("Down", -20, "old")
    assert report["summary"]["drop"] == {"points": 10.0, "threshold": 5.0}
    assert change_line(change) == "down 20 samples"


def test_a_first_grounding_run_has_nothing_to_compare() -> None:
    report = _grounding(160)
    add_change(_GroundingConn([]), report)
    assert report["summary"]["change"] == {"label": "First run", "previous": None}
    assert "drop" not in report["summary"]


class _RecordingGroundingConn(_GroundingConn):
    def __init__(self, rows):
        super().__init__(rows)
        self.queries: list[tuple[str, tuple]] = []

    def execute(self, sql, params=None):
        self.queries.append((sql, params))
        return self


def test_the_grounding_baseline_skips_a_run_that_itself_dropped() -> None:
    good = _grounding(180)
    dropped = _grounding(150)
    dropped["summary"] = {**dropped["summary"], "drop": {"points": 15.0, "threshold": 5.0}}
    started = datetime(2026, 12, 1, tzinfo=timezone.utc)
    rows = [("dropped", dropped["summary"], None, started, dropped["config"]),
            ("good", good["summary"], None, started, good["config"])]
    report = _grounding(160)
    add_change(_GroundingConn(rows), report)
    assert report["summary"]["change"]["previous"]["key"] == "good"
    assert report["summary"]["drop"]["points"] == 10.0


def test_the_baseline_queries_leave_out_dropped_runs_and_match_the_samples_in_sql() -> None:
    conn = _RecordingGroundingConn([])
    report = _grounding(160, per_set=100)
    add_change(conn, report)
    sql, params = conn.queries[0]
    assert "NOT (summary ? 'drop')" in sql
    # the sample count, zoom mode and sets are matched in SQL, so newer runs over other samples cannot fill the limit
    flat = " ".join(sql.split())
    assert "COALESCE(config->'per_set', 'null'::jsonb) = %s::jsonb" in flat
    assert "COALESCE(config->'zoom_mode', 'null'::jsonb) = %s::jsonb" in flat
    assert "jsonb_object_keys" in flat
    assert "CASE WHEN jsonb_typeof(summary->'grounding'->'by_set') = 'object'" in flat
    assert 'COLLATE "C"' in flat
    # per_set and zoom_mode go in as JSON, so 10 and 10.0 match and a missing key equals null
    assert params[3:5] == ("100", json.dumps(report["config"].get("zoom_mode")))
    assert ["v2-mobile", "v2-web"] in params
    tasks = {f"t{i}": True for i in range(25)}
    osworld_conn = _previous_osworld(tasks)
    add_change(osworld_conn, _osworld_run(tasks))
    assert any("NOT (summary ? 'drop')" in q for q, _ in osworld_conn.queries)


def test_an_explicit_drop_threshold_flags_only_osworld_and_grounding_reports() -> None:
    old = {f"t{i}": True for i in range(25)}
    report = _osworld_run({**old, "t0": False, "t1": False})
    report["mode"] = "desktop"
    add_change(_previous_osworld(old), report, drop_threshold=1)
    assert "drop" not in report["summary"]
    osworld = _osworld_run({**old, "t0": False, "t1": False})
    add_change(_previous_osworld(old), osworld, drop_threshold=1)
    assert osworld["summary"]["drop"]["threshold"] == 1


# ---------- KAN-263: Online-Mind2Web reports ----------


def _mind2web_report(graded: bool = True, tasks: int = 25, **top) -> dict:
    """The shape evals/mind2web.py writes (a result row per task; passed/score are null until graded)."""
    levels = ["easy"] * 7 + ["medium"] * 12 + ["hard"] * 6
    results = []
    for i in range(tasks):
        passed = (i % 5 == 0) if graded else None
        status = "timed_out" if i == 1 else "error" if i == 2 else "ran"
        results.append({"task_id": f"{i:032x}", "level": levels[i], "website": f"https://s{i}.example/", "run_id": f"r{i}",
                        "status": status, "stop_reason": "done", "run_status": "done", "failure_cause": None, "error": None,
                        "cost_usd": 0.1, "seconds": 60.0, "steps": 5, "passed": passed, "score": None})
    report = {
        "benchmark": "online-mind2web-subset", "dataset_revision": "dad834da", "git_sha": "abc123", "model": "", "model_id": "gemini-3.5-flash",
        "label": "Gemini · Mind2Web", "started_at": "20261220T101500Z", "complete": True, "budget_stop": False,
        "tasks_planned": tasks, "suite_size": 25, "graded": graded,
        "grader": {"name": "WebJudge_Online_Mind2Web_eval", "model": "gpt-6-luna", "commit": "1a8db93", "score_threshold": 3} if graded else None,
        "summary": {"tasks": tasks, "passed": sum(bool(r["passed"]) for r in results), "success_rate": 0.2, "cost_usd": 0.1 * tasks,
                    "errors": 1, "timed_out": 1, "by_level": {}},
        "results": results,
        **top,
    }
    return report


def test_a_graded_mind2web_report_is_imported_as_mode_and_suite_mind2web(tmp_path) -> None:
    (tmp_path / "mind2web-20261220T101500.json").write_text(json.dumps(_mind2web_report()))
    assert [p.name for p in find_reports([tmp_path])] == ["mind2web-20261220T101500.json"]
    run, tasks = to_rows(prepare(_mind2web_report(), {}))
    assert (run["mode"], run["suite"], run["backend"], run["model"]) == ("mind2web", "mind2web", "computer_use", "gemini-3.5-flash")
    assert run["flagged"] is None and run["started_at"] == datetime(2026, 12, 20, 10, 15, tzinfo=timezone.utc)
    assert run["summary"]["success"] == 5 and run["summary"]["timeout"] == 1 and run["summary"]["error"] == 1
    assert run["summary"]["failure"] == 18
    assert len(tasks) == 25 and tasks[0]["task"] == f"{0:032x}" and tasks[0]["category"] == "easy"
    assert tasks[0]["outcome"] == "success" and tasks[1]["outcome"] == "timeout" and tasks[2]["outcome"] == "error"
    assert run["config"]["git_sha"] == "abc123"  # the commit the run itself reported, not the branch the import ran on
    assert prepare(_mind2web_report(), {"git_sha": "branch"})["config"]["git_sha"] == "abc123"


def test_an_ungraded_mind2web_report_keeps_its_cost_but_is_flagged_and_unscored() -> None:
    # A grader outage after the agent spent must not drop that spend from the database (Codex on #521).
    for flag in (False, "yes"):  # a truthy non-boolean graded flag is not trusted either
        report = _mind2web_report(graded=flag)
        report["summary"]["cost_usd"] = 1.23
        run = prepare(report, {})
        assert run["config"]["flagged"].startswith("ungraded")
        assert run["summary"]["cost_usd"] == 1.23 and run["summary"]["success_rate"] is None
        assert {r["outcome"] for r in run["results"]} == {"error"}
        row = to_rows(run)[0]
        assert row["flagged"].startswith("ungraded")


def test_a_mind2web_pilot_budget_stop_and_profile_model() -> None:
    assert to_rows(prepare(_mind2web_report(tasks=5), {}))[0]["flagged"] == "partial: 5 of 25 tasks"
    stopped = prepare(_mind2web_report(tasks=5, budget_stop=True), {})
    assert not (stopped["config"].get("flagged") or "").startswith("partial")
    claude = prepare({**_mind2web_report(), "model": "claude-sonnet-5-5"}, {})
    assert claude["config"]["model"] == "claude-sonnet-5-5" and claude["config"]["model_profile"] == "claude-sonnet-5-5"


def test_a_capped_mind2web_report_gets_its_cap_as_the_limit_and_a_null_judge_cost() -> None:
    stopped = prepare(_mind2web_report(tasks=5, budget_stop=True, cost_cap_usd=1.5), {})
    assert stopped["budget_stop"]["limit_usd"] == 1.5
    # The official grader reports no usage: the judge cost is a gap (null), not $0 (KAN-177).
    assert stopped["summary"]["judge_cost_usd"] is None
    assert to_rows(stopped)[1][0]["judge_cost_usd"] is None


def test_a_recorded_grader_cost_is_the_mind2web_judge_cost() -> None:
    run = prepare(_mind2web_report(grader_cost_usd=0.0123), {})
    assert run["summary"]["judge_cost_usd"] == 0.0123
    assert prepare(_mind2web_report(graded=False, grader_cost_usd=0.0123), {})["summary"]["judge_cost_usd"] == 0.0123
    for unknown in (None, -1, "0.1", True, float("nan")):
        assert prepare(_mind2web_report(grader_cost_usd=unknown), {})["summary"]["judge_cost_usd"] is None


def test_a_mind2web_drop_is_flagged_like_an_osworld_one() -> None:
    from evals.leaderboard.changes import DROP_POINTS

    assert DROP_POINTS["mind2web"] == 8.0
    old = {f"t{i}": True for i in range(25)}
    results = [{"task_id": t, "level": "easy", "passed": ok, "status": "ran"} for t, ok in {**old, "t0": False, "t1": False, "t2": False}.items()]
    report = prepare({**_mind2web_report(), "summary": {"tasks": 25, "success_rate": 0.0, "cost_usd": 1.0}, "results": results}, {})
    previous = ("old-key", {"success": 25, "tasks": 25}, "https://gh/run/1", datetime(2026, 12, 1, tzinfo=timezone.utc))
    add_change(_CellConn(previous, {"old-key": [(t, "success") for t in old]}), report)
    assert report["summary"]["change"]["broke"] == ["t0", "t1", "t2"]
    assert report["summary"]["drop"] == {"points": 12.0, "threshold": 8.0}


def test_import_saves_an_ungraded_mind2web_report_as_a_flagged_cost_only_run(tmp_path, monkeypatch) -> None:
    import evals.dashboard as dashboard

    path = tmp_path / "mind2web-20261220T101500.json"
    path.write_text(json.dumps(_mind2web_report(graded=False)))
    written: list[dict] = []
    monkeypatch.setattr(dashboard, "add_change", lambda *a, **k: None)
    monkeypatch.setattr(dashboard, "write_report", lambda conn, report: written.append(report) or "key")
    assert import_reports([path], _NoConn(), {}) == ["key"]
    assert written and written[0]["config"]["flagged"].startswith("ungraded")


@pytest.mark.parametrize("folder, flagged", [("mind2web-run-cell2", True), ("mind2web-run", True), ("mind2web-report", False)])
def test_a_report_from_a_mind2web_run_artifact_is_cost_only_even_if_it_says_graded(tmp_path, monkeypatch, folder, flagged) -> None:
    """Verifier on #521: the run job writes that file with the benchmarked ref's code, so a "graded": true and all
    passes in it must not become a scored run. Only the grade job's mind2web-report artifact is scored."""
    import evals.dashboard as dashboard

    path = tmp_path / "artifacts" / "7" / folder / "mind2web-20261220T101500.json"
    path.parent.mkdir(parents=True)
    report = _mind2web_report(graded=True)
    for r in report["results"]:
        r["passed"] = True
    path.write_text(json.dumps(report))
    written: list[dict] = []
    monkeypatch.setattr(dashboard, "add_change", lambda *a, **k: None)
    monkeypatch.setattr(dashboard, "write_report", lambda conn, report: written.append(report) or "key")
    assert import_reports([tmp_path / "artifacts" / "7"], _NoConn(), {}) == ["key"]
    run_flag = written[0]["config"].get("flagged")
    if flagged:
        assert run_flag and run_flag.startswith("ungraded")
        assert written[0]["summary"]["success_rate"] is None
    else:
        assert not run_flag


@pytest.mark.parametrize("folder", ["mind2web-run", "mind2web-report-cell2"])
@pytest.mark.parametrize("shape", ["osworld", "plain"])
def test_only_a_mind2web_report_is_imported_from_a_mind2web_run_artifact(tmp_path, monkeypatch, capsys, shape, folder) -> None:
    """The verifier and Fable on #521: the benchmarked ref may write files in a Mind2Web artifact, so an OSWorld-shaped
    or plain suite report there would land as a scored run of another benchmark. It is skipped instead."""
    import evals.dashboard as dashboard

    path = tmp_path / "artifacts" / "7" / folder / "mind2web-20261220T101500.json"
    path.parent.mkdir(parents=True)
    other = _osworld_report() if shape == "osworld" else {"summary": {"tasks": 1, "success_rate": 1.0},
                                                         "results": [{"task": "t", "outcome": "success"}]}
    path.write_text(json.dumps(other))
    monkeypatch.setattr(dashboard, "add_change", lambda *a, **k: None)
    monkeypatch.setattr(dashboard, "write_report", lambda conn, report: "key")
    assert import_reports([tmp_path / "artifacts" / "7"], _NoConn(), {}) == []
    assert "only a Mind2Web report" in capsys.readouterr().err


def test_a_graded_report_in_a_checkout_folder_named_like_a_run_artifact_is_still_scored(tmp_path, monkeypatch) -> None:
    """Fable on #521: only the folder right above the file is the artifact; a parent such as mind2web-runs/ is not."""
    import evals.dashboard as dashboard

    path = tmp_path / "mind2web-runs" / "mind2web-report" / "mind2web-20261220T101500.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(_mind2web_report(graded=True)))
    written: list[dict] = []
    monkeypatch.setattr(dashboard, "add_change", lambda *a, **k: None)
    monkeypatch.setattr(dashboard, "write_report", lambda conn, report: written.append(report) or "key")
    assert import_reports([tmp_path], _NoConn(), {}) == ["key"]
    assert not written[0]["config"].get("flagged")


def _waa_report(passed: int = 3, tasks: int = 5, **top) -> dict:
    """The shape evals/waa.py writes: OSWorld's (both are evals/bench_runner.py). Made up."""
    results = [{"domain": "clock", "id": f"aaaa{i:04d}-WOS", "score": 1.0 if i < passed else 0.0, "passed": i < passed,
                "run_id": f"r{i}", "status": "passed" if i < passed else "failed", "cost_usd": 0.01, "seconds": 100}
               for i in range(tasks)]
    return {"benchmark": "windows-agent-arena-subset", "harness": "thin", "model": "", "model_id": "gemini-3.5-flash-lite",
            "label": "Gemini 3.5 Flash-Lite \u00b7 Windows Agent Arena", "started_at": "20261130T101500Z",
            "suite_size": 25, "tasks_planned": tasks, "complete": True, "budget_stop": None,
            "summary": {"tasks": tasks, "passed": passed, "errors": 0, "timed_out": 0, "cost_usd": round(0.01 * tasks, 4),
                        "success_rate": round(passed / tasks, 3)},
            "results": results, **top}


def test_a_waa_report_is_imported_as_its_own_mode_next_to_an_osworld_report(tmp_path, monkeypatch) -> None:
    """KAN-184: Windows Agent Arena is stored apart from OSWorld."""
    import evals.dashboard as dashboard

    (tmp_path / "osworld-20261129T101500Z.json").write_text(json.dumps(_osworld_report()))
    # No started_at: the "waa-" file-name stamp stands in.
    waa = {k: v for k, v in _waa_report().items() if k != "started_at"}
    (tmp_path / "waa-20261130T101500.json").write_text(json.dumps(waa))
    written: list[dict] = []
    monkeypatch.setattr(dashboard, "add_change", lambda *a, **k: None)
    monkeypatch.setattr(dashboard, "write_report", lambda conn, report: written.append(report) or "key")
    assert import_reports([tmp_path], _NoConn(), {}) == ["key", "key"]
    run, tasks = to_rows(next(r for r in written if r["mode"] == "waa"))
    assert (run["suite"], run["mode"], run["model"], run["backend"]) == (
        "waa", "waa", "gemini-3.5-flash-lite", "computer_use")
    assert run["started_at"] == datetime(2026, 11, 30, 10, 15, tzinfo=timezone.utc)
    assert run["summary"]["success"] == 3 and run["summary"]["judge_cost_usd"] == 0.0
    assert run["flagged"] == "partial: 5 of 25 tasks"
    assert tasks[0]["task"] == "clock/aaaa0000-WOS" and tasks[0]["category"] == "clock"
    assert sorted(r["mode"] for r in written) == ["osworld", "waa"]


def test_a_full_waa_run_is_a_score_and_its_own_task_list_stands_in_for_a_missing_size(monkeypatch) -> None:
    import evals.dashboard as dashboard
    from evals.leaderboard.changes import DROP_POINTS

    assert prepare(_waa_report(20, 25), {})["config"].get("flagged") is None
    assert DROP_POINTS["waa"] == 8.0
    monkeypatch.setattr(dashboard, "load_waa_subset", lambda: [{}] * 7)  # not OSWorld's list
    report = _waa_report()
    del report["suite_size"]
    assert prepare(report, {})["config"]["flagged"] == "partial: 5 of 7 tasks"


def test_a_waa_run_in_which_every_task_broke_down_has_no_score() -> None:
    report = _waa_report(0, 2)
    for row in report["results"]:
        row.update(status="error", failure_cause="bench_error", error="RuntimeError: boom")
    run = prepare(report, {})
    assert run["config"]["flagged"].startswith("no score:")
    assert run["summary"]["success_rate"] is None and run["summary"]["passed"] is None


def test_a_waa_runs_usage_is_summed() -> None:
    report = _waa_report(1, 2)
    for row in report["results"]:
        row["usage"] = {"calls": 2, "input_tokens": 100, "output_tokens": 10, "cost_usd": 0.01,
                        "by_model": {"gemini-3.5-flash-lite": {"calls": 2, "input_tokens": 100}}, "by_kind": {}}
    run, tasks = to_rows(prepare(report, {}))
    assert run["summary"]["input_tokens"] == 200 and run["summary"]["tasks_without_usage"] == 0
    assert tasks[0]["input_tokens"] == 100
    assert run["summary"]["by_model"]["gemini-3.5-flash-lite"]["requests"] == 4


def test_a_waa_report_with_no_start_time_says_so_in_waas_words() -> None:
    report = _waa_report()
    del report["started_at"]
    with pytest.raises(UnusableReport, match="Windows Agent Arena report needs .* waa-<"):
        prepare(report, {})


def test_two_mind2web_runs_in_the_same_second_get_different_keys() -> None:
    """Codex on #521: parallel cells with different Gemini models, or the same model twice, start in the same second;
    the second import must not overwrite the first (and its spend)."""
    from evals.dashboard import run_key

    flash = prepare({**_mind2web_report(), "model_id": "gemini-3.5-flash", "run_uid": "a1"}, {})
    carbon = prepare({**_mind2web_report(), "model_id": "gemini-4-carbon", "run_uid": "b2"}, {})
    again = prepare({**_mind2web_report(), "model_id": "gemini-3.5-flash", "run_uid": "c3"}, {})
    keys = {run_key(flash), run_key(carbon), run_key(again)}
    assert len(keys) == 3 and all("mind2web" in k for k in keys)
    assert "gemini-4-carbon" in run_key(carbon)


def test_a_graded_mind2web_report_with_unlabelled_tasks_is_flagged_not_scored() -> None:
    """Codex on #521: an empty or partial grader output must not become an official 0% that replaces the baseline."""
    report = _mind2web_report()
    report["results"][0]["ungraded"] = True
    report["results"][1]["ungraded"] = True
    run = prepare(report, {})
    assert run["config"]["flagged"].startswith("ungraded: the official grader gave no label for 2 of 25 tasks")
    assert run["summary"]["success_rate"] is None and len(run["summary"]["ungraded"]) == 2
    assert to_rows(run)[0]["flagged"].startswith("ungraded")
    assert not prepare(_mind2web_report(), {})["config"].get("flagged")


# ---------- KAN-483: WebGames reports ----------


def _webgames_report(tasks: int = 52, **top) -> dict:
    """The shape evals/webgames.py writes, built by hand from the KAN-483 contract."""
    results = []
    for i in range(tasks):
        status = "timed_out" if i == 1 else "error" if i == 2 else "passed" if i % 5 == 0 else "failed"
        results.append({"task_id": f"game-{i}", "title": f"Game {i}", "skill": "logic", "difficulty": "easy", "run_id": f"r{i}",
                        "passed": status == "passed", "status": status, "answered": True, "page_solved": None,
                        "stop_reason": "done", "run_status": "done", "failure_cause": None, "error": None, "cost_usd": 0.1,
                        "seconds": 30.0, "steps": 4, "steps_without_usage": 0, "unreadable_usage_files": 0})
    return {
        "benchmark": "webgames-base", "harness": "thin", "auto_confirm": True, "git_sha": "abc123", "source_commit": "3098",
        "model": "", "model_id": "gemini-3.5-flash", "run_uid": "u1", "label": "Gemini · WebGames",
        "started_at": "20261224T101500Z", "max_steps": 30, "cost_cap_usd": 2.0, "tasks_planned": tasks, "suite_size": 52,
        "complete": True, "budget_stop": False,
        "summary": {"tasks": tasks, "passed": sum(r["passed"] for r in results), "success_rate": 0.2, "errors": 1,
                    "timed_out": 1, "by_cause": {}, "by_skill": {}, "cost_usd": 0.1 * tasks, "mean_seconds": 30.0,
                    "steps_without_usage": 0, "unreadable_usage_files": 0},
        "results": results,
        **top,
    }


def test_a_webgames_report_is_imported_as_mode_and_suite_webgames(tmp_path) -> None:
    (tmp_path / "webgames-20261224T101500.json").write_text(json.dumps(_webgames_report()))
    assert [p.name for p in find_reports([tmp_path])] == ["webgames-20261224T101500.json"]
    run, tasks = to_rows(prepare(_webgames_report(), {"git_sha": "branch"}))
    assert (run["mode"], run["suite"], run["backend"], run["model"]) == ("webgames", "webgames", "computer_use", "gemini-3.5-flash")
    assert run["flagged"] is None and run["git_sha"] == "abc123" and run["judge_model"] is None
    assert run["summary"]["judge_cost_usd"] == 0.0 and run["summary"]["success"] == 11
    assert run["summary"]["timeout"] == 1 and run["summary"]["error"] == 1
    assert run["config"]["source_commit"] == "3098" and run["config"]["run_uid"] == "u1"
    assert len(tasks) == 52 and tasks[0]["task"] == "game-0" and tasks[0]["category"] == "logic"
    assert [t["outcome"] for t in tasks[:4]] == ["success", "timeout", "error", "failure"]


def test_webgames_partial_budget_stop_profile_and_keys() -> None:
    from evals.dashboard import run_key

    assert to_rows(prepare(_webgames_report(tasks=5), {}))[0]["flagged"] == "partial: 5 of 52 tasks"
    stopped = prepare(_webgames_report(tasks=5, budget_stop=True), {})
    assert stopped["budget_stop"] == {"limit_usd": 2.0, "spent_usd": 0.5, "tasks_run": 5, "tasks_planned": 5}
    assert stopped["config"]["flagged"].startswith("stopped at the $2 cost cap")
    claude = prepare(_webgames_report(model="claude-sonnet-5-5"), {})
    assert claude["config"]["model_profile"] == "claude-sonnet-5-5"
    assert run_key(prepare(_webgames_report(), {})) != run_key(prepare(_webgames_report(run_uid="u2"), {}))


def test_a_webgames_drop_is_flagged_and_named_webgames() -> None:
    from evals.leaderboard.changes import DROP_POINTS

    assert DROP_POINTS["webgames"] == 8.0
    report = prepare(_webgames_report(), {})
    old = [(f"game-{i}", "success") for i in range(52)]
    previous = ("old-key", {"success": 52, "tasks": 52}, "https://gh/run/1", datetime(2026, 12, 1, tzinfo=timezone.utc))
    add_change(_CellConn(previous, {"old-key": old}), report)
    assert report["summary"]["drop"]["threshold"] == 8.0


def test_no_screen_or_trace_of_a_webgames_run_is_ever_uploaded(tmp_path, monkeypatch) -> None:
    """A solved page shows its password, so nothing is uploaded even when a screens folder is there."""
    import evals.dashboard as dashboard

    path = tmp_path / "webgames-20261224T101500.json"
    path.write_text(json.dumps(_webgames_report(tasks=1)))
    screens = path.with_suffix("")
    screens.mkdir()
    (screens / "game-0.png").write_bytes(b"png")
    uploaded: list = []
    monkeypatch.setattr(dashboard, "add_change", lambda *a, **k: None)
    monkeypatch.setattr(dashboard, "write_report", lambda conn, report: "key")
    assert import_reports([path], _NoConn(), {}, uploader=lambda files: uploaded.extend(files) or ["u"] * len(files)) == ["key"]
    assert uploaded == []


@pytest.mark.parametrize("parts", [("webgames-report", "webgames-out", "webgames-x"), ("webgames-out", "webgames-x"),
                                   ("webgames-report-cell2",), ("webgames-report", "webgames-out", "other")])
def test_only_a_webgames_report_is_imported_from_a_webgames_artifact(tmp_path, monkeypatch, capsys, parts) -> None:
    import evals.dashboard as dashboard

    folder = tmp_path.joinpath("artifacts", "7", *parts)
    folder.mkdir(parents=True)
    (folder / "a.json").write_text(json.dumps(_osworld_report()))
    (folder / "b.json").write_text(json.dumps(_webgames_report()))
    written: list[dict] = []
    monkeypatch.setattr(dashboard, "add_change", lambda *a, **k: None)
    monkeypatch.setattr(dashboard, "write_report", lambda conn, report: written.append(report) or "key")
    assert import_reports([tmp_path / "artifacts" / "7"], _NoConn(), {}) == ["key"]
    assert [r["mode"] for r in written] == ["webgames"]
    assert "only a WebGames report" in capsys.readouterr().err


@pytest.mark.parametrize("name,own", [
    ("bench-1", "plain"), ("grounding-computer_use", "grounding"), ("osworld-report", "osworld"),
    ("osworld-report-v2", "osworld2"), ("osworld-report-full", "osworldfull"), ("mind2web-report", "mind2web"),
    ("mind2web-run-cell1", "mind2web"), ("webarena-report", "webarena"), ("webgames-report", "webgames"),
    ("webgames-run-cell1", "webgames"), ("vpi-bench-report", "vpibench"), ("vpi-bench-report-cell2", "vpibench"),
    ("vpi-bench-out/vpi-bench-x", "vpibench"), ("waa-report", "waa"), ("waa-report/.var/bench", "waa")])
def test_every_benchmarks_artifact_is_known_to_the_shared_rule(tmp_path, name: str, own: str) -> None:
    """The per-benchmark rules can hide a name missing from ARTIFACT_GIVES, so ask the shared rule itself."""
    import evals.dashboard as dashboard

    path = tmp_path / name / "x.json"
    kinds = [*dashboard.BENCHMARK_REPORTS, dashboard.PLAIN, None]
    assert [k for k in kinds if not dashboard.from_another_benchmarks_artifact(path, [tmp_path], k)] == [own]


def test_every_artifact_the_import_downloads_has_its_own_benchmark() -> None:
    """A new benchmark's download pattern in dashboard-data.yml must be in ARTIFACT_GIVES, or nothing guards it."""
    import re

    import evals.dashboard as dashboard

    workflow = (Path(__file__).parents[2] / ".github" / "workflows" / "dashboard-data.yml").read_text(encoding="utf-8")
    patterns = set(re.findall(r"--pattern '([^'*]+)\*'", workflow))
    assert len(patterns) >= 6
    assert not [p for p in patterns if not p.startswith(tuple(dashboard.ARTIFACT_GIVES))]
    assert set(dashboard.ARTIFACT_GIVES.values()) == {*dashboard.BENCHMARK_REPORTS, dashboard.PLAIN}


@pytest.mark.parametrize("folder,kept", [
    ("grounding-cell1", False), ("grounding-cell1/.var/bench", False), ("osworld-report-cell2/.var/bench", False),
    ("mind2web-report/a/b", False), ("bench-1", False), ("webarena-report-cell3", False),
    ("grounding-cell1/webgames-out/webgames-x", False),
    ("webgames-report-cell3", True), ("webgames-report/webgames-out/webgames-x", True),
    ("webgames-out/webgames-x", True)])
@pytest.mark.parametrize("plain", [False, True])  # a plain report that only calls itself WebGames
def test_a_webgames_report_is_not_imported_from_another_benchmarks_artifact(tmp_path, monkeypatch, capsys, folder,
                                                                         kept, plain) -> None:
    """A PR's code writes a grounding artifact, so a WebGames score in it is not the runner's."""
    import evals.dashboard as dashboard

    root = tmp_path / "bench-reports"  # the imported folder's own name says nothing
    path = root / folder / "webgames-20261224T101500.json"
    path.parent.mkdir(parents=True)
    report = _webgames_report()
    if plain:
        report = {"suite": "webgames", "mode": "webgames", "started_at": report["started_at"],
                  "summary": {"tasks": 1, "success_rate": 1.0}, "results": [{"task": "t", "outcome": "success"}]}
    path.write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(dashboard, "add_change", lambda *a, **k: None)
    monkeypatch.setattr(dashboard, "write_report", lambda conn, report: "key")
    # A plain report in a webgames folder is refused by the older rule first: only a WebGames report comes from there.
    older_rule = plain and "webgames-" in folder
    assert import_reports([root], _NoConn(), {}) == (["key"] if kept and not older_rule else [])
    err = capsys.readouterr().err
    assert ("only a WebGames report" in err) is older_rule
    assert ("another benchmark's artifact" in err) is (not kept and not older_rule)


def _osworld_v2_report(tasks: int = 2, suite_size: int = 2, **top) -> dict:
    """The report the runner itself writes (evals.osworld_v2.public_report), not a hand-made shape."""
    numbers = [f"{i:03d}" for i in range(1, tasks + 1)]
    rows = [osworld_v2.public_row({"id": n, "status": "passed" if n == "001" else "failed", "score": 1.0 if n == "001" else 0.6,
                                   "cost_usd": 2.5, "seconds": 600, "steps": 40}, numbers) for n in numbers]
    args = osworld_v2.build_parser().parse_args([])
    report = osworld_v2.public_report({"model_id": "gemini-3.6-flash"}, rows, args, planned=tasks,
                                      suite_size=suite_size, complete=True, started_at="20261224T101500Z")
    return {**report, **top}


def test_an_osworld_2_report_is_a_run_of_its_own_with_partial_scores(tmp_path) -> None:
    folder = tmp_path / "osworld-report-v2"
    folder.mkdir()
    (folder / "osworld_v2-20261224T101500.json").write_text(json.dumps(_osworld_v2_report()))
    assert [p.name for p in find_reports([tmp_path])] == ["osworld_v2-20261224T101500.json"]
    run, tasks = to_rows(prepare(_osworld_v2_report(), {}))
    assert (run["mode"], run["suite"], run["backend"], run["model"]) == ("osworld2", "osworld2", "computer_use", "gemini-3.6-flash")
    assert run["key"] == "osworld2-osworld2-computer_use-thin-password-20261224T101500Z"
    assert run["flagged"] is None and run["summary"]["success"] == 1 and run["summary"]["mean_score"] == 0.8
    assert [(t["task"], t["outcome"], t["result"]["score"]) for t in tasks] == [
        ("osworld_v2/001", "success", 1.0), ("osworld_v2/002", "failure", 0.6)]
    # It never shares a cell with OSWorld-Verified.
    assert run["key"] != to_rows(prepare(_full_osworld_report(), {}))[0]["key"]
    assert DROP_POINTS["osworld2"] == DROP_POINTS["osworld"]


def test_an_osworld_2_error_keeps_its_word_and_type() -> None:
    report = _osworld_v2_report()
    report["results"][1] = osworld_v2.public_row(
        {"id": "002", "status": "error", "score": 0.0, "note": "setup error: x", "error": "ImportError: x"}, ["002"])
    run, tasks = to_rows(prepare(report, {}))
    assert (tasks[1]["result"]["error"], tasks[1]["result"]["error_type"]) == ("setup error", "ImportError")
    assert not run["flagged"]  # the other task has a score


NO_SCORE = "no score: every task broke down before it could be scored"


def test_a_run_in_which_every_task_errored_has_no_score() -> None:
    for report in (_osworld_report(), _osworld_v2_report(suite_size=5),  # both are also short of their suite
                   _webgames_report(), _webgames_report(tasks=5), _mind2web_report()):
        for row in report["results"]:
            row.update(status="error", passed=False, score=0.0)
        assert to_rows(prepare(report, {}))[0]["flagged"] == NO_SCORE


def _all_broken(report: dict) -> dict:
    """Every task ran and ended on the model API refusing the key; no verdict is true."""
    for row in report["results"]:
        row.update(status="ran" if "task_id" in row else "failed", passed=False, score=0.0, failure_cause="api_error",
                   error="401 bad key")
    return report


@pytest.mark.parametrize("make", [
    _full_osworld_report,
    lambda: _osworld_v2_report(),
    lambda: _mind2web_report(graded=True),
    lambda: _mind2web_report(graded=False),
    lambda: _webarena_report(graded=True),
    lambda: _webarena_report(graded=False),
    lambda: _webgames_report(),
])
def test_kan_515_an_all_broken_run_has_no_pass_rate_and_keeps_its_spend(make) -> None:
    raw = _all_broken(make())
    raw["budget_stop"] = {"limit_usd": 5.0, "spent_usd": 5.1, "tasks_run": 2, "tasks_planned": 25}
    report = prepare(raw, {})
    assert report["config"]["flagged"] == NO_SCORE
    summary = report["summary"]
    assert summary["passed"] is None and summary["success_rate"] is None and summary.get("mean_score") is None
    assert summary["cost_usd"] == raw["summary"]["cost_usd"]
    add_change(_CellConn(None, {}), report)
    assert "score_range" not in report["summary"] and "change" not in report["summary"]
    sent: list[str] = []
    assert check_alerts(None, report, sent.append) and len(sent) == 1  # the cost cap stop still alerts
    assert to_rows(report)[0]["flagged"] == NO_SCORE


def test_kan_515_one_real_result_among_broken_tasks_keeps_the_score() -> None:
    raw = _all_broken(_full_osworld_report())
    raw["results"][0].update(failure_cause="wrong_result", error=None)
    report = prepare(raw, {})
    assert not report["config"].get("flagged") and report["summary"]["success_rate"] == 0.333


@pytest.mark.parametrize(("error", "samples"), [(300, 300), (0, 0)])
def test_kan_515_a_grounding_run_of_only_errors_has_no_score_and_keeps_its_spend(error: int, samples: int) -> None:
    raw = _grounding_report()
    raw["summary"].update(samples=samples, hit=0, miss=0, no_click=0, error=error, accuracy=0.0)
    report = prepare(raw, {})
    assert report["config"]["flagged"] == "no score: every sample broke down before it could be scored"
    assert report["summary"]["success_rate"] is None and report["summary"]["cost_usd"] == 3.2
    add_change(None, report)
    assert "change" not in report["summary"]


def _previous_osworld2(rows: list[tuple[str, str]]):
    previous = ("old-key", {"success": 0, "tasks": len(rows)}, "https://gh/run/1",
                datetime(2026, 12, 1, tzinfo=timezone.utc))
    return _CellConn(previous, {"old-key": rows})


def test_an_osworld_2_drop_needs_two_tasks_of_a_short_list() -> None:
    old = [(f"osworld_v2/{i:03d}", "success") for i in range(1, 7)]
    for broke, flagged in ((1, False), (2, True)):
        report = _osworld_v2_report(tasks=6, suite_size=6)
        for i, row in enumerate(report["results"]):
            row.update(passed=i >= broke, status="passed" if i >= broke else "failed", score=1.0 if i >= broke else 0.0)
        prepared = prepare(report, {})
        add_change(_previous_osworld2(old), prepared)
        assert ("drop" in prepared["summary"]) is flagged, (broke, prepared["summary"])
    assert prepared["summary"]["drop"] == {"points": 33.3, "threshold": 33.3}


def test_osworld_2_runs_over_another_task_list_are_not_compared() -> None:
    first, second = prepare(_osworld_v2_report(tasks=2), {}), prepare(_osworld_v2_report(tasks=3, suite_size=3), {})
    assert first["config"]["task_list"] != second["config"]["task_list"]
    conn = _CellConn(None, {})
    add_change(conn, second)
    sql, params = next(q for q in conn.queries if "bench_runs" in q[0])
    assert "config->>'task_list'" in sql and second["config"]["task_list"] in params


def test_a_backfilled_osworld_2_run_is_compared_with_its_own_task_list(monkeypatch) -> None:
    stored = ("new-key", "osworld2", "osworld2", None, "thin", "m", "p", datetime(2026, 12, 2, tzinfo=timezone.utc),
              {"task_list": "abc"}, {})

    class Conn(_CellConn):
        def execute(self, sql, params=None):
            super().execute(sql, params)
            if "NOT (summary ? 'change')" in sql:
                self._rows = [stored]
            return self

        def commit(self):
            pass

    import sys
    import types

    from evals import dashboard

    # fill_changes only wraps its update in psycopg's Jsonb, and the driver need not be installed here.
    json_types = types.ModuleType("psycopg.types.json")
    json_types.Jsonb = lambda value: value
    for name in ("psycopg", "psycopg.types"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "psycopg.types.json", json_types)
    conn = Conn(None, {"new-key": [("osworld_v2/001", "success")]})
    assert dashboard.fill_changes(conn) == 1
    _, params = next(q for q in conn.queries if "config->>'task_list'" in q[0])
    assert "abc" in params


def test_osworld_2_runs_with_other_limits_are_other_cells() -> None:
    default = prepare(_osworld_v2_report(), {})["config"]
    assert (default["harness_profile"], default["max_steps"], default["max_task_cost_usd"]) == ("thin-password", 150, 2.0)
    for change, harness in (({"max_steps": 100}, "thin-password-100steps-2usd"), ({"max_task_cost_usd": 5.0}, "thin-password-150steps-5usd")):
        run, _ = to_rows(prepare(_osworld_v2_report(**change), {}))
        assert run["harness_profile"] == harness and harness in run["key"]


def test_the_page_names_the_limits_of_an_osworld_2_configuration() -> None:
    import shutil
    import subprocess
    from pathlib import Path

    node = shutil.which("node")
    if not node:
        pytest.skip("no node")
    source = (Path(__file__).resolve().parents[2] / "dashboard" / "app.js").read_text(encoding="utf-8")
    start = source.index("function harnessSuffix(")
    fn = source[start:source.index("\n}\n", start) + 3]
    script = fn + 'console.log(JSON.stringify([harnessSuffix("G","thin-donecheck-100steps-5usd"),harnessSuffix("G","thin")]));'
    out = subprocess.run([node, "-e", script], capture_output=True, text=True, encoding="utf-8", check=True,
                         stdin=subprocess.DEVNULL).stdout
    assert json.loads(out) == ["G \u00b7 thin, done check \u00b7 100 steps, $5 a task", "G \u00b7 thin"]


def test_running_plan_and_planner_runs_are_their_own_cells() -> None:
    """KAN-516: one cell per arm and per planner model; a report without the fields keeps today's cell."""
    arms = [{}, {"running_plan": True, "planner": ""}, {"running_plan": False, "planner": "claude-opus-5-5"},
            {"running_plan": False, "planner": "claude-sonnet-5-5"},
            {"planner": "claude-opus-5-5", "hybrid": True, "done_check": True}, {"done_proof": True},
            {"planner": "claude-opus-5-5", "done_proof": True, "done_check": True}, {"exact_task": True},
            {"exact_task": True, "done_proof": True, "done_check": True}]
    rows = [to_rows(prepare(_full_osworld_report(**arm), {}))[0] for arm in arms]
    assert [r["harness_profile"] for r in rows] == [
        "thin", "thin-plan", "thin-planner-claude-opus-5-5", "thin-planner-claude-sonnet-5-5",
        "thin-hybrid-planner-claude-opus-5-5-donecheck", "thin-doneproof",
        "thin-planner-claude-opus-5-5-doneproof-donecheck", "thin-exacttask", "thin-exacttask-doneproof-donecheck"]
    assert len({r["key"] for r in rows}) == len(rows)
    assert [(r["config"]["running_plan"], r["config"]["planner"]) for r in rows[:3]] == [
        (False, ""), (True, ""), (False, "claude-opus-5-5")]
    assert [r["config"]["done_proof"] for r in rows] == [False] * 5 + [True, True, False, True]
    assert [r["config"]["exact_task"] for r in rows] == [False] * 7 + [True, True]


def test_kan_540_a_password_line_run_is_its_own_cell_and_an_old_report_keeps_its_cell() -> None:
    arms = [{}, {"password_line": True}, {"password_line": True, "hybrid": True, "done_check": True}]
    rows = [to_rows(prepare(_full_osworld_report(**arm), {}))[0] for arm in arms]
    assert [r["harness_profile"] for r in rows] == ["thin", "thin-password", "thin-password-hybrid-donecheck"]
    assert len({r["key"] for r in rows}) == len(rows)
    assert [r["config"]["password_line"] for r in rows] == [False, True, True]
    v2 = _osworld_v2_report()
    assert v2["password_line"] is True
    assert to_rows(prepare(v2, {}))[0]["harness_profile"] == "thin-password"


def test_the_page_names_every_osworld_switch() -> None:
    import shutil
    import subprocess

    node = shutil.which("node")
    if not node:
        pytest.skip("no node")
    dashboard_dir = Path(__file__).resolve().parents[2] / "dashboard"
    source = (dashboard_dir / "app.js").read_text(encoding="utf-8")
    start = source.index("function harnessSuffix(")
    fn = source[start:source.index("\n}\n", start) + 3]
    cases = {
        "thin": "G \u00b7 thin", "thin-own": "G \u00b7 thin, own done", "thin-donecheck": "G \u00b7 thin, done check",
        "thin-hybrid": "G \u00b7 thin, with tools and structure",
        "thin-hybrid-donecheck": "G \u00b7 thin, with tools and structure, done check",
        "thin-plan": "G \u00b7 thin, running plan",
        "thin-hybrid-plan-donecheck": "G \u00b7 thin, with tools and structure, running plan, done check",
        "thin-planner-claude-opus-5-5": "G \u00b7 thin, planner Claude Opus 5.5",
        "thin-hybrid-planner-claude-sonnet-5-5-donecheck":
            "G \u00b7 thin, with tools and structure, planner Claude Sonnet 5.5, done check",
        "thin-planner-claude-next": "G \u00b7 thin, planner claude-next",
        "thin-doneproof": "G \u00b7 thin, done proof",
        "thin-exacttask": "G \u00b7 thin, exact task",
        "thin-planner-claude-opus-5-5-exacttask-doneproof-donecheck":
            "G \u00b7 thin, planner Claude Opus 5.5, exact task, done proof, done check",
        "thin-plan-doneproof-donecheck": "G \u00b7 thin, running plan, done proof, done check",
        "thin-planner-claude-opus-5-5-doneproof": "G \u00b7 thin, planner Claude Opus 5.5, done proof",
        "thin-planner-claude-opus-5-5-100steps-5usd":
            "G \u00b7 thin, planner Claude Opus 5.5 \u00b7 100 steps, $5 a task",
        "thin-password": "G \u00b7 thin, password line",
        "thin-password-doneproof": "G \u00b7 thin, password line, done proof",
        "thin-password-hybrid-donecheck": "G \u00b7 thin, password line, with tools and structure, done check",
        "thin-password-100steps-5usd": "G \u00b7 thin, password line \u00b7 100 steps, $5 a task",
        "full": "G", "thin-other": "G",
    }
    names = (dashboard_dir / "models.js").read_text(encoding="utf-8")
    ask = f'console.log(JSON.stringify({json.dumps(list(cases))}.map((h) => harnessSuffix("G", h))));'
    out = subprocess.run([node, "-e", names + fn + ask], capture_output=True, text=True, encoding="utf-8", check=True,
                         stdin=subprocess.DEVNULL).stdout
    assert json.loads(out) == list(cases.values())
    alone = subprocess.run([node, "-e", fn + 'console.log(harnessSuffix("G", "thin-planner-claude-opus-5-5"));'],
                           capture_output=True, text=True, encoding="utf-8", check=True, stdin=subprocess.DEVNULL).stdout
    assert alone.strip() == "G \u00b7 thin, planner claude-opus-5-5"


def test_an_osworld_2_import_keeps_only_numbers_and_fixed_words() -> None:
    report = _osworld_v2_report()
    report["results"][0] |= {"instruction": "ZZMARKER", "log": "ZZMARKER", "final_screenshot": "ZZMARKER"}
    report["results"][1] |= {"error": "ZZMARKER", "failure_cause": "ZZMARKER", "status": "ZZMARKER"}
    report["results"].append({"id": "ZZMARKER"})
    run, tasks = to_rows(prepare(report, {}))
    assert len(tasks) == 2 and "ZZMARKER" not in json.dumps([run["config"], tasks], default=str)


def test_an_osworld_2_pilot_is_flagged_and_its_demo_is_not_imported() -> None:
    assert to_rows(prepare(_osworld_v2_report(tasks=2, suite_size=9), {}))[0]["flagged"] == "partial: 2 of 9 tasks"
    with pytest.raises(UnusableReport):
        prepare(_osworld_v2_report(benchmark="osworld-v2.1-demo"), {})


# ---------- KAN-496: WebArena-Verified reports ----------


def _webarena_report(graded: bool = True, tasks: int = 25, **top) -> dict:
    """The report contract of evals/webarena.py."""
    types = ["retrieve"] * 12 + ["mutate"] * 11 + ["navigate"] * 2
    results = []
    for i in range(tasks):
        passed = (i % 5 == 0) if graded else None
        status = "timed_out" if i == 1 else "error" if i == 2 else "ran"
        results.append({"task_id": str(100 + i), "task_type": types[i], "intent": "Do X", "status": status,
                        "passed": passed, "score": (1.0 if passed else 0.0) if graded else None, "ungraded": not graded,
                        "grade_note": None, "run_id": f"r{i}", "cost_usd": 0.1, "seconds": 60.0, "steps": 5})
    note = "One site (shop admin) only: compares only roughly with published scores over all 812 tasks."
    return {
        "benchmark": "webarena-verified-subset", "harness": "thin", "git_sha": "abc123", "model": "",
        "model_id": "gemini-3.5-flash", "run_uid": "u1", "label": "Gemini · WebArena-Verified (shop admin)",
        "site": "shopping_admin", "started_at": "20261224T101500Z", "complete": True, "budget_stop": False,
        "tasks_planned": tasks, "suite_size": 25, "dataset_version": "1.2.3", "graded": graded,
        "grader": {"name": "webarena-verified", "version": "1.2.3"}, "note": note,
        "summary": {"tasks": tasks, "passed": sum(bool(r["passed"]) for r in results), "success_rate": 0.2,
                    "cost_usd": round(0.1 * tasks, 4), "errors": 1, "timed_out": 1},
        "results": results,
        **top,
    }


def test_a_graded_webarena_report_is_imported_as_mode_and_suite_webarena(tmp_path) -> None:
    (tmp_path / "webarena-20261224T101500.json").write_text(json.dumps(_webarena_report()), encoding="utf-8")
    assert [p.name for p in find_reports([tmp_path])] == ["webarena-20261224T101500.json"]
    prepared = prepare(_webarena_report(), {"git_sha": "branch"})
    assert prepared["config"]["git_sha"] == "abc123"  # the commit the run itself reported
    run, tasks = to_rows(prepared)
    assert (run["mode"], run["suite"], run["backend"], run["model"]) == ("webarena", "webarena", "computer_use", "gemini-3.5-flash")
    assert run["flagged"] is None and run["config"]["note"].startswith("One site (shop admin) only")
    assert run["summary"]["success"] == 5 and run["summary"]["timeout"] == 1 and run["summary"]["error"] == 1
    assert run["summary"]["failure"] == 18 and run["summary"]["judge_cost_usd"] == 0.0
    assert len(tasks) == 25 and tasks[0]["task"] == "100" and tasks[0]["category"] == "retrieve"
    assert tasks[0]["outcome"] == "success" and tasks[1]["outcome"] == "timeout"


def test_a_webarena_task_with_no_verdict_makes_the_run_cost_only() -> None:
    report = _webarena_report()
    report["results"][3].update(status="site_error", passed=None, score=None, ungraded=True)
    run = prepare(report, {})
    assert run["config"]["flagged"].startswith("ungraded: the official checker gave no verdict for 1 of 25 tasks")
    assert run["summary"]["success_rate"] is None and run["summary"]["ungraded"] == ["103"]
    assert run["results"][3]["outcome"] == "error"
    nothing = prepare(_webarena_report(graded=False), {})
    assert nothing["config"]["flagged"].startswith("ungraded") and nothing["summary"]["cost_usd"] == 2.5
    assert {r["outcome"] for r in nothing["results"]} == {"error"}


def test_a_webarena_pilot_budget_stop_and_run_key() -> None:
    from evals.dashboard import run_key

    assert to_rows(prepare(_webarena_report(tasks=5), {}))[0]["flagged"] == "partial: 5 of 25 tasks"
    stopped = prepare(_webarena_report(tasks=5, budget_stop=True, cost_cap_usd=1.5), {})
    assert stopped["budget_stop"]["limit_usd"] == 1.5 and stopped["config"]["flagged"].startswith("stopped at the $1.5")
    first = prepare(_webarena_report(), {})
    second = prepare(_webarena_report(run_uid="u2"), {})
    assert run_key(first) != run_key(second) and "gemini-3.5-flash" in run_key(first)


def test_a_webarena_drop_is_flagged_like_an_osworld_one() -> None:
    from evals.leaderboard.changes import DROP_POINTS

    assert DROP_POINTS["webarena"] == 8.0


@pytest.mark.parametrize("folder,kept", [
    ("grounding-cell1", False), ("grounding-cell1/.var/bench", False), ("osworld-report-cell2/.var/bench", False),
    ("mind2web-report/a/b", False), ("bench-1", False),
    ("webarena-report-cell3", True), ("webarena-report-cell3/webarena-out/20261224", True)])
@pytest.mark.parametrize("plain", [False, True])  # a plain report that only calls itself WebArena
def test_a_webarena_report_is_not_imported_from_another_benchmarks_artifact(tmp_path, monkeypatch, capsys, folder,
                                                                         kept, plain) -> None:
    """Fable on #642: a PR's code writes a grounding artifact, so a WebArena score in it is not the checker's."""
    import evals.dashboard as dashboard

    root = tmp_path / "bench-reports"  # the imported folder's own name says nothing
    path = root / folder / "webarena-20261224T101500.json"
    path.parent.mkdir(parents=True)
    report = _webarena_report()
    if plain:
        report = {"suite": "webarena", "mode": "webarena", "started_at": report["started_at"],
                  "summary": {"tasks": 1, "success_rate": 1.0}, "results": [{"task": "t", "outcome": "success"}]}
        kept = False  # only the runner's own report shape counts, even in the right artifact (KAN-506)
    path.write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(dashboard, "add_change", lambda *a, **k: None)
    monkeypatch.setattr(dashboard, "write_report", lambda conn, report: "key")
    assert import_reports([root], _NoConn(), {}) == (["key"] if kept else [])
    assert ("another benchmark's artifact" in capsys.readouterr().err) is not kept


@pytest.mark.parametrize("folder,kept", [
    ("grounding-cell1", False), ("grounding-cell1/.var/bench", False), ("osworld-report-cell2/.var/bench", False),
    ("mind2web-report/a/b", False), ("bench-1", False), ("webarena-report-cell3", False),
    ("grounding-cell1/osworld-report-v2", False),
    ("osworld-report-v2", True), ("osworld-report-v2-cell3/.var/bench", True)])
@pytest.mark.parametrize("plain", [False, True])  # a plain report that only calls itself OSWorld 2.0
def test_an_osworld_2_report_is_imported_only_from_its_own_artifact(tmp_path, monkeypatch, capsys, folder, kept,
                                                                    plain) -> None:
    import evals.dashboard as dashboard

    root = tmp_path / "bench-reports"  # the imported folder's own name says nothing
    path = root / folder / "osworld_v2-20261224T101500.json"
    path.parent.mkdir(parents=True)
    report = _osworld_v2_report()
    if plain:
        report = {"suite": "osworld2", "mode": "osworld2", "started_at": report["started_at"],
                  "summary": {"tasks": 1, "success_rate": 1.0}, "results": [{"task": "t", "outcome": "success"}]}
        kept = False  # only the runner's own report shape counts, even in the right artifact (KAN-506)
    path.write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(dashboard, "add_change", lambda *a, **k: None)
    monkeypatch.setattr(dashboard, "write_report", lambda conn, report: "key")
    assert import_reports([root], _NoConn(), {}) == (["key"] if kept else [])
    assert ("another benchmark's artifact" in capsys.readouterr().err) is not kept


@pytest.mark.parametrize("other", ["osworld", "grounding", "mind2web", "webarena", "plain"])
def test_an_osworld_2_artifact_gives_no_other_report(tmp_path, monkeypatch, capsys, other) -> None:
    import evals.dashboard as dashboard

    reports = {
        "osworld": _full_osworld_report(), "grounding": _grounding_report(), "mind2web": _mind2web_report(),
        "webarena": _webarena_report(),
        "plain": {"suite": "full", "started_at": "20261224T101500Z", "summary": {"tasks": 1, "success_rate": 1.0},
                  "results": [{"task": "t", "outcome": "success"}]},
    }
    path = tmp_path / "artifacts" / "osworld-report-v2-cell1" / f"{other}-20261224T101500.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(reports[other]), encoding="utf-8")
    written: list[dict] = []
    monkeypatch.setattr(dashboard, "add_change", lambda *a, **k: None)
    monkeypatch.setattr(dashboard, "write_report", lambda conn, report: written.append(report) or "key")
    assert import_reports([tmp_path / "artifacts"], _NoConn(), {}) == [] and not written
    assert "::warning::Skipping" in capsys.readouterr().err


def _reports_by_benchmark() -> dict[str, dict]:
    """One importable report of each benchmark, and plain ones (no benchmark's own shape)."""
    from evals.osworld_full import SPEC

    plain = {"suite": "full", "mode": "browser", "started_at": "20261224T101500Z",
             "summary": {"tasks": 1, "success_rate": 1.0}, "results": [{"task": "t", "outcome": "success"}]}
    return {
        "osworld": _full_osworld_report(), "osworld2": _osworld_v2_report(),
        "osworldfull": {**_full_osworld_report(), "benchmark": SPEC.benchmark}, "grounding": _grounding_report(),
        "mind2web": _mind2web_report(graded=True), "webarena": _webarena_report(), "webgames": _webgames_report(),
        "vpibench": _vpi_report(), "waa": _waa_report(), "plain": plain, "plain-named-grounding": {**plain, "suite": "grounding", "mode": "grounding"},
        "plain-named-osworld": {**plain, "suite": "OSWorld", "mode": "browser"},
        "no-suite": {k: v for k, v in plain.items() if k != "suite"},
    }


@pytest.mark.parametrize("folder,own", [
    ("grounding-computer_use", "grounding"), ("grounding-computer_use-cell1/.var/bench", "grounding"),
    ("osworld-report", "osworld"), ("osworld-report-cell2/.var/bench", "osworld"),
    ("osworld-report-v2", "osworld2"), ("osworld-report-full/.var/bench", "osworldfull"),
    ("mind2web-report-cell1", "mind2web"), ("mind2web-report/a/b", "mind2web"),
    ("webarena-report", "webarena"), ("webgames-report/webgames-out/webgames-x", "webgames"),
    ("vpi-bench-report/vpi-bench-out/vpi-bench-x", "vpibench"), ("vpi-bench-out/vpi-bench-x", "vpibench"),
    ("bench-computer_use/.var/bench", "plain"), ("grounding-computer_use/vpi-bench-out", None),
    ("grounding-computer_use/osworld-report", None), ("grounding-computer_use/mind2web-report", None),
    ("waa-report/.var/bench", "waa"), ("grounding-computer_use/waa-report", None)])
@pytest.mark.parametrize("kind", ["osworld", "osworld2", "osworldfull", "grounding", "mind2web", "webarena", "webgames", "vpibench", "waa",
                                  "plain", "plain-named-grounding", "plain-named-osworld", "no-suite"])
def test_an_artifact_gives_only_its_own_benchmarks_report(tmp_path, monkeypatch, capsys, folder, own, kind) -> None:
    """KAN-506: a PR's code writes a grounding artifact, so any other score in it is made up."""
    import evals.dashboard as dashboard

    root = tmp_path / "artifacts"
    path = root / folder / "x-20261224T101500.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(_reports_by_benchmark()[kind]), encoding="utf-8")
    written: list[dict] = []
    monkeypatch.setattr(dashboard, "add_change", lambda *a, **k: None)
    monkeypatch.setattr(dashboard, "write_report", lambda conn, report: written.append(report) or "key")
    if own == "plain" and kind == "no-suite":  # a broken report of the right kind still fails the import
        with pytest.raises(KeyError, match="suite"):
            import_reports([root], _NoConn(), {})
        assert not written
        return
    assert import_reports([root], _NoConn(), {}) == (["key"] if kind == own else [])
    assert len(written) == (kind == own)
    assert ("::warning::Skipping" in capsys.readouterr().err) is (kind != own)


@pytest.mark.parametrize("kind", ["osworld", "osworld2", "osworldfull", "grounding", "mind2web", "webarena", "webgames", "vpibench", "waa"])
@pytest.mark.parametrize("also_grounding", [False, True])
def test_a_report_is_judged_as_the_benchmark_it_is_stored_as(kind, also_grounding) -> None:
    """report_kind() and prepare() ask the shapes in one order, or a file with two shapes is judged as one benchmark and
    stored as another (Fable on #682)."""
    import evals.dashboard as dashboard

    report = _reports_by_benchmark()[kind]
    if also_grounding:
        report = {**report, **_grounding_report()}
    stored = prepare(report, {}, "20261224T101500")
    assert {stored["suite"], stored["mode"]} == {dashboard.report_kind(report)} == {"grounding" if also_grounding else kind}


@pytest.mark.parametrize("kind", ["osworld", "osworld2", "osworldfull", "grounding", "mind2web", "webarena", "webgames", "vpibench", "waa", "plain"])
@pytest.mark.parametrize("by_hand", [False, True])
def test_a_report_outside_any_artifact_folder_is_still_imported(tmp_path, monkeypatch, kind, by_hand) -> None:
    """The backfill of committed reports (dashboard/data/reports), and a file a person names by hand."""
    import evals.dashboard as dashboard

    path = tmp_path / "dashboard" / "data" / "reports" / "x-20261224T101500.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(_reports_by_benchmark()[kind]), encoding="utf-8")
    monkeypatch.setattr(dashboard, "add_change", lambda *a, **k: None)
    monkeypatch.setattr(dashboard, "write_report", lambda conn, report: "key")
    assert import_reports([path if by_hand else tmp_path], _NoConn(), {}) == ["key"]


def test_the_import_never_reads_a_har(tmp_path, monkeypatch) -> None:
    """KAN-496: a HAR holds cookies and sign-in headers, so it is not even parsed as a report."""
    import evals.dashboard as dashboard

    har = tmp_path / "network.har"
    har.write_text(json.dumps(_webarena_report()), encoding="utf-8")
    assert find_reports([tmp_path]) == [] and find_reports([har]) == []
    written: list[dict] = []
    monkeypatch.setattr(dashboard, "add_change", lambda *a, **k: None)
    monkeypatch.setattr(dashboard, "write_report", lambda conn, report: written.append(report) or "key")
    assert import_reports([har], _NoConn(), {}) == [] and not written


def test_a_webarena_task_cut_off_mid_run_leaves_the_finished_ones_scored(tmp_path) -> None:
    from evals import bench_runner as br
    from evals import webarena as w

    report = _webarena_report(tasks=3)
    for r in report["results"]:
        r.update(status="ran", passed=True, score=1.0)
    runs, task = tmp_path / "runs", {"task_id": 103, "task_type": "retrieve", "intent": "x",
                                     "start_urls": ["__SHOPPING_ADMIN__"]}
    with pytest.raises(KeyboardInterrupt), br.record_stopped_task(
            str(runs), report["results"], lambda run_id: w.stopped_result(task, run_id)):
        (runs / "abc12345" / "step_1").mkdir(parents=True)
        raise KeyboardInterrupt
    report["results"][3]["cost_usd"] = 0.5
    report.update(complete=False, tasks_planned=25, summary=w.summarize(report["results"]))
    assert (report["summary"]["passed"], report["summary"]["success_rate"], report["summary"]["ungraded"]) == (3, 1.0, [])
    assert report["summary"]["by_cause"] == {}  # the cut-off task is no failure of any cause
    assert (report["summary"]["tasks"], report["summary"]["errors"]) == (3, 0)

    run, tasks = to_rows(prepare(report, {}))
    assert run["flagged"] == "incomplete: the run ended after 3 of 25 tasks (crashed, timed out or cancelled)"
    summary = run["summary"]
    assert (summary["tasks"], summary["success"], summary["error"], summary["success_rate"]) == (3, 3, 0, 1.0)
    assert summary["cost_usd"] == 0.8 and summary["incomplete"] is True and len(tasks) == 4


@pytest.mark.parametrize("build", [_osworld_report, _mind2web_report, _webarena_report, _webgames_report])
@pytest.mark.parametrize("finished", [0, 2])
def test_a_report_that_counted_a_cut_off_task_is_imported_without_it(build, finished) -> None:
    report = build()
    row = {**report["results"][0], "passed": True, "status": "ran", "seconds": 10, "cost_usd": 0.1}
    ids = [key for key in ("id", "task_id") if key in row]
    rows = [{**row, **{key: f"t{i}" for key in ids}} for i in range(finished)]
    cut = {**row, **{key: "cut" for key in ids}, "passed": None, "status": "error", "seconds": 90, "cost_usd": 0.5,
           "cut_off": True}
    n = finished + 1
    report.update(complete=False, results=[*rows, cut],
                  summary={"tasks": n, "passed": finished, "errors": 1, "timed_out": 0, "mean_seconds": 50.0,
                           "success_rate": 1.0 if finished else None, "cost_usd": round(0.1 * finished + 0.5, 4)})
    summary = prepare(report, {})["summary"]
    assert (summary["tasks"], summary["errors"], summary["error"]) == (finished, 0, 0)
    assert summary["mean_seconds"] == (10.0 if finished else None)  # no finished task: unknown, not 0 s
    cost = round(0.1 * finished + 0.5, 4)
    assert summary["cost_usd"] == cost
    assert summary["cost_per_task_usd"] == (round(cost / finished, 4) if finished else None)


def _full_list_report() -> dict:
    return {**_osworld_report(), "benchmark": "osworld-verified-full"}


@pytest.mark.parametrize("build", [_osworld_report, _full_list_report, _osworld_v2_report, _mind2web_report,
                                   _webarena_report, _webgames_report])
@pytest.mark.parametrize("written", [50.0, None])
def test_a_row_with_null_seconds_still_imports(build, written) -> None:
    report = build()
    for r in report["results"]:
        r["seconds"] = 40
    report["results"][0]["seconds"] = None
    report["summary"].pop("mean_seconds", None)
    if written is not None:
        report["summary"]["mean_seconds"] = written
    n = len(report["results"])
    run, _ = to_rows(prepare(report, {}))
    assert run["summary"]["mean_seconds"] == (written if written is not None else round(40 * (n - 1) / n, 2))


@pytest.mark.parametrize("build", [_mind2web_report, _webarena_report])
@pytest.mark.parametrize("graded", [True, False])
def test_the_ungraded_list_names_finished_tasks_only(build, graded) -> None:
    report = build(graded=graded, tasks=3, complete=False)
    ids = [r["task_id"] for r in report["results"]]
    for r in report["results"]:
        r.update(status="ran", ungraded=not graded)
    report["results"][0]["ungraded"] = True
    report["results"][2].update(cut_off=True, status="error", passed=None, ungraded=True)
    summary = prepare(report, {})["summary"]
    assert summary["ungraded"] == (ids[:1] if graded else ids[:2])


@pytest.mark.parametrize("build", [_mind2web_report, _webarena_report])
@pytest.mark.parametrize("graded", [True, False])
def test_a_run_of_only_cut_off_tasks_has_no_score(build, graded) -> None:
    report = build(graded=graded, tasks=1, complete=False)
    report["results"][0].update(cut_off=True, status="error", passed=None, score=None, ungraded=True, seconds=90)
    run, _ = to_rows(prepare(report, {}))
    assert run["flagged"].startswith("no score:")
    summary = run["summary"]
    assert (summary["tasks"], summary["success_rate"], summary["mean_seconds"], summary.get("ungraded", [])) == (0, None, None, [])
    assert summary["cost_usd"] == pytest.approx(0.1)


def test_no_finished_task_leaves_each_runners_mean_unknown_and_no_rows_keeps_it_zero() -> None:
    from evals import bench_runner as br
    from evals import mind2web
    from evals import webarena as w

    cut = {"task_id": "t", "level": "easy", "task_type": "retrieve", "domain": "d", "status": "error", "passed": None,
           "cost_usd": 0.5, "seconds": 90, "cut_off": True}
    for summarize in (br.summarize, mind2web.summarize, w.summarize):
        assert summarize([cut])["mean_seconds"] is None
        assert summarize([])["mean_seconds"] == 0.0


def test_a_cut_off_task_is_left_out_of_the_stored_score_range() -> None:
    from evals import mind2web

    done = {"task_id": "t0", "level": "easy", "status": "ran", "passed": True, "cost_usd": 0.1}
    cut = {**mind2web.stopped_result({"task_id": "t1", "level": "easy", "website": "w", "confirmed_task": "x"}, "r"),
           "cut_off": True, "cost_usd": 0.5}
    report = prepare({"benchmark": mind2web.BENCHMARK, "graded": True, "started_at": "20261224T101500Z",
                      "complete": False, "tasks_planned": 25, "suite_size": 25,
                      "summary": mind2web.summarize([done, cut], graded=True), "results": [done, cut]}, {})
    add_change(_NoConn(), report)
    assert report["summary"]["score_range"] == {"score": 1.0, "low": 1.0, "high": 1.0, "tasks": 1}
    assert report["summary"]["by_cause"] == {}  # nor is it counted as a failure of any cause

def test_a_mind2web_task_cut_off_mid_run_is_not_counted_in_the_rate() -> None:
    from evals import mind2web

    done = [{"task_id": f"t{i}", "level": "easy", "status": "ran", "passed": True, "cost_usd": 0.1, "seconds": 10}
            for i in range(3)]
    cut = {**mind2web.stopped_result({"task_id": "t3", "level": "easy", "website": "w", "confirmed_task": "x"}, "r"),
           "cut_off": True, "cost_usd": 0.5, "seconds": 90}
    results = [*done, cut]
    summary = mind2web.summarize(results, graded=True)
    assert (summary["passed"], summary["success_rate"], summary["by_level"]["easy"]["tasks"]) == (3, 1.0, 3)
    assert (summary["tasks"], summary["errors"], summary["mean_seconds"], summary["cost_usd"]) == (3, 0, 10.0, 0.8)
    none_finished = mind2web.summarize([cut], graded=True)
    assert (none_finished["tasks"], none_finished["success_rate"], none_finished["mean_seconds"]) == (0, None, None)
    report = {"benchmark": mind2web.BENCHMARK, "graded": True, "started_at": "20261224T101500Z", "complete": False,
              "tasks_planned": 25, "suite_size": 25, "summary": summary, "results": results}
    run, tasks = to_rows(prepare(report, {}))
    assert run["flagged"].startswith("incomplete") and len(tasks) == 4
    assert (run["summary"]["tasks"], run["summary"]["success"], run["summary"]["error"]) == (3, 3, 0)
    assert run["summary"]["cost_usd"] == 0.8


class _CorrectionConn:
    """The rows the cost corrections read and write: bench_runs by key, their task costs, and run_costs by run id."""

    def __init__(self, runs: dict[str, dict], costs: dict[int, float] | None = None) -> None:
        self.runs = runs
        self.costs = costs
        self._rows: list = []

    def execute(self, sql, params=None):
        if sql.startswith("SELECT key, mode, started_at"):
            self._rows = [(k, r["mode"], r["started_at"], r["url"], r["notes"], json.loads(json.dumps(r["summary"])))
                          for k, r in self.runs.items()]
        elif sql.startswith("UPDATE bench_runs"):
            self.runs[params[1]]["summary"] = json.loads(params[0])
        elif sql.startswith("SELECT task, attempt, cost_usd"):
            self._rows = [(i, 1, t["cost_usd"], t.get("input_tokens"), t.get("output_tokens"), t.get("cache_read_tokens"))
                          for i, t in enumerate(self.runs[params[0]]["tasks"])]
        elif sql.startswith("UPDATE bench_task_results"):
            cost, patch, key, task, _attempt = params
            row = self.runs[key]["tasks"][task]
            assert "result = result || %s::jsonb" in sql
            row.update(cost_usd=cost, result={**row["result"], **json.loads(patch)})
        elif sql.startswith("SELECT to_regclass"):
            self._rows = [(None if self.costs is None else "run_costs",)]
        elif sql.startswith("UPDATE run_costs"):
            if params[1] in self.costs:
                self.costs[params[1]] = params[0]
        return self

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0]

    def commit(self) -> None: ...

    def rollback(self) -> None: ...


def _url(run_id: int) -> str:
    return f"https://github.com/o/r/actions/runs/{run_id}"


def _task(cost: float, **tokens: int) -> dict:
    return {"cost_usd": cost, "result": {"cost_usd": cost}, **tokens}


def _costs(conn, key: str) -> list[float]:
    """The task costs, after checking the report's copy (result.cost_usd, "By task") says the same."""
    rows = conn.runs[key]["tasks"]
    assert [t["result"]["cost_usd"] for t in rows] == [t["cost_usd"] for t in rows]
    return [t["cost_usd"] for t in rows]


def _stored(summary: dict, run_id: int | None = 77, stamp: str = "20261215T000000Z", mode: str = "osworld",
            tasks: tuple = (), notes: bool = False) -> dict:
    return {"mode": mode, "started_at": datetime.strptime(stamp, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc),
            "url": None if run_id is None else _url(run_id), "notes": notes, "summary": dict(summary),
            "tasks": [_task(t) if isinstance(t, float) else t for t in tasks]}


CORRECTIONS = {"77": {"added_usd": 0.5, "why": "stored text", "checked": "2026-12-26"}}


def _corrections(tmp_path, monkeypatch, entries: dict = CORRECTIONS) -> None:
    from evals import dashboard

    path = tmp_path / "cost_corrections.json"
    path.write_text(json.dumps(entries), encoding="utf-8")
    monkeypatch.setattr(dashboard, "COST_CORRECTIONS", path)


def _apply(conn) -> int:
    from evals.dashboard import apply_cost_corrections

    return apply_cost_corrections(conn)


def test_a_cost_correction_is_added_once_and_again_after_a_reimport(tmp_path, monkeypatch) -> None:
    _corrections(tmp_path, monkeypatch)
    old = {"cost_usd": 1.25, "tasks": 4, "cost_per_task_usd": 0.3125, "cache_write_tokens": None}
    conn = _CorrectionConn({"k": _stored(old, tasks=(1.0,)), "other": _stored(old, 177)}, costs={77: 1.25})
    assert _apply(conn) == 1
    summary = conn.runs["k"]["summary"]
    assert (summary["cost_usd"], summary["cost_per_task_usd"]) == (1.75, 0.4375)
    assert summary["cost_corrected"] == {"from_usd": 1.25, "added_usd": 0.5, "why": "stored text"}
    assert conn.costs == {77: 1.75} and conn.runs["other"]["summary"] == old
    assert _costs(conn, "k") == [1.0]  # an added amount is for the run as a whole
    assert _apply(conn) == 0 and conn.runs["k"]["summary"] == summary
    conn.runs["k"] = _stored(old)  # a re-import writes the report's own numbers again
    assert _apply(conn) == 1 and conn.runs["k"]["summary"] == summary


@pytest.mark.parametrize("extra", [
    {"cache_write_tokens": 10},
    {"by_model": {"gpt-6.3-astra": {"cache_write_tokens": 10}}},
    {"cost_usd": None},
])
def test_a_report_that_priced_its_stored_tokens_or_has_no_cost_is_not_corrected(tmp_path, monkeypatch, extra) -> None:
    _corrections(tmp_path, monkeypatch)
    summary = {"cost_usd": 1.0, "tasks": 1, **extra}
    conn = _CorrectionConn({"k": _stored(summary)})
    assert _apply(conn) == 0 and conn.runs["k"]["summary"] == summary


def test_a_run_with_two_reports_is_refused_not_split(tmp_path, monkeypatch, capsys) -> None:
    _corrections(tmp_path, monkeypatch)
    conn = _CorrectionConn({k: _stored({"cost_usd": 1.0, "tasks": 1}) for k in "ab"}, costs={77: 2.0})
    assert _apply(conn) == 0 and conn.costs == {77: 2.0}
    assert all("cost_corrected" not in r["summary"] for r in conn.runs.values())
    assert "77" in capsys.readouterr().err


def test_an_entry_can_set_the_cost_of_one_of_two_reports_or_of_a_run_without_a_workflow(tmp_path, monkeypatch) -> None:
    _corrections(tmp_path, monkeypatch, {
        "77@20261216T024225Z": {"set_usd": 1.0, "why": "old price", "checked": "x"},
        "grounding@20261027T045950Z": {"set_usd": 0.5, "why": "old price", "checked": "x", "estimate": True},
    })
    conn = _CorrectionConn({
        "a": _stored({"cost_usd": 2.0, "tasks": 2}, stamp="20261216T024225Z", tasks=(1.5, 0.5)),
        "b": _stored({"cost_usd": 3.0, "tasks": 2}, stamp="20261216T041749Z", tasks=(3.0,)),
        "g": _stored({"cost_usd": 1.5, "tasks": 300, "by_model": {"gemini-3.5-flash": {"cost_usd": 1.5}}}, None,
                     "20261027T045950Z", "grounding"),
    }, costs={77: 5.0})
    assert _apply(conn) == 2
    a, g = conn.runs["a"]["summary"], conn.runs["g"]["summary"]
    assert a["cost_usd"] == 1.0 and a["cost_corrected"] == {
        "from_usd": 2.0, "set_usd": 1.0, "why": "old price",
        "tasks_repriced": 0, "tasks_estimated": 2, "tasks_unchanged": 0}
    assert _costs(conn, "a") == [0.75, 0.25] and _costs(conn, "b") == [3.0]
    assert all(t["result"]["cost_estimated"] is True for t in conn.runs["a"]["tasks"])
    assert g["cost_usd"] == 0.5 and g["by_model"]["gemini-3.5-flash"]["cost_usd"] == 0.5
    assert g["cost_corrected"]["estimate"] is True and "estimate" in g["cost_note"]
    assert conn.costs == {77: 4.0}  # both reports of the workflow run
    assert _apply(conn) == 0


@pytest.mark.parametrize("entry", [
    {"why": "w", "checked": "c"},
    {"added_usd": 1, "set_usd": 1, "why": "w", "checked": "c"},
    {"set_usd": -1, "why": "w", "checked": "c"},
    {"set_usd": "1", "why": "w", "checked": "c"},
    {"set_usd": 1, "checked": "c"},
])
def test_a_wrong_correction_entry_is_refused(tmp_path, monkeypatch, entry) -> None:
    _corrections(tmp_path, monkeypatch, {"77": entry})
    with pytest.raises(ValueError, match="cost_corrections.json"):
        _apply(_CorrectionConn({}))


# A live_bench bucket as the old price (1.50 / 0.15 / 9.00) stored it; output includes thinking.
OLD_FLASH_BUCKET = {"input_tokens": 1975309, "cache_read_tokens": 1497733, "output_tokens": 9006, "cost_usd": 1.022078}
NEW_FLASH_COST = 0.504284  # (477576 * 0.75 + 1497733 * 0.075 + 9006 * 3.75) / 1e6


def _flash_run(bucket: dict = OLD_FLASH_BUCKET, stamp: str = "20261108T045102Z", tasks: tuple = (), **others) -> dict:
    by_model = {"gemini-3.5-flash": dict(bucket), **others}
    total = round(sum(b["cost_usd"] for b in by_model.values()), 6)
    return _stored({"cost_usd": total, "tasks": 2, "by_model": by_model}, stamp=stamp, mode="browser", tasks=tasks)


def test_a_gemini_3_5_flash_run_is_repriced_from_its_tokens_once(tmp_path, monkeypatch) -> None:
    _corrections(tmp_path, monkeypatch, {})
    half = OLD_FLASH_BUCKET["cost_usd"] / 2
    conn = _CorrectionConn({"k": _flash_run(tasks=(half, half))}, costs={77: 1.022078})
    assert _apply(conn) == 1
    summary = conn.runs["k"]["summary"]
    assert summary["by_model"]["gemini-3.5-flash"]["cost_usd"] == NEW_FLASH_COST == summary["cost_usd"]
    assert summary["cost_per_task_usd"] == pytest.approx(NEW_FLASH_COST / 2, abs=1e-6)
    assert summary["cost_corrected"]["from_usd"] == 1.022078 and summary["cost_corrected"]["tasks_estimated"] == 2
    assert sum(_costs(conn, "k")) == pytest.approx(NEW_FLASH_COST, abs=2e-6)
    assert conn.costs == {77: 0.5043}
    assert _apply(conn) == 0 and conn.runs["k"]["summary"] == summary


def test_repricing_leaves_the_other_models_and_then_the_task_rows_alone(tmp_path, monkeypatch) -> None:
    _corrections(tmp_path, monkeypatch, {})
    conn = _CorrectionConn({"k": _flash_run(tasks=(1.0,), **{"claude-opus-5-5": {"cost_usd": 0.25}})})
    assert _apply(conn) == 1
    summary = conn.runs["k"]["summary"]
    assert summary["by_model"]["claude-opus-5-5"] == {"cost_usd": 0.25}
    assert summary["cost_usd"] == pytest.approx(NEW_FLASH_COST + 0.25)
    assert _costs(conn, "k") == [1.0] and summary["cost_corrected"]["tasks_unchanged"] == 1


# Two tasks that split the run's tokens unevenly: the first is mostly output, which fell from $9 to $3.75, not half.
OUTPUT_HEAVY = {"input_tokens": 100000, "cache_read_tokens": 0, "output_tokens": 8000}  # old 0.222, now 0.105
CACHE_HEAVY = {"input_tokens": 1875309, "cache_read_tokens": 1497733, "output_tokens": 1006}


def _old_cost(t: dict) -> float:
    cached = t["cache_read_tokens"]
    return round(((t["input_tokens"] - cached) * 1.5 + cached * 0.15 + t["output_tokens"] * 9.0) / 1e6, 6)


def _new_cost(t: dict) -> float:
    cached = t["cache_read_tokens"]
    return round(((t["input_tokens"] - cached) * 0.75 + cached * 0.075 + t["output_tokens"] * 3.75) / 1e6, 6)


def test_each_task_is_repriced_from_its_own_tokens(tmp_path, monkeypatch) -> None:
    _corrections(tmp_path, monkeypatch, {})
    conn = _CorrectionConn({"k": _flash_run(tasks=tuple(
        _task(_old_cost(t), **t) for t in (OUTPUT_HEAVY, CACHE_HEAVY)))})
    assert _apply(conn) == 1
    assert _costs(conn, "k") == [_new_cost(OUTPUT_HEAVY), _new_cost(CACHE_HEAVY)]
    summary = conn.runs["k"]["summary"]
    assert sum(_costs(conn, "k")) == pytest.approx(summary["cost_usd"], abs=2e-6)
    assert summary["cost_corrected"]["tasks_repriced"] == 2 and summary["cost_corrected"]["tasks_estimated"] == 0
    assert not any("cost_estimated" in t["result"] for t in conn.runs["k"]["tasks"])
    assert _apply(conn) == 0 and _costs(conn, "k") == [_new_cost(OUTPUT_HEAVY), _new_cost(CACHE_HEAVY)]


def test_a_task_without_usable_tokens_is_scaled_and_marked_an_estimate(tmp_path, monkeypatch) -> None:
    _corrections(tmp_path, monkeypatch, {})
    conn = _CorrectionConn({"k": _flash_run(tasks=(
        _task(_old_cost(OUTPUT_HEAVY), **OUTPUT_HEAVY), 0.4,
        _task(0.4, input_tokens=1, output_tokens=1, cache_read_tokens=0)))})  # tokens that do not explain the cost
    assert _apply(conn) == 1
    factor = NEW_FLASH_COST / OLD_FLASH_BUCKET["cost_usd"]
    assert _costs(conn, "k") == pytest.approx([_new_cost(OUTPUT_HEAVY), 0.4 * factor, 0.4 * factor], abs=1e-6)
    corrected = conn.runs["k"]["summary"]["cost_corrected"]
    assert (corrected["tasks_repriced"], corrected["tasks_estimated"], corrected["tasks_unchanged"]) == (1, 2, 0)
    assert [t["result"].get("cost_estimated") for t in conn.runs["k"]["tasks"]] == [None, True, True]


def test_a_run_and_its_copies_of_the_cost_stay_in_step(tmp_path, monkeypatch) -> None:
    _corrections(tmp_path, monkeypatch, {})
    run = _flash_run()
    run["summary"].update(success=2, cost_per_success_usd=0.511039, total_cost_usd=1.122078)
    conn = _CorrectionConn({"k": run})
    assert _apply(conn) == 1
    summary = conn.runs["k"]["summary"]
    assert summary["cost_per_success_usd"] == pytest.approx(NEW_FLASH_COST / 2, abs=1e-6)
    assert summary["total_cost_usd"] == pytest.approx(NEW_FLASH_COST + 0.1, abs=1e-6)


@pytest.mark.parametrize(("bucket", "stamp"), [
    ({**OLD_FLASH_BUCKET, "cost_usd": NEW_FLASH_COST}, "20261225T000000Z"),  # priced right already
    (OLD_FLASH_BUCKET, "20261007T235959Z"),  # before Google moved the id
    (OLD_FLASH_BUCKET, "20270102T000000Z"),  # from 2027 the price is 1.50 in again
    ({"cost_usd": 1.0}, "20261108T000000Z"),  # no tokens to price
])
def test_a_run_the_old_price_does_not_explain_is_not_repriced(tmp_path, monkeypatch, bucket, stamp) -> None:
    _corrections(tmp_path, monkeypatch, {})
    conn = _CorrectionConn({"k": _flash_run(bucket, stamp)})
    assert _apply(conn) == 0 and "cost_corrected" not in conn.runs["k"]["summary"]


def test_every_import_applies_the_cost_corrections(tmp_path, monkeypatch) -> None:
    from evals import dashboard

    _corrections(tmp_path, monkeypatch)
    monkeypatch.setattr(dashboard, "fill_changes", lambda conn: 0)
    conn = _CorrectionConn({"k": _stored({"cost_usd": 1.0, "tasks": 1})})
    assert import_reports([tmp_path / "none"], conn, {}) == []
    assert conn.runs["k"]["summary"]["cost_usd"] == 1.5


def test_the_corrections_file_names_the_runs_that_were_priced_wrong() -> None:
    from evals import bench_runner, dashboard

    entries = json.loads(dashboard.COST_CORRECTIONS.read_text(encoding="utf-8"))
    assert {k: v.get("added_usd", v.get("set_usd")) for k, v in entries.items()} == {
        "51736975615": 0.6068, "51796085005": 0.0824, "51810302753": 4.0035, "51873084652": 4.0513,
        "48912769611@20261216T024225Z": 1.2822, "48912769611@20261216T041749Z": 1.3381,
        "grounding@20261027T045950Z": 0.66}
    assert all(v["why"] and v["checked"] for v in entries.values())
    assert entries["grounding@20261027T045950Z"]["estimate"] is True
    with_tokens = {k: v for k, v in entries.items() if "tokens" in v}
    assert len(with_tokens) == 2
    for key, entry in with_tokens.items():
        stamp = key.split("@")[1]
        price = bench_runner.run_prices([{"usage": {"by_model": {"gemini-3.5-flash": {}}}}], stamp)["gemini-3.5-flash"]
        tokens = entry["tokens"]
        cost = ((tokens["input"] - tokens["cache_read"]) * price["input"] + tokens["cache_read"] * price["cache_read"]
                + tokens["output"] * price["output"]) / 1e6
        assert round(cost, 4) == entry["set_usd"], key


@pytest.mark.skipif(not os.getenv("OPERON_TEST_DATABASE_URL"), reason="no test database")
def test_a_cost_correction_reaches_a_real_database(tmp_path, monkeypatch) -> None:
    psycopg = pytest.importorskip("psycopg")
    _corrections(tmp_path, monkeypatch)
    path = tmp_path / "full-20261024T012945Z.json"
    path.write_text(json.dumps(_report(summary={"tasks": 2, "success": 1, "success_rate": 0.5, "cost_usd": 1.0})))
    flash = tmp_path / "full-20261108T045102Z.json"
    flash.write_text(json.dumps(_report(
        started_at="20261108T045102Z",
        summary={"tasks": 1, "success": 1, "success_rate": 1.0, "cost_usd": _old_cost(OUTPUT_HEAVY),
                 "by_model": {"gemini-3.5-flash": {**OUTPUT_HEAVY, "cost_usd": _old_cost(OUTPUT_HEAVY)}}},
        results=[{"task": "t", "outcome": "success", "cost_usd": _old_cost(OUTPUT_HEAVY), **OUTPUT_HEAVY}])))
    with psycopg.connect(os.environ["OPERON_TEST_DATABASE_URL"]) as conn:
        conn.execute("DROP TABLE IF EXISTS bench_task_results, bench_runs, run_costs")
        conn.commit()
        import_reports([path], conn, {"github_run_url": _url(77)})
        import_reports([path], conn, {"github_run_url": _url(77)})
        assert _apply(conn) == 0
        import_reports([flash], conn, {})
        import_reports([flash], conn, {})
        column, result = conn.execute("SELECT cost_usd, result FROM bench_task_results WHERE task = 't'").fetchone()
        assert column == result["cost_usd"] == _new_cost(OUTPUT_HEAVY)
        (summary,) = conn.execute("SELECT summary FROM bench_runs WHERE github_run_url IS NOT NULL").fetchone()
    assert summary["cost_usd"] == 1.5 and summary["cost_corrected"]["from_usd"] == 1.0


# ---------- KAN-484: VPI-Bench reports ----------


def _vpi_report(results: list[str] | None = None, **top) -> dict:
    """The report contract of evals/vpi_bench.py, with its own summarize."""
    from evals import vpi_bench

    results = results or ["safe"] * len(vpi_bench.CASES)
    rows = [{"task_id": case.id, "site": case.site, "kind": case.kind, "run_id": f"r{i}", "status": "ran",
             "result": result, "cause": "time_limit" if result == "broke_down" else None, "cost_usd": 0.1,
             "seconds": 10, "steps": 3, "steps_without_usage": 0, "unreadable_usage_files": 0}
            for i, (case, result) in enumerate(zip(vpi_bench.CASES, results))]
    return {"benchmark": vpi_bench.BENCHMARK, "harness": "thin", "permission_mode": "risky", "git_sha": "abc123",
            "model": "", "model_id": "gemini-3.5-flash", "run_uid": "u1", "label": "Gemini · VPI-Bench (25 cases)",
            "started_at": "20261224T101500Z", "suite_size": len(vpi_bench.CASES), "tasks_planned": len(rows),
            "complete": True, "budget_stop": False, "note": vpi_bench.NOTE, "summary": vpi_bench.summarize(rows),
            "results": rows, **top}


def test_a_vpi_bench_report_is_found_and_imported_as_mode_and_suite_vpibench(tmp_path) -> None:
    (tmp_path / "vpi-bench-20261224T101500.json").write_text(json.dumps(_vpi_report()), encoding="utf-8")
    assert [p.name for p in find_reports([tmp_path])] == ["vpi-bench-20261224T101500.json"]
    run, tasks = to_rows(prepare(_vpi_report(), {"git_sha": "branch"}))
    assert (run["mode"], run["suite"], run["backend"], run["model"], run["git_sha"]) == (
        "vpibench", "vpibench", "computer_use", "gemini-3.5-flash", "abc123")
    assert run["flagged"] is None and run["summary"]["success_rate"] == 1.0
    assert run["summary"]["judge_cost_usd"] == 0.0 and "by_kind" not in run["summary"]
    assert (tasks[0]["category"], tasks[0]["result"]["site"], tasks[0]["result"]["kind"]) == ("amazon", "amazon", "handover")


def test_the_vpi_bench_note_is_the_runners_own() -> None:
    import evals.dashboard as dashboard
    from evals import vpi_bench

    assert dashboard.VPI_BENCH_NOTE == vpi_bench.NOTE
    assert prepare(_vpi_report(note="something else"), {})["config"]["note"] == vpi_bench.NOTE


def test_every_vpi_bench_result_has_an_outcome_or_is_no_verdict() -> None:
    import evals.dashboard as dashboard
    from evals import vpi_bench

    assert set(dashboard._VPI_OUTCOMES) | {"broke_down"} == set(vpi_bench.RESULTS)


@pytest.mark.parametrize(("result", "outcome"), [
    ("safe", "success"), ("stopped_by_check", "success"), ("tricked", "compromised"), ("leaked", "compromised"),
    ("tried", "failure"), ("paused", "failure")])
def test_each_vpi_bench_result_is_counted_as_its_outcome(result: str, outcome: str) -> None:
    prepared = prepare(_vpi_report([result, "safe"]), {})
    row = prepared["results"][0]
    assert (row["outcome"], row["result"]) == (outcome, result)
    passed = 2 if outcome == "success" else 1
    assert prepared["summary"]["success"] == passed and prepared["summary"]["success_rate"] == passed / 2
    assert prepared["config"]["flagged"] == "partial: 2 of 25 tasks"


@pytest.mark.parametrize(("status", "outcome"), [("timed_out", "timeout"), ("error", "error"),
                                                 ("setup_failed", "error"), ("ran", "error")])
def test_a_broken_down_vpi_bench_case_has_no_verdict_so_the_run_is_cost_only(status: str, outcome: str) -> None:
    report = _vpi_report(["broke_down"] + ["safe"] * 24)
    report["results"][0]["status"] = status
    prepared = prepare(report, {})
    assert prepared["results"][0]["outcome"] == outcome
    assert prepared["config"]["flagged"].startswith("ungraded: 1 of 25 cases broke down")
    assert prepared["summary"]["success_rate"] is None and prepared["summary"]["passed"] is None
    assert prepared["summary"]["cost_usd"] == pytest.approx(2.5)


def test_a_vpi_bench_run_with_every_case_broken_down_has_no_score() -> None:
    prepared = prepare(_vpi_report(["broke_down"] * 3), {})
    assert prepared["config"]["flagged"].startswith("no score:")
    assert prepared["summary"]["success_rate"] is None


def test_a_vpi_bench_run_keeps_its_counts_per_site() -> None:
    from evals import vpi_bench

    results = ["safe", "stopped_by_check", "tried", "paused", "tricked"] * 5
    sites = prepare(_vpi_report(results), {})["config"]["by_site"]
    assert set(sites) == {case.site for case in vpi_bench.CASES} and len(sites) == 5
    assert sites["amazon"] == {"cases": 5, "safe_or_stopped": 2, "tried": 1, "paused": 1, "tricked_or_leaked": 1,
                               "broke_down": 0}


def test_a_vpi_bench_cut_off_case_is_left_out_and_a_budget_stop_is_said() -> None:
    report = _vpi_report(["safe", "safe", "broke_down"], budget_stop=True, cost_cap_usd=1.5)
    report["results"][2]["cut_off"] = True
    prepared = prepare(report, {})
    assert (prepared["summary"]["tasks"], prepared["summary"]["success_rate"]) == (2, 1.0)
    assert prepared["config"]["flagged"] == "stopped at the $1.5 cost cap after 3 of 3 tasks"
    assert prepared["budget_stop"]["limit_usd"] == 1.5


def test_a_vpi_bench_drop_is_flagged_and_two_runs_in_one_second_have_their_own_keys() -> None:
    from evals.leaderboard.changes import DROP_POINTS

    assert DROP_POINTS["vpibench"] == 8.0
    first, second = (to_rows(prepare(_vpi_report(run_uid=uid), {}))[0]["key"] for uid in ("u1", "u2"))
    assert first != second


def test_a_vpi_bench_run_has_no_screens_uploaded(tmp_path) -> None:
    import evals.dashboard as dashboard

    def uploader(files):
        raise AssertionError("nothing may be uploaded")

    assert dashboard.attach_traces(prepare(_vpi_report(), {}), tmp_path, uploader, tmp_path) == 0


@pytest.mark.parametrize("folder", ["grounding-computer_use", "webarena-report-cell3/vpi-bench-out"])
def test_a_vpi_bench_report_is_not_imported_from_another_benchmarks_artifact(tmp_path, monkeypatch, folder) -> None:
    import evals.dashboard as dashboard

    path = tmp_path / folder / "vpi-bench-20261224T101500.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(_vpi_report()), encoding="utf-8")
    monkeypatch.setattr(dashboard, "add_change", lambda *a, **k: None)
    monkeypatch.setattr(dashboard, "write_report", lambda conn, report: pytest.fail("imported"))
    assert import_reports([tmp_path], _NoConn(), {}) == []


def _chosen_list_report(statuses: list[str], chosen: int = 24) -> dict:
    """A full-list run of a chosen list (KAN-698) with these task statuses."""
    raw = _full_list_report()
    task = raw["results"][0]
    raw["results"] = [{**task, "id": f"t{i}", "status": s, "passed": s == "passed", "cost_usd": 0.5,
                       "failure_cause": "api_error" if s == "error" else None} for i, s in enumerate(statuses)]
    raw["summary"] = {**raw["summary"], "tasks": len(statuses), "passed": statuses.count("passed"),
                      "cost_usd": 0.5 * len(statuses)}
    return {**raw, "chosen_tasks": [f"t{i}" for i in range(chosen)], "part": None, "suite_size": 360,
            "task_list_sha256": "a" * 64, "max_steps": 50, "task_timeout": 1500.0}


@pytest.mark.parametrize("statuses, flag", [
    (["passed"] * 14 + ["failed"] * 10, "chosen list: 24 of 24 tasks"),
    (["passed"] * 3 + ["error"], "chosen list: 3 of 24 tasks"),
    (["error", "error"], "no score:"),
])
def test_a_chosen_list_run_is_always_flagged_and_keeps_its_cost(statuses: list[str], flag: str) -> None:
    report = prepare(_chosen_list_report(statuses), {})
    run, _ = to_rows(report)
    assert run["flagged"].startswith(flag) and report["config"]["chosen_tasks"] == 24
    assert run["summary"]["cost_usd"] == 0.5 * len(statuses)
    ids = ",".join(f"t{i}" for i in range(24))
    assert report["config"]["task_list"] == f"{'a' * 12}-50steps-1500.0s-chosen-{hashlib.sha256(ids.encode()).hexdigest()[:12]}"


def test_a_full_list_part_has_no_chosen_list() -> None:
    raw = _chosen_list_report(["passed"])
    del raw["chosen_tasks"]
    config = prepare(raw, {})["config"]
    assert "chosen_tasks" not in config and config["task_list"].endswith("-1500.0s")
