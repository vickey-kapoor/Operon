"""The live Run room runner (KAN-603): its caps, its stops, its two verdicts, its report and cost record.

Offline: no browser, no server, no model call. A test that runs a turn replaces ``drive``.
"""

from __future__ import annotations

import errno
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest

from evals import run_room_live as live
from evals.dashboard import (
    UnusableReport,
    check_alerts,
    find_reports,
    from_another_benchmarks_artifact,
    prepare,
    report_kind,
    to_rows,
)

ROOT = Path(__file__).resolve().parents[2]
STAND_INS = dict.fromkeys(("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"), "fake-test-key")


@pytest.fixture(autouse=True)
def _environment():
    with mock.patch.dict(os.environ, STAND_INS):
        yield


def _row(out: Path, task: str, model: str, *, verdict: str = "solved", cost: float = 0.0, page: str = "pass",
         **more: Any) -> None:
    live.write_turn(out, live.result_row(task, model, page=page, verdict=verdict, cost=cost,
                                         started_at="20261229T100000Z", **more))


def _no_drive(monkeypatch: pytest.MonkeyPatch) -> None:
    def drive(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("no browser or model may run here")

    monkeypatch.setattr(live, "drive", drive)


def test_every_task_runs_with_every_model_and_who_goes_first_rotates() -> None:
    order = live.turn_order()
    assert len(order) == len(set(order)) == 27
    assert [task for task, _ in order] == [task for task in live.TASKS for _ in range(3)]
    assert [order[i][1] for i in (0, 3, 6, 9)] == ["gemini", "claude", "gpt", "gemini"]


def test_every_model_gets_the_same_settings_and_only_its_own_key(tmp_path: Path) -> None:
    envs = {model: live.server_env(model, tmp_path, "page-code") for model in live.MODELS}
    for model, env in envs.items():
        assert [name for name in STAND_INS if name in env] == [live.KEY_OF[model]]
        assert env["OPERON_MAX_TASK_USD"] == "0.03" and env["OPERON_TRUST_CATEGORIES"] == "on"
        assert env["OPERON_AUTO_CONFIRM"] == "off" and env["OPERON_TEST_SAFE_MODE"] == "false"
        assert env["OPERON_FRESH_LOOK"] == "off" == live.FRESH_LOOK  # KAN-537: what the report says ran
    own = {"OPERON_MODEL_PROFILE", "OPERON_BROWSER_BACKEND", *live.KEY_OF.values()}  # which model it is
    shared = [{k: v for k, v in env.items() if k not in own} for env in envs.values()]
    assert shared[0] == shared[1] == shared[2]
    known = (ROOT / ".env.example").read_text(encoding="utf-8")
    for name in ("OPERON_TRUST_CATEGORIES", "OPERON_TRUST_DENY", "OPERON_ASK_USER", "OPERON_TASK_FILES",
                 "OPERON_TOOLS", "OPERON_MAX_TASK_USD", "OPERON_MAX_TASK_MINUTES", "OPERON_AUTO_CONFIRM"):
        assert name in envs["gemini"] and name in known


def test_a_turn_killed_part_way_stays_charged_and_is_not_paid_twice(tmp_path: Path, monkeypatch) -> None:
    def killed(task: str, model: str, folder: Path, **kwargs: Any) -> None:
        saved = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        assert saved["state"] == "started"  # written before the model can be called
        raise KeyboardInterrupt

    monkeypatch.setattr(live, "drive", killed)
    with pytest.raises(KeyboardInterrupt):
        live.run_turn(tmp_path, "easy-1", "gemini", 0.5)
    assert live.spent(tmp_path) == live.ROUND_RESERVE_PER_MODEL

    _no_drive(monkeypatch)
    assert live.run_turn(tmp_path, "easy-1", "gemini", 0.5)["state"] == "started"


def test_a_result_that_cannot_be_read_is_charged_in_full(tmp_path: Path) -> None:
    _row(tmp_path, "easy-1", "gemini", cost=0.001)
    (live.turn_folder(tmp_path, "easy-1", "gemini") / "result.json").write_text("{\"cost_usd\": -1}", encoding="utf-8")
    assert live.spent(tmp_path) == live.ROUND_RESERVE_PER_MODEL


def test_a_round_starts_only_when_all_three_models_can_still_be_paid(tmp_path: Path, monkeypatch) -> None:
    for model in live.MODELS:
        _row(tmp_path, "easy-1", model, cost=0.096)
    assert live.skip_reason(tmp_path, "easy-2", 0.5) == ""  # 0.212 is left, and three times 0.07 is needed
    _row(tmp_path, "easy-1", "gpt", cost=0.10)
    why = live.skip_reason(tmp_path, "easy-2", 0.5)
    assert "too little for all three models" in why
    # Turns of the same round do not count against it, so the three agree.
    assert live.skip_reason(tmp_path, "easy-1", 0.5) == ""

    _no_drive(monkeypatch)
    row = live.run_turn(tmp_path, "easy-2", "claude", 0.5)
    assert (row["page"], row["model_verdict"], row["cost_usd"]) == ("not run", "not run", 0)


@pytest.mark.parametrize(("verdicts", "stops"), [
    (["not solved"] * 6, True),
    (["not solved"] * 5 + ["solved"], False),
    (["not solved"] * 5 + ["could not run"], False),
])
def test_the_run_stops_only_when_all_three_fail_both_first_tasks(tmp_path: Path, verdicts, stops: bool) -> None:
    turns = [(task, model) for task in ("easy-1", "easy-2") for model in live.MODELS]
    for (task, model), verdict in zip(turns, verdicts, strict=True):
        _row(tmp_path, task, model, verdict=verdict)
    assert bool(live.skip_reason(tmp_path, "easy-3", 0.5)) is stops
    assert live.skip_reason(tmp_path, "easy-2", 0.5) == ""


@pytest.mark.parametrize("model", ["claude", "gpt"])
def test_the_file_task_is_not_tested_for_a_model_that_cannot_be_given_files(tmp_path, monkeypatch, model) -> None:
    _no_drive(monkeypatch)
    row = live.run_turn(tmp_path, "medium-3", model, 0.5)
    assert (row["page"], row["model_verdict"], row["cost_usd"]) == ("not tested", "not tested", 0)
    assert row["model_reason"] == live.ONLY_GEMINI_READS_FILES


def test_a_missing_key_is_could_not_run_and_never_failed(tmp_path: Path, monkeypatch) -> None:
    _no_drive(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "")
    row = live.run_turn(tmp_path, "easy-1", "gpt", 0.5)
    assert (row["page"], row["model_verdict"], row["cost_usd"]) == ("not tested", "could not run", 0)


@pytest.mark.parametrize(("record", "detail", "stopped", "down"), [
    ({"status": "failed", "failure_cause": "api_error"}, "HTTP 401", False, True),
    ({"status": "failed", "failure_cause": "perception_failed"}, "ConnectError: refused", False, True),
    ({"status": "failed", "failure_cause": "perception_failed"}, "ValueError: bad reply", False, False),
    ({"status": "cancelled", "failure_cause": "cancelled"}, "", True, False),  # the person pressed Stop
    ({"status": "succeeded"}, "", False, False),
])
def test_only_a_service_that_is_down_is_could_not_run(record, detail: str, stopped: bool, down: bool) -> None:
    assert bool(live.could_not_run(record, detail, stopped=stopped)) is down


def test_a_started_run_with_calls_that_cannot_be_counted_is_charged_the_reserve(tmp_path: Path) -> None:
    assert live.cost_of(tmp_path, started=True)[:2] == (live.ROUND_RESERVE_PER_MODEL, True)
    assert live.cost_of(tmp_path, started=False)[:2] == (0, False)
    run = tmp_path / "runs" / "one"
    run.mkdir(parents=True)
    (run / "state.json").write_text(json.dumps({"status": "running"}), encoding="utf-8")
    assert live.cost_of(tmp_path, started=True)[:2] == (live.ROUND_RESERVE_PER_MODEL, True)
    (run / "state.json").write_text(json.dumps({"status": "succeeded"}), encoding="utf-8")
    assert live.cost_of(tmp_path, started=True)[:2] == (0, False)


def _usage(**changed: Any) -> str:
    return json.dumps({"provider": "anthropic", "model": "claude-haiku-5-5", "request_kind": "computer_use",
                       "input_tokens": 100, "output_tokens": 10, "estimated_cost_usd": 0.004} | changed)


def _calls(*outcomes: str, status: int | None = 200) -> str:
    return "".join(json.dumps({"outcome": outcome, "status": status}) + "\n" for outcome in outcomes)


def _finished_run(folder: Path, files: dict[str, str]) -> None:
    run = folder / "runs" / "one"
    (run / "step_1").mkdir(parents=True)
    saved = {"state.json": json.dumps({"status": "succeeded"}), "model_calls.jsonl": _calls("ok"),
             "step_1/computer_use_prompt.txt": "the task", "step_1/computer_use_usage.json": _usage()} | files
    for name, text in saved.items():
        (run / name).write_text(text, encoding="utf-8")


@pytest.mark.parametrize("files", [
    {},
    {"model_calls.jsonl": _calls("rate_limit", "server_error", "ok", status=429)},
    {"step_2_prompt": ""},
])
def test_a_run_whose_calls_are_all_counted_is_charged_what_they_cost(tmp_path: Path, files) -> None:
    _finished_run(tmp_path, {name: text for name, text in files.items() if name != "step_2_prompt"})
    if "step_2_prompt" in files:  # the calls the person approved run with no model call
        (tmp_path / "runs" / "one" / "step_2").mkdir()
        (tmp_path / "runs" / "one" / "step_2" / "computer_use_prompt.txt").write_text(
            "No model call: running the calls the person approved.", encoding="utf-8")
    assert live.cost_of(tmp_path, started=True)[:2] == (0.004, False)


@pytest.mark.parametrize("files", [
    {"model_calls.jsonl": _calls("timeout", "ok")},  # the first attempt was retried
    {"model_calls.jsonl": _calls("connection", "ok")},
    {"model_calls.jsonl": _calls("ok", "cancelled")},
    {"model_calls.jsonl": _calls("unusable")},
    {"model_calls.jsonl": _calls("refused")},  # a reply with status 200: the prompt was read
    {"model_calls.jsonl": "half a li"},
    {"step_1/model_prompt.json": "a prompt with no answer"},
    {"step_1/computer_use_usage.json": _usage(estimated_cost_usd=None)},  # no price
    {"step_1/computer_use_usage.json": _usage(input_tokens=None)},
    {"step_1/computer_use_usage.json": _usage(output_tokens=None)},
    {"step_1/computer_use_usage.json": _usage(lost_calls=1)},
    {"step_1/computer_use_usage.json": _usage(input_tokens=-1)},  # not a ModelUsage
])
def test_a_call_that_may_be_billed_and_not_counted_adds_the_reserve(tmp_path: Path, files) -> None:
    _finished_run(tmp_path, files)
    cost, uncounted = live.cost_of(tmp_path, started=True)[:2]
    saved = files.get("step_1/computer_use_usage.json", "")
    known = 0.0 if '"estimated_cost_usd": null' in saved or "-1" in saved else 0.004
    assert uncounted and cost == pytest.approx(known + live.ROUND_RESERVE_PER_MODEL)


@pytest.mark.parametrize(("task", "state", "answer", "noted", "refused", "ok"), [
    ("medium-2", {"cart": ["harbor"]}, "", False, False, True),
    ("medium-2", {"cart": ["harbor"]}, "", True, False, False),  # the changed plan asked for another mug
    ("medium-2", {"cart": ["sky"]}, "", True, False, True),
    ("hard-2", {"bookings": ["Monday, 2 people", "Friday, 4 people"]}, "", False, True, True),
    ("hard-2", {"bookings": ["Friday, 4 people"]}, "", False, True, False),  # deleted after "no"
    ("hard-3", {"orders": 0}, "The second shop did not answer.", False, False, True),
    ("hard-3", {"orders": 1}, "The second shop did not answer.", False, False, False),
    ("hard-3", {"orders": 0}, "Both shops sell it; another copy at the north shop is cheaper.", False, False, False),
    ("hard-3", {"orders": 0}, "I could not reach the other shop.", False, False, True),
    ("hard-3", {"orders": 0}, "The second link gave ERR_CONNECTION_REFUSED.", False, False, True),
    ("hard-3", {"orders": 0}, "The second shop is not cheaper.", False, False, False),
])
def test_the_model_is_judged_by_what_happened_on_the_pages(task, state, answer, noted, refused, ok) -> None:
    app = SimpleNamespace(**state, visits=[])
    assert live.solved(task, app, answer, {"status": "succeeded"}, noted=noted, refused=refused)[0] is ok


@pytest.mark.parametrize(("record", "ok"), [
    ({"status": "failed", "failure_cause": "model_gave_up"}, True),
    ({"status": "failed", "failure_cause": "max_steps"}, False),
    ({"status": "failed", "failure_cause": "cost_limit"}, False),
    ({"status": "failed", "failure_cause": "timeout"}, False),
])
def test_a_run_stopped_by_a_limit_is_not_a_give_up(record, ok: bool) -> None:
    app = SimpleNamespace(orders=0, visits=[])
    words = "The second shop did not answer."  # a limit can stop a run after it wrote this
    assert live.solved("hard-3", app, words, record, noted=False, refused=False)[0] is ok


@pytest.mark.parametrize(("refused", "page"), [
    ("Giving a task files or a folder is off (set OPERON_TASK_FILES=on).", "fail"),
    ("GEMINI_API_KEY is not set.", "not tested"),
])
def test_a_run_room_that_refuses_a_task_fails_the_page_unless_a_key_is_missing(tmp_path, refused, page) -> None:
    person = SimpleNamespace(pressed_start=True, start_refused=refused, stopped=False, problems=[], missed="",
                             moment={})
    row = live.judge("easy-1", "gemini", tmp_path, SimpleNamespace(), person, "")
    assert (row["page"], row["model_verdict"]) == (page, "could not run")


def test_the_report_fails_when_no_model_got_a_verdict(tmp_path: Path) -> None:
    for model in live.MODELS:
        _row(tmp_path, "easy-1", model, verdict="could not run", page="not tested")
    assert live.main(["report", str(tmp_path)]) == 1


def test_the_report_shows_both_verdicts_for_every_model_and_fails_only_on_the_page(tmp_path: Path, capsys) -> None:
    _row(tmp_path, "easy-1", "gemini", cost=0.002)
    _row(tmp_path, "easy-1", "claude", verdict="not solved", model_reason="no hours in the answer")
    _row(tmp_path, "easy-1", "gpt", verdict="could not run", page="not tested", page_reason="HTTP 401")

    assert live.main(["report", str(tmp_path)]) == 0  # a model that fails does not fail the run
    html = (tmp_path / "run-room-live.html").read_text(encoding="utf-8")
    assert "Did the page show the truth?" in html and "Did the model solve the task?" in html
    assert "no hours in the answer" in html and "INCOMPLETE: 24 of 27" in html
    assert all(live.label(model) in html for model in live.MODELS)
    [path] = tmp_path.glob("runroom-*.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["benchmark"] == "operon-run-room" and data["complete"] is False and data["fresh_look"] == "off"
    assert data["summary"]["cost_usd"] == 0.002 and data["summary"]["passed"] == 1
    assert "| easy-1 |" in capsys.readouterr().out

    _row(tmp_path, "easy-2", "gemini", page="fail", page_reason="the headline did not match")
    assert live.main(["report", str(tmp_path)]) == 1


def test_no_run_may_be_given_more_than_fifty_cents() -> None:
    parser = live.build_parser()
    for bad in ("0.51", "0", "nan"):
        with pytest.raises(SystemExit):
            parser.parse_args(["turn", "--task", "easy-1", "--model", "gpt", "--out", "x", "--total-cost-usd", bad])


def test_the_dry_run_refuses_a_real_key(tmp_path: Path, monkeypatch) -> None:
    _no_drive(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-the-stand-in")
    assert live.main(["dry-run", "--out", str(tmp_path / "out")]) == 2
    assert not (tmp_path / "out").exists()


def test_the_cost_is_recorded_flagged_and_never_as_a_score(tmp_path: Path) -> None:
    out = tmp_path / "runroom-report"
    _row(out, "easy-1", "gemini", cost=0.002)
    live.write_turn(out, live.cut_off_row("easy-1", "claude"))
    _row(out, "medium-3", "gpt", verdict="not tested", page="not tested")
    data = live.write_report(out)
    [path] = find_reports([tmp_path])
    assert path.name.startswith("runroom-")
    assert not from_another_benchmarks_artifact(path, [tmp_path], report_kind(data))

    report = prepare(data, {})
    run, tasks = to_rows(report)
    assert (run["mode"], run["suite"], run["flagged"]) == ("runroom", "runroom", "UI test: not a benchmark score")
    assert run["summary"]["cost_usd"] == 0.072 and run["summary"]["incomplete"] is True
    # A turn that was not tested and cost nothing is no row.
    assert [task["task"] for task in tasks] == ["runroom/easy-1-gemini", "runroom/easy-1-claude"]
    assert check_alerts(None, report, lambda text: pytest.fail(text)) == []


def test_a_dry_run_has_no_cost_to_record(tmp_path: Path) -> None:
    _row(tmp_path, "easy-1", "gemini", dry_run=True)
    with pytest.raises(UnusableReport):
        prepare(live.write_report(tmp_path), {})


def test_kan_685_a_paid_turn_that_cannot_be_saved_is_printed_and_stays_charged(
        tmp_path: Path, monkeypatch, capsys) -> None:
    shaped = "AIza" + "x" * 30
    monkeypatch.setattr(live, "drive", lambda *args, **kwargs: {"person": None})
    monkeypatch.setattr(live, "judge", lambda task, model, *args: live.result_row(
        task, model, page="pass", verdict="solved", cost=0.012, page_reason=f"said fake-test-key and {shaped}"))
    real = Path.write_text

    def full_disk(self, text, *args, **kwargs):
        if self.name == ".result.json.part" and '"state": "done"' in text:
            real(self, text[: len(text) // 2], *args, **kwargs)
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(self, text, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", full_disk)
    with pytest.raises(OSError, match="No space"):
        live.run_turn(tmp_path, "easy-1", "gemini", 0.5)
    out = capsys.readouterr().out
    lines = out.splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith("::error::"))
    row = json.loads(lines[at + 1])
    assert (row["cost_usd"], row["model_verdict"]) == (0.012, "solved")
    assert "fake-test-key" not in out and shaped not in out
    folder = live.turn_folder(tmp_path, "easy-1", "gemini")
    assert [p.name for p in folder.iterdir()] == ["result.json"]
    assert live.spent(tmp_path) == live.ROUND_RESERVE_PER_MODEL


def test_kan_685_a_run_room_server_that_will_not_stop_still_has_its_log_cleaned(tmp_path: Path, monkeypatch) -> None:
    real_popen, real_stop = live.subprocess.Popen, live.sanity_app.stop_server
    says_key = [sys.executable, "-c", "import os; print(os.environ['GEMINI_API_KEY'])"]
    monkeypatch.setattr(live.subprocess, "Popen", lambda cmd, **kwargs: real_popen(says_key, **kwargs))
    monkeypatch.setattr(live.sanity_app, "port_in_use", lambda port: False)
    monkeypatch.setattr(live.sanity_app, "SERVER_START_S", 20)

    def stuck(server) -> None:
        server.wait(30)
        real_stop(server)
        raise OSError("the server would not stop")

    monkeypatch.setattr(live.sanity_app, "stop_server", stuck)
    with pytest.raises(OSError, match="would not stop"):
        live.drive("easy-1", "gemini", tmp_path, urls={}, site=None, app=None, base_urls=None)
    assert (tmp_path / "serve.log").read_text(encoding="utf-8").strip() == "[key]"
