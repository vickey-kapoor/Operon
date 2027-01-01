"""evals/mind2web.py (KAN-263): the frozen task list, the run environment, the trajectory and the grading, offline."""

from __future__ import annotations

import argparse
import ast
import errno
import hashlib
import http.client
import json
import os
import re
import ssl
import subprocess
import sys
import textwrap
import time
import urllib.error
from email.message import Message
from pathlib import Path

import pytest

from evals import bench_runner
from evals import mind2web as m
from operon.executor.batch_detail import batch_blocked_fields, batch_failure_fields
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction
from operon.store.private_screens import delete_private_screens
from tests.evals.fake_operon_process import fake_operon_python, gone
from tests.evals.test_bench_runner import full_disk_report, printed_report
from tests.fixtures import openai_rules
from tests.fixtures.fresh_look import COUNTS, write_fresh_look


def row(i: int, level: str, site: str, task: str = "Find the opening hours.") -> dict:
    return {"task_id": f"id{i:03d}", "confirmed_task": task, "website": f"https://www.{site}/", "level": level,
            "reference_length": 5}


def synthetic() -> list[dict]:
    rows = []
    n = 0
    for level, count in (("easy", 10), ("medium", 15), ("hard", 10)):
        for _ in range(count):
            n += 1
            rows.append(row(n, level, f"site{n}.com"))
    return rows


def test_freeze_takes_the_quota_per_level_in_hash_order() -> None:
    tasks = m.freeze_tasks(synthetic())
    assert [t["level"] for t in tasks] == ["easy"] * 7 + ["medium"] * 12 + ["hard"] * 6
    easy = [t["task_id"] for t in tasks if t["level"] == "easy"]
    assert easy == sorted(easy, key=lambda i: hashlib.sha256(i.encode()).hexdigest())
    assert tasks == m.freeze_tasks(list(reversed(synthetic())))  # the input order does not matter


def test_freeze_keeps_one_task_per_host_and_drops_login_style_tasks() -> None:
    rows = synthetic()
    rows += [row(100 + i, "easy", "site1.com") for i in range(5)]  # the same host again
    rows += [row(200, "easy", "fresh.com", "Sign in and check my order")]
    rows += [row(201, "easy", "fresh2.com", "Add the shoes to the cart")]
    tasks = m.freeze_tasks(rows)
    hosts = [m.host_of(t["website"]) for t in tasks]
    assert len(hosts) == len(set(hosts))
    assert "fresh.com" not in hosts and "fresh2.com" not in hosts


@pytest.mark.parametrize("text", [
    "Please Sign in first", "log in to the site", "Sign up for the newsletter", "Create an account", "Go to checkout",
    "Pay the bill", "Make a purchase", "buy a laptop", "Add it to the cart", "Subscribe to the feed", "Book a room",
    "book tickets to Paris", "Reserve a table", "Place an order", "Open my wishlist", "Show my home store"])
def test_exclude_matches(text: str) -> None:
    assert m.EXCLUDE.search(text)


@pytest.mark.parametrize("text", [
    "Find the Book of Mormon showtimes", "Compare phones by display", "Show the payload of the rocket",
    "Find the border crossing times", "Find the cheapest hotel"])
def test_exclude_is_word_bounded(text: str) -> None:
    assert not m.EXCLUDE.search(text)


def test_the_committed_task_file_keeps_its_invariants() -> None:
    doc = json.loads(m.TASKS_FILE.read_text(encoding="utf-8"))
    tasks = doc["tasks"]
    assert len(tasks) == m.SUITE_SIZE == 25
    assert [sum(t["level"] == lv for t in tasks) for lv in ("easy", "medium", "hard")] == [7, 12, 6]
    assert [t["level"] for t in tasks] == sorted((t["level"] for t in tasks), key=["easy", "medium", "hard"].index)
    assert len({t["task_id"] for t in tasks}) == 25
    hosts = [m.host_of(t["website"]) for t in tasks]
    assert len(set(hosts)) == 25
    assert all(t["website"].startswith("https://") for t in tasks)
    assert not [t["task_id"] for t in tasks if m.EXCLUDE.search(t["confirmed_task"])]
    assert doc["revision"] == m.DATASET_REVISION and doc["license"] == "CC-BY-4.0" and "2504.01382" in doc["attribution"]
    assert m.freeze_tasks(tasks) == tasks  # the rule keeps its own output


def test_freeze_command_writes_the_document(tmp_path: Path) -> None:
    data, out = tmp_path / "d.json", tmp_path / "t.json"
    data.write_text(json.dumps(synthetic()), encoding="utf-8")
    assert m.main(["freeze", "--dataset", str(data), "--out", str(out)]) == 0
    assert len(json.loads(out.read_text(encoding="utf-8"))["tasks"]) == 25
    data.write_text(json.dumps(synthetic()[:12]), encoding="utf-8")
    with pytest.raises(SystemExit):
        m.main(["freeze", "--dataset", str(data), "--out", str(out)])


# -- the command and its environment ---------------------------------------------------------------


def test_the_command_is_a_headless_auto_run_from_the_website() -> None:
    task = {"website": "https://x.test/", "confirmed_task": "Do it"}
    cmd = m.operon_command(task, 30, "py")
    assert cmd == ["py", "-m", "operon.cli", "run", "--url", "https://x.test/", "--mode", "auto", "--headless",
                   "--max-steps", "30", "Do it"]


def test_a_gemini_run_sets_every_model_setting_whatever_the_parent_has(monkeypatch) -> None:
    for name, value in (("OPERON_BROWSER_BACKEND", "model"), ("OPERON_MODEL_PROFILE", "claude-opus-5-5"),
                        ("OPERON_BROWSER_MODEL", "other"), ("GEMINI_MODEL", "other"), ("OPERON_DONE_CHECK", "on"),
                        ("OPERON_TOOLS", "all"), ("OPERON_STRUCTURE", "on"), ("OPERON_INTENT_CHECK", "on"),
                        ("OPERON_SUBTASK_PLANNER", "on"), ("OPERON_BROWSER_ALLOW_PRIVATE", "true")):
        monkeypatch.setenv(name, value)
    env = m.operon_env("/runs", "", "gemini-3.8-flash")
    assert env["OPERON_BROWSER_ALLOW_PRIVATE"] == "false"
    assert env["OPERON_BROWSER_BACKEND"] == "computer_use" and env["OPERON_MODEL_PROFILE"] == ""
    assert env["OPERON_BROWSER_MODEL"] == env["GEMINI_MODEL"] == "gemini-3.8-flash"
    assert (env["OPERON_DONE_CHECK"], env["OPERON_TOOLS"], env["OPERON_STRUCTURE"]) == ("off",) * 3
    assert env["OPERON_INTENT_CHECK"] == "off" and env["OPERON_SUBTASK_PLANNER"] == "off"
    assert env["OPERON_AUTO_CONFIRM"] == "on" and env["OPERON_RUNS_ROOT"] == "/runs"
    assert env["OPERON_BENCHMARK"] == "on"
    assert m.operon_env()["OPERON_BROWSER_MODEL"] == m.DEFAULT_GEMINI_MODEL


def test_a_profile_run_selects_the_model_backend() -> None:
    env = m.operon_env("/runs", "claude-sonnet-5-5")
    assert env["OPERON_BROWSER_BACKEND"] == "model" and env["OPERON_MODEL_PROFILE"] == "claude-sonnet-5-5"


def tasks_file(tmp_path: Path, n: int = 3) -> Path:
    path = tmp_path / "tasks.json"
    tasks = [{"task_id": f"abc{i}0000", "confirmed_task": f"Task {i}", "website": f"https://s{i}.test/",
              "level": "easy", "reference_length": 3} for i in range(n)]
    path.write_text(json.dumps({"tasks": tasks}), encoding="utf-8")
    return path


def step(i: int, action: dict, success: bool = True, **extra) -> dict:
    return {"step_index": i, "executed_action": {"action": action, "success": success, "detail": "d", **extra}}


def write_run(runs: Path, run_id: str, rows: list[dict], cost: float = 0.0) -> None:
    run = runs / run_id
    run.mkdir(parents=True)
    lines = [{"record_type": "run_start", "run_id": run_id}] + rows + [{"record_type": "run_end", "run_id": run_id}]
    (run / "run.jsonl").write_text("\n".join(json.dumps(r) for r in lines), encoding="utf-8")
    for r in rows:
        d = run / f"step_{r['step_index']}"
        d.mkdir()
        (d / "before.png").write_bytes(m.tiny_png(8))
        (d / "after.png").write_bytes(m.tiny_png(9))
        (d / "model_usage.json").write_text(json.dumps({"estimated_cost_usd": cost}), encoding="utf-8")
    (run / "state.json").write_text(json.dumps({"status": "succeeded", "stop_reason": "model_done"}), encoding="utf-8")


def fake_operon(tmp_path: Path, seen: list, cost: float = 0.5):
    def fake(cmd, env, **kw):
        seen.append((cmd, env))
        run_id = f"{len(seen):08x}-0000-0000-0000-000000000000"
        write_run(Path(env["OPERON_RUNS_ROOT"]), run_id,
                  [step(1, {"action_type": "click", "x": 3, "y": 4}), step(2, {"action_type": "stop", "text": "done it"})], cost)
        write_fresh_look(Path(env["OPERON_RUNS_ROOT"]) / run_id)
        return subprocess.CompletedProcess(cmd, 0, f"Run {run_id} started: browser\n", "")
    return fake


def test_run_passes_the_explicit_env_to_every_task_and_records_the_report(tmp_path: Path) -> None:
    seen: list = []
    out = tmp_path / "out"
    assert m.main(["run", "--tasks-file", str(tasks_file(tmp_path)), "--out-dir", str(out), "--gemini-model", "gemini-4-carbon",
                   "--steps", "9", "--max-cost-usd", "0"], run=fake_operon(tmp_path, seen)) == 0
    assert len(seen) == 3
    for cmd, env in seen:
        assert env["OPERON_BROWSER_MODEL"] == "gemini-4-carbon" and env["OPERON_BROWSER_BACKEND"] == "computer_use"
        assert cmd[cmd.index("--max-steps") + 1] == "9"
    report = json.loads(next(out.rglob("mind2web-*.json")).read_text(encoding="utf-8"))
    assert report["benchmark"] == "online-mind2web-subset" and report["graded"] is False and report["grader"] is None
    assert report["complete"] and not report["budget_stop"] and report["suite_size"] == 25
    assert report["model_id"] == "gemini-4-carbon" and report["label"] == "Gemini 4 Carbon · Mind2Web"
    first = report["results"][0]
    assert first["status"] == "ran" and first["steps"] == 2 and first["cost_usd"] == 1.0 and first["passed"] is None
    assert first["run_status"] == "succeeded" and first["stop_reason"] == "model_done"
    assert report["fresh_look"] == "watch" and first["fresh_look"] == COUNTS


def test_videos_flag_renders_one_mp4_per_task_without_a_model_call(tmp_path: Path, monkeypatch) -> None:
    seen: list = []
    out = tmp_path / "o"
    calls: list = []
    real_videos = m.save_task_videos

    def fake_videos(results, out_dir, python, videos_dir=None, run=None):
        def vid(cmd, **kw):
            calls.append(cmd)
            Path(cmd[cmd.index("--out") + 1]).write_bytes(b"mp4")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return real_videos(results, out_dir, python, videos_dir=videos_dir, run=vid)

    monkeypatch.setattr(m, "save_task_videos", fake_videos)
    m.main(["run", "--tasks-file", str(tasks_file(tmp_path, 2)), "--out-dir", str(out), "--videos"], run=fake_operon(tmp_path, seen))
    assert len(calls) == 2 and all("evals.run_video" in c for c in calls)
    assert len(list((out / "videos").glob("*-ran.mp4"))) == 2


def test_a_profile_run_records_the_profile(tmp_path: Path) -> None:
    seen: list = []
    m.main(["run", "--tasks-file", str(tasks_file(tmp_path, 1)), "--out-dir", str(tmp_path / "o"), "--model", "claude-sonnet-5-5"],
           run=fake_operon(tmp_path, seen))
    assert seen[0][1]["OPERON_BROWSER_BACKEND"] == "model" and seen[0][1]["OPERON_MODEL_PROFILE"] == "claude-sonnet-5-5"
    report = json.loads(next((tmp_path / "o").rglob("mind2web-*.json")).read_text(encoding="utf-8"))
    assert report["model"] == "claude-sonnet-5-5" and report["label"] == "Claude Sonnet 5.5 · Mind2Web"


def test_the_cost_cap_stops_between_tasks(tmp_path: Path) -> None:
    seen: list = []
    m.main(["run", "--tasks-file", str(tasks_file(tmp_path)), "--out-dir", str(tmp_path / "o"), "--max-cost-usd", "1.0"],
           run=fake_operon(tmp_path, seen))  # each task costs 2 x 0.5
    assert len(seen) == 1
    report = json.loads(next((tmp_path / "o").rglob("mind2web-*.json")).read_text(encoding="utf-8"))
    assert report["budget_stop"] is True and report["complete"] is True and len(report["results"]) == 1


def test_the_cap_defaults_from_the_environment(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MAX_RUN_COST_USD", "1.0")
    seen: list = []
    m.main(["run", "--tasks-file", str(tasks_file(tmp_path)), "--out-dir", str(tmp_path / "o")], run=fake_operon(tmp_path, seen))
    assert len(seen) == 1


def test_a_timeout_and_a_crash_are_recorded_and_the_run_goes_on(tmp_path: Path) -> None:
    calls = []

    def fake(cmd, env, **kw):
        calls.append(cmd)
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(cmd, 1, output="Run 11111111 started", stderr="")
        raise OSError("no python")

    m.main(["run", "--tasks-file", str(tasks_file(tmp_path, 2)), "--out-dir", str(tmp_path / "o")], run=fake)
    report = json.loads(next((tmp_path / "o").rglob("mind2web-*.json")).read_text(encoding="utf-8"))
    # The first one saved no run state: it hung before its first step.
    assert [r["status"] for r in report["results"]] == ["error", "error"]
    assert "did not start a run" in report["results"][0]["error"] and "no python" in report["results"][1]["error"]


def test_bad_model_settings_are_refused_before_anything_runs(tmp_path: Path) -> None:
    base = ["run", "--tasks-file", str(tasks_file(tmp_path)), "--out-dir", str(tmp_path / "o")]
    for extra in (["--model", "nope"], ["--gemini-model", "nope"], ["--model", "claude-sonnet-5-5", "--gemini-model", "gemini-4-carbon"],
                  ["--only", "zzz"]):
        with pytest.raises(SystemExit):
            m.main(base + extra, run=lambda *a, **k: pytest.fail("ran"))


# -- run.jsonl -> the official trajectory -----------------------------------------------------------


def test_actions_are_built_only_from_what_ran() -> None:
    click = {"action_type": "click", "x": 5, "y": 6}
    typed = {"action_type": "type", "text": "hello", "press_enter": True}
    scroll = {"action_type": "scroll", "scroll_amount": -500}
    nav = {"action_type": "navigate", "url": "https://a.test/"}
    key = {"action_type": "press_key", "key": "Enter"}
    assert m.step_actions(step(1, click)) == ["click (5, 6)"]
    assert m.step_actions(step(1, typed)) == ['type "hello" and press Enter']
    assert m.step_actions(step(1, scroll)) == ["scroll down 500"]
    assert m.step_actions(step(1, nav)) == ["navigate https://a.test/"]
    assert m.step_actions(step(1, key)) == ["press_key Enter"]
    for noop in ({"action_type": "wait", "wait_ms": 5}, {"action_type": "stop", "text": "done"}, {"action_type": "screenshot_region"}):
        assert m.step_actions(step(1, noop)) == []
    assert m.step_actions(step(1, click, success=False)) == []
    batch = {"action_type": "batch", "actions": [click, typed, key]}
    assert m.step_actions(step(1, batch)) == ["click (5, 6)", 'type "hello" and press Enter', "press_key Enter"]
    assert m.step_actions(step(1, batch, success=False, batch_failed_index=1)) == ["click (5, 6)"]
    assert m.step_actions(step(1, batch, success=False)) == []
    nested = {"action_type": "batch", "actions": [click, {"action_type": "batch", "actions": [typed, key, click]}]}
    assert m.step_actions(step(1, nested, success=False, batch_failed_index=1, inner_failed_indexes=[1])) == [
        "click (5, 6)", 'type "hello" and press Enter']
    assert m.step_actions(step(1, click, failure_category="stale_target_before_action")) == []


def _failed_rows(detail: str, chars: int | None = None) -> list[dict]:
    """A failed type alone, in a batch and in a nested batch, with the executor's own batch fields."""
    typing = AgentAction(action_type=ActionType.TYPE, text="hello", x=1, y=2, press_enter=True)
    click = AgentAction(action_type=ActionType.CLICK, x=5, y=6)
    batch = AgentAction(action_type=ActionType.BATCH, actions=[click, typing, click])
    nested = AgentAction(action_type=ActionType.BATCH, actions=[click, batch])
    single = ExecutedAction(action=typing, success=False, detail=detail, typed_prefix_chars=chars)
    once = ExecutedAction(action=batch, success=False, **batch_failure_fields(typing, single, 1))
    twice = ExecutedAction(action=nested, success=False, **batch_failure_fields(batch, once, 1))
    return [{"executed_action": e.model_dump(mode="json")} for e in (single, once, twice)]


@pytest.mark.parametrize(("detail", "chars", "typed"), [
    ("type ran but Enter failed: boom", None, 'type "hello" (Enter failed)'),
    ("Type failed after typing at least 3 of 5 characters", 3, 'type "hel" (stopped part-way)'),
])
def test_a_failed_type_keeps_the_text_that_went_in(detail: str, chars: int | None, typed: str) -> None:
    single, batch, nested = (m.step_actions(r) for r in _failed_rows(detail, chars))
    assert single == [typed]
    assert batch == ["click (5, 6)", typed]
    assert nested == ["click (5, 6)", "click (5, 6)", typed]


@pytest.mark.parametrize("detail", ["Type failed: it broke off part-way", "type failed: no focus"])
def test_a_failed_type_with_nothing_confirmed_adds_nothing(detail: str) -> None:
    single, batch, nested = (m.step_actions(r) for r in _failed_rows(detail))
    assert single == []
    assert batch == ["click (5, 6)"]
    assert nested == ["click (5, 6)", "click (5, 6)"]


def test_a_batch_refused_before_its_type_adds_no_text() -> None:
    typing = AgentAction(action_type=ActionType.TYPE, text="hello")
    batch = AgentAction(action_type=ActionType.BATCH, actions=[typing])
    executed = ExecutedAction(action=batch, success=False, **batch_blocked_fields(typing, "held", 0))
    assert m.step_actions({"executed_action": executed.model_dump(mode="json")}) == []


def test_the_trajectory_is_schema_v2_with_one_screenshot_per_step(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    write_run(runs, "r1", [step(1, {"action_type": "navigate", "url": "https://a.test/"}),
                           step(2, {"action_type": "click", "x": 1, "y": 2}, success=False),
                           step(3, {"action_type": "stop", "text": "all good"})])
    task = {"task_id": "t1", "confirmed_task": "Do X", "website": "https://a.test/", "level": "easy", "reference_length": 4}
    counts = m.write_trajectory(task, runs / "r1", tmp_path / "t1")
    assert counts == {"steps": 3, "screenshots": 3}
    result = json.loads((tmp_path / "t1" / "result.json").read_text(encoding="utf-8"))
    assert result["schema_version"] == "online-mind2web-v2" and result["task"] == "Do X" and result["task_id"] == "t1"
    assert [s["action"] for s in result["action_history"]] == ["navigate https://a.test/", "(no action)", "(no action)"]
    assert [s["screenshot"] for s in result["action_history"]] == ["1.png", "2.png", "3.png"]
    assert result["agent_final_answer"] == "all good" and result["reference_length"] == 4
    assert (tmp_path / "t1" / "trajectory" / "3.png").read_bytes() == m.tiny_png(9)  # after.png wins


SENT_BACK = {"status": "uncertain", "stop_condition_met": False}
STOOD = {"status": "success", "stop_condition_met": True}


def stop_row(i: int, text: str, verification: dict) -> dict:
    return {**step(i, {"action_type": "stop", "text": text}), "verification_result": verification}


@pytest.mark.parametrize("rows, answer", [
    ([stop_row(1, "rejected", SENT_BACK), step(2, {"action_type": "click", "x": 1, "y": 2})], None),
    ([stop_row(1, "rejected", SENT_BACK), stop_row(2, "final", STOOD)], "final"),
    ([stop_row(1, "final", STOOD)], "final"),
])
def test_the_grader_never_gets_an_answer_that_was_sent_back(tmp_path: Path, rows: list[dict], answer: str | None) -> None:
    write_run(tmp_path / "runs", "r1", rows)
    task = {"task_id": "t1", "confirmed_task": "Do X", "website": "https://a.test/"}
    counts = m.write_trajectory(task, tmp_path / "runs" / "r1", tmp_path / "t1")
    result = json.loads((tmp_path / "t1" / "result.json").read_text(encoding="utf-8"))
    assert result["agent_final_answer"] == answer
    assert counts["steps"] == len(result["action_history"]) == len(rows)  # the step itself stays


def private_run(tmp_path: Path, rows: list[dict], private: int | None) -> Path:
    """A saved run whose private screens were then deleted the way an ended run's are."""
    write_run(tmp_path / "runs", "r1", rows)
    run = tmp_path / "runs" / "r1"
    if private is not None:
        (run / f"step_{private}" / "private_screen").write_text("")
        delete_private_screens(run, tmp_path / "browser", tmp_path / "desktop")
    return run


PRIVATE_TASK = {"task_id": "t1", "confirmed_task": "Do X", "website": "https://a.test/"}


def test_kan_598_a_private_step_keeps_its_action_with_a_grey_picture(tmp_path: Path) -> None:
    run = private_run(tmp_path, [step(1, {"action_type": "navigate", "url": "https://a.test/"}),
                                 step(2, {"action_type": "type", "text": "hunter2"}),
                                 step(3, {"action_type": "press_key", "key": "Enter"})], private=2)
    assert not list((run / "step_2").glob("*.png")) and not (run / "step_3" / "before.png").exists()
    (run / "step_3" / "after.png").write_bytes(m.tiny_png(10))
    assert m.write_trajectory(PRIVATE_TASK, run, tmp_path / "t1") == {"steps": 3, "screenshots": 2}
    history = json.loads((tmp_path / "t1" / "result.json").read_text(encoding="utf-8"))["action_history"]
    assert [s["action"] for s in history] == ["navigate https://a.test/", 'type "hunter2"', "press_key Enter"]
    shots = [(tmp_path / "t1" / "trajectory" / s["screenshot"]).read_bytes() for s in history]
    assert shots == [m.tiny_png(9), m.tiny_png(), m.tiny_png(10)]
    assert m.trajectory_names_are_plain(tmp_path / "t1", "t1")
    assert not list((run / "step_2").glob("*.png")) and not (run / "step_3" / "before.png").exists()


def test_kan_598_a_run_with_only_private_steps_is_graded_on_its_actions(tmp_path: Path) -> None:
    run = private_run(tmp_path, [step(1, {"action_type": "type", "text": "hunter2"})], private=1)
    assert m.write_trajectory(PRIVATE_TASK, run, tmp_path / "t1") == {"steps": 1, "screenshots": 0}
    history = json.loads((tmp_path / "t1" / "result.json").read_text(encoding="utf-8"))["action_history"]
    assert history == [{"action": 'type "hunter2"', "screenshot": "1.png"}]
    assert (tmp_path / "t1" / "trajectory" / "1.png").read_bytes() == m.tiny_png()


def test_kan_598_a_run_with_no_picture_and_no_private_step_stays_empty(tmp_path: Path) -> None:
    run = private_run(tmp_path, [step(1, {"action_type": "press_key", "key": "Enter"})], private=None)
    for shot in run.glob("step_*/*.png"):
        shot.unlink()
    assert m.write_trajectory(PRIVATE_TASK, run, tmp_path / "t1") == {"steps": 1, "screenshots": 0}
    assert json.loads((tmp_path / "t1" / "result.json").read_text(encoding="utf-8"))["action_history"] == []
    assert not list((tmp_path / "t1" / "trajectory").iterdir())


def test_kan_598_a_step_that_saved_no_picture_keeps_its_action(tmp_path: Path) -> None:
    run = private_run(tmp_path, [step(1, {"action_type": "press_key", "key": "Tab"}),
                                 step(2, {"action_type": "press_key", "key": "Enter"})], private=None)
    for shot in (run / "step_1").glob("*.png"):
        shot.unlink()
    assert m.write_trajectory(PRIVATE_TASK, run, tmp_path / "t1") == {"steps": 2, "screenshots": 1}
    history = json.loads((tmp_path / "t1" / "result.json").read_text(encoding="utf-8"))["action_history"]
    assert [s["action"] for s in history] == ["press_key Tab", "press_key Enter"]


def test_a_missing_run_writes_an_empty_trajectory(tmp_path: Path) -> None:
    task = {"task_id": "t1", "confirmed_task": "Do X", "website": "https://a.test/"}
    assert m.write_trajectory(task, None, tmp_path / "t1") == {"steps": 0, "screenshots": 0}
    assert json.loads((tmp_path / "t1" / "result.json").read_text(encoding="utf-8"))["action_history"] == []


# -- grading with a fake grader --------------------------------------------------------------------

FAKE_GRADER = textwrap.dedent('''
    import argparse, json, os, sys
    p = argparse.ArgumentParser()
    for a in ("--mode", "--model", "--trajectories_dir", "--api_key", "--output_path", "--num_worker", "--score_threshold"):
        p.add_argument(a)
    a = p.parse_args()
    # Upstream uses --api_key as given (it reads OPENAI_API_KEY only when the argument is None, which argparse never
    # allows), so the real key must arrive there; the wrapper's tests check it stays off the OS command line.
    assert a.api_key == os.environ["OPENAI_API_KEY"], "the grader would call OpenAI with " + repr(a.api_key[:4])
    ids = sorted(d for d in os.listdir(a.trajectories_dir) if os.path.isdir(os.path.join(a.trajectories_dir, d)))
    os.makedirs(a.output_path, exist_ok=True)
    out = os.path.join(a.output_path, f"{a.mode}_{a.model}_score_threshold_{a.score_threshold}_auto_eval_results.json")
    with open(out, "a+") as f:
        for i in ids:
            if i.startswith("nolabel"):
                continue
            if i.startswith("crash"):  # upstream's one sorted worker dies here: no later task gets a label
                break
            if i.startswith("zdie"):  # the grader process fails after labelling the tasks before this one
                f.flush()
                sys.exit(1)
            if i.startswith("flaky"):  # no label on the first call only, like a worker that died mid-run
                seen = os.path.join(a.output_path, "seen-" + i)
                if not os.path.exists(seen):
                    open(seen, "w").close()
                    continue
            f.write(json.dumps({"task_id": i, "predicted_label": 1 if i.startswith("pass") else 0}) + "\\n")
    print("key is", os.environ["OPENAI_API_KEY"])  # a leaky grader: the wrapper must not repeat this
''')


# A stand-in for the pinned ``openai`` package, which only the grader's own environment has. It refuses what the real
# model refuses (tests/fixtures/openai_rules.py) and writes down every request that reaches it.
FAKE_OPENAI = textwrap.dedent('''
    import json, os
    from types import SimpleNamespace as N
    import openai_rules

    SENT = []

    def send_like_the_client(body):
        """The pinned client's requests: one httpx send each, sent again after no answer or a 5xx. FAKE_HTTP names what
        the first sends of the process get (timeout, drop, 500, killed: the process dies with the request out, broken: a
        200 whose body cannot be read); every later one gets a 200."""
        import httpx

        def handle(request):
            SENT.append(1)
            plan = os.environ["FAKE_HTTP"].split(",")
            what = plan[len(SENT) - 1] if len(SENT) <= len(plan) else "200"
            if what == "killed":
                os.kill(os.getpid(), 9)
            if what == "broken":
                return httpx.Response(200, content=b"{half")
            if what == "timeout":
                raise httpx.ReadTimeout("timed out", request=request)
            if what == "drop":
                raise httpx.RemoteProtocolError("server disconnected", request=request)
            return httpx.Response(int(what))

        with httpx.Client(transport=httpx.MockTransport(handle)) as client:
            for attempt in range(3):
                try:
                    response = client.send(client.build_request("POST", "http://fake/v1/chat/completions", json=body))
                except httpx.TransportError:
                    continue
                if response.status_code < 500:
                    response.read()
                    if response.content == b"{half":
                        raise RuntimeError("the reply could not be read")
                    return
        raise RuntimeError("no answer")

    class Completions:
        def create(self, **body):
            if os.environ.get("REQUESTS_LOG"):
                with open(os.environ["REQUESTS_LOG"], "a") as f:
                    f.write(json.dumps(body) + "\\n")
            if os.environ.get("FAKE_HTTP"):
                send_like_the_client(body)
            error = openai_rules.refusal(body)
            if error:
                raise RuntimeError("Error code: 400 - " + error["message"])
            text, why = openai_rules.answer(body, "Status: success")
            text = os.environ.get("FAKE_ANSWER", text)
            why = os.environ.get("FAKE_FINISH", why)
            usage = None
            if not os.environ.get("FAKE_NO_USAGE"):
                usage = N(prompt_tokens=1000, completion_tokens=200,
                          prompt_tokens_details=N(cached_tokens=300, model_extra={"cache_write_tokens": 100}))
            return N(choices=[N(finish_reason=why, message=N(content=text))], usage=usage)
''')


def write_fake_openai(src: Path) -> None:
    """Put the stand-in in a fake grader's own src/, which is first on the path of the process the launcher starts."""
    folder = src / "openai" / "resources" / "chat"
    folder.mkdir(parents=True)
    for package in (folder, folder.parent, folder.parent.parent):
        (package / "__init__.py").write_text("", encoding="utf-8")
    (folder / "completions.py").write_text(FAKE_OPENAI, encoding="utf-8")
    (src / "openai_rules.py").write_text(Path(openai_rules.__file__).read_text(encoding="utf-8"), encoding="utf-8")


def fake_grader_dir(tmp_path: Path, monkeypatch) -> Path:
    """A grader folder that passes the hash check (the table is patched to the fake files) with a fake run.py."""
    d = tmp_path / "grader"
    (d / "src").mkdir(parents=True)
    write_fake_openai(d / "src")
    (d / "src" / "run.py").write_text(FAKE_GRADER, encoding="utf-8")
    monkeypatch.setattr(m, "GRADER_SHA256", {"src/run.py": m.sha256_file(d / "src" / "run.py")})
    monkeypatch.setattr(m, "frozen_tasks", lambda path=m.TASKS_FILE: {i: f"Frozen task {i}." for i in ("pass1", "fail1", "nolabel1", "noshot1", "flaky1", "crash1", "zdie1")})
    return d


def report_for(tmp_path: Path, ids: list[str], with_shots: dict[str, bool] | None = None) -> tuple[Path, Path]:
    traj = tmp_path / "trajectories"
    results = []
    for i in ids:
        shots = (with_shots or {}).get(i, True)
        (traj / i / "trajectory").mkdir(parents=True)
        if shots:
            (traj / i / "trajectory" / "1.png").write_bytes(m.tiny_png(8))
        (traj / i / "result.json").write_text(json.dumps({"schema_version": m.SCHEMA_VERSION, "task_id": i, "task": "t",
                                                          "action_history": []}), encoding="utf-8")
        results.append({"task_id": i, "level": "easy", "status": "ran", "steps": 2 if shots else 0, "cost_usd": 0.25,
                        "failure_cause": "wrong_result"})
    path = tmp_path / "report.json"
    path.write_text(json.dumps({"benchmark": m.BENCHMARK, "graded": False, "grader": None, "results": results}), encoding="utf-8")
    return path, traj


KEY = "fake-openai-credential-value"


def grade(tmp_path, report, traj, grader, capsys, **extra):
    argv = ["grade", "--report", str(report), "--trajectories", str(traj), "--grader-dir", str(grader),
            "--grader-python", sys.executable, "--grader-model", "gpt-test"]
    return m.main(argv + extra.get("argv", []))


def test_grade_sets_labels_and_the_summary(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    grader = fake_grader_dir(tmp_path, monkeypatch)
    report, traj = report_for(tmp_path, ["pass1", "fail1", "nolabel1", "noshot1"], {"noshot1": False})
    assert grade(tmp_path, report, traj, grader, capsys) == 0
    data = json.loads(report.read_text(encoding="utf-8"))
    by = {r["task_id"]: r for r in data["results"]}
    assert by["pass1"]["passed"] is True and by["pass1"]["score"] == 1
    assert by["fail1"]["passed"] is False
    assert by["nolabel1"]["passed"] is False and by["nolabel1"]["ungraded"] is True
    assert by["noshot1"]["passed"] is False and "no screenshot" in by["noshot1"]["grade_note"] and not by["noshot1"].get("ungraded")
    assert data["graded"] is True
    # The grader reports no usage: its cost is a gap (null with a note), never $0 (KAN-177).
    assert data["grader_cost_usd"] is None and "not measured" in data["grader_cost_note"]
    assert data["grader"] == {"name": "WebJudge_Online_Mind2Web_eval", "model": "gpt-test", "commit": m.GRADER_COMMIT,
                              "score_threshold": 3}
    s = data["summary"]
    assert (s["tasks"], s["passed"], s["success_rate"], s["cost_usd"]) == (4, 1, 0.25, 1.0)
    assert s["by_level"]["easy"] == {"tasks": 4, "passed": 1} and s["ungraded"] == ["nolabel1"]
    assert (traj / "pass1" / "result.json").exists()
    seen = capsys.readouterr()
    assert KEY not in seen.out + seen.err and KEY not in report.read_text(encoding="utf-8")


def test_grade_neither_passes_nor_fails_a_task_that_was_cut_off(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    grader = fake_grader_dir(tmp_path, monkeypatch)
    report, traj = report_for(tmp_path, ["pass1", "fail1"])
    data = json.loads(report.read_text(encoding="utf-8"))
    data["results"][1].update(status="error", cut_off=True, steps=0)
    report.write_text(json.dumps(data), encoding="utf-8")
    capsys.readouterr()
    assert m.main(["grade", "--report", str(report), "--trajectories", str(traj), "--grader-dir", str(grader),
                   "--grader-python", sys.executable]) == 0
    assert "graded 1 tasks: 1 passed (100.0%)" in capsys.readouterr().out
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["results"][1]["passed"] is None and "stopped" in data["results"][1]["grade_note"]
    s = data["summary"]
    assert (s["passed"], s["success_rate"], s["cost_usd"], s["ungraded"]) == (1, 1.0, 0.5, [])


def test_grade_refuses_without_the_key(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    grader = fake_grader_dir(tmp_path, monkeypatch)
    report, traj = report_for(tmp_path, ["pass1"])
    with pytest.raises(SystemExit):
        grade(tmp_path, report, traj, grader, None)
    assert json.loads(report.read_text(encoding="utf-8"))["graded"] is False


def test_grade_refuses_a_changed_or_missing_grader_file(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    grader = fake_grader_dir(tmp_path, monkeypatch)
    report, traj = report_for(tmp_path, ["pass1"])
    (grader / "src" / "run.py").write_text(FAKE_GRADER + "\n# edited\n", encoding="utf-8")
    assert grade(tmp_path, report, traj, grader, capsys) == 2
    assert "sha256" in capsys.readouterr().err
    (grader / "src" / "run.py").unlink()
    assert grade(tmp_path, report, traj, grader, capsys) == 2
    assert json.loads(report.read_text(encoding="utf-8"))["graded"] is False


def test_fetch_downloads_then_verifies(tmp_path: Path, monkeypatch) -> None:
    files = {rel: f"content of {rel}".encode() for rel in m.GRADER_SHA256}
    monkeypatch.setattr(m, "GRADER_SHA256", {rel: hashlib.sha256(b).hexdigest() for rel, b in files.items()})
    urls = []

    def opener(url: str) -> bytes:
        urls.append(url)
        return files[url.split(m.GRADER_COMMIT + "/", 1)[1]]

    m.fetch_grader(tmp_path / "g", opener)
    m.verify_grader(tmp_path / "g")
    assert all(f"/{m.GRADER_COMMIT}/" in u and u.startswith("https://raw.githubusercontent.com/") for u in urls)
    with pytest.raises(m.GraderError):
        m.fetch_grader(tmp_path / "bad", lambda url: b"tampered") or m.verify_grader(tmp_path / "bad")


class _Reply:
    """What the default opener gets from urlopen: a response whose body read returns bytes or raises."""

    def __init__(self, body: bytes | Exception) -> None:
        self.body = body

    def __enter__(self) -> _Reply:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def read(self) -> bytes:
        if isinstance(self.body, Exception):
            raise self.body
        return self.body


def one_grader_file(monkeypatch) -> list[float]:
    """Pin one made-up grader file and record the waits instead of sleeping them."""
    monkeypatch.setattr(m, "GRADER_SHA256", {"src/run.py": hashlib.sha256(b"grader").hexdigest()})
    waits: list[float] = []
    monkeypatch.setattr(m.time, "sleep", waits.append)
    return waits


def http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://example.invalid", code, "Backend.max_conn reached", Message(), None)


def answering(*answers: bytes | Exception):
    """An opener that gives these answers in turn, and the URLs it was asked for."""
    calls: list[str] = []

    def opener(url: str) -> bytes:
        calls.append(url)
        answer = answers[len(calls) - 1]
        if isinstance(answer, Exception):
            raise answer
        return answer

    return opener, calls


@pytest.mark.parametrize("error", [
    http_error(503), http_error(500), http_error(429), urllib.error.URLError("no route"), TimeoutError("timed out"),
    ConnectionResetError("reset"), http.client.RemoteDisconnected("closed"), http.client.IncompleteRead(b"gra"),
    ssl.SSLEOFError("EOF occurred in violation of protocol"), ssl.SSLError("bad record mac"), http.client.BadStatusLine("junk"),
], ids=["503", "500", "429", "urlerror", "timeout", "reset", "disconnected", "incomplete", "ssl-eof", "ssl", "status-line"])
def test_a_busy_or_dropped_download_is_tried_again(tmp_path: Path, monkeypatch, capsys, error: Exception) -> None:
    waits = one_grader_file(monkeypatch)
    opener, calls = answering(error, b"grader")
    m.fetch_grader(tmp_path, opener)
    m.verify_grader(tmp_path)
    assert len(calls) == 2 and waits == [2]
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 1 and "src/run.py" in lines[0] and str(error) in lines[0]


def test_the_default_opener_tries_again_when_the_body_is_cut_off(tmp_path: Path, monkeypatch) -> None:
    waits = one_grader_file(monkeypatch)
    replies = [_Reply(http.client.IncompleteRead(b"gra")), _Reply(b"grader")]
    monkeypatch.setattr(m.urllib.request, "urlopen", lambda url, timeout: replies.pop(0))
    m.fetch_grader(tmp_path)
    m.verify_grader(tmp_path)
    assert not replies and waits == [2]


def test_a_download_that_stays_busy_raises_its_error_after_four_tries(tmp_path: Path, monkeypatch) -> None:
    waits = one_grader_file(monkeypatch)
    errors = [http_error(503) for _ in range(5)]
    opener, calls = answering(*errors)
    with pytest.raises(urllib.error.HTTPError) as raised:
        m.fetch_grader(tmp_path, opener)
    assert raised.value is errors[3] and len(calls) == 4 and waits == [2, 5, 10]


@pytest.mark.parametrize("code", [403, 404])
def test_a_refused_download_fails_at_once(tmp_path: Path, monkeypatch, code: int) -> None:
    waits = one_grader_file(monkeypatch)
    opener, calls = answering(http_error(code), b"grader")
    with pytest.raises(urllib.error.HTTPError):
        m.fetch_grader(tmp_path, opener)
    assert len(calls) == 1 and waits == []


def bad_certificate() -> ssl.SSLCertVerificationError:
    """As a real handshake raises it: unlike one built in Python, it has a ``reason``, and that is a string."""
    error = ssl.SSLCertVerificationError("certificate has expired")
    error.reason = "CERTIFICATE_VERIFY_FAILED"
    return error


@pytest.mark.parametrize("error", [bad_certificate(), urllib.error.URLError(bad_certificate())], ids=["raw", "in-urlerror"])
def test_a_bad_certificate_fails_at_once(tmp_path: Path, monkeypatch, error: Exception) -> None:
    waits = one_grader_file(monkeypatch)
    opener, calls = answering(error, b"grader")
    with pytest.raises(type(error)):
        m.fetch_grader(tmp_path, opener)
    assert len(calls) == 1 and waits == []


def slow_downloads(monkeypatch, *answers: tuple[float, bytes | Exception]):
    """Two made-up grader files, a clock that only moves by a download's seconds or a wait, and the answers in turn."""
    monkeypatch.setattr(m, "GRADER_SHA256", {rel: hashlib.sha256(b"grader").hexdigest() for rel in ("a.py", "b.py")})
    now = [1000.0]
    waits: list[float] = []
    calls: list[str] = []
    monkeypatch.setattr(m.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(m.time, "sleep", lambda s: (waits.append(s), now.__setitem__(0, now[0] + s)))

    def opener(url: str) -> bytes:
        seconds, answer = answers[len(calls)]
        calls.append(url)
        now[0] += seconds
        if isinstance(answer, Exception):
            raise answer
        return answer

    return opener, calls, waits


@pytest.mark.parametrize(("seconds", "tries"), [(100, 2), (179, 1), (177, 2)])
def test_no_retry_starts_after_the_overall_limit(tmp_path: Path, monkeypatch, seconds: int, tries: int) -> None:
    errors = [http_error(503) for _ in range(4)]
    opener, calls, waits = slow_downloads(monkeypatch, *[(seconds, e) for e in errors])
    with pytest.raises(urllib.error.HTTPError) as raised:
        m.fetch_grader(tmp_path, opener)
    assert raised.value is errors[tries - 1] and len(calls) == tries and waits == [2][: tries - 1]


def test_the_limit_covers_all_files_and_still_gives_each_its_first_try(tmp_path: Path, monkeypatch) -> None:
    opener, calls, waits = slow_downloads(monkeypatch, (200, b"grader"), (0, b"grader"))
    m.fetch_grader(tmp_path / "ok", opener)
    m.verify_grader(tmp_path / "ok")
    assert len(calls) == 2 and waits == []
    opener, calls, waits = slow_downloads(monkeypatch, (200, b"grader"), (0, http_error(503)), (0, b"grader"))
    with pytest.raises(urllib.error.HTTPError):
        m.fetch_grader(tmp_path / "late", opener)
    assert len(calls) == 2 and waits == []


def test_a_wrong_file_is_refused_and_not_downloaded_again(tmp_path: Path, monkeypatch) -> None:
    waits = one_grader_file(monkeypatch)
    opener, calls = answering(b"tampered", b"grader")
    m.fetch_grader(tmp_path, opener)
    with pytest.raises(m.GraderError, match="sha256"):
        m.verify_grader(tmp_path)
    assert len(calls) == 1 and waits == []


def saved_copy(tmp_path: Path, body: bytes = b"grader") -> Path:
    """A saved folder holding ``body`` as the one pinned file of ``one_grader_file``."""
    saved = tmp_path / "saved"
    (saved / "src").mkdir(parents=True)
    (saved / "src" / "run.py").write_bytes(body)
    return saved


def test_a_saved_copy_is_used_while_every_download_is_busy(tmp_path: Path, monkeypatch) -> None:
    waits = one_grader_file(monkeypatch)
    opener, calls = answering(*[http_error(503) for _ in range(4)])
    m.fetch_grader(tmp_path / "g", opener, saved_copy(tmp_path))
    m.verify_grader(tmp_path / "g")
    assert calls == [] and waits == []


@pytest.mark.parametrize("cmd", ["grade", "check-grader"])
def test_the_command_line_uses_the_saved_copy_while_github_is_busy(tmp_path: Path, monkeypatch, capsys, cmd) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    grader = fake_grader_dir(tmp_path, monkeypatch)
    saved = saved_copy(tmp_path, (grader / "src" / "run.py").read_bytes())
    (grader / "src" / "run.py").unlink()
    asked: list[str] = []
    waits: list[float] = []

    def busy(url: str, timeout: float):
        asked.append(url)
        raise http_error(503)

    monkeypatch.setattr(m.urllib.request, "urlopen", busy)
    sleep = m.time.sleep  # the process runner sleeps too: only the download's retry waits count
    monkeypatch.setattr(m.time, "sleep", lambda s: waits.append(s) if s in m.GRADER_RETRY_WAITS else sleep(s))
    argv = [cmd, "--fetch", "--saved-dir", str(saved), "--grader-dir", str(grader), "--grader-python", sys.executable,
            "--grader-model", "gpt-test"]
    if cmd == "grade":
        report, traj = report_for(tmp_path, ["pass1"])
        argv += ["--report", str(report), "--trajectories", str(traj)]
    assert m.main(argv) == 0
    assert asked == [] and waits == []


def test_a_wrong_saved_copy_is_downloaded_instead_and_repaired(tmp_path: Path, monkeypatch, capsys) -> None:
    one_grader_file(monkeypatch)
    saved = saved_copy(tmp_path, b"tampered")
    opener, calls = answering(b"grader")
    monkeypatch.setattr(m.urllib.request, "urlopen", lambda url, timeout: _Reply(opener(url)))
    m.prepare_grader(tmp_path / "g", True, saved)
    assert len(calls) == 1 and (tmp_path / "g" / "src" / "run.py").read_bytes() == b"grader"
    assert [p.name for p in (saved / "src").iterdir()] == ["run.py"]
    assert (saved / "src" / "run.py").read_bytes() == b"grader"
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 1 and "src/run.py" in lines[0] and "does not match its pin" in lines[0]


def test_a_wrong_saved_copy_never_reaches_the_grader_folder(tmp_path: Path, monkeypatch) -> None:
    one_grader_file(monkeypatch)
    saved = saved_copy(tmp_path, b"tampered")
    opener, _ = answering(http_error(404))
    with pytest.raises(urllib.error.HTTPError):
        m.fetch_grader(tmp_path / "g", opener, saved)
    assert not (tmp_path / "g" / "src" / "run.py").exists()


def test_only_the_files_missing_from_the_saved_folder_are_downloaded(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(m, "GRADER_SHA256", {rel: hashlib.sha256(b"grader").hexdigest() for rel in ("src/run.py", "b.py")})
    opener, calls = answering(b"grader")
    m.fetch_grader(tmp_path / "g", opener, saved_copy(tmp_path))
    m.verify_grader(tmp_path / "g")
    assert len(calls) == 1 and calls[0].endswith("/b.py")


def test_an_extra_file_in_the_saved_folder_never_reaches_the_grader_folder(tmp_path: Path, monkeypatch) -> None:
    one_grader_file(monkeypatch)
    saved = saved_copy(tmp_path)
    (saved / "src" / "json.py").write_text("raise SystemExit", encoding="utf-8")
    m.fetch_grader(tmp_path / "g", answering()[0], saved)
    assert [p.name for p in (tmp_path / "g").rglob("*") if p.is_file()] == ["run.py"]


def test_nothing_is_saved_when_a_download_fails_its_pin(tmp_path: Path, monkeypatch) -> None:
    one_grader_file(monkeypatch)
    monkeypatch.setattr(m.urllib.request, "urlopen", lambda url, timeout: _Reply(b"tampered"))
    with pytest.raises(m.GraderError, match="sha256"):
        m.prepare_grader(tmp_path / "g", True, tmp_path / "saved")
    assert not (tmp_path / "saved").exists()


def test_a_saved_folder_that_cannot_be_written_only_warns(tmp_path: Path, monkeypatch, capsys) -> None:
    one_grader_file(monkeypatch)
    monkeypatch.setattr(m.urllib.request, "urlopen", lambda url, timeout: _Reply(b"grader"))
    (tmp_path / "saved").write_text("a file, not a folder", encoding="utf-8")
    m.prepare_grader(tmp_path / "g", True, tmp_path / "saved")
    m.verify_grader(tmp_path / "g")
    assert "were not saved" in capsys.readouterr().err


def test_fetch_grader_needs_no_key_and_uses_the_saved_copy_while_github_is_busy(tmp_path: Path, monkeypatch,
                                                                               capsys) -> None:
    one_grader_file(monkeypatch)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def busy(url: str, timeout: float):
        raise http_error(503)

    monkeypatch.setattr(m.urllib.request, "urlopen", busy)
    argv = ["fetch-grader", "--grader-dir", str(tmp_path / "g"), "--saved-dir", str(saved_copy(tmp_path))]
    assert m.main(argv) == 0
    assert (tmp_path / "g" / "src" / "run.py").read_bytes() == b"grader"
    assert capsys.readouterr().out.startswith("grader files ok:")
    assert m.main(["fetch-grader", "--grader-dir", str(tmp_path / "none"), "--saved-dir", str(tmp_path / "empty")]) == 2
    assert "error: " in capsys.readouterr().err


def test_the_pinned_table_names_the_expected_files() -> None:
    assert m.GRADER_COMMIT == "1a8db93168d5d7870402b7f453160e1c557153c8"
    assert {"src/run.py", "src/utils.py", "src/methods/webjudge_online_mind2web.py", "requirements.txt", "LICENSE"} <= set(m.GRADER_SHA256)
    assert all(len(h) == 64 for h in m.GRADER_SHA256.values())


def test_a_grader_crash_leaves_the_report_alone_and_hides_the_key(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    grader = fake_grader_dir(tmp_path, monkeypatch)
    (grader / "src" / "run.py").write_text(f"import sys; print('boom {KEY}', file=sys.stderr); sys.exit(1)", encoding="utf-8")
    monkeypatch.setattr(m, "GRADER_SHA256", {"src/run.py": m.sha256_file(grader / "src" / "run.py")})
    report, traj = report_for(tmp_path, ["pass1"])
    assert grade(tmp_path, report, traj, grader, capsys) == 3
    seen = capsys.readouterr()
    assert KEY not in seen.out + seen.err
    assert json.loads(report.read_text(encoding="utf-8"))["graded"] is False


@pytest.mark.parametrize("failure", ["no key", "changed grader", "grader crash"])
def test_a_failed_grading_never_keeps_a_score_the_run_wrote(tmp_path: Path, monkeypatch, capsys, failure) -> None:
    """Codex on #521: the run job writes the report with the benchmarked ref's code; when grading then fails, the
    workflow still publishes that report, so a "graded": true and passes in it must be cleared first."""
    grader = fake_grader_dir(tmp_path, monkeypatch)
    report, traj = report_for(tmp_path, ["pass1"])
    forged = json.loads(report.read_text(encoding="utf-8"))
    forged.update(graded=True, grader={"name": "x"}, grader_cost_usd=0.0,
                  summary={"tasks": 1, "passed": 1, "success_rate": 1.0, "ungraded": []})
    forged["results"][0].update(passed=True, score=1)
    report.write_text(json.dumps(forged), encoding="utf-8")
    if failure == "no key":
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        with pytest.raises(SystemExit):
            grade(tmp_path, report, traj, grader, capsys)
    else:
        monkeypatch.setenv("OPENAI_API_KEY", KEY)
        if failure == "changed grader":
            (grader / "src" / "run.py").write_text(FAKE_GRADER + "\n# edited\n", encoding="utf-8")
        else:
            (grader / "src" / "run.py").write_text("import sys; sys.exit(1)", encoding="utf-8")
            monkeypatch.setattr(m, "GRADER_SHA256", {"src/run.py": m.sha256_file(grader / "src" / "run.py")})
        assert grade(tmp_path, report, traj, grader, capsys) in (2, 3)
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["graded"] is False and data["grader"] is None and "grader_cost_usd" not in data
    assert "passed" not in data["results"][0] and "score" not in data["results"][0]
    assert "success_rate" not in data["summary"] and data["summary"]["cost_usd"] == 0.25


def test_check_grader_runs_the_grader_on_a_tiny_trajectory(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    grader = fake_grader_dir(tmp_path, monkeypatch)
    # the fake labels ids starting with "pass"; the check id is "check0001" so it gets a 0 label, which still proves the call works
    assert m.main(["check-grader", "--grader-dir", str(grader), "--grader-python", sys.executable, "--grader-model", "g"]) == 0
    assert KEY not in capsys.readouterr().out
    (grader / "src" / "run.py").write_text("import sys; sys.exit(0)", encoding="utf-8")
    monkeypatch.setattr(m, "GRADER_SHA256", {"src/run.py": m.sha256_file(grader / "src" / "run.py")})
    assert m.main(["check-grader", "--grader-dir", str(grader), "--grader-python", sys.executable]) == 3  # no label: non-zero


def test_check_grader_needs_the_key(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        m.main(["check-grader", "--grader-dir", str(tmp_path)])


def test_the_tiny_png_is_a_valid_png() -> None:
    import io

    from PIL import Image

    assert Image.open(io.BytesIO(m.tiny_png())).size == (64, 64)


# -- KAN-543: the grader's usage and cost -----------------------------------------------------------------

# Calls the model twice per task, from a forked worker like upstream's, and labels the task from the reply. With
# FAKE_CRASH set it dies after the calls, so a grading that fails still spent money.
CALLING_GRADER = textwrap.dedent('''
    import argparse, json, multiprocessing, os, sys
    p = argparse.ArgumentParser()
    for a in ("--mode", "--model", "--trajectories_dir", "--api_key", "--output_path", "--num_worker", "--score_threshold"):
        p.add_argument(a)
    a = p.parse_args()
    ids = sorted(os.listdir(a.trajectories_dir))
    os.makedirs(a.output_path, exist_ok=True)
    out = os.path.join(a.output_path, f"{a.mode}_{a.model}_score_threshold_{a.score_threshold}_auto_eval_results.json")

    def work():
        from openai.resources.chat.completions import Completions
        with open(out, "a+") as f:
            for i in ids:
                try:
                    for _ in range(2):
                        reply = Completions().create(model=a.model, max_tokens=512, temperature=0, messages=[])
                except RuntimeError as error:
                    print(error)
                    continue
                if os.environ.get("FAKE_CRASH"):
                    sys.exit(1)
                if os.environ.get("FAKE_KILL"):
                    os.kill(os.getppid(), 9)
                label = 1 if reply.choices[0].message.content == "Status: success" else 0
                f.write(json.dumps({"task_id": i, "predicted_label": label}) + "\\n")

    worker = multiprocessing.get_context("fork").Process(target=work)
    worker.start()
    worker.join()  # like upstream run.py, the worker's exit code is ignored
    sys.exit(1 if os.environ.get("FAKE_CRASH") else 0)
''')

# One call at GPT-6 Luna's list price: 600 input at $0.10, 300 cached at $0.01, 100 written at $0.125 and
# 200 output at $0.50 per million.
ONE_CALL_USD = (600 * 0.10 + 300 * 0.01 + 100 * 0.125 + 200 * 0.50) / 1_000_000


def graded_with_calls(tmp_path: Path, monkeypatch, capsys, *, model: str = "gpt-6-luna", ids=("pass1", "fail1"),
                      want: int = 0) -> dict:
    if sys.platform == "win32":
        pytest.skip("the grader's worker is forked")
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    grader = fake_grader_dir(tmp_path, monkeypatch)
    (grader / "src" / "run.py").write_text(CALLING_GRADER, encoding="utf-8")
    monkeypatch.setattr(m, "GRADER_SHA256", {"src/run.py": m.sha256_file(grader / "src" / "run.py")})
    report, traj = report_for(tmp_path, list(ids))
    assert grade(tmp_path, report, traj, grader, capsys, argv=["--grader-model", model]) == want
    return json.loads(report.read_text(encoding="utf-8"))


def test_the_graders_usage_is_summed_over_its_calls_and_priced(tmp_path: Path, monkeypatch, capsys) -> None:
    data = graded_with_calls(tmp_path, monkeypatch, capsys)
    assert data["grader_usage"] == {"calls": 4, "input_tokens": 4000, "output_tokens": 800, "cache_read_tokens": 1200,
                                    "cache_write_tokens": 400}
    assert data["grader_cost_usd"] == pytest.approx(4 * ONE_CALL_USD) and "grader_cost_note" not in data
    assert data["summary"]["passed"] == 2


def test_every_grader_try_counts_and_a_cut_off_answer_too(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("FAKE_FINISH", "length")
    data = graded_with_calls(tmp_path, monkeypatch, capsys)
    assert sorted(data["summary"]["ungraded"]) == ["fail1", "pass1"]
    calls = 2 * m.GRADER_ATTEMPTS  # the first answer of each try raises
    assert data["grader_usage"]["calls"] == calls
    assert data["grader_cost_usd"] == pytest.approx(calls * ONE_CALL_USD)


def test_a_failed_grading_keeps_what_it_spent(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("FAKE_CRASH", "1")
    data = graded_with_calls(tmp_path, monkeypatch, capsys, ids=("pass1",), want=3)
    assert data["graded"] is False and data["grader_usage"]["calls"] == 2 * m.GRADER_ATTEMPTS
    assert data["grader_cost_usd"] == pytest.approx(2 * m.GRADER_ATTEMPTS * ONE_CALL_USD)


def full_disk(monkeypatch, hit) -> None:
    """Every write that ``hit(path, text)`` picks leaves half the text behind and raises, as on a full disk."""
    real = Path.write_text

    def write(self, text, *args, **kwargs):
        if hit(self, text):
            real(self, text[: len(text) // 2], *args, **kwargs)
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(self, text, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", write)


def test_kan_673_grades_are_printed_when_the_graded_report_cannot_be_saved(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    grader = fake_grader_dir(tmp_path, monkeypatch)
    report, traj = report_for(tmp_path, ["pass1", "fail1", "nolabel1"])
    full_disk(monkeypatch, lambda path, text: path.parent == report.parent and '"graded": true' in text)
    assert grade(tmp_path, report, traj, grader, capsys) == 3
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["graded"] is False and "score" not in data["results"][0]
    seen = capsys.readouterr()
    lines = seen.out.splitlines()
    at = lines.index("the graded report could not be saved; the grades follow")
    kept = json.loads(lines[at + 1])
    assert kept["grades"] == {"pass1": 1, "fail1": 0, "nolabel1": None}
    assert "grader_usage" in kept and "grader_cost_usd" in kept
    assert "error: " in seen.err and "No space left" in seen.err
    assert KEY not in seen.out + seen.err


def test_kan_673_spend_is_printed_when_a_failed_grading_cannot_save_it(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("FAKE_CRASH", "1")
    full_disk(monkeypatch, lambda path, text: path.parent == tmp_path and '"grader_usage"' in text)
    data = graded_with_calls(tmp_path, monkeypatch, capsys, ids=("pass1",), want=3)  # reads the report as JSON
    assert data["graded"] is False and "grader_usage" not in data
    seen = capsys.readouterr()
    lines = seen.out.splitlines()
    at = lines.index("the report could not be saved; the grader's spend follows")
    assert json.loads(lines[at + 1])["grader_usage"]["calls"] == 2 * m.GRADER_ATTEMPTS
    assert KEY not in seen.out + seen.err


def grade_with_a_broken_second_try(tmp_path, monkeypatch, ids, how: str) -> tuple[int, Path]:
    """Grade with the disk or the process start failing for every task that is asked again."""
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    grader = fake_grader_dir(tmp_path, monkeypatch)
    report, traj = report_for(tmp_path, ids)
    error = OSError(errno.ENOSPC, f"No space left on device {KEY}")
    real_stage = m.stage_trajectory

    def stage(source, dest, task_text):
        if how == "copy" and dest.parent.parent.name.startswith("retry"):
            raise error
        real_stage(source, dest, task_text)

    def run(cmd, **kwargs):
        if how == "start" and Path(cmd[cmd.index("--trajectories_dir") + 1]).parent.name.startswith("retry"):
            raise error
        return subprocess.run(cmd, **kwargs)

    monkeypatch.setattr(m, "stage_trajectory", stage)
    code = m.main(["grade", "--report", str(report), "--trajectories", str(traj), "--grader-dir", str(grader),
                   "--grader-python", sys.executable, "--grader-model", "gpt-test"], run=run)
    return code, report


@pytest.mark.parametrize("how", ["copy", "start"])
def test_kan_673_a_failed_second_try_keeps_the_grades_already_given(tmp_path: Path, monkeypatch, capsys, how) -> None:
    code, report = grade_with_a_broken_second_try(tmp_path, monkeypatch, ["pass1", "fail1", "nolabel1"], how)
    assert code == 0
    data = json.loads(report.read_text(encoding="utf-8"))
    by = {r["task_id"]: r for r in data["results"]}
    assert data["graded"] is True and by["pass1"]["score"] == 1 and by["fail1"]["score"] == 0
    assert by["nolabel1"]["ungraded"] is True
    seen = capsys.readouterr()
    assert "warning: " in seen.err and "No space left" in seen.err
    assert KEY not in seen.out + seen.err + report.read_text(encoding="utf-8")


def test_kan_673_grades_are_printed_when_the_second_try_and_the_save_fail(tmp_path: Path, monkeypatch, capsys) -> None:
    full_disk(monkeypatch, lambda path, text: path.parent == tmp_path and '"graded": true' in text)
    code, report = grade_with_a_broken_second_try(tmp_path, monkeypatch, ["pass1", "fail1", "nolabel1"], "copy")
    assert code == 3 and json.loads(report.read_text(encoding="utf-8"))["graded"] is False
    seen = capsys.readouterr()
    lines = seen.out.splitlines()
    at = lines.index("the graded report could not be saved; the grades follow")
    assert json.loads(lines[at + 1])["grades"] == {"pass1": 1, "fail1": 0, "nolabel1": None}
    assert KEY not in seen.out + seen.err


def test_kan_673_a_failed_second_try_with_no_grade_at_all_fails_the_grading(tmp_path: Path, monkeypatch, capsys) -> None:
    code, report = grade_with_a_broken_second_try(tmp_path, monkeypatch, ["nolabel1"], "copy")
    assert code == 3 and json.loads(report.read_text(encoding="utf-8"))["graded"] is False
    seen = capsys.readouterr()
    assert KEY not in seen.out + seen.err


@pytest.mark.parametrize(("first", "complete"), [("timeout", False), ("drop", False), ("500", True),
                                               ("504", False), ("408", False), ("429", True)])
def test_a_request_the_client_sent_again_after_no_answer_leaves_the_cost_unknown(
        tmp_path: Path, monkeypatch, capsys, first: str, complete: bool) -> None:
    """The first request may have been billed, also when a 408 or 504 answered it (KAN-646); another error answer is
    not billed (KAN-543)."""
    monkeypatch.setenv("FAKE_HTTP", first)
    data = graded_with_calls(tmp_path, monkeypatch, capsys)
    assert data["summary"]["passed"] == 2
    assert data["grader_usage"]["input_tokens"] == 4000 and data["grader_usage"]["calls"] == (4 if complete else 5)
    if complete:
        assert data["grader_cost_usd"] == pytest.approx(4 * ONE_CALL_USD)
    else:
        assert data["grader_cost_usd"] is None and "no token count" in data["grader_cost_note"]


def test_the_launchers_timeout_statuses_are_the_clients() -> None:
    """The grader's venv has no operon, so the launcher spells them out."""
    from operon.clients.lost_calls import TIMEOUT_STATUSES

    (spelled,) = re.findall(r"^TIMEOUT_STATUSES = (.+)$", m.GRADER_LAUNCHER, re.MULTILINE)
    assert set(ast.literal_eval(spelled)) == set(TIMEOUT_STATUSES)


def test_a_grader_killed_by_a_signal_leaves_the_cost_unknown(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("FAKE_KILL", "1")
    data = graded_with_calls(tmp_path, monkeypatch, capsys, ids=("pass1",))
    assert data["grader_usage"]["input_tokens"] > 0
    assert data["grader_cost_usd"] is None and "signal" in data["grader_cost_note"]


@pytest.mark.parametrize("lost", ["killed", "broken"])
def test_a_request_with_no_recorded_outcome_leaves_the_cost_unknown(tmp_path: Path, monkeypatch, capsys,
                                                                    lost: str) -> None:
    """The first call is recorded; the second is sent and then its process is killed, which the grader does not
    report, or its 200 reply cannot be read (KAN-543)."""
    monkeypatch.setenv("FAKE_HTTP", f"200,{lost}")
    data = graded_with_calls(tmp_path, monkeypatch, capsys, ids=("pass1",))
    assert data["grader_usage"]["input_tokens"] > 0
    assert data["grader_cost_usd"] is None and "not recorded" in data["grader_cost_note"]


@pytest.mark.parametrize(("setting", "model", "why"), [
    ("FAKE_NO_USAGE", "gpt-6-luna", "no token count"),
    ("", "gpt-6-unpriced", "no price"),
])
def test_usage_or_a_price_that_is_missing_leaves_the_cost_unknown(tmp_path: Path, monkeypatch, capsys, setting: str,
                                                                  model: str, why: str) -> None:
    if setting:
        monkeypatch.setenv(setting, "1")
    data = graded_with_calls(tmp_path, monkeypatch, capsys, model=model)
    assert data["grader_cost_usd"] is None and why in data["grader_cost_note"]
    assert data["summary"]["passed"] == 2 and data["grader_usage"]["calls"] == 4  # grading is unchanged


def test_a_usage_file_that_cannot_be_written_leaves_grading_intact(tmp_path: Path, monkeypatch, capsys) -> None:
    real = m.grader_usage_path

    def folder(output_dir: Path) -> Path:
        path = real(output_dir)
        path.mkdir(parents=True, exist_ok=True)  # opening a folder for append fails
        return path

    monkeypatch.setattr(m, "grader_usage_path", folder)
    data = graded_with_calls(tmp_path, monkeypatch, capsys)
    assert data["graded"] is True and data["summary"]["passed"] == 2 and data["summary"]["ungraded"] == []
    assert data["grader_cost_usd"] is None and "not measured" in data["grader_cost_note"]


def test_one_call_that_was_not_recorded_leaves_the_cost_unknown(tmp_path: Path) -> None:
    """A lower sum than what was spent is never shown."""
    path = tmp_path / "usage.jsonl"
    path.write_text(json.dumps({"model": "gpt-6-luna", "prompt_tokens": 1, "completion_tokens": 1}) + "\n", encoding="utf-8")
    assert m.grader_spend(path, [])["grader_cost_usd"] > 0
    assert m.grader_spend(path, ["a call was not recorded"])["grader_cost_usd"] is None
    path.write_text(path.read_text(encoding="utf-8") + "{half", encoding="utf-8")
    assert m.grader_spend(path, [])["grader_cost_usd"] is None
    path.write_text(json.dumps({"model": "gpt-6-luna", "prompt_tokens": m.GRADER_LONG_PROMPT_TOKENS + 1,
                                "completion_tokens": 1}) + "\n", encoding="utf-8")
    assert m.grader_spend(path, [])["grader_cost_usd"] is None


def test_grading_with_nothing_to_ask_the_grader_cost_nothing(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    grader = fake_grader_dir(tmp_path, monkeypatch)
    report, traj = report_for(tmp_path, ["pass1", "noshot1"], {"pass1": False, "noshot1": False})
    data = json.loads(report.read_text(encoding="utf-8"))
    data["results"][0]["steps"] = 2
    report.write_text(json.dumps(data), encoding="utf-8")
    assert grade(tmp_path, report, traj, grader, capsys) == 0
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["grader_cost_usd"] == 0 and data["grader_usage"]["calls"] == 0


def test_the_usage_file_holds_numbers_and_nothing_of_the_call(tmp_path: Path, monkeypatch, capsys) -> None:
    kept: list[str] = []
    real = m.grader_spend

    def spy(path: Path, gaps: list[str]) -> dict:
        kept.append(path.read_text(encoding="utf-8"))
        return real(path, gaps)

    monkeypatch.setattr(m, "grader_spend", spy)
    graded_with_calls(tmp_path, monkeypatch, capsys, ids=("pass1",))
    assert [json.loads(line) for line in kept[0].splitlines()] == [
        {"model": "gpt-6-luna", "prompt_tokens": 1000, "completion_tokens": 200, "cached_tokens": 300,
         "cache_write_tokens": 100, "finish_reason": "stop"}] * 2


# -- KAN-263 Codex round 1 -----------------------------------------------------------------------------------


def test_two_runs_into_one_out_dir_keep_separate_reports_and_trajectories(tmp_path: Path) -> None:
    out = tmp_path / "out"
    for _ in range(2):
        m.main(["run", "--tasks-file", str(tasks_file(tmp_path, 1)), "--out-dir", str(out)], run=fake_operon(tmp_path, []))
    folders = sorted(p for p in out.iterdir() if p.is_dir())
    assert len(folders) == 2 and all(f.name.startswith("mind2web-") for f in folders)
    seen_reports = set()
    for folder in folders:
        report_path = folder / f"{folder.name}.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["trajectories"] == str(folder / "trajectories")
        assert (folder / "trajectories" / "abc00000" / "result.json").is_file()
        assert (folder / "runs").is_dir() and (folder / "logs").is_dir()
        seen_reports.add(report_path)
    assert len(seen_reports) == 2
    assert len(list(out.rglob("mind2web-*.json"))) == 2  # the workflow's `find ... -name 'mind2web-*.json'` still sees both


def test_videos_stay_where_the_workflow_uploads_them(tmp_path: Path, monkeypatch) -> None:
    out = tmp_path / "o"
    real = m.save_task_videos

    def fake_videos(results, out_dir, python, videos_dir=None, run=None):
        def vid(cmd, **kw):
            Path(cmd[cmd.index("--out") + 1]).write_bytes(b"mp4")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return real(results, out_dir, python, videos_dir=videos_dir, run=vid)

    monkeypatch.setattr(m, "save_task_videos", fake_videos)
    m.main(["run", "--tasks-file", str(tasks_file(tmp_path, 1)), "--out-dir", str(out), "--videos"], run=fake_operon(tmp_path, []))
    assert len(list((out / "videos").glob("*-ran.mp4"))) == 1


def test_a_batch_a_dialog_stopped_keeps_the_children_through_the_stopping_one() -> None:
    click = {"action_type": "click", "x": 5, "y": 6}
    other = {"action_type": "click", "x": 7, "y": 8}
    key = {"action_type": "press_key", "key": "Enter"}
    batch = {"action_type": "batch", "actions": [click, other, key]}
    assert m.step_actions(step(1, batch, batch_failed_index=1)) == ["click (5, 6)", "click (7, 8)"]


def test_nested_dialog_stops_apply_inside_out_at_two_and_three_levels() -> None:
    a, b, c, d = ({"action_type": "click", "x": i, "y": i} for i in (1, 2, 3, 4))
    inner = {"action_type": "batch", "actions": [a, b, c]}
    outer = {"action_type": "batch", "actions": [d, inner, d]}
    # The executor's layout (executor/batch_detail.py): the outer batch's stopping child in batch_failed_index, only
    # the deeper indexes in inner_stopped_indexes. Here the outer batch stopped at its child 1 (inner), which stopped
    # at its own child 1.
    assert m.step_actions(step(1, outer, batch_failed_index=1, inner_stopped_indexes=[1])) == [
        "click (4, 4)", "click (1, 1)", "click (2, 2)"]
    # Codex on #521: outer stopped at child 1, its nested batch at child 0: the nested action ran and is kept.
    assert m.step_actions(step(1, outer, batch_failed_index=1, inner_stopped_indexes=[0])) == [
        "click (4, 4)", "click (1, 1)"]
    deepest = {"action_type": "batch", "actions": [c, d]}
    mid = {"action_type": "batch", "actions": [a, deepest, b]}
    top = {"action_type": "batch", "actions": [d, mid, a]}
    assert m.step_actions(step(1, top, batch_failed_index=1, inner_stopped_indexes=[0, 1])) == [
        "click (4, 4)", "click (1, 1)", "click (3, 3)"]


def test_a_type_that_stopped_before_typing_keeps_only_its_focus_click() -> None:
    typed = {"action_type": "type", "text": "secret words", "x": 9, "y": 9}
    click = {"action_type": "click", "x": 1, "y": 2}
    batch = {"action_type": "batch", "actions": [click, typed, click]}
    assert m.step_actions(step(1, batch, batch_failed_index=1, stopped_before_typing=True)) == ["click (1, 2)", "click (9, 9)"]
    assert m.step_actions(step(1, typed, stopped_before_typing=True)) == ["click (9, 9)"]
    no_point = {"action_type": "type", "text": "x"}
    assert m.step_actions(step(1, {"action_type": "batch", "actions": [no_point]}, batch_failed_index=0,
                               stopped_before_typing=True)) == []


def run_that_exits(code: int, stderr: str, write_state: bool):
    def fake(cmd, env, **kw):
        run_id = "00000001-0000-0000-0000-000000000000"
        if write_state:
            write_run(Path(env["OPERON_RUNS_ROOT"]), run_id, [step(1, {"action_type": "click", "x": 1, "y": 1})])
        return subprocess.CompletedProcess(cmd, code, f"Run {run_id} started: browser\n" if write_state else "", stderr)
    return fake


def test_a_non_zero_exit_with_no_run_state_is_an_error_and_hides_keys(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key-value")
    task = {"task_id": "abc00000", "confirmed_task": "t", "website": "https://s.test/", "level": "easy"}
    result = m.run_one(task, max_steps=3, timeout_s=5, out=tmp_path,
                       run=run_that_exits(2, "line one\nTraceback boom fake-test-key-value\nValueError: bad", False))
    assert result["status"] == "error" and result["failure_cause"] == "bench_error"
    assert result["error"].startswith("operon run exited 2 before the run ended: ") and "ValueError: bad" in result["error"]
    assert "fake-test-key-value" not in result["error"]


def test_the_exit_message_is_withheld_when_the_masker_cannot_load(tmp_path: Path, monkeypatch) -> None:
    import operon.core.secret_text as st

    def broken(*_a, **_k):
        raise RuntimeError("no masker")

    monkeypatch.setattr(st, "clean_text", broken)
    task = {"task_id": "abc00000", "confirmed_task": "t", "website": "https://s.test/", "level": "easy"}
    result = m.run_one(task, max_steps=3, timeout_s=5, out=tmp_path, run=run_that_exits(2, "leak-me-if-you-can", False))
    assert result["status"] == "error" and "leak-me-if-you-can" not in result["error"]
    assert "output withheld" in result["error"]


def test_a_non_zero_exit_that_the_run_state_explains_stays_ran(tmp_path: Path) -> None:
    task = {"task_id": "abc00000", "confirmed_task": "t", "website": "https://s.test/", "level": "easy"}
    result = m.run_one(task, max_steps=3, timeout_s=5, out=tmp_path, run=run_that_exits(1, "failed run", True))
    assert result["status"] == "ran" and result["run_status"] == "succeeded"


def test_a_stop_without_text_takes_the_models_completion_words() -> None:
    row = {"executed_action": {"success": True, "action": {"action_type": "stop"}},
           "policy_decision": {"rationale": "The cheapest fare is $42 on May 3."}}
    assert m.final_answer(row) == "The cheapest fare is $42 on May 3."


def test_a_stop_text_wins_and_a_stand_in_rationale_is_no_answer() -> None:
    from operon.api.legacy_rationale import legacy_rationales

    with_text = {"executed_action": {"action": {"action_type": "stop", "text": "42"}}, "policy_decision": {"rationale": "other"}}
    assert m.final_answer(with_text) == "42"
    stand_in = next(iter(legacy_rationales()))
    row = {"executed_action": {"action": {"action_type": "stop"}}, "policy_decision": {"rationale": stand_in}}
    assert m.final_answer(row) is None


def test_the_grade_step_keeps_the_report_when_grading_fails() -> None:
    """Drift check (Codex on #521): a grader outage must not drop the run's spend from the dashboard, so the Grade step
    copies the report into graded/ before it exits with the grader's status."""
    import yaml

    wf = yaml.safe_load((Path(__file__).resolve().parents[2] / ".github/workflows/mind2web.yml").read_text(encoding="utf-8"))
    step = next(s for s in wf["jobs"]["grade"]["steps"] if s.get("name") == "Grade")
    script = step["run"]
    assert "|| status=$?" in script
    assert script.index("|| status=$?") < script.index('cp "$report" graded/') < script.index('exit "$status"')


@pytest.mark.parametrize("task_id", ["../../.var/grader/src/backoff", "..", "a/b", "a\\b", "pass1.", "", 7, None])
def test_a_task_id_that_is_not_a_frozen_id_never_becomes_a_path(tmp_path: Path, task_id) -> None:
    """Verifier on #521: the report comes from the run artifact, which a PR's code may write; a crafted id could copy
    a package into the grader's folder. Such an id is refused before any path is built."""
    reason = m.ungradable_reason({"task_id": task_id, "steps": 3}, tmp_path, frozenset({"pass1"}))
    assert reason == "its task id is not one of the frozen subset's"


def test_an_id_outside_the_real_frozen_list_is_refused_and_a_listed_one_is_not() -> None:
    ids = m.frozen_task_ids()
    assert len(ids) == 25 and "6db4a0e346976f2729ba9afcd3208941" in ids
    assert m.ungradable_reason({"task_id": "0" * 32, "steps": 1}, Path("/nonexistent"), ids) == "its task id is not one of the frozen subset's"
    assert m.ungradable_reason({"task_id": "6db4a0e346976f2729ba9afcd3208941", "steps": 1}, Path("/nonexistent"), ids) == "no screenshot was saved"


def test_a_trajectory_folder_with_a_link_is_not_graded(tmp_path: Path) -> None:
    folder = tmp_path / "pass1" / "trajectory"
    folder.mkdir(parents=True)
    (folder / "0.png").write_bytes(b"png")
    try:
        (folder / "secret.png").symlink_to(tmp_path / "elsewhere")
    except OSError:
        pytest.skip("this system cannot make a symlink")
    assert m.ungradable_reason({"task_id": "pass1", "steps": 1}, tmp_path, frozenset({"pass1"})) == "its trajectory folder holds a link"


def test_grade_never_copies_a_crafted_id_into_the_grader(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    grader = fake_grader_dir(tmp_path, monkeypatch)
    report, traj = report_for(tmp_path, ["pass1"])
    data = json.loads(report.read_text(encoding="utf-8"))
    evil = os.path.relpath(grader / "src" / "backoff", traj / "x" / "y")  # copytree's target is stage/trajectories/<id>
    (traj / evil).mkdir(parents=True, exist_ok=True)
    (traj / evil / "__init__.py").write_text("raise SystemExit('planted')", encoding="utf-8")
    data["results"].append({**data["results"][0], "task_id": evil})
    report.write_text(json.dumps(data), encoding="utf-8")
    assert grade(tmp_path, report, traj, grader, capsys) == 0
    graded = {r["task_id"]: r for r in json.loads(report.read_text(encoding="utf-8"))["results"]}
    assert graded[evil]["passed"] is False and "frozen subset" in graded[evil]["grade_note"]
    assert not (grader / "src" / "backoff").exists() and graded["pass1"]["passed"] is True


@pytest.mark.parametrize("shot", ["/etc/passwd", "../../secret.png", "1.png/../../x.png", "a.png", 5])
def test_a_result_json_naming_a_screenshot_outside_its_folder_is_not_graded(tmp_path: Path, shot) -> None:
    """Verifier on #521: the official grader opens os.path.join(trajectory, screenshot) and sends it to the grader
    model, so a crafted name could send any file on the runner."""
    folder = tmp_path / "pass1"
    (folder / "trajectory").mkdir(parents=True)
    (folder / "trajectory" / "1.png").write_bytes(b"png")
    (folder / "result.json").write_text(json.dumps({"task_id": "pass1", "action_history": [{"action": "a", "screenshot": shot}]}),
                                        encoding="utf-8")
    reason = m.ungradable_reason({"task_id": "pass1", "steps": 1}, tmp_path, frozenset({"pass1"}))
    assert reason == "its result.json names another task or a screenshot outside its own folder"


def test_a_result_json_for_another_task_is_not_graded_and_a_plain_one_is(tmp_path: Path) -> None:
    folder = tmp_path / "pass1"
    (folder / "trajectory").mkdir(parents=True)
    (folder / "trajectory" / "1.png").write_bytes(b"png")
    ok = {"task_id": "pass1", "action_history": [{"action": "a", "screenshot": "1.png"}]}
    (folder / "result.json").write_text(json.dumps(ok), encoding="utf-8")
    assert m.ungradable_reason({"task_id": "pass1", "steps": 1}, tmp_path, frozenset({"pass1"})) is None
    (folder / "result.json").write_text(json.dumps({**ok, "task_id": "fail1"}), encoding="utf-8")
    assert m.ungradable_reason({"task_id": "pass1", "steps": 1}, tmp_path, frozenset({"pass1"})) is not None


def test_a_regrade_with_a_label_clears_the_earlier_ungraded_marker(tmp_path: Path, monkeypatch, capsys) -> None:
    """Codex on #521: a first grade that gave no label marks the task ungraded; a later grade that labels it must
    clear that marker and its note, or the dashboard keeps hiding the whole run's score."""
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    grader = fake_grader_dir(tmp_path, monkeypatch)
    report, traj = report_for(tmp_path, ["pass1", "fail1"])
    data = json.loads(report.read_text(encoding="utf-8"))
    data["results"][0].update(passed=False, score=0, ungraded=True, grade_note="the grader returned no label")
    report.write_text(json.dumps(data), encoding="utf-8")
    assert grade(tmp_path, report, traj, grader, capsys) == 0
    by = {r["task_id"]: r for r in json.loads(report.read_text(encoding="utf-8"))["results"]}
    assert by["pass1"]["passed"] is True and "ungraded" not in by["pass1"] and "grade_note" not in by["pass1"]
    assert json.loads(report.read_text(encoding="utf-8"))["summary"]["ungraded"] == []


def recording_run(seen: list[list[str]]):
    def run(cmd, **kwargs):
        seen.append(list(cmd))
        return subprocess.run(cmd, **kwargs)
    return run


def test_the_grader_gets_the_key_in_its_own_process_not_on_the_command_line(tmp_path: Path, monkeypatch, capsys) -> None:
    """Fable on #521: upstream's run.py sends --api_key as given, so the placeholder reached OpenAI and every grade got
    a 401. The fake grader now fails unless --api_key is the real key; the OS command line must still not hold it."""
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    grader = fake_grader_dir(tmp_path, monkeypatch)
    report, traj = report_for(tmp_path, ["pass1"])
    cmds: list[list[str]] = []
    assert m.main(["grade", "--report", str(report), "--trajectories", str(traj), "--grader-dir", str(grader),
                   "--grader-python", sys.executable, "--grader-model", "gpt-test"], run=recording_run(cmds)) == 0
    assert json.loads(report.read_text(encoding="utf-8"))["results"][0]["passed"] is True
    assert cmds and all(KEY not in " ".join(c) for c in cmds)
    assert cmds[0][cmds[0].index("--api_key") + 1] == m.KEY_PLACEHOLDER


def test_a_task_the_grader_missed_is_asked_again(tmp_path: Path, monkeypatch, capsys) -> None:
    """Fable on #521: one error in the grader's single worker leaves later tasks unlabelled; a second call grades
    only what is missing, and a task that never gets a label stops after GRADER_ATTEMPTS calls."""
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    grader = fake_grader_dir(tmp_path, monkeypatch)
    report, traj = report_for(tmp_path, ["pass1", "flaky1"])
    cmds: list[list[str]] = []
    assert m.main(["grade", "--report", str(report), "--trajectories", str(traj), "--grader-dir", str(grader),
                   "--grader-python", sys.executable, "--grader-model", "gpt-test"], run=recording_run(cmds)) == 0
    by = {r["task_id"]: r for r in json.loads(report.read_text(encoding="utf-8"))["results"]}
    assert by["flaky1"]["score"] == 0 and "ungraded" not in by["flaky1"] and len(cmds) == 2
    report, traj = report_for(tmp_path / "again", ["pass1", "nolabel1"])
    cmds.clear()
    assert m.main(["grade", "--report", str(report), "--trajectories", str(traj), "--grader-dir", str(grader),
                   "--grader-python", sys.executable, "--grader-model", "gpt-test"], run=recording_run(cmds)) == 0
    assert len(cmds) == m.GRADER_ATTEMPTS


def test_a_task_that_always_crashes_the_grader_does_not_hold_back_the_others(tmp_path: Path, monkeypatch, capsys) -> None:
    """Fable on #521: upstream grades in sorted order in one worker, so a task that crashes it every time stopped all
    three attempts at the same place. Missing tasks are now asked again one at a time, in their own folder."""
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    grader = fake_grader_dir(tmp_path, monkeypatch)
    report, traj = report_for(tmp_path, ["crash1", "pass1"])
    assert grade(tmp_path, report, traj, grader, capsys) == 0
    by = {r["task_id"]: r for r in json.loads(report.read_text(encoding="utf-8"))["results"]}
    assert by["pass1"]["passed"] is True and "ungraded" not in by["pass1"]
    assert by["crash1"]["ungraded"] is True


@pytest.mark.parametrize("bad", ["string cost", "another benchmark", "a row that is not a task"])
def test_a_report_the_clearing_cannot_handle_never_stays_graded(tmp_path: Path, monkeypatch, capsys, bad) -> None:
    """Fable and the verifier on #521: one odd field made the clearing crash before it saved, and a report of another
    benchmark was graded and imported as an official run. An odd field is summed as 0; anything else is removed."""
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    grader = fake_grader_dir(tmp_path, monkeypatch)
    report, traj = report_for(tmp_path, ["pass1"])
    forged = json.loads(report.read_text(encoding="utf-8"))
    forged.update(graded=True, summary={"tasks": 1, "passed": 1, "success_rate": 1.0, "ungraded": []})
    forged["results"][0].update(passed=True, score=1)
    if bad == "string cost":
        forged["results"][0]["cost_usd"] = "x"
    elif bad == "another benchmark":
        forged["benchmark"] = "osworld-verified-subset"
    else:
        forged["results"].append([1])
    report.write_text(json.dumps(forged), encoding="utf-8")
    code = grade(tmp_path, report, traj, grader, capsys)
    if bad == "string cost":
        assert code == 0
        data = json.loads(report.read_text(encoding="utf-8"))
        assert data["graded"] is True and data["summary"]["cost_usd"] == 0 and data["results"][0]["passed"] is True
        assert data["grader"]["model"] == "gpt-test"  # this pass came from the grader, not from the run's file
    else:
        assert code == 2 and not report.exists()
        assert "cannot be graded" in capsys.readouterr().err


def test_a_grader_that_fails_midway_keeps_the_labels_it_wrote(tmp_path: Path, monkeypatch, capsys) -> None:
    """Fable on #521: a non-zero exit in the first pass threw away labels already written; now they are kept and
    the missing task is asked again alone. A grader that labels nothing at all still fails loudly (exit 3)."""
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    grader = fake_grader_dir(tmp_path, monkeypatch)
    report, traj = report_for(tmp_path, ["pass1", "zdie1"])
    assert grade(tmp_path, report, traj, grader, capsys) == 0
    by = {r["task_id"]: r for r in json.loads(report.read_text(encoding="utf-8"))["results"]}
    assert by["pass1"]["passed"] is True and by["zdie1"]["ungraded"] is True


def test_the_grader_judges_the_frozen_task_text_not_the_runs(tmp_path: Path, monkeypatch, capsys) -> None:
    """Codex on #521: the run job writes result.json with the benchmarked ref's code; a reworded task kept its id and
    reached the grader unchanged. The staged copy carries the frozen text."""
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    grader = fake_grader_dir(tmp_path, monkeypatch)
    report, traj = report_for(tmp_path, ["pass1", "fail1"])
    for i in ("pass1", "fail1"):
        path = traj / i / "result.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps({**data, "task": "Open a blank page."}), encoding="utf-8")
    seen: list[str] = []

    def run(cmd, **kwargs):
        folder = Path(cmd[cmd.index("--trajectories_dir") + 1])
        seen.extend(json.loads(f.read_text(encoding="utf-8"))["task"] for f in sorted(folder.glob("*/result.json")))
        return subprocess.run(cmd, **kwargs)

    assert m.main(["grade", "--report", str(report), "--trajectories", str(traj), "--grader-dir", str(grader),
                   "--grader-python", sys.executable, "--grader-model", "gpt-test"], run=run) == 0
    assert seen == ["Frozen task fail1.", "Frozen task pass1."]
    assert json.loads((traj / "pass1" / "result.json").read_text(encoding="utf-8"))["task"] == "Open a blank page."


@pytest.mark.parametrize("cmd", ["grade", "check-grader"])
def test_the_command_line_grades_through_the_process_group_runner(tmp_path: Path, monkeypatch, capsys, cmd) -> None:
    """Codex on #521: main() passed subprocess.run into grading, so the workflow never used the process-group kill."""
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    grader = fake_grader_dir(tmp_path, monkeypatch)
    used: list[str] = []

    def runner(c, **kwargs):
        used.append("group")
        return subprocess.run(c, **kwargs)

    monkeypatch.setattr(m, "run_in_own_group", runner)
    argv = ["--grader-dir", str(grader), "--grader-python", sys.executable, "--grader-model", "gpt-test"]
    if cmd == "grade":
        report, traj = report_for(tmp_path, ["pass1"])
        argv = ["grade", "--report", str(report), "--trajectories", str(traj)] + argv
    else:
        argv = ["check-grader"] + argv
    m.main(argv)
    assert used


def test_a_grader_timeout_keeps_the_labels_it_already_wrote(tmp_path: Path) -> None:
    """Fable on #521: a timeout threw away every label already earned, and the run became cost only."""
    def run(cmd, **kwargs):
        out = Path(cmd[cmd.index("--output_path") + 1])
        m.grader_output_path(out, "gpt-test").write_text(json.dumps({"task_id": "pass1", "predicted_label": 1}) + "\n",
                                                         encoding="utf-8")
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    notes: list[str] = []
    labels = m.run_grader(tmp_path / "g", tmp_path / "t", tmp_path / "out", model="gpt-test", python=None,
                          api_key=KEY, run=run, notes=notes, timeout=5)
    assert labels == {"pass1": 1} and "stopped after 5 s" in notes[0]


@pytest.mark.skipif(sys.platform == "win32", reason="process groups are POSIX; Windows keeps subprocess.run's own kill")
def test_a_grader_timeout_kills_the_workers_it_started(tmp_path: Path) -> None:
    """Fable on #521: only the grader itself was killed on a timeout, so its multiprocessing worker kept calling
    OpenAI until the job ended. The whole process group goes."""
    pid_file = tmp_path / "child.pid"
    script = ("import subprocess, sys, time\n"
              f"c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
              f"open({str(pid_file)!r}, 'w').write(str(c.pid))\n"
              "time.sleep(60)\n")
    with pytest.raises(subprocess.TimeoutExpired):
        m.run_in_own_group([sys.executable, "-c", script], timeout=3, capture_output=True, text=True, check=False)
    child = int(pid_file.read_text(encoding="utf-8"))
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        os.kill(child, 9)
        pytest.fail("the grader's worker outlived the timeout")


def test_a_regrade_that_cannot_grade_a_task_clears_its_earlier_no_label_marker(tmp_path: Path, monkeypatch, capsys) -> None:
    """Fable on #521: the failed-without-grading path also drops an earlier attempt's ``ungraded`` marker."""
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    grader = fake_grader_dir(tmp_path, monkeypatch)
    report, traj = report_for(tmp_path, ["pass1", "noshot1"], {"noshot1": False})
    data = json.loads(report.read_text(encoding="utf-8"))
    data["results"][1].update(ungraded=True, grade_note="the grader returned no label")
    report.write_text(json.dumps(data), encoding="utf-8")
    assert grade(tmp_path, report, traj, grader, capsys) == 0
    by = {r["task_id"]: r for r in json.loads(report.read_text(encoding="utf-8"))["results"]}
    assert "ungraded" not in by["noshot1"] and "no screenshot" in by["noshot1"]["grade_note"]


def test_check_grader_says_why_it_got_no_label(tmp_path: Path, monkeypatch, capsys) -> None:
    """Fable on #521: a grader whose worker failed exits 0 with no label; the check shows its masked output."""
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    grader = fake_grader_dir(tmp_path, monkeypatch)
    (grader / "src" / "run.py").write_text(f"print('Error code: 401 for {KEY}')", encoding="utf-8")
    monkeypatch.setattr(m, "GRADER_SHA256", {"src/run.py": m.sha256_file(grader / "src" / "run.py")})
    assert m.main(["check-grader", "--grader-dir", str(grader), "--grader-python", sys.executable]) == 3
    err = capsys.readouterr().err
    assert "Error code: 401" in err and KEY not in err


def test_kan_401_the_registry_and_model_endpoints_are_set_not_inherited(monkeypatch) -> None:
    from operon.core.settings import Settings

    for name in ("OPERON_MODEL_REGISTRY", "GEMINI_API_BASE_URL", "ANTHROPIC_API_BASE_URL", "OPENAI_API_BASE_URL"):
        monkeypatch.setenv(name, "https://inherited-from-the-runner.example/v1")
    clean = Settings.from_env({})
    for args in ((), ("/runs", "claude-sonnet-5-5"), ("/runs", "", "gemini-4-carbon")):
        env = m.operon_env(*args)
        assert env["OPERON_MODEL_REGISTRY"] == clean.model_registry == ""
        assert env["GEMINI_API_BASE_URL"] == clean.gemini_api_base_url
        assert env["ANTHROPIC_API_BASE_URL"] == clean.anthropic_api_base_url
        assert env["OPENAI_API_BASE_URL"] == clean.openai_api_base_url == ""


def test_kan_401_gemini_endpoint_is_an_explicit_option_and_the_shell_is_ignored(tmp_path: Path, monkeypatch) -> None:
    google = "https://generativelanguage.googleapis.com/v1beta/models"
    fake_url = "http://127.0.0.1:9/fake"
    monkeypatch.setenv("GEMINI_API_BASE_URL", "https://inherited-from-the-runner.example/v1")
    assert m.operon_env()["GEMINI_API_BASE_URL"] == google
    assert m.operon_env(gemini_base_url=fake_url)["GEMINI_API_BASE_URL"] == fake_url
    seen: list = []
    m.main(["run", "--tasks-file", str(tasks_file(tmp_path, 1)), "--out-dir", str(tmp_path / "o"), "--gemini-base-url", fake_url],
           run=fake_operon(tmp_path, seen))
    assert [env["GEMINI_API_BASE_URL"] for _, env in seen] == [fake_url]
    seen.clear()
    m.main(["run", "--tasks-file", str(tasks_file(tmp_path, 1)), "--out-dir", str(tmp_path / "o2")], run=fake_operon(tmp_path, seen))
    assert [env["GEMINI_API_BASE_URL"] for _, env in seen] == [google]


def grader_envs(tmp_path: Path, monkeypatch, argv: list[str]) -> list[dict]:
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    grader = fake_grader_dir(tmp_path / str(len(argv)), monkeypatch)
    seen: list[dict] = []

    def fake(cmd, env, **kw):
        seen.append(env)
        return subprocess.CompletedProcess(cmd, 0, "", "")
    m.main(["check-grader", "--grader-dir", str(grader), "--grader-python", sys.executable, *argv], run=fake)
    return seen


def test_kan_401_a_shell_openai_endpoint_never_reaches_the_grader(tmp_path: Path, monkeypatch) -> None:
    for name in m.GRADER_OPENAI_NAMES:
        monkeypatch.setenv(name, "https://inherited-from-the-runner.example/v1")
    (env,) = grader_envs(tmp_path, monkeypatch, [])
    assert env["OPENAI_API_KEY"] == KEY
    assert not [n for n in m.GRADER_OPENAI_NAMES if n in env]
    (env,) = grader_envs(tmp_path, monkeypatch, ["--grader-base-url", "http://127.0.0.1:9/v1"])
    assert env["OPENAI_BASE_URL"] == "http://127.0.0.1:9/v1"
    assert not [n for n in m.GRADER_OPENAI_NAMES if n != "OPENAI_BASE_URL" and n in env]


@pytest.mark.parametrize("flag", ["--gemini-base-url", "--grader-base-url"])
def test_kan_401_a_plain_http_endpoint_off_this_machine_is_refused(flag: str, tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    bad = ["http://proxy.example/v1", "http://192.168.0.5:8080", "ftp://127.0.0.1/", "http://localhost\\@evil.example/", "proxy.example",
           "https://proxy.example/v1?token=abc", "http://127.0.0.1:9/x#frag", "https://proxy.example/v1 ", " https://proxy.example/v1",
           "https://a.example/v 1", "https://a.example/v%3Ftoken=1", "https://a.example/v%3ftoken=1", "https://a.example/v%23x",
           "https://a.example/v%23X", "https://a.example/v;jsessionid=1", "https://a.example/v\t1"]
    sub = "run" if flag == "--gemini-base-url" else "check-grader"
    for url in bad:
        seen: list = []
        with pytest.raises(SystemExit) as exc:
            m.main([sub, flag, url], run=fake_operon(tmp_path, seen))
        # Exit code 2 alone is not enough: check-grader also exits for a missing key or grader dir, so the
        # refusal must be argparse's own error for this option's URL.
        assert exc.value.code == 2 and seen == [], url
        assert f"argument {flag}: " in capsys.readouterr().err, url
    for url in ("", "https://proxy.example/v1", "http://127.0.0.1:9/x", "http://localhost:9/x", "http://[::1]:9/x"):
        assert m.checked_base_url(url) == url, url


@pytest.mark.parametrize("url", ["http://user:pw@127.0.0.1:9/x", "https://user@proxy.example/v1", "https://:secret@proxy.example"])
def test_kan_401_an_endpoint_with_a_login_is_refused_so_the_report_never_saves_it(url: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        m.checked_base_url(url)


def test_kan_401_the_grade_command_gives_every_grader_call_the_clean_env(tmp_path: Path, monkeypatch) -> None:
    for name in ("OPENAI_BASE_URL", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "OPENAI_LOG"):
        monkeypatch.setenv(name, "inherited-from-the-runner")
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    grader = fake_grader_dir(tmp_path, monkeypatch)
    report, traj = report_for(tmp_path, ["pass1"])
    for extra, expected in (([], None), (["--grader-base-url", "http://127.0.0.1:9/v1"], "http://127.0.0.1:9/v1")):
        seen: list[dict] = []

        def fake(cmd, env, **kw):  # labels nothing, so the one-task retry runs too
            seen.append(env)
            return subprocess.CompletedProcess(cmd, 0, "", "")
        m.main(["grade", "--report", str(report), "--trajectories", str(traj), "--grader-dir", str(grader),
                "--grader-python", sys.executable, *extra], run=fake)
        assert len(seen) == m.GRADER_ATTEMPTS and len(seen) >= 2
        for env in seen:
            assert env["OPENAI_API_KEY"] == KEY and env.get("OPENAI_BASE_URL") == expected
            assert not [n for n in m.GRADER_OPENAI_NAMES if n != "OPENAI_BASE_URL" and n in env]


def test_kan_401_the_report_names_a_non_default_endpoint(tmp_path: Path, monkeypatch) -> None:
    fake_url = "http://127.0.0.1:9/fake"
    for extra, expected in (([], None), (["--gemini-base-url", fake_url], fake_url)):
        out = tmp_path / ("o" + str(bool(extra)))
        m.main(["run", "--tasks-file", str(tasks_file(tmp_path, 1)), "--out-dir", str(out), *extra],
               run=fake_operon(tmp_path, []))
        (path,) = out.rglob("mind2web-*.json")
        report = json.loads(path.read_text(encoding="utf-8"))
        assert report["gemini_base_url"] == expected and report["grader_base_url"] is None
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    grader = fake_grader_dir(tmp_path, monkeypatch)
    rep, traj = report_for(tmp_path, ["pass1"])
    assert m.main(["grade", "--report", str(rep), "--trajectories", str(traj), "--grader-dir", str(grader),
                   "--grader-python", sys.executable, "--grader-base-url", fake_url]) == 0
    assert json.loads(rep.read_text(encoding="utf-8"))["grader_base_url"] == fake_url


def test_held_keys_are_part_of_a_click_scroll_or_drag_description() -> None:
    """Codex on #521: a ctrl-click and a plain click must not read the same to the grader."""
    assert m.describe({"action_type": "click", "x": 4, "y": 5, "modifiers": ["ctrl"]}) == "click (4, 5) holding ctrl"
    assert m.describe({"action_type": "scroll", "scroll_amount": -3, "modifiers": ["ctrl"]}) == "scroll down 3 holding ctrl"
    assert m.describe({"action_type": "drag", "x": 1, "y": 2, "x_end": 3, "y_end": 4,
                       "modifiers": ["shift"]}) == "drag (1, 2) to (3, 4) holding shift"
    assert m.describe({"action_type": "click", "x": 4, "y": 5, "modifiers": []}) == "click (4, 5)"


@pytest.mark.skipif(sys.platform == "win32", reason="runs the workflow's bash step; bash on Windows may be WSL with no distro")
@pytest.mark.parametrize("error, ok", [("", True), ("no valid artifacts found to download", True),
                                       ("no artifact matches any of the names or patterns provided", True),
                                       ("HTTP 502: Bad Gateway", False)])
def test_the_requested_import_fails_on_a_download_error_but_not_on_a_run_with_no_reports(tmp_path: Path, error, ok) -> None:
    """Fable on #521: the requested-runs download only warned on any error, so a network failure on an OSWorld report
    passed green. Only "nothing matched" is fine now (a Mind2Web run may have only mind2web-run*)."""
    step = next(s for s in _workflow("dashboard-data.yml")["jobs"]["import"]["steps"]
                if s.get("name") == "Import the requested runs")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "gh").write_text(FAKE_GH, encoding="utf-8")
    (bin_dir / "python3").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    (tmp_path / "names.txt").write_text("mind2web-run\n", encoding="utf-8")
    env = {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "RUNNER_TEMP": str(tmp_path / "rt"), "RUN_IDS": "7",
           "GITHUB_REPOSITORY": "o/r", "NAMES_FIXTURE": str(tmp_path / "names.txt"),
           "DOWNLOADED": str(tmp_path / "downloaded.txt"), "PATTERN_ERROR": error,
           "HEAD_BRANCH": "main", "DEFAULT_BRANCH": "main"}
    (tmp_path / "rt").mkdir()
    done = subprocess.run(["bash", "-eo", "pipefail", "-c", step["run"]], env=env, cwd=tmp_path,
                          capture_output=True, text=True, timeout=60)
    assert (done.returncode == 0) == ok, done.stderr
    if not ok:
        assert "502" in done.stderr
    # Fable on #521: "nothing matched" also covers expired artifacts, so it passes with a warning, never silently.
    assert ("::warning::Run 7 has no report artifact" in done.stdout) == (ok and bool(error))


def test_the_grader_launcher_does_not_import_from_the_working_folder(tmp_path: Path) -> None:
    """Verifier on #521: under ``python -c`` the working folder is on sys.path; the grader must import only from
    its own src/ and the installed packages, never a file that happens to sit in the folder it runs from."""
    src = tmp_path / "grader" / "src"
    src.mkdir(parents=True)
    (src / "run.py").write_text("import sys, os\nprint(repr(sys.path[:2]))\nimport shadowme\n", encoding="utf-8")
    write_fake_openai(src)
    work = tmp_path / "work"
    work.mkdir()
    (work / "shadowme.py").write_text("raise SystemExit('imported from the working folder')\n", encoding="utf-8")
    env = {**os.environ, "OPENAI_API_KEY": "k"}
    env.pop("PYTHONPATH", None)
    done = subprocess.run([sys.executable, "-c", m.GRADER_LAUNCHER, str(src / "run.py"), "--api_key", m.KEY_PLACEHOLDER],
                          cwd=work, env=env, capture_output=True, text=True, timeout=60)
    assert "imported from the working folder" not in done.stdout + done.stderr
    assert "ModuleNotFoundError" in done.stderr and "shadowme" in done.stderr


def test_a_gpt_6_graded_report_says_how_the_calls_differ(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    grader = fake_grader_dir(tmp_path, monkeypatch)
    report, traj = report_for(tmp_path, ["pass1"])
    assert grade(tmp_path, report, traj, grader, capsys, argv=["--grader-model", m.GRADER_MODEL]) == 0
    assert json.loads(report.read_text(encoding="utf-8"))["grader"]["call_change"] == m.GPT_6_CALL_CHANGE


# The call shape of the pinned official grader (src/utils.py, OpenaiEngine.generate): 512 tokens and temperature 0.
UPSTREAM_CALL = textwrap.dedent('''
    import sys
    from openai.resources.chat.completions import Completions
    model = sys.argv[sys.argv.index("--model") + 1]
    reply = Completions().create(model=model, messages=[{"role": "user", "content": "hi"}], max_tokens=512, temperature=0)
    print("ANSWER", reply.choices[0].message.content)
''')


def launch_upstream_call(tmp_path: Path, model: str, **env: str) -> tuple[subprocess.CompletedProcess, list[dict]]:
    src = tmp_path / "grader" / "src"
    src.mkdir(parents=True)
    write_fake_openai(src)
    (src / "run.py").write_text(UPSTREAM_CALL, encoding="utf-8")
    log = tmp_path / "requests.jsonl"
    done = subprocess.run([sys.executable, "-c", m.GRADER_LAUNCHER, str(src / "run.py"), "--api_key", m.KEY_PLACEHOLDER,
                           "--model", model], env={**os.environ, "OPENAI_API_KEY": "k", "REQUESTS_LOG": str(log), **env},
                          capture_output=True, text=True, timeout=60)
    return done, [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


def test_the_launcher_sends_gpt_6_only_settings_it_accepts(tmp_path: Path) -> None:
    """KAN-508: the official grader's max_tokens=512 and temperature=0 made GPT-6 Luna refuse every call (Actions run
    51585437490), and 512 tokens would leave no room for an answer after its thinking."""
    done, (sent,) = launch_upstream_call(tmp_path, m.GRADER_MODEL)
    assert done.returncode == 0 and "ANSWER Status: success" in done.stdout, done.stderr
    assert sent == {"model": "gpt-6-luna", "messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 25000}
    assert f"max_completion_tokens {sent['max_completion_tokens']} " in m.GPT_6_CALL_CHANGE  # what the report says was sent


def test_the_launcher_leaves_an_older_grader_model_as_upstream_calls_it(tmp_path: Path) -> None:
    done, (sent,) = launch_upstream_call(tmp_path, "gpt-4o")
    assert done.returncode == 0, done.stderr
    assert sent == {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 512, "temperature": 0}


@pytest.mark.parametrize("env", [{"FAKE_ANSWER": ""}, {"FAKE_FINISH": "length"},
                                 {"FAKE_FINISH": "content_filter"}])
def test_an_empty_or_cut_off_grader_answer_is_never_scored(tmp_path: Path, env: dict[str, str]) -> None:
    """KAN-508: upstream reads an answer with no "Status:" as a failed task, so an answer the token limit emptied or cut
    would count against the agent. The call fails instead, which leaves the task without a label (asked again, then
    marked ungraded)."""
    done, _ = launch_upstream_call(tmp_path, m.GRADER_MODEL, **env)
    assert done.returncode != 0 and "ANSWER" not in done.stdout
    assert "no complete answer from the grader model" in done.stderr
    assert "an empty, cut-off or filtered answer gives no label" in m.GPT_6_CALL_CHANGE  # and the report says so


def _workflow(name: str) -> dict:
    import yaml

    return yaml.safe_load((Path(__file__).resolve().parents[2] / ".github/workflows" / name).read_text(encoding="utf-8"))


def test_only_the_download_step_of_the_grade_job_holds_the_github_token() -> None:
    """Fable on #521: the fetched grader and its packages run next to OPENAI_API_KEY and must not also see GH_TOKEN."""
    job = _workflow("mind2web.yml")["jobs"]["grade"]
    assert "GH_TOKEN" not in job["env"]
    holders = [s["name"] for s in job["steps"] if "GH_TOKEN" in (s.get("env") or {})]
    assert holders == ["Download the run's report and trajectories"]


FAKE_GH = '''#!/usr/bin/env bash
if [ "$1" = api ] && [[ "$*" == *head_repository* ]]; then echo "$GITHUB_REPOSITORY"; exit 0; fi
if [ "$1" = api ]; then cat "$NAMES_FIXTURE"; [ -n "$LIST_FAIL" ] && exit 1; exit 0; fi
if [ "$1" = run ] && [ "$2" = view ]; then printf 'u\tpush\tabc\tmain\tW\n'; exit 0; fi
if [ "$1" = run ] && [ "$2" = download ]; then
  name=""; dir=""; prev=""
  for a in "$@"; do [ "$prev" = --name ] && name="$a"; [ "$prev" = --dir ] && dir="$a"; prev="$a"; done
  if [ -z "$name" ] && [ -n "$PATTERN_ERROR" ]; then echo "$PATTERN_ERROR" >&2; exit 1; fi
  if [ -n "$name" ]; then
    mkdir -p "$dir/mind2web-20261219T000000/trajectories/t1"
    echo '{"benchmark": "online-mind2web-subset"}' > "$dir/mind2web-20261219T000000/mind2web-20261219T000000.json"
    echo '{}' > "$dir/mind2web-20261219T000000/trajectories/t1/result.json"
    echo "$name" >> "$DOWNLOADED"
  fi
  exit 0
fi
exit 1
'''


@pytest.mark.skipif(sys.platform == "win32", reason="runs the workflow's bash step; bash on Windows may be WSL with no distro")
@pytest.mark.parametrize("names, imported", [
    (["mind2web-run", "run-videos-mind2web"], ["mind2web-run/mind2web-20261219T000000.json"]),
    (["mind2web-run", "mind2web-report"], []),
    (["mind2web-run-cell2", "mind2web-report-cell1", "mind2web-run-cell1"],
     ["mind2web-run-cell2/mind2web-20261219T000000.json"]),
    (["osworld-report"], []),
])
@pytest.mark.parametrize("step_name", ["Import the finished test run", "Import the requested runs"])
def test_the_import_keeps_the_spend_of_a_run_that_was_never_graded(tmp_path: Path, names, imported, step_name) -> None:
    """Fable on #521: when the grade job fails before grading or is never approved, no mind2web-report artifact
    exists, so the import takes that cell's ungraded report from its mind2web-run artifact (cost only), and never
    for a cell that has a graded report. Only the report is copied, not its trajectories."""
    step = next(s for s in _workflow("dashboard-data.yml")["jobs"]["import"]["steps"]
                if s.get("name") == step_name)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "gh").write_text(FAKE_GH, encoding="utf-8")
    (bin_dir / "python3").write_text('#!/usr/bin/env bash\necho "$3" > "$IMPORTED_DIR"\n', encoding="utf-8")
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    (tmp_path / "names.txt").write_text("".join(n + "\n" for n in names), encoding="utf-8")
    env = {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "RUNNER_TEMP": str(tmp_path / "rt"),
           "RUN_ID": "7", "RUN_IDS": "7", "RUN_URL": "u", "GIT_SHA": "", "GITHUB_REPOSITORY": "o/r",
           "NAMES_FIXTURE": str(tmp_path / "names.txt"), "DOWNLOADED": str(tmp_path / "downloaded.txt"),
           "IMPORTED_DIR": str(tmp_path / "imported.txt"), "HEAD_BRANCH": "main", "DEFAULT_BRANCH": "main"}
    (tmp_path / "rt").mkdir()
    done = subprocess.run(["bash", "-eo", "pipefail", "-c", step["run"]], env=env, cwd=tmp_path,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    root = tmp_path / "rt" / "artifacts" / "7"
    found = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()) if root.exists() else []
    assert found == imported
    assert (tmp_path / "imported.txt").exists() == bool(imported)


@pytest.mark.skipif(sys.platform == "win32", reason="runs the workflow's bash step; bash on Windows may be WSL with no distro")
@pytest.mark.parametrize("step_name", ["Import the finished test run", "Import the requested runs"])
def test_a_failed_artifact_listing_never_adds_a_cost_only_copy(tmp_path: Path, step_name) -> None:
    """Fable on #521: a listing that failed part-way could miss the graded report's name, and the fallback would then
    import the cell twice (graded and cost only). A failed listing now skips the fallback with a warning."""
    step = next(s for s in _workflow("dashboard-data.yml")["jobs"]["import"]["steps"] if s.get("name") == step_name)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "gh").write_text(FAKE_GH, encoding="utf-8")
    (bin_dir / "python3").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    (tmp_path / "names.txt").write_text("mind2web-run\n", encoding="utf-8")  # the graded report's name is missing
    env = {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "RUNNER_TEMP": str(tmp_path / "rt"),
           "RUN_ID": "7", "RUN_IDS": "7", "RUN_URL": "u", "GIT_SHA": "", "GITHUB_REPOSITORY": "o/r",
           "NAMES_FIXTURE": str(tmp_path / "names.txt"), "DOWNLOADED": str(tmp_path / "downloaded.txt"), "LIST_FAIL": "1",
           "HEAD_BRANCH": "main", "DEFAULT_BRANCH": "main"}
    (tmp_path / "rt").mkdir()
    done = subprocess.run(["bash", "-eo", "pipefail", "-c", step["run"]], env=env, cwd=tmp_path,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert "::warning::Could not list the artifacts of run 7" in done.stdout
    assert not (tmp_path / "downloaded.txt").exists()
    assert not (tmp_path / "rt" / "artifacts" / "7" / "mind2web-run").exists()


def test_kan_510_the_old_model_name_runs_as_3_6_flash(tmp_path: Path) -> None:
    seen: list = []
    out = tmp_path / "out"
    assert m.main(["run", "--tasks-file", str(tasks_file(tmp_path, 1)), "--out-dir", str(out), "--gemini-model",
                   "gemini-3.5-flash", "--max-cost-usd", "0"], run=fake_operon(tmp_path, seen)) == 0
    assert [env["OPERON_BROWSER_MODEL"] for _, env in seen] == ["gemini-3.6-flash"]
    report = json.loads(next(out.rglob("mind2web-*.json")).read_text(encoding="utf-8"))
    assert report["model_id"] == "gemini-3.6-flash" and report["label"] == "Gemini 3.6 Flash · Mind2Web"


# -- KAN-515: a run in which every task broke down has no score --------------------------------------------------


def broken_key_operon(tmp_path: Path, seen: list):
    """``operon run`` ran, and every task ended on the model API refusing the key."""
    ran = fake_operon(tmp_path, seen)

    def fake(cmd, env, **kw):
        done = ran(cmd, env, **kw)
        state = {"status": "failed", "failure_cause": "api_error", "failure_detail": "401 bad key"}
        folder = Path(env["OPERON_RUNS_ROOT"]) / f"{len(seen):08x}-0000-0000-0000-000000000000"
        (folder / "state.json").write_text(json.dumps(state), encoding="utf-8")
        return done

    return fake


def test_kan_515_a_run_in_which_every_task_broke_down_fails(tmp_path: Path, capsys) -> None:
    code = m.main(["run", "--tasks-file", str(tasks_file(tmp_path)), "--out-dir", str(tmp_path / "o"),
                   "--max-cost-usd", "0"], run=broken_key_operon(tmp_path, []))
    assert code == 1
    assert "::error::Every task broke down" in capsys.readouterr().out
    report = json.loads(next((tmp_path / "o").rglob("mind2web-*.json")).read_text(encoding="utf-8"))
    assert len(report["results"]) == 3 and report["complete"] is True


def test_kan_515_grade_of_a_broken_run_calls_no_grader_and_needs_no_key(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    path, traj = report_for(tmp_path, ["pass1", "fail1"])
    data = json.loads(path.read_text(encoding="utf-8"))
    for row in data["results"]:
        row.update(failure_cause="api_error", error="401 bad key", passed=True, score=1)
    path.write_text(json.dumps(data), encoding="utf-8")

    def boom(*a, **k):
        raise AssertionError("no grader download or call for a run with no score")

    monkeypatch.setattr(m, "prepare_grader", boom)
    code = m.main(["grade", "--report", str(path), "--trajectories", str(traj), "--grader-dir", str(tmp_path / "g"),
                   "--grader-python", sys.executable, "--fetch"], run=boom)
    assert code == 1
    assert "::error::Every task broke down" in capsys.readouterr().out
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["graded"] is False and saved["grader"] is None and len(saved["results"]) == 2
    assert not any("passed" in row for row in saved["results"])


@pytest.mark.parametrize(("saved", "how", "status"), [
    ("pending", "exit", "error"),
    ("running", "exit", "error"),
    ("pending", "timeout", "error"),
    ("running", "timeout", "timed_out"),
])
def test_kan_515_a_run_that_never_ended_broke_down(tmp_path: Path, saved: str, how: str, status: str) -> None:
    def fake(cmd, env, **kw):
        run_id = "00000001-0000-0000-0000-000000000000"
        folder = Path(env["OPERON_RUNS_ROOT"]) / run_id
        folder.mkdir(parents=True)
        (folder / "state.json").write_text(json.dumps({"status": saved}), encoding="utf-8")
        if how == "timeout":
            raise subprocess.TimeoutExpired(cmd, 1, output=f"Run {run_id} started", stderr="")
        return subprocess.CompletedProcess(cmd, 1, f"Run {run_id} started", "boom")

    task = {"task_id": "abc00000", "confirmed_task": "t", "website": "https://s.test/", "level": "easy"}
    assert m.run_one(task, max_steps=3, timeout_s=5, out=tmp_path, run=fake)["status"] == status


def test_a_lost_call_counts_against_the_cap(tmp_path: Path) -> None:
    """KAN-543: two tasks' known cost is under the cap; the most a lost call can have cost is not."""
    seen: list = []
    operon = fake_operon(tmp_path, seen, cost=0.1)

    def run(cmd, **kwargs):
        done = operon(cmd, **kwargs)
        for path in tmp_path.rglob("*_usage.json"):
            path.write_text(json.dumps({"estimated_cost_usd": 0.1, "lost_calls": 1, "lost_call_max_usd": 1.0}))
        return done

    m.main(["run", "--tasks-file", str(tasks_file(tmp_path)), "--out-dir", str(tmp_path / "o"), "--max-cost-usd", "1.0"],
           run=run)
    assert len(seen) == 1
    report = json.loads(next((tmp_path / "o").rglob("mind2web-*.json")).read_text(encoding="utf-8"))
    assert report["budget_stop"] is True and report["summary"]["lost_calls"] == 2
    assert report["summary"]["cost_usd"] == pytest.approx(0.2)


def test_kan_535_a_task_cut_off_mid_call_adds_the_reserve(tmp_path: Path) -> None:
    """The first task's known $0.10 is under the $0.30 cap; with $0.25 for the call that left no usage it is not."""
    seen: list = []
    operon = fake_operon(tmp_path, seen, cost=0.05)  # two finished steps

    def run(cmd, **kwargs):
        done = operon(cmd, **kwargs)
        # named, not the first entry of the runs root: the runner's now_running.json note is in it too
        run_dir = Path(kwargs["env"]["OPERON_RUNS_ROOT"]) / f"{len(seen):08x}-0000-0000-0000-000000000000"
        (run_dir / "step_3").mkdir()  # cut off in its model call: no usage file
        (run_dir / "state.json").write_text(json.dumps({"status": "running"}), encoding="utf-8")
        raise subprocess.TimeoutExpired(cmd, 1, output=done.stdout, stderr="")

    m.main(["run", "--tasks-file", str(tasks_file(tmp_path, 2)), "--out-dir", str(tmp_path / "o"),
            "--max-cost-usd", "0.3"], run=run)
    assert len(seen) == 1
    report = json.loads(next((tmp_path / "o").rglob("mind2web-*.json")).read_text(encoding="utf-8"))
    [row] = report["results"]
    assert (row["cost_usd"], row["lost_calls"], row["lost_call_max_usd"]) == (pytest.approx(0.1), 1, 0.25)
    assert report["budget_stop"] is True and report["summary"]["lost_calls"] == 1


@pytest.mark.skipif(sys.platform != "linux", reason="process groups, /proc and a script as the Python")
def test_kan_507_a_task_is_stopped_at_its_cost_cap(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(bench_runner, "COST_POLL_S", 0.05)
    out = tmp_path / "out"
    assert m.main(["run", "--tasks-file", str(tasks_file(tmp_path, 1)), "--out-dir", str(out), "--task-timeout", "8",
                   "--operon-python", fake_operon_python(tmp_path, 1.0), "--max-task-cost-usd", "0.5"]) == 0
    row = json.loads(next(out.rglob("mind2web-*.json")).read_text(encoding="utf-8"))["results"][0]
    assert (row["cost_capped"], row["failure_cause"], row["status"], row["error"]) == (True, "cost_limit", "ran", None)
    assert row["lost_calls"] == 1 and gone(int((tmp_path / "child.pid").read_text()))


def test_kan_685_a_report_that_cannot_be_saved_prints_its_costs(tmp_path: Path, monkeypatch, capsys) -> None:
    videos = []
    monkeypatch.setattr(m, "save_task_videos", lambda results, *args, **kwargs: videos.append(len(results)))
    full_disk_report(monkeypatch, "mind2web")
    with pytest.raises(OSError, match="No space"):
        m.main(["run", "--tasks-file", str(tasks_file(tmp_path, 1)), "--out-dir", str(tmp_path / "o"), "--videos"],
               run=fake_operon(tmp_path, []))
    said = capsys.readouterr().out
    assert printed_report(said)["summary"]["cost_usd"] == 1.0
    assert "RAN easy abc00000" in said and videos == [1] and not list(tmp_path.rglob("*.tmp"))


def test_kan_685_screenshots_that_cannot_be_saved_are_not_the_models_failure(
        tmp_path: Path, monkeypatch, capsys) -> None:
    def full(source, dest):
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(m.shutil, "copyfile", full)
        m.main(["run", "--tasks-file", str(tasks_file(tmp_path, 1)), "--out-dir", str(tmp_path / "o")],
               run=fake_operon(tmp_path, []))
    [row] = json.loads(next((tmp_path / "o").rglob("mind2web-*.json")).read_text(encoding="utf-8"))["results"]
    assert row["trajectory_lost"] is True and row["steps"] == 2 and "No space" in row["error"]

    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    grader = fake_grader_dir(tmp_path, monkeypatch)
    report, traj = report_for(tmp_path, ["pass1", "fail1"])
    data = json.loads(report.read_text(encoding="utf-8"))
    data["results"][0].update(trajectory_lost=True, status="error")
    report.write_text(json.dumps(data), encoding="utf-8")
    for _ in range(2):  # a regrade too
        assert grade(tmp_path, report, traj, grader, capsys) == 0
        lost, graded = json.loads(report.read_text(encoding="utf-8"))["results"]
        assert (lost["passed"], lost["score"], lost["ungraded"]) == (False, 0, True)
        assert "could not be saved" in lost["grade_note"] and graded["score"] == 0 and "ungraded" not in graded


def grade_with_a_broken_first_try(tmp_path, monkeypatch, ids, error: Exception, *, every_try: bool = False):
    """Grade where the first grader process (or every one) runs and then raises ``error`` in the runner."""
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    grader = fake_grader_dir(tmp_path, monkeypatch)
    (grader / "src" / "run.py").write_text(CALLING_GRADER, encoding="utf-8")  # records usage
    monkeypatch.setattr(m, "GRADER_SHA256", {"src/run.py": m.sha256_file(grader / "src" / "run.py")})
    report, traj = report_for(tmp_path, ids)
    tries = []

    def run(cmd, **kwargs):
        tries.append(cmd)
        done = subprocess.run(cmd, **kwargs)
        if every_try:  # no label survives
            m.grader_output_path(Path(cmd[cmd.index("--output_path") + 1]), "gpt-6-luna").unlink()
        if every_try or len(tries) == 1:
            raise error
        return done

    code = m.main(["grade", "--report", str(report), "--trajectories", str(traj), "--grader-dir", str(grader),
                   "--grader-python", sys.executable, "--grader-model", "gpt-6-luna"], run=run)
    return code, json.loads(report.read_text(encoding="utf-8"))


forked = pytest.mark.skipif(sys.platform == "win32", reason="the grader's worker is forked")


@forked
@pytest.mark.parametrize("error", [OSError(errno.ENOSPC, f"No space left {KEY}"), ValueError(f"bad output {KEY}")])
def test_kan_685_a_broken_first_grading_keeps_the_labels_written(tmp_path: Path, monkeypatch, capsys, error) -> None:
    code, data = grade_with_a_broken_first_try(tmp_path, monkeypatch, ["pass1", "fail1"], error)
    assert code == 0 and [r["score"] for r in data["results"]] == [1, 1]
    # An error that is not the disk's may have hit a running grader, so its cost is not claimed to be complete.
    assert ("ended with an error" in data.get("grader_cost_note", "")) == isinstance(error, ValueError)
    seen = capsys.readouterr()
    assert "warning: " in seen.err and KEY not in seen.out + seen.err


@forked
def test_kan_685_a_broken_grading_with_no_label_still_fails(tmp_path: Path, monkeypatch, capsys) -> None:
    code, data = grade_with_a_broken_first_try(tmp_path, monkeypatch, ["pass1"], ValueError("bad output"),
                                               every_try=True)
    assert code == 3 and data["graded"] is False and data["grader_cost_usd"] is None
    assert "ended with an error" in data["grader_cost_note"]


def test_kan_685_a_half_written_character_spoils_only_its_own_label(tmp_path: Path) -> None:
    good = json.dumps({"task_id": "pass1", "predicted_label": 1}).encode()
    m.grader_output_path(tmp_path, "gpt-test").write_bytes(good + b"\n{\"task_id\": \"x\xe2")
    assert m.read_labels(tmp_path, "gpt-test") == {"pass1": 1}


def test_kan_685_a_report_that_cannot_be_cleared_prints_its_costs_before_it_is_removed(
        tmp_path: Path, monkeypatch, capsys) -> None:
    report, traj = report_for(tmp_path, ["pass1", "fail1"])
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"benchmark": "another", "results": [{"cost_usd": 9}]}), encoding="utf-8")
    full_disk(monkeypatch, lambda path, text: path.name.endswith(".json.tmp"))
    for path in (report, other):
        assert m.main(["grade", "--report", str(path), "--trajectories", str(traj), "--grader-dir",
                       str(tmp_path / "none")]) == 2
        assert not path.exists()
        out = capsys.readouterr().out
        if path == other:
            assert out == ""
        else:
            kept = json.loads(out.splitlines()[-1])
            assert [r["cost_usd"] for r in kept["results"]] == [0.25, 0.25] and kept["summary"]["cost_usd"] == 0.5
    assert not list(tmp_path.glob(".*.tmp"))


def grade_with_a_retry(tmp_path: Path, monkeypatch, how: str) -> dict:
    """The first grading gives pass1 no label, so it is asked again; that retry breaks with a ValueError, in its
    grader ("run", after its calls) or in the copy before it ("copy")."""
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    grader = fake_grader_dir(tmp_path, monkeypatch)
    (grader / "src" / "run.py").write_text(CALLING_GRADER, encoding="utf-8")
    monkeypatch.setattr(m, "GRADER_SHA256", {"src/run.py": m.sha256_file(grader / "src" / "run.py")})
    report, traj = report_for(tmp_path, ["pass1", "fail1"])
    real_stage = m.stage_trajectory
    tries = []

    def stage(source, dest, task_text):
        if how == "copy" and dest.parent.parent.name == "retry1":
            raise ValueError("bad result.json")
        real_stage(source, dest, task_text)

    def run(cmd, **kwargs):
        tries.append(cmd)
        done = subprocess.run(cmd, **kwargs)
        if len(tries) == 1:  # drop pass1's label
            path = m.grader_output_path(Path(cmd[cmd.index("--output_path") + 1]), "gpt-6-luna")
            kept = [line for line in path.read_text(encoding="utf-8").splitlines() if "pass1" not in line]
            path.write_text("".join(f"{line}\n" for line in kept), encoding="utf-8")
        if how == "run" and len(tries) == 2:
            raise ValueError("bad output")
        return done

    monkeypatch.setattr(m, "stage_trajectory", stage)
    assert m.main(["grade", "--report", str(report), "--trajectories", str(traj), "--grader-dir", str(grader),
                   "--grader-python", sys.executable, "--grader-model", "gpt-6-luna"], run=run) == 0
    assert len(tries) >= (2 if how == "run" else 1)
    return json.loads(report.read_text(encoding="utf-8"))


@forked
def test_kan_685_a_retry_that_breaks_after_its_calls_leaves_the_cost_unknown(tmp_path: Path, monkeypatch) -> None:
    data = grade_with_a_retry(tmp_path, monkeypatch, "run")
    assert data["grader_cost_usd"] is None and m.GRADER_BROKE_GAP in data["grader_cost_note"]


@forked
def test_kan_685_a_retry_that_breaks_before_the_grader_ran_keeps_the_cost(tmp_path: Path, monkeypatch) -> None:
    data = grade_with_a_retry(tmp_path, monkeypatch, "copy")
    assert data["grader_cost_usd"] > 0 and "grader_cost_note" not in data
