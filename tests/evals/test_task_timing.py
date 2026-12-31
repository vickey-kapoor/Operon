"""KAN-544: each task row says when it ran, how long each phase took, how the model calls went and where it broke. All
data is made up and nothing calls a model."""

from __future__ import annotations

import json
import re
import subprocess
import time
import types
from pathlib import Path

import httpx

from evals import bench_runner as br
from evals import (
    live_bench,
    mind2web,
    osworld,
    osworld_v2,
    sanity,
    stopped_cost,
)
from evals.dashboard import prepare, to_rows
from tests.evals.test_dashboard import _osworld_v2_report, _report
from tests.evals.test_mind2web import fake_operon as mind2web_operon
from tests.evals.test_mind2web import tasks_file as mind2web_tasks
from tests.evals.test_webarena import FakeRun, FakeSite, run_main
from tests.evals.test_webgames import _run_cli, fake_operon

STAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")
KEYS = {"started_at", "finished_at", "setup_s", "operon_s", "grade_s", "model_calls", "model_call_s", "retries",
        "timeouts", "rate_limits", "wait_s", "error_at", "error_step", "error_after_s"}
NO_ERROR = (None, None, None)


def _call(outcome: str = "ok", attempt: int = 1, seconds: float = 2.0, wait_s: float = 0.0) -> str:
    return json.dumps({"at": "2026-12-27T10:00:00Z", "step": 1, "provider": "p", "model": "m", "attempt": attempt,
                       "seconds": seconds, "outcome": outcome, "status": None, "wait_s": wait_s})


CALLS = [_call("timeout", seconds=30, wait_s=1.5), _call("rate_limit", 2, 1, 4), "{broken", "", "[1]", _call("ok", 3, 2.5)]
COUNTS = {"model_calls": 3, "model_call_s": 33.5, "retries": 2, "timeouts": 1, "rate_limits": 1, "wait_s": 5.5}


def _run_dir(root: Path, run_id: str, steps: int = 2, calls: list[str] | None = CALLS) -> Path:
    run = root / run_id
    for n in range(1, steps + 1):
        (run / f"step_{n}").mkdir(parents=True, exist_ok=True)
    run.mkdir(parents=True, exist_ok=True)
    if calls is not None:
        (run / "model_calls.jsonl").write_text("\n".join(calls) + "\n", encoding="utf-8")
    return run


def _errors(timing: dict) -> tuple:
    return timing["error_at"], timing["error_step"], timing["error_after_s"]


def test_timing_counts_the_model_calls_and_skips_broken_lines(tmp_path: Path) -> None:
    _run_dir(tmp_path, "a", steps=11)
    now = time.time()
    timing = br.task_timing(tmp_path, ["a", None], started=now - 90, finished=now, operon_s=80.04, error_at=now)
    assert set(timing) == KEYS and {k: timing[k] for k in COUNTS} == COUNTS
    assert STAMP.fullmatch(timing["started_at"]) and STAMP.fullmatch(timing["finished_at"])
    assert timing["operon_s"] == 80.0 and timing["setup_s"] is None and timing["grade_s"] is None
    assert timing["error_step"] == 11 and timing["error_after_s"] == 90.0 and timing["error_at"] == timing["finished_at"]


def test_a_run_with_no_call_file_has_unknown_counts_not_zero(tmp_path: Path) -> None:
    _run_dir(tmp_path, "a", calls=None)
    for root, ids in ((tmp_path, ["a"]), (None, []), (tmp_path, ["missing"])):
        timing = br.task_timing(root, ids, started=time.time())
        assert [timing[k] for k in COUNTS] == [None] * len(COUNTS) and _errors(timing) == NO_ERROR


def test_cleaning_keeps_only_numbers_times_and_known_keys() -> None:
    dirty = {"started_at": "2026-12-27T10:00:00Z", "finished_at": "secret text", "operon_s": 3.25, "setup_s": "1",
             "model_calls": 2, "error_step": True, "prompt": "secret text", "wait_s": float("nan")}
    clean = br.clean_timing(dirty)
    assert set(clean) == KEYS and "secret" not in json.dumps(clean)
    assert (clean["started_at"], clean["model_calls"], clean["operon_s"]) == ("2026-12-27T10:00:00Z", 2, 3.2)
    assert clean["setup_s"] is None and clean["error_step"] is None and clean["wait_s"] is None
    assert br.clean_timing(clean) == clean and br.clean_timing("x") is None


def test_the_task_log_says_when_the_task_started_without_changing_how_it_is_read(tmp_path: Path) -> None:
    path = br.write_task_log(str(tmp_path), "t", "operon exit 1", "", "", started=0.0)
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    assert lines[0] == "operon exit 1" and "1970-01-01T00:00:00Z" in lines[1]
    assert sanity.log_ending(Path(path)) == ("operon exit 1", "")


def _osworld(tmp_path: Path, monkeypatch, *, timeout: bool) -> dict:
    runs = tmp_path / "runs"

    def operon(cmd, **_):
        _run_dir(runs, "abc12345")
        if timeout:
            raise subprocess.TimeoutExpired(cmd, 5, output="")
        return subprocess.CompletedProcess(cmd, 0, "Run abc12345 started", "")

    monkeypatch.setattr(br, "wait_for_desktop", lambda *a, **k: True)
    monkeypatch.setattr(br, "find_run_since", lambda *a, **k: "abc12345")
    env = types.SimpleNamespace(reset=lambda task_config: {}, evaluate=lambda: 1.0)
    return br.run_one(osworld.SPEC, env, {"domain": "d", "id": "i", "instruction": "x"}, {}, url=lambda: "u",
                      task_env=lambda url: {}, max_steps=1, timeout_s=5, python=None, runs_root=str(runs), settle_s=0,
                      logs_dir=None, run=operon, needs_state=False)


def test_an_osworld_task_has_its_phase_times(tmp_path: Path, monkeypatch) -> None:
    timing = _osworld(tmp_path, monkeypatch, timeout=False)["timing"]
    assert all(timing[k] is not None for k in ("started_at", "finished_at", "setup_s", "operon_s", "grade_s"))
    assert {k: timing[k] for k in COUNTS} == COUNTS and _errors(timing) == NO_ERROR


def test_a_timed_out_task_says_when_and_at_which_step(tmp_path: Path, monkeypatch) -> None:
    timing = _osworld(tmp_path, monkeypatch, timeout=True)["timing"]
    assert STAMP.fullmatch(timing["error_at"]) and timing["error_step"] == 2 and timing["error_after_s"] >= 0


def _suite(tmp_path: Path, run_task) -> dict:
    spec = types.SimpleNamespace(prog="osworld", benchmark=osworld.SPEC.benchmark, title="t", hybrid=False, client_password="",
                                 planning=False, exact_task=False)
    args = types.SimpleNamespace(out=str(tmp_path / "out"), done_check="off", model="", gemini_model="",
                                 max_cost_usd=0)
    try:
        br.run_suite(spec, args, [{"domain": "d", "id": "0"}], suite_size=1, model_id=None, env_factory=object,
                     run_task=run_task)
    except KeyboardInterrupt:
        pass
    (path,) = (tmp_path / "out").glob("osworld-*.json")
    return json.loads(path.read_text(encoding="utf-8"))


def test_a_setup_error_and_a_stopped_task_still_have_timing(tmp_path: Path) -> None:
    def broken(env, task, **_):
        raise RuntimeError("no desktop")

    report = _suite(tmp_path / "a", broken)
    assert STAMP.fullmatch(report["finished_at"])
    timing = report["results"][0]["timing"]
    assert timing["error_at"] and timing["model_calls"] is None and timing["operon_s"] is None

    def stopped(env, task, *, runs_root, logs_dir):
        _run_dir(Path(runs_root), "abc12345", steps=3)
        raise KeyboardInterrupt

    report = _suite(tmp_path / "b", stopped)
    assert STAMP.fullmatch(report["finished_at"]) and report["complete"] is False
    timing = report["results"][0]["timing"]
    assert timing["error_step"] == 3 and timing["model_calls"] == 3 and timing["setup_s"] is None


def test_the_cost_step_of_a_killed_run_adds_timing_and_the_finish_time(tmp_path: Path) -> None:
    out = tmp_path / "out"
    runs = out / "osworld-runs"
    _run_dir(runs, "abc12345")
    report = {"started_at": "20261227T100000Z", "results": [], "summary": {}, "finished_at": None, "complete": False}
    (out / "osworld-1.json").write_text(json.dumps(report), encoding="utf-8")
    started = time.time() - 120
    (runs / br.STOPPED_NOTE).write_text(json.dumps({"report": "osworld-1.json", "rows": 0, "before": [],
                                                    "started": started, "row": {"id": "0"}}), encoding="utf-8")
    assert stopped_cost.main(["--bench-dir", str(tmp_path)]) == 0
    saved = json.loads((out / "osworld-1.json").read_text(encoding="utf-8"))
    timing = saved["results"][0]["timing"]
    assert STAMP.fullmatch(saved["finished_at"]) and timing["started_at"] == br.utc_text(started)
    assert timing["error_after_s"] >= 120 and timing["error_step"] == 2


def test_a_mind2web_task_has_timing(tmp_path: Path) -> None:
    out = tmp_path / "o"
    mind2web.main(["run", "--tasks-file", str(mind2web_tasks(tmp_path, 1)), "--out-dir", str(out), "--max-cost-usd", "0"],
                  run=mind2web_operon(tmp_path, []))
    report = json.loads(next(out.rglob("mind2web-*.json")).read_text(encoding="utf-8"))
    timing = report["results"][0]["timing"]
    assert STAMP.fullmatch(report["finished_at"]) and timing["operon_s"] is not None
    assert timing["setup_s"] is None and timing["grade_s"] is None and _errors(timing) == NO_ERROR


def test_webarena_rows_have_timing(tmp_path: Path, private_tmp: Path) -> None:
    _, report, _ = run_main(tmp_path, FakeRun())
    timing = report["results"][0]["timing"]
    assert all(timing[k] is not None for k in ("setup_s", "operon_s", "grade_s")) and _errors(timing) == NO_ERROR
    assert STAMP.fullmatch(report["finished_at"])
    _, report, _ = run_main(tmp_path / "site", FakeRun(), FakeSite(errors=["not ready"]))
    timing = report["results"][0]["timing"]
    assert timing["setup_s"] is not None and timing["operon_s"] is None and timing["error_at"]


def test_a_webgames_task_has_timing(site_dir: Path, tasks_file: Path, tmp_path: Path) -> None:
    report = _run_cli(site_dir, tasks_file, tmp_path / "out", fake_operon(["x"]), "--only", "one")
    timing = report["results"][0]["timing"]
    assert STAMP.fullmatch(report["finished_at"]) and timing["operon_s"] is not None and timing["grade_s"] is None


def test_the_public_osworld_2_row_keeps_only_cleaned_timing() -> None:
    timing = br.task_timing(None, [], started=time.time())
    row = osworld_v2.public_row({"id": "001", "status": "passed", "score": 1.0,
                                 "timing": {**timing, "note": "task text"}}, ["001"])
    assert row["timing"] == timing and osworld_v2.public_row(row, ["001"]) == row
    args = osworld_v2.build_parser().parse_args([])
    report = osworld_v2.public_report({}, [row], args, planned=1, suite_size=1, complete=True,
                                      started_at="20261227T100000Z", finished_at="2026-12-27T11:00:00Z")
    assert report["finished_at"] == "2026-12-27T11:00:00Z"


def test_an_unfinished_osworld_2_task_has_its_start_and_calls(tmp_path: Path) -> None:
    runs = tmp_path / "raw" / f"{osworld_v2.SPEC.prog}-runs"
    _run_dir(runs / "001", "abc12345")
    (runs / br.STOPPED_NOTE).write_text(json.dumps({"started": 0.0, "row": {"id": "001"}}), encoding="utf-8")
    (row,) = osworld_v2.unfinished_rows(tmp_path, ["001"], [], ended=60.0)
    assert row["timing"]["started_at"] == "1970-01-01T00:00:00Z" and row["timing"]["error_after_s"] == 60.0
    assert row["timing"]["model_calls"] == 3 and row["timing"]["error_step"] == 2
    (row,) = osworld_v2.unfinished_rows(tmp_path, ["001"], [])  # still running: nothing has ended
    assert row["timing"]["finished_at"] is None and row["timing"]["error_at"] is None
    assert row["timing"]["error_step"] is None


def test_the_dashboard_import_keeps_cleaned_timing() -> None:
    timing = br.task_timing(None, [], started=0.0, finished=5.0, operon_s=4)
    plain = _report()
    plain["results"][0]["timing"] = {**timing, "note": "task text"}
    plain["results"][1]["timing"] = "task text"
    _, tasks = to_rows(prepare(plain, {}))
    assert tasks[0]["result"]["timing"] == timing and "timing" not in tasks[1]["result"]

    v2 = _osworld_v2_report()
    v2["results"][0]["timing"] = timing
    _, tasks = to_rows(prepare(v2, {}))  # the second public_row pass
    assert tasks[0]["result"]["timing"] == timing
    _, again = to_rows(prepare(prepare(v2, {}), {}))  # importing an already prepared report
    assert again[0]["result"]["timing"] == timing


async def test_a_live_bench_task_has_timing(tmp_path: Path, monkeypatch) -> None:
    _run_dir(tmp_path, "run-1")
    monkeypatch.setattr(live_bench, "runs_dir", lambda: tmp_path)

    async def no_sleep(_s: float) -> None:
        return None

    monkeypatch.setattr(live_bench.asyncio, "sleep", no_sleep)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/run-task":
            return httpx.Response(202, json={"run_id": "run-1", "status": "running"})
        return httpx.Response(200, json={"status": "failed", "step_count": 2})

    async def judge(task, screenshot):
        raise AssertionError("no screenshot to judge")

    async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        result = await live_bench.run_task(client, live_bench.TASKS[0], judge, timeout_s=60, approve_pauses=0)
    assert result.timing["model_calls"] == 3 and result.timing["operon_s"] is not None
    interrupted = live_bench.interrupted_result({"task": live_bench.TASKS[0], "attempt": 1, "run_id": "run-1",
                                                 "started": time.monotonic(), "wall": time.time()})
    assert interrupted.timing["error_step"] == 2


# Operon can end by itself and save a failure that is not the model's (the API gave up after its retries): no runner
# code raises, so the error fields come from the saved state.
API_DIED = {"status": "failed", "failure_cause": "api_error", "failure_detail": "GeminiError: HTTP 503"}
MODELS_OWN = [{"status": "failed", "failure_cause": "max_steps"}, {"status": "succeeded"},
              {"status": "failed", "failure_cause": "api_error", "failure_detail": "candidate parts were missing"}]


def _osworld_state(tmp_path: Path, monkeypatch, state: dict, score: float = 0.0) -> dict:
    runs = tmp_path / "runs"

    def operon(cmd, **_):
        (_run_dir(runs, "abc12345") / "state.json").write_text(json.dumps(state), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "Run abc12345 started", "")

    monkeypatch.setattr(br, "wait_for_desktop", lambda *a, **k: True)
    env = types.SimpleNamespace(reset=lambda task_config: {}, evaluate=lambda: score)
    return br.run_one(osworld.SPEC, env, {"domain": "d", "id": "i", "instruction": "x"}, {}, url=lambda: "u",
                      task_env=lambda url: {}, max_steps=1, timeout_s=5, python=None, runs_root=str(runs), settle_s=0,
                      logs_dir=None, run=operon)


def _broke(timing: dict) -> bool:
    if _errors(timing) == NO_ERROR:
        return False
    assert STAMP.fullmatch(timing["error_at"]) and timing["error_step"] and timing["error_after_s"] >= 0
    return True


def test_an_osworld_run_that_saved_an_api_failure_has_the_error_fields(tmp_path: Path, monkeypatch) -> None:
    assert _broke(_osworld_state(tmp_path / "api", monkeypatch, API_DIED)["timing"])
    for n, state in enumerate(MODELS_OWN):
        assert not _broke(_osworld_state(tmp_path / str(n), monkeypatch, state)["timing"])
    assert not _broke(_osworld_state(tmp_path / "passed", monkeypatch, API_DIED, score=1.0)["timing"])


def test_an_osworld_2_task_whose_run_saved_an_api_failure_has_the_error_fields(tmp_path: Path, monkeypatch) -> None:
    def capped_run(task_runs, *_a):
        def run(cmd, **_):
            (_run_dir(task_runs, "abc12345") / "state.json").write_text(json.dumps(API_DIED), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, "Run abc12345 started", "")
        return run

    monkeypatch.setattr(osworld_v2, "capped_run", capped_run)
    monkeypatch.setattr(br, "wait_for_desktop", lambda *a, **k: True)
    env = types.SimpleNamespace(reset=lambda task_config: {}, evaluate=lambda: 0.0, vm_ip="x", server_port=1)
    cfg = {"setup_timeout": 30, "tasks_dir": "t", "max_task_cost_usd": 1.0, "cost_poll_s": 1, "demo_recording": "",
           "operon_python": "python", "model": "", "done_check": "off", "gemini_model": "", "max_steps": 1,
           "task_timeout": 5, "settle_s": 0}
    row = osworld_v2.run_task(env, {"domain": "d", "id": "001"}, cfg, {}, lambda path: {"instruction": "x"},
                              runs_root=str(tmp_path / "runs"), logs_dir=str(tmp_path / "logs"))
    assert _broke(osworld_v2.public_row(row, ["001"])["timing"])


def test_a_mind2web_run_that_saved_an_api_failure_has_the_error_fields(tmp_path: Path) -> None:
    operon = mind2web_operon(tmp_path, [])

    def run(cmd, env, **kw):
        done = operon(cmd, env, **kw)
        (next(Path(env["OPERON_RUNS_ROOT"]).iterdir()) / "state.json").write_text(json.dumps(API_DIED), encoding="utf-8")
        return done

    out = tmp_path / "o"
    mind2web.main(["run", "--tasks-file", str(mind2web_tasks(tmp_path, 1)), "--out-dir", str(out), "--max-cost-usd", "0"],
                  run=run)
    report = json.loads(next(out.rglob("mind2web-*.json")).read_text(encoding="utf-8"))
    assert _broke(report["results"][0]["timing"])


def test_a_webarena_run_that_saved_an_api_failure_has_the_error_fields(tmp_path: Path, private_tmp: Path) -> None:
    _, report, _ = run_main(tmp_path, FakeRun(state=API_DIED))
    assert _broke(report["results"][0]["timing"])


def test_a_webgames_run_that_saved_an_api_failure_has_the_error_fields(site_dir: Path, tasks_file: Path,
                                                                       tmp_path: Path) -> None:
    run = fake_operon(["x"], status="failed", cause="api_error", detail=API_DIED["failure_detail"])
    report = _run_cli(site_dir, tasks_file, tmp_path / "out", run, "--only", "one", code=1)
    assert _broke(report["results"][0]["timing"])


async def test_a_live_bench_run_that_saved_an_api_failure_has_the_error_fields(tmp_path: Path, monkeypatch) -> None:
    (_run_dir(tmp_path, "run-1") / "state.json").write_text(json.dumps(API_DIED), encoding="utf-8")
    (tmp_path / "run-1" / "step_1" / "before.png").write_bytes(b"png")  # a screen to judge, so grading works
    monkeypatch.setattr(live_bench, "runs_dir", lambda: tmp_path)

    async def no_sleep(_s: float) -> None:
        return None

    monkeypatch.setattr(live_bench.asyncio, "sleep", no_sleep)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/run-task":
            return httpx.Response(202, json={"run_id": "run-1", "status": "running"})
        return httpx.Response(200, json={"status": "failed", "step_count": 2})

    async def judge(task, screenshot):
        return live_bench.Verdict(False, "not there")

    async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
        result = await live_bench.run_task(client, live_bench.TASKS[0], judge, timeout_s=60, approve_pauses=0)
    assert _broke(result.timing)


def test_a_step_folder_with_a_digit_that_is_no_number_is_ignored(tmp_path: Path) -> None:
    (_run_dir(tmp_path, "a") / "step_\u00b2").mkdir()
    assert br.last_step(tmp_path, ["a"]) == 2


def test_broken_run_files_never_cost_a_task_its_row_or_price(tmp_path: Path, monkeypatch) -> None:
    runs = tmp_path / "runs"

    def operon(cmd, **_):
        step = _run_dir(runs, "abc12345", calls=["[" * 100_000, _call()]) / "step_1"
        (step / "a_usage.json").write_text(json.dumps({"estimated_cost_usd": 0.25}), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "Run abc12345 started", "")

    monkeypatch.setattr(br, "wait_for_desktop", lambda *a, **k: True)
    env = types.SimpleNamespace(reset=lambda task_config: {}, evaluate=lambda: 0.0)
    row = br.run_one(osworld.SPEC, env, {"domain": "d", "id": "i", "instruction": "x"}, {}, url=lambda: "u",
                     task_env=lambda url: {}, max_steps=1, timeout_s=5, python=None, runs_root=str(runs), settle_s=0,
                     logs_dir=None, run=operon, needs_state=False)
    assert row["cost_usd"] == 0.25 and row["timing"]["model_calls"] == 1


def test_the_timing_helpers_give_unknown_instead_of_raising(tmp_path: Path, monkeypatch) -> None:
    def broken(*_a, **_k):
        raise RuntimeError("a timing bug")

    timing = br.task_timing(None, [], started=1e300)  # no calendar holds it
    assert set(timing) == KEYS and set(timing.values()) == {None}
    monkeypatch.setattr(br, "not_the_models_cause", broken)
    assert br.run_error_at(None, 5.0, "a", tmp_path) is None
    monkeypatch.setattr(br, "_amount", broken)
    _run_dir(tmp_path, "a")
    assert set(br.call_counts(tmp_path, ["a"]).values()) == {None}
