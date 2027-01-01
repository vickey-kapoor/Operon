"""evals/stopped_cost.py (KAN-543): a killed run keeps the cost of the task it was on. Offline, no model call."""

from __future__ import annotations

import errno
import json
import os
import signal
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest
import yaml

from evals import bench_runner as br
from evals import mind2web, stopped_cost, vpi_bench, webarena, webgames
from evals.dashboard import prepare

ROOT = Path(__file__).resolve().parents[2]

# A real run_suite whose second task saves one model call and then never ends, so the test can kill it there.
CHILD = """
import json, sys, time, types
from pathlib import Path
from evals import bench_runner as br

out = Path(sys.argv[1])
spec = types.SimpleNamespace(prog="osworld", benchmark="osworld-verified-subset", title="OSWorld", hybrid=False, client_password="",
                             planning=False, exact_task=False)
args = types.SimpleNamespace(done_check="off", out=str(out), max_cost_usd=0, model="", gemini_model="")

def run_task(env, task, *, runs_root, logs_dir):
    run_id = "abc1234" + task["id"]
    step = Path(runs_root) / run_id / "step_1"
    step.mkdir(parents=True)
    (step / "computer_use_usage.json").write_text(json.dumps({"estimated_cost_usd": 0.25, "model": "m"}))
    if task["id"] == "2":
        (out / "ready").write_text("")
        time.sleep(120)
    return {**br.error_result(task, "ok", "", run_id=run_id), "status": "passed", "passed": True, "cost_usd": 0.25}

br.run_suite(spec, args, [{"domain": "d", "id": "1"}, {"domain": "d", "id": "2"}], suite_size=2, model_id=None,
             env_factory=object, run_task=run_task)
"""


def _add(bench: Path) -> subprocess.CompletedProcess:
    # -S: no site-packages, so it must run on the standard library alone, without Operon.
    return subprocess.run([sys.executable, "-S", "-m", "evals.stopped_cost", "--bench-dir", str(bench)], cwd=ROOT,
                          env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True, timeout=60,
                          check=False)


def _report(bench: Path) -> dict:
    [path] = bench.glob("osworld-*.json")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.skipif(sys.platform == "win32", reason="SIGKILL")
def test_a_run_killed_in_the_middle_of_a_task_still_has_that_tasks_cost(tmp_path: Path) -> None:
    bench = tmp_path / "bench"
    bench.mkdir()
    child = subprocess.Popen([sys.executable, "-c", CHILD, str(bench)], cwd=ROOT,
                             env={**os.environ, "PYTHONPATH": str(ROOT)})
    try:
        deadline = time.monotonic() + 60
        while not (bench / "ready").exists():
            assert child.poll() is None and time.monotonic() < deadline
            time.sleep(0.05)
        child.send_signal(signal.SIGKILL)
        child.wait(30)
    finally:
        child.kill()
    assert len(_report(bench)["results"]) == 1  # the kill left no row for the second task

    done = _add(bench)

    assert done.returncode == 0, done.stderr
    report = _report(bench)
    finished, cut = report["results"]
    assert (cut["id"], cut["domain"], cut["run_id"], cut["error"]) == ("2", "d", "abc12342", "stopped")
    assert cut["cut_off"] and cut["cost_usd"] == 0.25 and cut["steps"] == 1 and cut["usage"]["calls"] == 1
    assert report["summary"] == br.summarize([finished, cut]) and report["summary"]["cost_usd"] == 0.5
    assert report["complete"] is False and "m" in report["prices"]
    assert _add(bench).returncode == 0 and _report(bench) == report  # a second time adds nothing


def _suite(out: Path, run_task) -> None:
    spec = types.SimpleNamespace(prog="osworld", benchmark="osworld-verified-subset", title="OSWorld", hybrid=False, client_password="",
                                 planning=False, exact_task=False)
    args = types.SimpleNamespace(done_check="off", out=str(out), max_cost_usd=0, model="", gemini_model="")
    br.run_suite(spec, args, [{"domain": "d", "id": "1"}], suite_size=1, model_id=None, env_factory=object,
                 run_task=run_task)


def _spend(runs_root: str | Path, run_id: str = "abc12345") -> None:
    step = Path(runs_root) / run_id / "step_1"
    step.mkdir(parents=True)
    (step / "computer_use_usage.json").write_text('{"estimated_cost_usd": 0.25}', encoding="utf-8")


@pytest.mark.parametrize("end", ["finished", "ctrl_c"])
def test_a_run_whose_task_has_its_row_is_left_as_it_is(tmp_path: Path, end: str, capsys) -> None:
    def run_task(env, task, *, runs_root, logs_dir):
        assert _report(tmp_path)["results"] == [] and _report(tmp_path)["complete"] is False  # saved before the task
        _spend(runs_root)
        if end == "ctrl_c":
            raise KeyboardInterrupt
        return {**br.error_result(task, "ok", "", run_id="abc12345"), "cost_usd": 0.25}

    if end == "ctrl_c":
        with pytest.raises(KeyboardInterrupt):
            _suite(tmp_path, run_task)
    else:
        _suite(tmp_path, run_task)
    before = _report(tmp_path)
    capsys.readouterr()
    assert stopped_cost.main(["--bench-dir", str(tmp_path)]) == 0
    assert _report(tmp_path) == before and capsys.readouterr().out == ""


def test_an_earlier_runs_report_beside_it_is_not_touched(tmp_path: Path) -> None:
    earlier = tmp_path / "osworld-20260101T000000.json"
    earlier.write_text('{"results": [], "summary": {}}', encoding="utf-8")
    runs = tmp_path / "osworld-runs"
    target = tmp_path / "osworld-20260102T000000.json"
    target.write_text(json.dumps({"results": [], "summary": br.summarize([]), "started_at": "20260102T000000Z"}),
                      encoding="utf-8")
    with br.record_stopped_task(str(runs), [], lambda run_id: br.error_result({"domain": "d", "id": "1"}, "s", "s"),
                                target):
        _spend(runs)  # the note stays, as it would after a kill here

    assert stopped_cost.main(["--bench-dir", str(tmp_path)]) == 0
    assert earlier.read_text(encoding="utf-8") == '{"results": [], "summary": {}}'
    assert json.loads(target.read_text(encoding="utf-8"))["summary"]["cost_usd"] == 0.25


def test_a_report_that_cannot_be_read_warns_and_never_fails_the_job(tmp_path: Path, capsys) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / br.STOPPED_NOTE).write_text('{"report": "gone.json", "rows": 0, "before": []}', encoding="utf-8")
    assert stopped_cost.main(["--bench-dir", str(tmp_path)]) == 0
    assert capsys.readouterr().out.startswith("::warning::")


def _rows() -> dict:
    mind = mind2web.stopped_result(
        {"task_id": "t1", "level": "easy", "website": "https://example.com", "confirmed_task": "x"}, "r")
    arena = webarena.stopped_result(
        {"task_id": 1, "task_type": "retrieve", "intent": "x", "start_urls": ["__SHOPPING_ADMIN__"]}, "r")
    games = webgames.stopped_result({"task_id": "one", "title": "One", "skill": "click"}, "r")
    return {"osworld": (br.summarize, br.error_result({"domain": "d", "id": "i"}, "s", "s")),
            "mind2web": (mind2web.summarize, mind), "webarena": (webarena.summarize, arena),
            "webgames": (webgames.summarize, games),
            "vpibench": (vpi_bench.summarize, vpi_bench.stopped_result(vpi_bench.CASES[0], "r"))}


@pytest.mark.parametrize("benchmark", ["osworld", "mind2web", "webarena", "webgames", "vpibench"])
@pytest.mark.parametrize("finished", [0, 1])
def test_the_added_row_changes_a_summary_as_the_runners_own_summarize_would(benchmark: str, finished: int) -> None:
    summarize, row = _rows()[benchmark]
    gaps = {"steps_without_usage": 1, "unreadable_usage_files": 2}
    cut = {**row, **gaps, "cost_usd": 0.5, "seconds": 9, "cut_off": True}
    done = [{**row, "cost_usd": 0.25, "seconds": 5, "passed": True, "status": "passed", "ungraded": False,
             "steps_without_usage": 0, "unreadable_usage_files": 0}] * finished
    summary = summarize(done)
    stopped_cost.add_to_summary(summary, [*done, cut], cut)
    assert summary == summarize([*done, cut])


@pytest.mark.parametrize("module", [mind2web, webarena, webgames], ids=["mind2web", "webarena", "webgames"])
def test_a_browser_runner_saves_its_report_before_the_first_task_and_names_it_in_the_note(module) -> None:
    source = Path(module.__file__).read_text(encoding="utf-8")
    loop = source[source.index("def cmd_run("):]
    assert loop.index("        save()  # before the first task") < loop.index("        for task in tasks:\n")
    assert "stopped_result(task, run_id), target):" in loop

@pytest.mark.parametrize("workflow, job, bench_dir", [
    ("osworld-bench.yml", "bench", ".var/bench"), ("osworld-full-bench.yml", "bench", ".var/bench"),
    ("osworld-full-bench.yml", "split", ".var/bench"),
    ("waa-bench.yml", "waa", ".var/bench"), ("webarena.yml", "run", "webarena-out"),
    ("mind2web.yml", "run", "mind2web-out"), ("webgames.yml", "run", "webgames-out"),
    ("vpi-bench.yml", "run", "vpi-bench-out"),
    ("sanity.yml", "run", ".var/bench/sanity"),
])
def test_each_paid_task_job_keeps_a_cut_off_tasks_cost_before_it_uploads(workflow, job, bench_dir) -> None:
    spec = yaml.safe_load((ROOT / ".github" / "workflows" / workflow).read_text(encoding="utf-8"))
    steps = spec["jobs"][job]["steps"]
    names = [s.get("name", "") for s in steps]
    at = names.index("Keep the cost of a task that was cut off")
    assert steps[at] == {"name": names[at], "if": "always()",  # no env: no secret reaches it
                         "run": f"python3 -m evals.stopped_cost --bench-dir {bench_dir}"}
    upload = next(i for i, n in enumerate(names) if n.startswith("Upload the report"))
    task = next(i for i, n in enumerate(names) if n.startswith(("Run the", "Run Gemini")))
    assert task < at < upload
    if workflow == "waa-bench.yml":  # the container writes the report: only after it is gone
        assert names.index("Stop WAA's containers and tidy up") < at


@pytest.mark.parametrize("benchmark", ["osworld-verified-subset", "online-mind2web-subset"])
def test_a_report_saved_before_the_first_task_ended_imports_as_no_score(benchmark: str) -> None:
    summarize = br.summarize if benchmark.startswith("osworld") else mind2web.summarize
    report = prepare({"benchmark": benchmark, "started_at": "20260102T000000Z", "model": "", "results": [],
                      "summary": summarize([]), "complete": False, "tasks_planned": 3, "suite_size": 3}, {})
    assert "incomplete" in report["config"]["flagged"]
    assert "broke down" not in report["config"]["flagged"] and report["summary"]["incomplete"] is True
    assert report["summary"].get("success_rate") is None and report["summary"]["cost_usd"] == 0


@pytest.mark.parametrize("benchmark", ["osworld-verified-subset", "online-mind2web-subset", "webarena-verified-subset",
                                       "webgames-base", "vpi-bench-subset"])
def test_a_run_killed_before_any_task_finished_is_incomplete_not_every_task_broke_down(benchmark: str) -> None:
    summarize, row = _rows()[{"osworld": "osworld", "online": "mind2web", "webarena": "webarena",
                              "webgames": "webgames", "vpi": "vpibench"}[benchmark.split("-")[0]]]
    cut = {**row, "cost_usd": 0.5, "seconds": 9, "cut_off": True, "steps_without_usage": 0, "unreadable_usage_files": 0}
    report = prepare({"benchmark": benchmark, "started_at": "20260102T000000Z", "model": "", "results": [cut],
                      "summary": summarize([cut]), "complete": False, "tasks_planned": 3, "suite_size": 3}, {})
    assert report["config"]["flagged"] == "no score: incomplete, the run ended before any task finished"
    assert report["summary"].get("success_rate") is None
    assert report["summary"]["incomplete"] is True


def test_kan_685_a_cut_off_cost_that_cannot_be_saved_is_printed(tmp_path: Path, monkeypatch, capsys) -> None:
    runs = tmp_path / "osworld-runs"
    target = tmp_path / "osworld-20260102T000000.json"
    body = json.dumps({"results": [], "summary": br.summarize([]), "started_at": "20260102T000000Z"})
    target.write_text(body, encoding="utf-8")
    with br.record_stopped_task(str(runs), [], lambda run_id: br.error_result({"domain": "d", "id": "1"}, "s", "s"),
                                target):
        _spend(runs)  # the note stays, as it would after a kill here

    def full(source, dest):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(br.os, "replace", full)
    assert stopped_cost.main(["--bench-dir", str(tmp_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith("::error::the report could not be saved"))
    [row] = json.loads(lines[at + 1])["results"]
    assert (row["id"], row["cost_usd"], row["cut_off"]) == ("1", 0.25, True)
    assert any(line.startswith("::warning::") for line in lines[at + 2:])
    assert target.read_text(encoding="utf-8") == body and not list(tmp_path.glob(".*.tmp"))
