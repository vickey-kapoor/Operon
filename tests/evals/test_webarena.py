"""evals/webarena.py (KAN-496): the frozen task list, the prompt, the answer, the site, the checker and the run, offline."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from evals import bench_runner, dashboard
from evals import webarena as w
from operon.models.common import MAX_INTENT_CHARS
from tests.evals.fake_operon_process import fake_operon_python, gone
from tests.evals.test_bench_runner import full_disk_report, printed_report
from tests.fixtures.fresh_look import COUNTS, write_fresh_look

RUN_ID = "0123456789abcdef"
NETWORK_LOG = "the network log of this run"  # what the fake run records; it must never leave the private folder


def dataset_row(task_id: int, kind: str, template: int, sites: list[str] | None = None) -> dict:
    return {"task_id": task_id, "intent_template_id": template, "sites": sites or ["shopping_admin"],
            "start_urls": ["__SHOPPING_ADMIN__"], "intent": f"Task {task_id}",
            "eval": [{"evaluator": "AgentResponseEvaluator",
                      "expected": {"task_type": kind, "status": "SUCCESS", "retrieved_data": ["SECRET-ANSWER"]}}]}


def synthetic() -> list[dict]:
    rows = [dataset_row(i, ("retrieve", "mutate", "navigate")[i % 3], i) for i in range(90)]
    rows += [dataset_row(1000 + i, "retrieve", 0) for i in range(20)]  # one template again and again
    rows += [dataset_row(2000 + i, "retrieve", 2000 + i, ["shopping_admin", "gitlab"]) for i in range(20)]
    return rows


def test_freeze_takes_the_quota_in_hash_order_and_keeps_no_answers() -> None:
    tasks = w.freeze_tasks(synthetic())
    assert {k: sum(t["task_type"] == k for t in tasks) for k in w.TYPE_QUOTA} == w.TYPE_QUOTA
    ids = [t["task_id"] for t in tasks]
    assert ids == sorted(ids, key=lambda i: hashlib.sha256(str(i).encode()).hexdigest())
    assert len({t["intent_template_id"] for t in tasks}) == 25 and not [i for i in ids if i >= 2000]
    assert "SECRET-ANSWER" not in json.dumps(tasks)
    assert tasks == w.freeze_tasks(list(reversed(synthetic())))


def test_the_committed_task_file_keeps_its_invariants() -> None:
    text = w.TASKS_FILE.read_text(encoding="utf-8")
    doc = json.loads(text)
    tasks = doc["tasks"]
    assert len(tasks) == w.SUITE_SIZE == 25
    assert {k: sum(t["task_type"] == k for t in tasks) for k in w.TYPE_QUOTA} == {"retrieve": 12, "mutate": 11,
                                                                                "navigate": 2}
    ids = [t["task_id"] for t in tasks]
    assert len(set(ids)) == 25 and ids == sorted(ids, key=w.order_key)
    assert len({t["intent_template_id"] for t in tasks}) == 25
    assert all(set(t) == {"task_id", "task_type", "intent_template_id", "start_urls", "intent"} for t in tasks)
    assert all(u.startswith("__SHOPPING_ADMIN__") for t in tasks for u in t["start_urls"])
    assert '"expected"' not in text and "retrieved_data" not in text and "AgentResponseEvaluator" not in text
    assert doc["dataset_sha256"] == w.DATA_CHECKSUM and doc["dataset_version"] == w.CHECKER_VERSION
    assert doc["license"] == "Apache-2.0" and "ServiceNow" in doc["attribution"] and doc["selection"] == w.SELECTION_RULE


def test_freeze_refuses_another_dataset_and_writes_nothing(tmp_path: Path) -> None:
    source = tmp_path / "data.json"
    source.write_text(json.dumps(synthetic()), encoding="utf-8")
    with pytest.raises(SystemExit):
        w.main(["freeze", "--dataset", str(source), "--out", str(tmp_path / "out.json")])
    assert not (tmp_path / "out.json").exists()


def test_every_prompt_is_filled_and_fits_the_intent_limit() -> None:
    for task in json.loads(w.TASKS_FILE.read_text(encoding="utf-8"))["tasks"]:
        prompt = w.render_prompt(task)
        assert len(prompt) <= MAX_INTENT_CHARS, task["task_id"]
        assert f"`{task['intent']}`" in prompt and "  - http://localhost:7780/admin" in prompt
        assert "{{" not in prompt.replace(task["intent"], "") and "{%" not in prompt
        assert "__SHOPPING_ADMIN__" not in prompt and "admin / admin1234" in prompt


ANSWER = {"task_type": "RETRIEVE", "status": "SUCCESS", "retrieved_data": ["a } b"], "error_details": None}


@pytest.mark.parametrize("text", [
    json.dumps(ANSWER),
    "Done.\n```json\n" + json.dumps(ANSWER) + "\n```",
    '```json\n{"old": 1}\n```\nNo, this one:\n```\n' + json.dumps(ANSWER) + "\n```\nbye",
    'First {"old": 1} then ' + json.dumps(ANSWER) + " end.",
    "An open { brace and a \"quote\nthen " + json.dumps(ANSWER),
    "I saw {not json} and " + json.dumps(ANSWER) + " {also not}",
])
def test_the_answer_object_is_found(text: str) -> None:
    assert w.extract_object(text) == ANSWER


@pytest.mark.parametrize("text", ["I could not finish.", "[1, 2]", "{ broken", ""])
def test_words_without_an_object_go_to_the_checker_as_they_are(text: str) -> None:
    assert w.extract_object(text) is None and w.answer_file_text(text) == text


@pytest.mark.parametrize("unit", ["{", "}", '{"', "{}", "```", '\\"{', "{ a ", '{"a":'])
def test_finding_the_answer_takes_linear_time(unit: str) -> None:
    text = unit * (200_000 // len(unit))
    started = time.process_time()
    w.extract_object(text)
    assert time.process_time() - started < 2.0


# -- the site -------------------------------------------------------------------------------------


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def site_fixture(log: list[str], *, run_code: int = 0, healthy: bool = True, page: int = 200):
    calls: list[list[str]] = []
    clock = Clock()

    def docker(cmd, **kwargs):
        calls.append(cmd)
        assert kwargs["timeout"] > 0
        if cmd[1] == "exec":
            return subprocess.CompletedProcess(cmd, 0, log.pop(0) if len(log) > 1 else log[0], "")
        return subprocess.CompletedProcess(cmd, run_code if cmd[1] == "run" else 0, "", "")

    def fetch(url: str, timeout: float):
        assert timeout > 0
        if url == w.STATUS_URL:
            return 200, json.dumps({"success": healthy}).encode()
        return page, b""

    return w.Site(docker, fetch, clock.sleep, clock), calls, clock


def test_a_site_is_fresh_and_ready_only_when_its_setup_finished() -> None:
    site, calls, _ = site_fixture(["starting\n", "all done [OK]\n"])
    assert site.start() is None
    assert [c[1] for c in calls] == ["rm", "run", "exec", "exec"]
    assert w.IMAGE in calls[1] and "127.0.0.1:7780:80" in calls[1] and "127.0.0.1:7781:8877" in calls[1]


@pytest.mark.parametrize("options,why", [
    ({"run_code": 1}, "docker run failed"),
    ({"healthy": False}, "control server"),
    ({"page": 503}, "admin page"),
])
def test_a_site_that_is_not_ready_says_why_within_the_limit(options: dict, why: str) -> None:
    site, _, clock = site_fixture(["[OK]"], **options)
    assert why in (site.start() or "")
    assert clock.now <= w.READY_TIMEOUT_S + 2


# -- the checker ----------------------------------------------------------------------------------


def verdict_file(task_id: int = 7, status: str = "success", score: float = 1.0, parts=None, **other) -> dict:
    return {"task_id": task_id, "status": status, "score": score,
            "evaluators_results": parts or [{"evaluator_name": "AgentResponseEvaluator", "status": status}],
            "webarena_verified_version": "1.2.3", "webarena_verified_evaluator_checksum": w.EVALUATOR_CHECKSUM,
            "webarena_verified_data_checksum": w.DATA_CHECKSUM, **other}


@pytest.mark.parametrize("result,passed", [
    (verdict_file(), True),
    (verdict_file(status="failure", score=0.0), False),
    (verdict_file(status="partial_match", score=1.0), False),
    (verdict_file(score=0.0), False),
    (verdict_file(status="error", score=0.0), False),  # only the answer check raised: the answer was unreadable
    (verdict_file(status="error", score=0.0, parts=[{"evaluator_name": "NetworkEventEvaluator", "status": "error"}]),
     None),
    (verdict_file(status="error", score=0.0, parts=[{"evaluator_name": "x", "status": "success"}]), None),
    (verdict_file(task_id=8), None),
    (verdict_file(webarena_verified_data_checksum="x"), None),
    (verdict_file(webarena_verified_evaluator_checksum="x"), None),
    (verdict_file(webarena_verified_version="1.2.4"), None),
    (verdict_file(score="1"), None),
    ([], None),
])
def test_read_verdict(result, passed) -> None:
    got = w.read_verdict(result, 7)
    assert got["passed"] is passed and got["ungraded"] is (passed is None)


def checker_python(tmp_path: Path) -> str:
    python = tmp_path / "checker" / "python"
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_text("", encoding="utf-8")
    Path(w.checker_bin(str(python))).write_text("", encoding="utf-8")
    return str(python)


GOOD_CHECK = f"1.2.3\n{w.EVALUATOR_CHECKSUM}\n{w.DATA_CHECKSUM}\n"


@pytest.mark.parametrize("code,out,ready", [(0, GOOD_CHECK, True), (1, "", False),
                                            (0, GOOD_CHECK.replace("1.2.3", "1.2.2"), False),
                                            (0, f"1.2.3\nx\n{w.DATA_CHECKSUM}\n", False)])
def test_check_checker(tmp_path: Path, code: int, out: str, ready: bool) -> None:
    def run(cmd, **kwargs):
        assert "GEMINI_API_KEY" not in kwargs["env"]
        return subprocess.CompletedProcess(cmd, code, out, "")

    assert (w.check_checker(checker_python(tmp_path), run) is None) is ready


def test_check_checker_needs_the_command_next_to_the_python(tmp_path: Path) -> None:
    python = checker_python(tmp_path)
    Path(w.checker_bin(python)).unlink()
    assert "command" in (w.check_checker(python, lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, GOOD_CHECK, "")) or "")


# -- the run --------------------------------------------------------------------------------------


class FakeSite(w.Site):
    def __init__(self, errors: list[str | None] | None = None, image: bool = True) -> None:
        self.errors, self.image, self.starts, self.removes = errors or [], image, 0, 0

    def ensure_image(self) -> bool:
        return self.image

    def start(self) -> str | None:
        self.starts += 1
        return self.errors.pop(0) if self.errors else None

    def remove(self) -> None:
        self.removes += 1


class FakeRun:
    """Stands in for ``operon run`` and the official checker; writes the files they would."""

    def __init__(self, answer: str | None = json.dumps(ANSWER), *, har: bool = True, status: str = "success",
                 timeout: bool = False, checker: str = "ok", cost: float = 0.25, interrupt: bool = False,
                 state: dict | None = None, exit_code: int = 0, start_error: str = "") -> None:
        self.answer, self.har, self.status, self.timeout = answer, har, status, timeout
        self.checker, self.cost, self.interrupt = checker, cost, interrupt
        self.state, self.exit_code, self.start_error = state or {"status": "succeeded"}, exit_code, start_error
        self.operon_env: dict[str, str] = {}
        self.operon_calls = 0
        self.graded_answers: list[str] = []
        self.checker_env: dict[str, str] = {}

    def __call__(self, cmd, **kwargs):
        if cmd[1] == "-c":
            return subprocess.CompletedProcess(cmd, 0, GOOD_CHECK, "")
        if "operon.cli" in cmd:
            return self._operon(cmd, **kwargs)
        return self._checker(cmd, **kwargs)

    def _operon(self, cmd, env, timeout, **kwargs):
        self.operon_calls += 1
        self.operon_env = env
        if self.start_error == "hang":
            raise subprocess.TimeoutExpired(cmd, timeout, output="")
        if self.start_error == "os":
            raise OSError("cannot start python")
        if self.start_error == "crash":  # died before any run state was saved
            return subprocess.CompletedProcess(cmd, 1, "", "ImportError: no module")
        run_dir = Path(env["OPERON_RUNS_ROOT"]) / RUN_ID
        (run_dir / "step_1").mkdir(parents=True, exist_ok=True)
        (run_dir / "step_1" / "a_usage.json").write_text(json.dumps({"estimated_cost_usd": self.cost}), encoding="utf-8")
        row = {"step_index": 1, "executed_action": {"success": True,
                                                    "action": {"action_type": "stop", "text": self.answer}}}
        (run_dir / "run.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
        (run_dir / "state.json").write_text(json.dumps(self.state), encoding="utf-8")
        write_fresh_look(run_dir)
        if self.har:
            # Operon's browser records no log in a folder others can open (Windows has no such bits).
            assert os.name != "posix" or not Path(env["OPERON_BROWSER_HAR_DIR"]).stat().st_mode & 0o077
            (Path(env["OPERON_BROWSER_HAR_DIR"]) / f"{RUN_ID}.har").write_text(NETWORK_LOG, encoding="utf-8")
        if self.interrupt:
            raise KeyboardInterrupt
        if self.timeout:
            raise subprocess.TimeoutExpired(cmd, timeout, output=f"Run {RUN_ID} started")
        return subprocess.CompletedProcess(cmd, self.exit_code, f"Run {RUN_ID} started\nprompt {w.DEMO_PASSWORD}", "")

    def _checker(self, cmd, env, **kwargs):
        self.checker_env = env
        out = Path(cmd[cmd.index("--output-dir") + 1])
        task_id = int(cmd[cmd.index("--task-ids") + 1])
        folder = out / str(task_id)
        assert (folder / "network.har").read_text(encoding="utf-8") == NETWORK_LOG
        config = json.loads(Path(cmd[cmd.index("--config") + 1]).read_text(encoding="utf-8"))
        assert config["environments"]["__SHOPPING_ADMIN__"]["urls"] == [w.ADMIN_URL]
        self.graded_answers.append((folder / "agent_response.json").read_text(encoding="utf-8"))
        if self.checker == "crash":
            raise OSError("boom")
        if self.checker == "nothing":
            return subprocess.CompletedProcess(cmd, 2, "", "it broke")
        score = 1.0 if self.status == "success" else 0.0
        result = verdict_file(task_id, self.status, score, actual={"headers": w.DEMO_LOGIN})
        (folder / "eval_result.json").write_text(json.dumps(result), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 1, "", "")  # the exit code is not the grade


def run_main(tmp_path: Path, fake: FakeRun, site: FakeSite | None = None, *extra: str) -> tuple[int, dict, FakeSite]:
    site = site or FakeSite()
    out = tmp_path / "out"
    code = w.main(["run", "--checker-python", checker_python(tmp_path), "--out-dir", str(out), "--limit", "1", *extra],
                  run=fake, site=site)
    report = json.loads(next(out.rglob("webarena-*.json")).read_text(encoding="utf-8"))
    return code, report, site


def assert_nothing_left(tmp_path: Path, private_tmp: Path) -> None:
    assert not list(tmp_path.rglob("*.har"))
    assert not list(private_tmp.glob("webarena-*"))


def test_a_passing_task_is_graded_and_leaves_no_network_log(tmp_path: Path, private_tmp: Path, monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    fake = FakeRun()
    code, report, site = run_main(tmp_path, fake)
    assert code == 0 and site.starts == 1 and site.removes == 1
    row = report["results"][0]
    assert row["passed"] is True and row["score"] == 1.0 and row["status"] == "ran" and row["ungraded"] is False
    assert row["task_id"] == str(json.loads(w.TASKS_FILE.read_text(encoding="utf-8"))["tasks"][0]["task_id"])
    assert row["failure_cause"] is None and row["steps"] == 1 and row["cost_usd"] == 0.25
    assert report["fresh_look"] == "watch" and row["fresh_look"] == COUNTS
    assert report["benchmark"] == "webarena-verified-subset" and report["graded"] is True and report["complete"] is True
    assert report["site"] == "shopping_admin" and report["suite_size"] == 25 and report["note"] == w.NOTE
    assert report["label"].endswith("· WebArena-Verified (shop admin)")
    assert report["grader"] == {"name": "webarena-verified", "version": "1.2.3",
                                "evaluator_checksum": w.EVALUATOR_CHECKSUM, "data_checksum": w.DATA_CHECKSUM}
    assert report["summary"]["passed"] == 1 and report["summary"]["success_rate"] == 1.0
    env = fake.operon_env
    assert json.loads(env["OPERON_BROWSER_EXTRA_HEADERS"]) == {"X-M2-Admin-Auto-Login": "admin:admin1234"}
    assert Path(env["OPERON_BROWSER_HAR_DIR"]).is_relative_to(private_tmp)
    assert env["OPERON_DONE_CHECK"] == "off"
    assert env["OPERON_BROWSER_ALLOW_PRIVATE"] == "true"  # the shop is on localhost (KAN-356)
    assert "GEMINI_API_KEY" not in fake.checker_env
    everything = "".join(p.read_text(encoding="utf-8", errors="replace")
                         for p in (tmp_path / "out").rglob("*") if p.is_file() and "runs" not in p.parts)
    assert w.DEMO_PASSWORD not in everything and NETWORK_LOG not in everything
    assert list((tmp_path / "out").rglob("eval_result.json"))
    assert_nothing_left(tmp_path, private_tmp)


def test_the_official_checker_can_fail_a_task(tmp_path: Path, private_tmp: Path) -> None:
    _, report, _ = run_main(tmp_path, FakeRun(status="failure"))
    row = report["results"][0]
    assert row["passed"] is False and row["score"] == 0.0 and row["failure_cause"] == "wrong_result"
    assert report["graded"] is True


@pytest.mark.parametrize("fake,status,note", [
    (FakeRun(answer=None), "ran", "no final answer"),
    (FakeRun(answer=None, har=False, state={"status": "succeeded"}), "ran", "no final answer"),  # ended normally
    (FakeRun(timeout=True, state={"status": "running"}), "timed_out", "timed out"),
    (FakeRun(timeout=True, har=False, state={"status": "running"}), "timed_out", "timed out"),
    (FakeRun(answer=None, state={"status": "failed", "failure_cause": "max_steps"}, exit_code=1), "ran",
     "no final answer"),
    (FakeRun(answer=None, state={"status": "failed", "failure_cause": "perception_failed",
                                 "failure_detail": "BackendCompatibilityError: Unsupported call: fly"}, exit_code=1),
     "ran", "no final answer"),
])
def test_a_task_without_answer_or_in_time_fails_without_grading(tmp_path: Path, private_tmp: Path, fake: FakeRun,
                                                           status: str, note: str) -> None:
    _, report, _ = run_main(tmp_path, fake)
    row = report["results"][0]
    assert row["passed"] is False and row["status"] == status and note in row["grade_note"]
    assert report["graded"] is True and not fake.graded_answers  # an official-style fail is a score
    assert_nothing_left(tmp_path, private_tmp)


@pytest.mark.parametrize("detail", [
    "BackendCompatibilityError: Unsupported call: fly", "KeyError: 'url'", "ValueError: invalid literal for int()",
    "ValidationError: 1 validation error for AgentAction", "TypeError: 'int' object is not iterable",
    "AttributeError: 'list' object has no attribute 'get'",
    "RuntimeError: The browser has no open page left: the last tab was closed", "",
    "GeminiComputerUseError: Gemini Computer Use candidate content was missing.",
    "GeminiComputerUseError: Gemini Computer Use candidate parts were missing.",
])
def test_an_unusable_model_reply_is_the_models_failure(tmp_path: Path, private_tmp: Path, detail: str) -> None:
    state = perception_failed(detail)
    if detail.startswith("GeminiComputerUseError"):
        state["failure_cause"] = "api_error"  # what the loop saves for any error of the Gemini client
    code, report, _ = run_main(tmp_path, FakeRun(answer=None, state=state, exit_code=1), None, "--limit", "3")
    assert len(report["results"]) == 3  # the model's failures never stop the run early
    for row in report["results"]:
        assert row["passed"] is False and row["ungraded"] is False and row["failure_cause"] == "perception_failed"
    assert report["graded"] is True and report["summary"]["success_rate"] == 0.0


def test_kan_515_a_task_that_stopped_for_a_person_is_failed_as_the_models(tmp_path: Path, private_tmp: Path) -> None:
    state = {"status": "cancelled", "stop_reason": "waiting_for_user"}
    code, report, _ = run_main(tmp_path, FakeRun(answer=None, state=state, exit_code=1))
    row = report["results"][0]
    assert code == 0 and row["passed"] is False and row["ungraded"] is False and row["failure_cause"] == "needs_user"
    assert report["graded"] is True and report["summary"]["success_rate"] == 0.0


def test_an_answered_task_with_no_network_log_is_left_ungraded(tmp_path: Path, private_tmp: Path, capsys) -> None:
    fake = FakeRun(har=False)
    _, report, _ = run_main(tmp_path, fake)
    row = report["results"][0]
    assert row["passed"] is None and row["score"] is None and row["ungraded"] is True
    assert row["failure_cause"] == "bench_error" and "network log was not written" in row["grade_note"]
    assert report["graded"] is False and report["summary"]["ungraded"] == [row["task_id"]]
    assert not fake.graded_answers and "UNGRADED" in capsys.readouterr().out
    assert_nothing_left(tmp_path, private_tmp)


API_ERROR = {"status": "failed", "failure_cause": "api_error", "failure_detail": "401 bad key admin:admin1234"}


def perception_failed(detail: str) -> dict:
    """What the loop saves for any error while it reads the screen."""
    return {"status": "failed", "stop_reason": "pre_step_perception_failed", "failure_cause": "perception_failed",
            "failure_detail": detail}


NO_BROWSER = perception_failed("Error: BrowserType.launch: Executable doesn't exist at /x/chrome")


@pytest.mark.parametrize("options,cause,note", [
    ({"start_error": "crash"}, "bench_error", "operon run exited 1 before the run ended: ImportError"),
    ({"start_error": "os"}, "bench_error", "OSError: cannot start python"),
    ({"start_error": "hang"}, "bench_error", "did not start a run before the time limit"),
    ({"state": {"status": "running"}, "exit_code": 1, "answer": None}, "bench_error", "operon run exited 1"),
    ({"state": API_ERROR, "exit_code": 1, "answer": None}, "api_error", "api_error: 401 bad key"),
    ({"state": API_ERROR, "timeout": True}, "api_error", "api_error"),
    ({"state": {"status": "failed", "failure_cause": "environment_error"}}, "environment_error", "environment_error"),
    ({"state": {"status": "failed", "failure_cause": "run_crashed"}}, "run_crashed", "run_crashed"),
    ({"state": {"status": "cancelled"}, "answer": None}, "cancelled", "cancelled"),
    ({"state": NO_BROWSER, "exit_code": 1, "answer": None}, "run_crashed", "BrowserType.launch"),
    ({"state": perception_failed("TargetClosedError: Page.screenshot: Target closed"), "answer": None}, "run_crashed",
     "TargetClosedError"),
    ({"state": perception_failed("FileNotFoundError: /x/before.png"), "answer": None}, "run_crashed", "FileNotFound"),
    ({"state": perception_failed("UnidentifiedImageError: cannot identify image file"), "answer": None}, "run_crashed",
     "UnidentifiedImageError"),
    ({"state": perception_failed("RuntimeError: playwright is not installed for native browser execution."),
      "answer": None}, "run_crashed", "playwright is not installed"),
])
def test_a_failure_that_is_not_the_models_leaves_the_task_ungraded(tmp_path: Path, private_tmp: Path,
                                                                options: dict, cause: str, note: str) -> None:
    fake = FakeRun(**options)
    code, report, _ = run_main(tmp_path, fake)
    row = report["results"][0]
    assert code == 1  # one task is enough: nothing was graded
    assert row["passed"] is None and row["score"] is None and row["ungraded"] is True
    assert row["failure_cause"] == cause and note in row["grade_note"] and w.DEMO_PASSWORD not in row["grade_note"]
    assert report["summary"]["success_rate"] is None and report["summary"]["by_cause"] == {cause: 1} and not fake.graded_answers
    run = dashboard.prepare(report, {})
    assert run["config"]["flagged"].startswith("no score") and run["summary"]["success_rate"] is None
    assert_nothing_left(tmp_path, private_tmp)


@pytest.mark.parametrize("har", [True, False])
def test_a_run_that_ended_and_then_hung_is_graded_when_it_has_its_network_log(tmp_path: Path, private_tmp: Path,
                                                                           har: bool) -> None:
    fake = FakeRun(timeout=True, har=har)
    _, report, _ = run_main(tmp_path, fake)
    row = report["results"][0]
    assert row["status"] == "ran" and row["passed"] is (True if har else None)
    assert bool(fake.graded_answers) is har
    assert har or "network log was not written" in row["grade_note"]
    assert_nothing_left(tmp_path, private_tmp)


@pytest.mark.parametrize("options", [{"start_error": "os"}, {"state": API_ERROR, "exit_code": 1},
                                     {"state": NO_BROWSER, "exit_code": 1, "answer": None}])
def test_two_failures_of_ours_in_a_row_stop_the_run(tmp_path: Path, private_tmp: Path, capsys, options: dict) -> None:
    fake = FakeRun(**options)
    code, report, site = run_main(tmp_path, fake, None, "--limit", "4")
    assert code == 1 and fake.operon_calls == 2 and len(report["results"]) == 2 and report["complete"] is False
    assert "::error::two tasks in a row" in capsys.readouterr().out


def test_a_site_error_and_a_crash_in_a_row_stop_the_run(tmp_path: Path, private_tmp: Path) -> None:
    code, report, _ = run_main(tmp_path, FakeRun(start_error="crash"), FakeSite(["no"]), "--limit", "4")
    assert code == 1 and [r["status"] for r in report["results"]] == ["site_error", "error"]


def test_the_printed_result_line_hides_the_demo_login(tmp_path: Path, private_tmp: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(w, "run_checker", lambda *a, **kw: {"passed": False, "score": 0.0, "ungraded": False,
                                                           "grade_note": f"sent {w.DEMO_LOGIN}"})
    run_main(tmp_path, FakeRun())
    out = capsys.readouterr().out
    assert "FAIL" in out and w.DEMO_PASSWORD not in out


@pytest.mark.parametrize("checker", ["crash", "nothing"])
def test_a_checker_failure_leaves_the_task_ungraded(tmp_path: Path, private_tmp: Path, checker: str) -> None:
    _, report, _ = run_main(tmp_path, FakeRun(checker=checker))
    row = report["results"][0]
    assert row["passed"] is None and row["ungraded"] is True and row["grade_note"]
    assert report["graded"] is False and report["summary"]["ungraded"] == [row["task_id"]]
    assert_nothing_left(tmp_path, private_tmp)


@pytest.mark.parametrize("checker", ["ok", "nothing"])
def test_kan_673_a_failed_copy_of_the_checkers_files_keeps_the_verdict(tmp_path: Path, private_tmp: Path, monkeypatch,
                                                                       capsys, checker: str) -> None:
    real = Path.write_text

    def write(self, text, *args, **kwargs):
        if self.name == "eval_result.json" or self.name == "agent_response.json":
            if self.parent.parent.name == "eval":  # only the kept copy, on a full disk
                raise OSError(errno.ENOSPC, "No space left on device")
        return real(self, text, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", write)
    _, report, _ = run_main(tmp_path, FakeRun(checker=checker))
    row = report["results"][0]
    if checker == "ok":
        assert row["passed"] is True and row["score"] == 1.0 and row["ungraded"] is False
    else:
        assert row["ungraded"] is True and row["grade_note"].startswith("the checker wrote no readable result")
    assert f"::warning::task {row['task_id']}: the checker's files were not copied (OSError)" in capsys.readouterr().out
    assert_nothing_left(tmp_path, private_tmp)


def test_words_without_json_reach_the_checker_unchanged(tmp_path: Path, private_tmp: Path) -> None:
    fake = FakeRun(answer="I am done.", status="failure")
    run_main(tmp_path, fake)
    assert fake.graded_answers == ["I am done."]


@pytest.mark.parametrize("words,taken", [
    ("```json\n" + json.dumps(ANSWER) + "\n```", True),
    ('{"retrieved_data": [1]}', False),  # no status: not an answer
    ("I will look at the dashboard.", False),
])
def test_an_answer_given_before_any_action_is_taken_from_the_last_words(tmp_path: Path, words: str,
                                                                       taken: bool) -> None:
    rows = [{"step_index": i, "executed_action": {"success": True, "action": {"action_type": "wait"}},
             "policy_decision": {"words_only": "earlier" if i < 3 else words}} for i in (1, 2, 3)]
    (tmp_path / "run.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert w.final_words(tmp_path) == (words if taken else None)


def test_a_long_answer_in_words_is_read_whole_not_from_the_cut_copy(tmp_path: Path) -> None:
    words = json.dumps({**ANSWER, "retrieved_data": [f"product {i}, size L" for i in range(300)]})
    assert len(words) > 2000
    row = {"step_index": 1, "executed_action": {"success": True, "action": {"action_type": "wait"}},
           "policy_decision": {"words_only": words[:2000], "rationale": words}}
    (tmp_path / "run.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert w.final_words(tmp_path) == words


@pytest.mark.parametrize("mark", ["\u2028", "\u2029", "\u0085"])
def test_an_answer_with_an_odd_line_mark_is_not_lost(tmp_path: Path, mark: str) -> None:
    words = json.dumps({**ANSWER, "retrieved_data": [f"a{mark}b"]}, ensure_ascii=False)
    row = {"step_index": 1, "executed_action": {"success": True, "action": {"action_type": "stop", "text": words}}}
    (tmp_path / "run.jsonl").write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    assert w.final_words(tmp_path) == words


def test_a_stop_answer_wins_over_later_words(tmp_path: Path) -> None:
    rows = [{"step_index": 1, "executed_action": {"success": True, "action": {"action_type": "stop", "text": "kept"}}},
            {"step_index": 2, "executed_action": {"success": True, "action": {"action_type": "wait"}},
             "policy_decision": {"words_only": json.dumps(ANSWER)}}]
    (tmp_path / "run.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert w.final_words(tmp_path) == "kept"


def test_an_answer_that_was_sent_back_is_not_the_runs_answer(tmp_path: Path) -> None:
    """KAN-491: the reader is shared with Mind2Web."""
    rows = [{"step_index": 1, "executed_action": {"success": True, "action": {"action_type": "stop", "text": "rejected"}},
             "verification_result": {"status": "uncertain", "stop_condition_met": False}},
            {"step_index": 2, "executed_action": {"success": True, "action": {"action_type": "wait"}}}]
    (tmp_path / "run.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert w.final_words(tmp_path) is None


def test_two_site_errors_in_a_row_stop_the_run_without_a_model_call(tmp_path: Path, private_tmp: Path) -> None:
    fake = FakeRun()
    code, report, site = run_main(tmp_path, fake, FakeSite(["no", "still no"]), "--limit", "4")
    assert code == 1 and fake.operon_calls == 0 and site.starts == 2 and site.removes == 2
    assert [r["status"] for r in report["results"]] == ["site_error", "site_error"]
    assert all(r["passed"] is None and r["ungraded"] for r in report["results"])
    assert report["complete"] is False and report["graded"] is False and report["tasks_planned"] == 4


def test_one_site_error_between_good_tasks_does_not_stop(tmp_path: Path, private_tmp: Path) -> None:
    fake = FakeRun()
    code, report, _ = run_main(tmp_path, fake, FakeSite(["no", None, "no"]), "--limit", "4")
    assert code == 0 and len(report["results"]) == 4 and fake.operon_calls == 2


def test_the_cost_cap_is_checked_before_each_task(tmp_path: Path, private_tmp: Path) -> None:
    fake = FakeRun(cost=2.0)
    _, report, _ = run_main(tmp_path, fake, None, "--limit", "3", "--max-cost-usd", "1")
    assert fake.operon_calls == 1 and report["budget_stop"] is True and len(report["results"]) == 1


def test_ctrl_c_removes_the_container_and_the_network_log(tmp_path: Path, private_tmp: Path) -> None:
    site = FakeSite()
    with pytest.raises(KeyboardInterrupt):
        run_main(tmp_path, FakeRun(interrupt=True), site)
    assert site.removes == 1
    assert_nothing_left(tmp_path, private_tmp)
    report = json.loads(next((tmp_path / "out").rglob("webarena-*.json")).read_text(encoding="utf-8"))
    assert report["complete"] is False


@pytest.mark.parametrize("problem", ["checker", "image"])
def test_nothing_is_spent_when_the_checker_or_the_image_is_not_ready(tmp_path: Path, problem: str) -> None:
    fake = FakeRun()
    python = checker_python(tmp_path)
    if problem == "checker":
        Path(w.checker_bin(python)).unlink()
    with pytest.raises(SystemExit):
        w.main(["run", "--checker-python", python, "--out-dir", str(tmp_path / "out")], run=fake,
               site=FakeSite(image=problem != "image"))
    assert fake.operon_calls == 0


def test_only_takes_an_exact_task_id() -> None:
    tasks = [{"task_id": 34}, {"task_id": 344}]
    assert w.select_tasks(tasks, "34", 0) == [{"task_id": 34}]
    assert w.select_tasks(tasks, "3", 0) == []


def test_the_operon_command_starts_at_the_first_start_url() -> None:
    task = {"task_id": 1, "intent": "Look", "start_urls": ["__SHOPPING_ADMIN__/sales/order/", "__SHOPPING_ADMIN__"]}
    command = w.operon_command(task, 12, "py")
    assert command[command.index("--url") + 1] == "http://localhost:7780/admin/sales/order/"
    assert command[command.index("--max-steps") + 1] == "12" and "--headless" in command
    assert command[-1] == w.render_prompt(task)


# What webarena-verified 1.2.3 requires at one exact version (its requires_dist on PyPI). Remake it when the checker moves.
CHECKER_VERSION = "1.2.3"
CHECKER_EXACT = {
    "beautifulsoup4": "4.14.2", "compact-json": "1.8.1", "geographiclib": "2.1", "geopy": "2.4.1", "jsonpath-ng": "1.7.0",
    "pint": "0.25", "price-parser": "0.5.0", "pydantic": "2.12.0", "python-dateutil": "2.9.0.post0",
    "pytimeparse2": "1.7.1", "unidecode": "1.4.0", "url-normalize": "2.2.1", "us": "3.2.0", "usaddress": "0.5.16",
    "usaddress-scourgify": "0.6.0", "word2number": "1.1"}


def pinned_versions(name: str) -> dict[str, str]:
    text = (Path(w.__file__).parent / name).read_text(encoding="utf-8")
    return dict(line.split()[0].split("==") for line in text.splitlines() if "==" in line and line[0].isalnum())


def test_the_checkers_exact_pins_are_kept_and_dependabot_leaves_them_alone() -> None:
    import yaml

    checker, other_grader = (pinned_versions(f"{name}_requirements.txt") for name in ("webarena_checker", "mind2web_grader"))
    assert checker["webarena-verified"] == CHECKER_VERSION, "a new checker version: remake CHECKER_EXACT from PyPI"
    assert {name: checker.get(name) for name in CHECKER_EXACT} == CHECKER_EXACT

    config = yaml.safe_load((Path(w.__file__).parents[1] / ".github" / "dependabot.yml").read_text(encoding="utf-8"))
    [entry] = [u for u in config["updates"] if u["package-ecosystem"] == "pip" and u["directory"] == "/evals"]
    # An ignore covers every file of the folder, so a package the Mind2Web grader also uses keeps its security fixes.
    assert entry["ignore"] == [{"dependency-name": name} for name in sorted(CHECKER_EXACT.keys() - other_grader.keys())]


def test_kan_510_the_old_model_name_runs_as_3_6_flash(tmp_path: Path, private_tmp: Path, monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    fake = FakeRun()
    code, report, _ = run_main(tmp_path, fake, None, "--gemini-model", "gemini-3.5-flash")
    assert code == 0 and fake.operon_env["OPERON_BROWSER_MODEL"] == "gemini-3.6-flash"
    assert report["model_id"] == "gemini-3.6-flash"
    assert report["label"] == "Gemini 3.6 Flash · WebArena-Verified (shop admin)"


@pytest.mark.parametrize(("fake", "words"), [
    (FakeRun(state=API_ERROR, exit_code=1, answer=None), "Every task broke down"),
    (FakeRun(checker="crash"), "No task got a verdict, so this run has no score."),
    (FakeRun(har=False), "No task got a verdict, so this run has no score."),
])
def test_kan_515_a_run_with_no_verdict_at_all_fails(tmp_path: Path, private_tmp: Path, capsys, fake: FakeRun,
                                                    words: str) -> None:
    code, report, _ = run_main(tmp_path, fake)
    assert code == 1 and len(report["results"]) == 1 and report["graded"] is False
    said = capsys.readouterr().out
    assert f"::error::{words}" in said and ("Every task broke down" in said) is words.startswith("Every")


def test_kan_515_one_verdict_among_broken_tasks_is_a_score(tmp_path: Path, private_tmp: Path, capsys) -> None:
    code, report, _ = run_main(tmp_path, FakeRun(), FakeSite(["no"]), "--limit", "2")
    assert code == 0 and report["graded"] is True
    assert "::error::" not in capsys.readouterr().out


def test_a_lost_call_counts_against_the_cap(tmp_path: Path, private_tmp: Path) -> None:
    """KAN-543: the first task's known cost is under the cap; the most its lost call can have cost is not."""
    fake = FakeRun()

    def run(cmd, *args, **kwargs):
        done = fake(cmd, *args, **kwargs)
        for path in (tmp_path / "out").rglob("*_usage.json"):
            path.write_text(json.dumps({"estimated_cost_usd": 0.1, "lost_calls": 1, "lost_call_max_usd": 2.0}))
        return done

    out = tmp_path / "out"
    w.main(["run", "--checker-python", checker_python(tmp_path), "--out-dir", str(out), "--limit", "2",
            "--max-cost-usd", "1.0"], run=run, site=FakeSite())
    report = json.loads(next(out.rglob("webarena-*.json")).read_text(encoding="utf-8"))
    assert report["budget_stop"] is True and len(report["results"]) == 1 and report["tasks_planned"] == 2
    assert report["results"][0]["cost_usd"] == pytest.approx(0.1) and report["results"][0]["lost_calls"] == 1


def test_kan_535_a_task_cut_off_mid_call_adds_the_reserve(tmp_path: Path, private_tmp: Path) -> None:
    """The first task's known $0.10 is under the $0.30 cap; with $0.25 for the call that left no usage it is not."""
    fake = FakeRun(cost=0.1, timeout=True, state={"status": "running"})
    _, report, _ = run_main(tmp_path, fake, None, "--limit", "2", "--max-cost-usd", "0.3")
    assert fake.operon_calls == 1 and report["budget_stop"] is True and report["tasks_planned"] == 2
    [row] = report["results"]
    assert (row["cost_usd"], row["lost_calls"], row["lost_call_max_usd"]) == (0.1, 1, 0.25)
    assert report["summary"]["lost_calls"] == 1 and report["summary"]["cost_usd"] == pytest.approx(0.1)


@pytest.mark.skipif(sys.platform != "linux", reason="process groups, /proc and a script as the Python")
def test_kan_507_a_task_is_stopped_at_its_cost_cap(tmp_path: Path, private_tmp: Path, monkeypatch) -> None:
    monkeypatch.setattr(bench_runner, "COST_POLL_S", 0.05)
    task = json.loads(w.TASKS_FILE.read_text(encoding="utf-8"))["tasks"][0]
    row = w.run_one(task, max_steps=2, timeout_s=8, out=tmp_path / "out", checker_python="unused",
                    python=fake_operon_python(tmp_path, 1.0), site=FakeSite(), run=subprocess.run, cap_usd=0.5)
    assert (row["cost_capped"], row["failure_cause"], row["status"], row["error"]) == (True, "cost_limit", "ran", None)
    assert row["passed"] is False and row["score"] == 0.0 and "cost cap" in row["grade_note"]
    assert gone(int((tmp_path / "child.pid").read_text()))


def test_kan_685_a_report_that_cannot_be_saved_prints_its_scores(
        tmp_path: Path, private_tmp: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    videos = []
    monkeypatch.setattr(w.m, "save_task_videos", lambda results, *args, **kwargs: videos.append(len(results)))
    full_disk_report(monkeypatch, "webarena")
    with pytest.raises(OSError, match="No space"):
        run_main(tmp_path, FakeRun(), None, "--videos")
    said = capsys.readouterr().out
    kept = printed_report(said)
    assert kept["results"][0]["passed"] is True and kept["summary"]["passed"] == 1
    assert "PASS " in said and videos == [1] and not list((tmp_path / "out").rglob("*.tmp"))
