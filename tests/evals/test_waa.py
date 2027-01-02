"""evals/waa.py (KAN-184): the Windows Agent Arena runner, offline with a fake env and a fake operon run."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
from pathlib import Path
from unittest import mock

import pytest

from evals import bench_runner, waa

SUBSET = json.loads(waa.SUBSET_FILE.read_text(encoding="utf-8"))["tasks"]
WAA_DOMAINS = {"chrome", "clock", "file_explorer", "libreoffice_calc", "libreoffice_writer", "microsoft_paint",
               "msedge", "notepad", "settings", "vlc", "vs_code", "windows_calc"}


class Done:
    returncode, stdout, stderr = 0, "", ""


class Pre:
    returncode, stdout, stderr = 0, "", ""


class FakeEnv:
    def __init__(self, reset_result=None, evaluate=1.0, fail_evaluate_on=()):
        self.reset_result = {"obs": 1} if reset_result is None else reset_result
        self.evaluate_value = evaluate
        self.fail_evaluate_on = set(fail_evaluate_on)
        self.resets = 0
        self.closed = False

    def reset(self, task_config):
        self.resets += 1
        return None if self.reset_result == "none" and self.resets == 1 else {"obs": 1}

    def evaluate(self):
        if self.resets in self.fail_evaluate_on:
            raise ValueError("checker blew up")
        return self.evaluate_value

    def close(self):
        self.closed = True


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "waa"
    for t in SUBSET:
        d = waa.client_dir(root) / "evaluation_examples_windows" / "examples" / t["domain"]
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{t['id']}.json").write_text(json.dumps({"id": t["id"]}), encoding="utf-8")
    return root


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    monkeypatch.setattr(bench_runner, "wait_for_desktop", lambda *a, **k: True)
    monkeypatch.setattr(bench_runner.time, "sleep", lambda s: None)
    monkeypatch.setattr(bench_runner, "operon_model_id", lambda *a, **k: "gemini-3.5-flash")


def go(argv, repo, tmp_path, env=None, run=None):
    calls = {"factory": 0, "run": []}
    the_env = env or FakeEnv()

    def factory(r, ip):
        calls["factory"] += 1
        calls["ip"] = ip
        return the_env

    def fake_run(cmd, env=None, **kw):
        if cmd[1:] == ["-c", bench_runner.OPERON_IMPORTS]:  # the pre-flight import check
            calls["preflight"] = calls.get("preflight", 0) + 1
            return Pre()
        calls["run"].append((cmd, env, kw))
        if run:
            return run(cmd, env, **kw)
        return Done()

    with mock.patch.dict(os.environ):
        code = waa.main(["--waa-repo", str(repo), "--out", str(tmp_path / "out"), *argv],
                        env_factory=factory, run=fake_run)
    return code, calls, the_env


def report(tmp_path):
    return json.loads(next((tmp_path / "out").glob("waa-*.json")).read_text("utf-8"))


def test_the_subset_is_25_tasks_over_all_12_domains() -> None:
    assert len(SUBSET) == 25 and len({t["id"] for t in SUBSET}) == 25
    assert {t["domain"] for t in SUBSET} == WAA_DOMAINS
    assert not any(t["id"].startswith("INF-") for t in SUBSET)
    assert all(t["instruction"].strip() for t in SUBSET)


def test_list_prints_every_task_and_runs_nothing(capsys, tmp_path) -> None:
    def boom(*a, **k):
        raise AssertionError("must not run")

    assert waa.main(["--list"], env_factory=boom, run=boom) == 0
    assert len(capsys.readouterr().out.strip().splitlines()) == 25


@pytest.mark.parametrize("argv,text", [
    (["--model", "claude-sonnet-5"], "--model must be one of"),
    (["--gemini-model", "gemini-9"], "--gemini-model must be one of"),
    (["--model", "claude-sonnet-5-5", "--gemini-model", "gemini-4-carbon"], "Drop one"),
])
def test_refusals_run_nothing(argv, text, repo, tmp_path, capsys) -> None:
    with pytest.raises(SystemExit):
        go(argv, repo, tmp_path)
    err = capsys.readouterr().err
    assert text in err and "Nothing ran." in err
    assert not (tmp_path / "out").exists()


def test_a_missing_waa_repo_runs_nothing(tmp_path, capsys, monkeypatch) -> None:
    monkeypatch.delenv("WAA_REPO", raising=False)
    calls = []
    with pytest.raises(SystemExit):
        waa.main([], env_factory=lambda *a: calls.append("factory"), run=lambda *a, **k: calls.append("run"))
    assert calls == [] and "--waa-repo" in capsys.readouterr().err


def test_waa_env_overrides_everything_the_parent_holds(monkeypatch) -> None:
    for name, value in {"OPERON_DESKTOP_MODEL": "x1", "GEMINI_MODEL": "x2", "OPERON_DONE_CHECK_MODEL": "x3",
                        "OPERON_TOOLS": "all", "OPERON_ENVIRONMENT": "osworld",
                        "OPERON_STRUCTURE": "on", "OPERON_ALLOWED_FILE_ROOTS": "/etc", "OPERON_DONE_CHECK": "on",
                        "OPERON_DESKTOP_BACKEND": "model", "OPERON_MODEL_PROFILE": "gpt-6.2-sol",
                        "OPERON_DESKTOP_PLATFORM": "linux", "OPERON_INTENT_CHECK": "on",
                        "OPERON_SUBTASK_PLANNER": "on", "OPERON_SUBTASK_PLANNER_MODEL": "x5"}.items():
        monkeypatch.setenv(name, value)
    env = waa.waa_env("http://1.2.3.4:5000", "/runs")
    assert env["OPERON_DESKTOP_MODEL"] == env["GEMINI_MODEL"] == bench_runner.DEFAULT_GEMINI_MODEL
    assert env["OPERON_DONE_CHECK_MODEL"] == bench_runner.DONE_CHECK_MODEL
    assert env["OPERON_INTENT_CHECK"] == "off"
    assert (env["OPERON_SUBTASK_PLANNER"], env["OPERON_SUBTASK_PLANNER_MODEL"]) == (
        "off", bench_runner.SUBTASK_PLANNER_MODEL)
    assert (env["OPERON_TOOLS"], env["OPERON_STRUCTURE"], env["OPERON_ALLOWED_FILE_ROOTS"]) == ("off", "off", "")
    assert (env["OPERON_DONE_CHECK"], env["OPERON_DESKTOP_BACKEND"], env["OPERON_MODEL_PROFILE"]) == (
        "off", "computer_use", "")
    assert env["OPERON_ENVIRONMENT"] == "waa" and env["OPERON_WAA_URL"] == "http://1.2.3.4:5000"
    assert env["OPERON_DESKTOP_PLATFORM"] == "windows" and env["OPERON_AUTO_CONFIRM"] == "on"
    assert env["OPERON_RUNS_ROOT"] == "/runs"
    other = waa.waa_env("http://h:5000", None, "", True, "gemini-4-carbon")
    assert other["OPERON_DESKTOP_MODEL"] == other["GEMINI_MODEL"] == "gemini-4-carbon"
    assert other["OPERON_DONE_CHECK"] == "on"
    assert waa.waa_env("u", None, "claude-sonnet-5-5")["OPERON_DESKTOP_BACKEND"] == "model"


def test_kan_401_the_registry_and_model_endpoints_are_set_not_inherited(monkeypatch) -> None:
    from operon.core.settings import Settings

    for name in ("OPERON_MODEL_REGISTRY", "GEMINI_API_BASE_URL", "ANTHROPIC_API_BASE_URL", "OPENAI_API_BASE_URL"):
        monkeypatch.setenv(name, "https://inherited-from-the-runner.example/v1")
    clean = Settings.from_env({})
    for args in (("http://h:5000", None), ("http://h:5000", None, "claude-sonnet-5-5"), ("http://h:5000", None, "", False, "gemini-4-carbon")):
        env = waa.waa_env(*args)
        assert env["OPERON_MODEL_REGISTRY"] == clean.model_registry == ""
        assert env["GEMINI_API_BASE_URL"] == clean.gemini_api_base_url
        assert env["ANTHROPIC_API_BASE_URL"] == clean.anthropic_api_base_url
        assert env["OPENAI_API_BASE_URL"] == clean.openai_api_base_url == ""


def test_kan_401_the_task_subprocess_env_ignores_the_shells_model_endpoints(repo, tmp_path, monkeypatch) -> None:
    google = "https://generativelanguage.googleapis.com/v1beta/models"
    for argv, backend in (([], "computer_use"), (["--model", "claude-sonnet-5-5"], "model")):
        for name in ("OPERON_MODEL_REGISTRY", "GEMINI_API_BASE_URL", "ANTHROPIC_API_BASE_URL", "OPENAI_API_BASE_URL"):
            monkeypatch.setenv(name, "https://inherited-from-the-runner.example/v1")
        code, calls, _ = go(["--limit", "1", *argv], repo, tmp_path / backend)
        assert code == 0
        (_cmd, env, _kw), = calls["run"]
        assert env["OPERON_DESKTOP_BACKEND"] == backend
        assert env["OPERON_MODEL_REGISTRY"] == "" and env["OPENAI_API_BASE_URL"] == ""
        assert env["GEMINI_API_BASE_URL"] == google
        assert env["ANTHROPIC_API_BASE_URL"] == "https://api.anthropic.com/v1/messages"


def test_the_task_subprocess_gets_the_waa_argv_and_env(repo, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OPERON_ENVIRONMENT", "osworld")
    monkeypatch.setenv("OPERON_TOOLS", "all")
    code, calls, _ = go(["--limit", "1", "--emulator-ip", "9.9.9.9", "--max-steps", "7"], repo, tmp_path)
    assert code == 0 and calls["ip"] == "9.9.9.9" and len(calls["run"]) == 1
    cmd, env, _kw = calls["run"][0]
    assert cmd[1:9] == ["-m", "operon.cli", "run", "--desktop", "--env", "waa", "--mode", "auto"]
    assert cmd[9:11] == ["--max-steps", "7"] and cmd[-1] == SUBSET[0]["instruction"]
    assert env["OPERON_ENVIRONMENT"] == "waa" and env["OPERON_WAA_URL"] == "http://9.9.9.9:5000"
    assert env["OPERON_TOOLS"] == "off" and env["OPERON_DESKTOP_PLATFORM"] == "windows"


def test_a_failed_reset_a_failed_evaluate_and_a_timeout_do_not_stop_the_run(repo, tmp_path) -> None:
    def run(cmd, env, **kw):
        if cmd[-1] == SUBSET[2]["instruction"]:
            raise subprocess.TimeoutExpired(cmd, 1, output=b"partial", stderr=b"")
        return Done()

    fake = FakeEnv(reset_result="none", evaluate=0.0, fail_evaluate_on={2})
    code, calls, env = go(["--limit", "4"], repo, tmp_path, env=fake, run=run)
    assert code == 0 and env.closed
    rows = report(tmp_path)["results"]
    # The task that timed out saved no run state: it hung before its first step.
    assert [r["status"] for r in rows] == ["error", "error", "error", "failed"]
    assert "reset error" in rows[0]["note"] and "no observation" in rows[0]["error"]
    assert "evaluate error" in rows[1]["note"] and "checker blew up" in rows[1]["error"]
    assert "did not start a run before the time limit" in rows[2]["error"]
    assert len(calls["run"]) == 3  # the task whose reset failed never ran Operon


def test_the_cost_cap_stops_starting_tasks(repo, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(bench_runner, "run_cost", lambda *a, **k: 2.0)
    code, calls, _ = go(["--max-cost-usd", "3"], repo, tmp_path)
    assert code == 0 and len(calls["run"]) == 2
    rep = report(tmp_path)
    assert rep["complete"] is True and rep["budget_stop"]["tasks_run"] == 2 and rep["tasks_planned"] == 25


def test_the_report_has_the_fields_and_label(repo, tmp_path) -> None:
    go(["--limit", "2", "--gemini-model", "gemini-4-carbon"], repo, tmp_path)
    rep = report(tmp_path)
    for key in ("benchmark", "harness", "started_at", "git_sha", "version", "model", "model_id", "done_check",
                "label", "summary", "results", "tasks_planned", "suite_size", "complete", "budget_stop"):
        assert key in rep
    assert rep["benchmark"] == "windows-agent-arena-subset" and rep["harness"] == "thin"
    assert rep["label"] == "Gemini 4 Carbon · Windows Agent Arena"
    assert "password_line" not in rep  # KAN-540: only OSWorld is told a password
    assert (rep["suite_size"], rep["tasks_planned"], rep["complete"]) == (25, 2, True)
    assert rep["summary"]["passed"] == 2


def test_the_default_label_and_a_model_label(repo, tmp_path) -> None:
    go(["--limit", "1"], repo, tmp_path)
    assert report(tmp_path)["label"] == "Gemini 3.5 Flash-Lite · Windows Agent Arena"


def test_the_waa_runner_files_parse_as_python_39() -> None:
    """waa.py runs in WAA's Python 3.9 and imports these evals modules, so they parse as 3.9 too."""
    for module in ("waa", "osworld", "bench_runner", "failure_cause", "__init__"):
        path = Path(waa.__file__).with_name(f"{module}.py")
        ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 9))


def test_a_missing_httpx_runs_nothing(repo, tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(waa.importlib.util, "find_spec", lambda name: None if name == "httpx" else object())
    with pytest.raises(SystemExit):
        go([], repo, tmp_path)
    err = capsys.readouterr().err
    assert "httpx" in err and "Nothing ran." in err and not (tmp_path / "out").exists()


def test_an_operon_that_cannot_be_imported_runs_nothing_and_builds_no_env(repo, tmp_path, capsys) -> None:
    class Bad:
        returncode, stdout, stderr = 1, "", "No module named operon"

    calls = {"factory": 0}

    def run(cmd, env=None, **kw):
        assert cmd[1:] == ["-c", bench_runner.OPERON_IMPORTS], "nothing else may run"
        return Bad()

    with pytest.raises(SystemExit):
        waa.main(["--waa-repo", str(repo), "--out", str(tmp_path / "out")],
                 env_factory=lambda *a: calls.update(factory=1), run=run)
    err = capsys.readouterr().err
    assert "not importable by --operon-python" in err and "Nothing ran." in err
    assert calls["factory"] == 0 and not (tmp_path / "out").exists()


def test_the_desktop_size_floor_is_not_the_unsourced_100k() -> None:
    assert waa.DESKTOP_MIN_BYTES == 30_000


def test_kan_510_the_old_model_name_runs_as_3_6_flash(repo, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(bench_runner, "operon_model_id", lambda python, env, run: env["OPERON_DESKTOP_MODEL"])
    ran_with = []

    def run(cmd, env=None, **kw):
        ran_with.append(env["OPERON_DESKTOP_MODEL"])
        return Pre()

    code, _, _ = go(["--limit", "1", "--gemini-model", "gemini-3.5-flash"], repo, tmp_path, run=run)
    assert code == 0 and ran_with == ["gemini-3.6-flash"]
    rep = report(tmp_path)
    assert rep["model_id"] == "gemini-3.6-flash" and rep["label"] == "Gemini 3.6 Flash · Windows Agent Arena"


def operon_with_state(state: dict):
    """A fake operon run that saves ``state`` as the run's final state."""

    def run(cmd, env, **kw):
        run_id = "abcdef01"
        folder = Path(env["OPERON_RUNS_ROOT"]) / run_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "state.json").write_text(json.dumps(state), encoding="utf-8")
        done = Done()
        done.stdout = f"Run {run_id} started"
        return done

    return run


@pytest.mark.parametrize(("evaluate", "state", "code"), [
    (0.0, {"status": "failed", "failure_cause": "api_error", "failure_detail": "401 bad key"}, 1),
    (0.0, {"status": "succeeded", "stop_reason": "model_done"}, 0),
])
def test_kan_515_a_run_in_which_every_task_broke_down_fails(repo, tmp_path, capsys, evaluate, state, code) -> None:
    got, _, _ = go(["--limit", "2"], repo, tmp_path, env=FakeEnv(evaluate=evaluate), run=operon_with_state(state))
    assert got == code and len(report(tmp_path)["results"]) == 2
    assert ("::error::Every task broke down" in capsys.readouterr().out) is (code == 1)


def test_kan_515_one_real_failure_among_errors_is_a_score(repo, tmp_path) -> None:
    code, _, _ = go(["--limit", "3"], repo, tmp_path, env=FakeEnv(evaluate=0.0, fail_evaluate_on={1, 2}))
    assert code == 0 and [r["status"] for r in report(tmp_path)["results"]] == ["error", "error", "failed"]


@pytest.mark.parametrize("saved", [False, True])
def test_kan_515_an_operon_that_crashed_at_start_is_an_error_not_a_fail(repo, tmp_path, capsys, saved) -> None:
    """Exit 1 with no saved run state is a crash; with a saved state it is a failed run, scored as before."""
    env = FakeEnv(evaluate=0.0)
    failed_run = operon_with_state({"status": "failed", "stop_reason": "max_step_limit_reached"})

    def run(cmd, env=None, **kw):
        done = failed_run(cmd, env, **kw) if saved else Done()
        done.returncode, done.stderr = 1, "Traceback: api key hidden-value"
        return done

    code, _, _ = go(["--limit", "2"], repo, tmp_path, env=env, run=run)
    rows = report(tmp_path)["results"]
    said = capsys.readouterr().out
    if saved:
        assert code == 0 and [r["status"] for r in rows] == ["failed", "failed"]
        return
    assert code == 1 and [r["status"] for r in rows] == ["error", "error"]
    assert rows[0]["failure_cause"] == "bench_error"
    assert rows[0]["note"] == ("operon error: RuntimeError: operon run exited 1 before the run ended; "
                               "see the task log")
    assert "hidden-value" not in said + json.dumps(rows) and "::error::Every task broke down" in said
    assert "hidden-value" in Path(rows[0]["log"]).read_text(encoding="utf-8")


@pytest.mark.parametrize(("state", "how", "status"), [
    ({"status": "pending"}, "exit", "error"),
    ({"status": "running"}, "exit", "error"),
    ({"status": "pending"}, "timeout", "error"),
    ({"status": "running"}, "timeout", "timed_out"),
])
def test_kan_515_a_run_that_never_ended_broke_down(repo, tmp_path, state, how, status) -> None:
    saves = operon_with_state(state)

    def run(cmd, env=None, **kw):
        done = saves(cmd, env, **kw)
        if how == "timeout":
            raise subprocess.TimeoutExpired(cmd, 1, output=done.stdout, stderr="")
        done.returncode = 1
        return done

    code, _, _ = go(["--limit", "1"], repo, tmp_path, env=FakeEnv(evaluate=0.0), run=run)
    assert report(tmp_path)["results"][0]["status"] == status and code == (1 if status == "error" else 0)


def test_kan_515_every_load_check_names_the_same_operon_modules(repo, tmp_path) -> None:
    root = Path(__file__).resolve().parents[2] / "scripts"
    scripts = ("waa-vm/waa.sh", "osworld-vm/setup.sh", "osworld-vm/setup-v2.sh",
               "sanity-setup.sh")
    for name in scripts:
        text = (root / name).read_text(encoding="utf-8")
        assert re.findall(r'-c "(import operon[^"]*)"', text) == [bench_runner.OPERON_IMPORTS], name
    _, calls, _ = go(["--limit", "1"], repo, tmp_path)
    assert calls["preflight"] == 1  # go() counts only a probe that loads exactly these modules


def test_kan_507_each_task_is_given_its_cost_cap(repo, tmp_path, monkeypatch) -> None:
    caps: list[float] = []
    monkeypatch.setattr(bench_runner, "task_runner", lambda run, root, cap, hit: caps.append(cap) or run)
    go(["--limit", "1", "--max-task-cost-usd", "0.5"], repo, tmp_path)
    assert caps == [0.5]


# WAA's chrome task 7b6c7e24 (the parts task_config reads).
COOKIES_TASK = {
    "config": [
        {"type": "launch", "parameters": {"command": [
            "google-chrome", "--remote-debugging-port=1337", "--force-renderer-accessibility",
            "--disable-features=LockProfileCookieDatabase"]}},
        {"type": "launch", "parameters": {"command": ["socat", "tcp-listen:9222,fork", "tcp:localhost:1337"]}},
        {"type": "chrome_open_tabs", "parameters": {"urls_to_open": [
            "https://www.amazon.com", "https://www.amazon.com/s?k=huggingface+transformers+book"]}},
        {"type": "sleep", "parameters": {"seconds": 2}},
    ],
    "evaluator": {"func": "is_cookie_deleted", "result": {"type": "cookie_data", "dest": "Cookies"},
                  "expected": {"type": "rule", "rules": {"type": "domains", "domains": [".amazon.com"]}}},
}
CLOSE_CHROME = [
    {"type": "execute", "parameters": {"command": ["taskkill", "/IM", "chrome.exe"]}},
    {"type": "sleep", "parameters": {"seconds": 10}},
    {"type": "execute", "parameters": {"command": ["taskkill", "/IM", "chrome.exe", "/F"]}},
    {"type": "sleep", "parameters": {"seconds": 2}},
]


def write_task(repo: Path, config: dict, task: dict = SUBSET[0]) -> dict:
    folder = waa.client_dir(repo) / "evaluation_examples_windows" / "examples" / task["domain"]
    (folder / f"{task['id']}.json").write_text(json.dumps(config), encoding="utf-8")
    return task


def check_adjusted_cookies_task(config: dict) -> None:
    chrome, socat, load, settle = config["config"]
    assert chrome["parameters"]["command"] == COOKIES_TASK["config"][0]["parameters"]["command"] + [
        "--no-first-run", "https://www.amazon.com", "https://www.amazon.com/s?k=huggingface+transformers+book"]
    assert socat == COOKIES_TASK["config"][1] and settle == COOKIES_TASK["config"][3]
    assert load == {"type": "sleep", "parameters": {"seconds": 30}}
    assert config["evaluator"] == {**COOKIES_TASK["evaluator"], "postconfig": CLOSE_CHROME}


def test_kan_184_the_cookies_task_opens_its_tabs_at_launch_and_closes_chrome_to_score(repo) -> None:
    task = write_task(repo, COOKIES_TASK)
    path = next(waa.client_dir(repo).rglob(f"{task['id']}.json"))
    before = path.read_text(encoding="utf-8")
    check_adjusted_cookies_task(waa.task_config(repo, task))
    assert path.read_text(encoding="utf-8") == before  # WAA's file is not edited


def test_kan_184_a_list_result_keeps_the_postconfig_it_had(repo) -> None:
    kept = {"type": "sleep", "parameters": {"seconds": 1}}
    task = write_task(repo, {"evaluator": {"result": [{"type": "other"}, {"type": "cookie_data"}],
                                           "postconfig": [kept]}})
    assert waa.task_config(repo, task)["evaluator"]["postconfig"] == [kept, *CLOSE_CHROME]


@pytest.mark.parametrize("url", ["https://a.example/?x=1&y=2", "https://a.example/a b", "https://a.example/%20"])
def test_kan_184_a_url_cmd_would_change_leaves_the_steps(repo, url) -> None:
    config = {"config": [
        {"type": "launch", "parameters": {"command": ["google-chrome"]}},
        {"type": "chrome_open_tabs", "parameters": {"urls_to_open": ["https://a.example", url]}},
    ]}
    assert waa.task_config(repo, write_task(repo, config)) == config


@pytest.mark.parametrize("config", [
    {"config": [{"type": "chrome_open_tabs", "parameters": {"urls_to_open": ["https://a.example"]}},
                {"type": "launch", "parameters": {"command": ["google-chrome"]}}]},  # no launch before it
    {"config": [{"type": "launch", "parameters": {"command": ["msedge"]}},
                {"type": "sleep", "parameters": {"seconds": 2}}],
     "evaluator": {"result": {"type": "cookie_data_for_edge"}, "postconfig": [
         {"type": "sleep", "parameters": {"seconds": 1}}]}},
])
def test_kan_184_other_tasks_are_returned_as_they_are(repo, config) -> None:
    assert waa.task_config(repo, write_task(repo, config)) == config


def test_kan_184_env_reset_is_given_the_adjusted_config(repo, tmp_path) -> None:
    write_task(repo, COOKIES_TASK)
    given = []

    class Env(FakeEnv):
        def reset(self, task_config):
            given.append(task_config)
            return super().reset(task_config)

    code, _, _ = go(["--limit", "1"], repo, tmp_path, env=Env())
    assert code == 0 and len(given) == 1
    check_adjusted_cookies_task(given[0])


# WAA's Clock task 91A30BE9 (the parts task_config reads).
CLOCK_TASK = {
    "config": [
        {"type": "launch", "parameters": {"command": ["start", "ms-clock://"]}},
        {"type": "sleep", "parameters": {"seconds": 1}},
    ],
    "evaluator": {"result": {"type": "check_if_world_clock_exists", "city": "Munich", "country": "Germany"}},
}


def test_kan_184_the_clock_task_waits_for_clocks_first_start_update(repo) -> None:
    config = waa.task_config(repo, write_task(repo, CLOCK_TASK))
    waits = config["config"][2:]
    assert config["config"][:2] == CLOCK_TASK["config"] and config["evaluator"] == CLOCK_TASK["evaluator"]
    assert len(waits) == 4 and all(step["type"] == "execute" for step in waits)
    for step in waits:
        *shell, script = step["parameters"]["command"]
        assert shell == ["powershell", "-NoProfile", "-Command"]
        assert set(step["parameters"]) == {"command"}  # WAA's "until" has no limit: it would wait for ever
        assert '"' not in script and "AddSeconds(75)" in script  # WAA's server stops a command at 120 s
