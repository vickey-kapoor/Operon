"""evals/osworld.py --model (KAN-184 follow-up): the environment of a Claude or GPT run, with no network."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from evals import (
    bench_runner,
    osworld,
    osworld_full,
    osworld_v2,
    practice_desktop,
    sanity,
    waa,
)


def test_a_gemini_run_does_not_inherit_the_runners_backend(monkeypatch) -> None:
    monkeypatch.setenv("OPERON_DESKTOP_BACKEND", "model")
    monkeypatch.setenv("OPERON_MODEL_PROFILE", "claude-sonnet-5-5")
    env = osworld.operon_env("http://vm:5000", "/runs")
    assert env["OPERON_DESKTOP_BACKEND"] == "computer_use" and env["OPERON_MODEL_PROFILE"] == ""
    assert env["OPERON_ENVIRONMENT"] == "osworld" and env["OPERON_DESKTOP_PLATFORM"] == "linux"


@pytest.mark.parametrize("profile", ["claude-sonnet-5-6", "claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2",
                                     "openai-computer-use", "gpt-6.2-sol", "gpt-6.3-astra"])
def test_a_model_run_selects_the_model_backend(profile) -> None:
    env = osworld.operon_env("http://vm:5000", "/runs", profile)
    assert env["OPERON_DESKTOP_BACKEND"] == "model" and env["OPERON_MODEL_PROFILE"] == profile
    assert env["OPERON_OSWORLD_URL"] == "http://vm:5000" and env["OPERON_TOOLS"] == "off"


def test_the_allow_list_names_real_registry_profiles() -> None:
    from operon.agent.backends.model_adapter.registry import load_registry

    assert set(bench_runner.MODEL_LABELS) <= set(load_registry())


class _FakeEnv:
    vm_ip, server_port = "1.2.3.4", 5000

    def reset(self, task_config): ...

    def evaluate(self):
        return 1.0


class _Done:
    def __init__(self, returncode=0, stdout=""):
        self.returncode, self.stdout, self.stderr = returncode, stdout, ""


def _stub_task(monkeypatch) -> None:
    task = {"domain": "chrome", "id": "abcd1234", "instruction": "x"}
    monkeypatch.setattr(osworld, "load_subset", lambda *a: [task])
    monkeypatch.setattr(osworld, "task_config", lambda repo, t: {})
    monkeypatch.setattr(bench_runner, "wait_for_desktop", lambda url, **kw: True)
    monkeypatch.setattr(bench_runner.time, "sleep", lambda s: None)


def _read_report(tmp_path: Path) -> dict:
    return json.loads(next((tmp_path / "out").glob("osworld-*.json")).read_text("utf-8"))


def _run_with_option(tmp_path, monkeypatch, option, value):
    _stub_task(monkeypatch)
    seen = {}

    def fake_run(cmd, env, **kw):
        seen["env"] = env
        return _Done()

    code = osworld.main(
        ["--osworld-repo", str(tmp_path), option, value, "--out", str(tmp_path / "out")],
        env_factory=lambda repo: _FakeEnv(), run=fake_run,
    )
    assert code == 0
    return seen["env"], _read_report(tmp_path)


def test_main_passes_the_model_and_records_it(tmp_path, monkeypatch) -> None:
    env, report = _run_with_option(tmp_path, monkeypatch, "--model", "claude-sonnet-5-5")
    assert env["OPERON_MODEL_PROFILE"] == "claude-sonnet-5-5"
    assert report["model"] == "claude-sonnet-5-5" and report["label"] == "Claude Sonnet 5.5 · OSWorld"
    assert report["model_id"] is None  # KAN-306: the profile is already in "model"; the Operon interpreter is not asked
    # KAN-287: the dashboard keys the run on this stamp (live_bench format).
    assert re.fullmatch(r"\d{8}T\d{6}Z", report["started_at"])
    assert (report["tasks_planned"], report["complete"], report["budget_stop"]) == (1, True, None)
    assert report["summary"]["mean_seconds"] == report["results"][0]["seconds"]


def test_main_refuses_an_unknown_model(tmp_path, capsys) -> None:
    with pytest.raises(SystemExit):
        osworld.main(["--osworld-repo", str(tmp_path), "--model", "claude-sonnet-5"], env_factory=lambda r: None)
    assert "--model must be one of" in capsys.readouterr().err


def test_the_done_check_is_off_unless_asked_even_if_the_runner_has_it_on(monkeypatch) -> None:
    monkeypatch.setenv("OPERON_DONE_CHECK", "on")
    assert osworld.operon_env("http://vm:5000", "/runs")["OPERON_DONE_CHECK"] == "off"
    assert osworld.operon_env("http://vm:5000", "/runs", done_check=True)["OPERON_DONE_CHECK"] == "on"


def test_main_passes_the_done_check_and_records_it(tmp_path, monkeypatch) -> None:
    env, report = _run_with_option(tmp_path, monkeypatch, "--done-check", "on")
    assert env["OPERON_DONE_CHECK"] == "on"
    assert report["done_check"] is True and report["label"] == "Gemini 3.5 Flash-Lite · OSWorld · done check"
    assert report["results"][0]["done_checks"] == {}


def test_hybrid_is_off_unless_asked_even_if_the_runner_has_tools_and_structure_on(monkeypatch) -> None:
    """KAN-276: both vars are set either way, so a run never inherits the runner's own settings."""
    monkeypatch.setenv("OPERON_TOOLS", "all")
    monkeypatch.setenv("OPERON_STRUCTURE", "on")
    env = osworld.operon_env("http://vm:5000", "/runs")
    assert (env["OPERON_TOOLS"], env["OPERON_STRUCTURE"]) == ("off", "off")


def test_hybrid_on_turns_on_tools_and_structure(monkeypatch) -> None:
    monkeypatch.delenv("OPERON_TOOLS", raising=False)
    monkeypatch.delenv("OPERON_STRUCTURE", raising=False)
    env = osworld.operon_env("http://vm:5000", "/runs", hybrid=True)
    assert (env["OPERON_TOOLS"], env["OPERON_STRUCTURE"]) == ("all", "on")
    assert env["OPERON_DONE_CHECK"] == "off" and env["OPERON_ENVIRONMENT"] == "osworld"


def _guard_after(env: dict[str, str], monkeypatch, path: str, tmp_path: Path) -> str | None:
    """What Operon's file guard says about a read_file of ``path`` in a run with ``env``."""
    from types import SimpleNamespace

    from operon.agent.policy.file_guard import blocked_file_path
    from operon.models.policy import ActionType

    for key, value in env.items():
        monkeypatch.setenv(key, value)
    action = SimpleNamespace(action_type=ActionType.TOOL, tool="read_file", tool_args={"path": path})
    return blocked_file_path(action, intent="Rename the quarterly report", run_dir=tmp_path / "run")


@pytest.mark.skipif(sys.platform == "win32", reason="OSWorld runs from a Linux runner; these are its POSIX paths")
@pytest.mark.parametrize("path", ["/home/user/Desktop/notes.txt", "Desktop", "~/Documents/a.csv", "/tmp/out.txt"])
def test_a_hybrid_run_lets_the_file_tools_reach_the_task_vms_files(monkeypatch, tmp_path, path) -> None:
    """KAN-276: the file guard waits for a person on a path the task does not name, and auto mode never answers it,
    so before these roots the first file call ended a hybrid task."""
    monkeypatch.delenv("OPERON_ALLOWED_FILE_ROOTS", raising=False)
    env = osworld.operon_env("http://vm:5000", str(tmp_path), hybrid=True)
    assert _guard_after(env, monkeypatch, path, tmp_path) is None


def test_a_hybrid_run_still_stops_file_tools_outside_home_and_tmp(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("OPERON_ALLOWED_FILE_ROOTS", raising=False)
    env = osworld.operon_env("http://vm:5000", str(tmp_path), hybrid=True)
    assert _guard_after(env, monkeypatch, "/etc/passwd", tmp_path) == "/etc/passwd"


def test_a_vision_only_run_allows_no_extra_file_roots_even_if_the_runner_has_some(monkeypatch) -> None:
    monkeypatch.setenv("OPERON_ALLOWED_FILE_ROOTS", "/")
    assert osworld.operon_env("http://vm:5000", "/runs")["OPERON_ALLOWED_FILE_ROOTS"] == ""


def _hybrid_main(tmp_path, monkeypatch, argv, *, import_ok=True, import_raises=False, seen=None):
    """Run main with a fake ``run``: the guard's import check answers ``import_ok``; a task run records its env."""
    seen = {} if seen is None else seen
    seen.update({"guard": [], "envs": [], "factory": 0})

    def fake_run(cmd, env=None, **kw):
        if cmd[1:2] == ["-c"] and "get_settings" in cmd[2]:
            return _Done(stdout="gemini-x\n")  # the model id question (KAN-306), not the guard
        if cmd[1:2] == ["-c"]:
            seen["guard"].append(cmd)
            if import_raises:
                raise FileNotFoundError(cmd[0])
            return _Done(returncode=0 if import_ok else 1)
        seen["envs"].append(env)
        return _Done()

    def factory(repo):
        seen["factory"] += 1
        return _FakeEnv()

    _stub_task(monkeypatch)
    code = osworld.main(["--osworld-repo", str(tmp_path), "--operon-python", "/opt/operon/python",
                         "--out", str(tmp_path / "out"), *argv], env_factory=factory, run=fake_run)
    return code, seen


def test_main_passes_hybrid_and_records_it(tmp_path, monkeypatch) -> None:
    code, seen = _hybrid_main(tmp_path, monkeypatch, ["--hybrid", "on", "--done-check", "on"])
    assert code == 0 and seen["factory"] == 1
    assert seen["guard"] == [["/opt/operon/python", "-c",
                              "import operon.environments.osworld_tools, operon.environments.osworld_structure"]]
    assert (seen["envs"][0]["OPERON_TOOLS"], seen["envs"][0]["OPERON_STRUCTURE"]) == ("all", "on")
    report = _read_report(tmp_path)
    assert report["hybrid"] is True and report["label"] == "Gemini 3.5 Flash-Lite · OSWorld · hybrid · done check"


def test_main_without_hybrid_records_it_off_and_skips_the_check(tmp_path, monkeypatch) -> None:
    code, seen = _hybrid_main(tmp_path, monkeypatch, [])
    assert code == 0 and seen["guard"] == []
    assert (seen["envs"][0]["OPERON_TOOLS"], seen["envs"][0]["OPERON_STRUCTURE"]) == ("off", "off")
    report = _read_report(tmp_path)
    assert report["hybrid"] is False and report["label"] == "Gemini 3.5 Flash-Lite · OSWorld"


@pytest.mark.parametrize("failure", ["exit", "raises"])
def test_hybrid_stops_before_any_task_without_the_osworld_tool_runner(tmp_path, monkeypatch, capsys, failure) -> None:
    """KAN-276: without KAN-273, every task would fail Operon's environment check, so nothing may start."""
    seen: dict = {}
    with pytest.raises(SystemExit):
        _hybrid_main(tmp_path, monkeypatch, ["--hybrid", "on"], import_ok=False, import_raises=failure == "raises",
                     seen=seen)
    err = capsys.readouterr().err
    assert "KAN-273" in err and "Nothing ran" in err
    assert len(seen["guard"]) == 1 and seen["factory"] == 0 and seen["envs"] == []
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("model", ["claude-sonnet-5-5", "openai-computer-use"])
def test_hybrid_with_a_registry_model_is_refused_before_the_check_and_any_vm(tmp_path, monkeypatch, capsys,
                                                                             model) -> None:
    """KAN-276: the model adapter gets no tool or structure declarations, so hybrid would silently run vision-only."""
    seen: dict = {}
    with pytest.raises(SystemExit):
        _hybrid_main(tmp_path, monkeypatch, ["--hybrid", "on", "--model", model], seen=seen)
    err = capsys.readouterr().err
    assert "Gemini only for now (KAN-276)" in err and "Nothing ran" in err
    assert seen["guard"] == [] and seen["factory"] == 0 and seen["envs"] == []
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("flag", ["--list", "--job-minutes"])
def test_free_commands_stay_free_with_hybrid_and_a_model(monkeypatch, flag) -> None:
    def no_run(*a, **kw):
        raise AssertionError("a free command ran something")

    monkeypatch.setattr(osworld, "load_subset", lambda *a: [{"domain": "chrome", "id": "abcd1234", "instruction": "x"}])
    assert osworld.main([flag, "--hybrid", "on", "--model", "claude-sonnet-5-5"], env_factory=lambda r: None,
                        run=no_run) == 0


@pytest.mark.parametrize("flag", ["--list", "--job-minutes"])
def test_free_commands_never_run_the_hybrid_check(tmp_path, monkeypatch, flag) -> None:
    def no_run(*a, **kw):
        raise AssertionError("a free command ran something")

    monkeypatch.setattr(osworld, "load_subset", lambda *a: [{"domain": "chrome", "id": "abcd1234", "instruction": "x"}])
    assert osworld.main([flag, "--hybrid", "on"], env_factory=lambda r: None, run=no_run) == 0


def test_a_task_result_carries_the_runs_done_check_counts(tmp_path) -> None:
    run_dir = tmp_path / "r1"
    run_dir.mkdir()
    (run_dir / "state.json").write_text(json.dumps({"done_checks": {"checked": 2, "rejected": 1, "accepted": 1}}), "utf-8")
    assert bench_runner.run_done_checks("r1", tmp_path) == {"checked": 2, "rejected": 1, "accepted": 1}
    assert bench_runner.run_done_checks("missing", tmp_path) == {} and bench_runner.run_done_checks(None, tmp_path) == {}


def test_a_cost_cap_stop_is_recorded_as_budget_stop(tmp_path, monkeypatch) -> None:
    tasks = [{"domain": "chrome", "id": f"id{i}", "instruction": "x"} for i in range(3)]
    monkeypatch.setattr(osworld, "load_subset", lambda *a: tasks)
    monkeypatch.setattr(osworld, "task_config", lambda repo, t: {})
    monkeypatch.setattr(bench_runner, "wait_for_desktop", lambda url, **kw: True)
    monkeypatch.setattr(bench_runner.time, "sleep", lambda s: None)
    monkeypatch.setattr(bench_runner, "run_cost", lambda *a: 2.0)

    osworld.main(["--osworld-repo", str(tmp_path), "--max-cost-usd", "3", "--out", str(tmp_path / "out")],
                 env_factory=lambda repo: _FakeEnv(), run=lambda *a, **k: _Done())
    report = _read_report(tmp_path)
    assert report["tasks_planned"] == 3 and len(report["results"]) == 2
    assert report["budget_stop"]["tasks_run"] == 2 and report["budget_stop"]["limit_usd"] == 3
    assert report["complete"] is True


def test_a_crash_in_the_task_loop_leaves_the_report_incomplete(tmp_path, monkeypatch) -> None:
    tasks = [{"domain": "chrome", "id": f"id{i}", "instruction": "x"} for i in range(2)]
    monkeypatch.setattr(osworld, "load_subset", lambda *a: tasks)
    monkeypatch.setattr(osworld, "task_config", lambda repo, t: {})

    def interrupted(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(osworld, "run_one", interrupted)
    with pytest.raises(KeyboardInterrupt):
        osworld.main(["--osworld-repo", str(tmp_path), "--out", str(tmp_path / "out")], env_factory=lambda repo: _FakeEnv())
    report = _read_report(tmp_path)
    assert report["complete"] is False and report["tasks_planned"] == 2 and report["suite_size"] == 2


def _drive(tmp_path, monkeypatch, run):
    monkeypatch.setattr(bench_runner, "checkout_commit", lambda: "f" * 40)
    _stub_task(monkeypatch)
    code = osworld.main(["--osworld-repo", str(tmp_path), "--out", str(tmp_path / "out"),
                         "--operon-python", "operon-py"], env_factory=lambda repo: _FakeEnv(), run=run)
    assert code == 0
    return _read_report(tmp_path)


def test_main_without_a_model_asks_the_operon_interpreter_for_the_model_id(tmp_path, monkeypatch) -> None:
    """KAN-306: the report names the model and the commit it ran, for the dashboard to read."""
    asked = []

    def run(cmd, env=None, **kw):
        if "-c" in cmd:
            asked.append((cmd[0], env["OPERON_DESKTOP_BACKEND"], kw.get("timeout")))
            return _Done(stdout="gemini-test-model\n")
        return _Done()

    report = _drive(tmp_path, monkeypatch, run)
    assert report["model_id"] == "gemini-test-model"
    assert report["git_sha"] == "f" * 40
    assert asked == [("operon-py", "computer_use", 30)]


@pytest.mark.parametrize("failure", ["exit", "oserror", "timeout"])
def test_a_failed_model_id_question_still_writes_the_report(tmp_path, monkeypatch, failure) -> None:
    """KAN-510: the report names the model the run set, never nothing (the dashboard reads that as the old default)."""
    def run(cmd, env=None, **kw):
        if "-c" in cmd:
            if failure == "oserror":
                raise OSError("no such python")
            if failure == "timeout":
                raise subprocess.TimeoutExpired(cmd, 30)
            return _Done(returncode=1, stdout="")
        return _Done()

    report = _drive(tmp_path, monkeypatch, run)
    assert report["model_id"] == bench_runner.DEFAULT_GEMINI_MODEL and report["complete"] is True


@pytest.mark.parametrize(("gemini_model", "profile", "expected"), [
    ("", "", "gemini-3.5-flash-lite"), ("gemini-3.8-flash", "", "gemini-3.8-flash"), ("", "claude-sonnet-5-5", None)])
def test_an_unreadable_model_id_is_the_model_the_run_sets(capsys, gemini_model, profile, expected) -> None:
    args = argparse.Namespace(model=profile, gemini_model=gemini_model, operon_python="py")
    assert bench_runner.read_model_id(args, {}, lambda cmd, **kw: _Done(returncode=1), "model id") == expected
    out = capsys.readouterr().out
    assert (f"records {expected}, the model this run sets" in out) if expected else not out


def test_an_unreadable_model_id_prints_one_warning(tmp_path, monkeypatch, capsys) -> None:
    def run(cmd, env=None, **kw):
        return _Done(returncode=1) if "-c" in cmd else _Done()

    _drive(tmp_path, monkeypatch, run)
    out = capsys.readouterr().out
    assert out.count("::warning::Could not read the OSWorld model id") == 1


def test_a_readable_model_id_prints_no_warning(tmp_path, monkeypatch, capsys) -> None:
    _drive(tmp_path, monkeypatch, lambda cmd, env=None, **kw: _Done(stdout="m\n") if "-c" in cmd else _Done())
    assert "::warning::" not in capsys.readouterr().out


def test_the_model_id_question_loads_the_env_files_before_the_settings() -> None:
    """KAN-306 (review): the child of ``operon run`` loads .env and the user key file, so the question must too,
    and it must not touch the OS credential store."""
    seen: list[str] = []

    def run(cmd, **kw):
        seen.append(cmd[2])
        return _Done(stdout="m\n")

    bench_runner.operon_model_id("py", {}, run)
    code = seen[0]
    assert "load_dotenv(" in code and "load_user_env()" in code
    assert code.index("load_user_env()") < code.index("get_settings()")
    assert "load_stored_keys" not in code


def test_main_never_imports_operon_settings_in_its_own_process(tmp_path, monkeypatch) -> None:
    """KAN-306 (Codex on #497): OSWorld's Python has no Operon, so main must not import it."""
    monkeypatch.setitem(sys.modules, "operon.core.settings", None)  # an import now raises ImportError

    def run(cmd, env=None, **kw):
        return _Done(stdout="gemini-test-model\n") if "-c" in cmd else _Done()

    report = _drive(tmp_path, monkeypatch, run)
    assert report["model_id"] == "gemini-test-model"


def test_operon_model_id_runs_the_given_python_once(tmp_path, monkeypatch) -> None:
    calls = []
    assert bench_runner.operon_model_id("py", {}, lambda cmd, **kw: calls.append(cmd) or _Done(stdout="m\n")) == "m"
    assert len(calls) == 1 and calls[0][0] == "py"


def test_checkout_commit_is_none_when_git_fails() -> None:
    def boom(*a, **k):
        raise OSError("no git")

    assert bench_runner.checkout_commit(boom) is None


# --- save_recordings (KAN-249) -------------------------------------------------------------------------------


def _result(run_id: str | None, task_id: str = "abcd1234-ffff") -> dict:
    return {"domain": "chrome", "id": task_id, "score": 1.0, "passed": True, "run_id": run_id}


def test_save_recordings_calls_the_operon_python_and_writes_the_metadata(tmp_path: Path) -> None:
    (tmp_path / "osworld-runs" / "r1").mkdir(parents=True)
    calls: list[list[str]] = []

    def run(cmd, **kw):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout='{"task": "osw_abcd1234", "steps": []}', stderr="")

    made = osworld.save_recordings([_result("r1"), _result(None, "nope0000")], tmp_path, "/operon/python", run=run,
                                   git_sha="a" * 40)
    assert made == 1 and len(calls) == 1
    assert calls[0][:4] == ["/operon/python", "-m", "evals.replay", "record"]
    assert calls[0][calls[0].index("--task") + 1] == "osw_abcd1234" and calls[0][calls[0].index("--mode") + 1] == "desktop"
    saved = json.loads((tmp_path / "recordings" / "osw_abcd1234.json").read_text(encoding="utf-8"))
    assert saved["task"] == "osw_abcd1234"
    assert saved["osworld"] == {"domain": "chrome", "id": "abcd1234-ffff", "score": 1.0, "passed": True,
                                "git_sha": "a" * 40}


def test_save_recordings_skips_a_done_check_run(tmp_path: Path) -> None:
    (tmp_path / "osworld-runs" / "r1").mkdir(parents=True)
    calls: list[list[str]] = []

    def run(cmd, **kw):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout='{"task": "osw_abcd1234"}', stderr="")

    assert osworld.save_recordings([_result("r1")], tmp_path, "py", run=run, done_check=True) == 0
    assert calls == [] and not (tmp_path / "recordings").exists()


def test_save_recordings_survives_a_failed_record(tmp_path: Path, capsys) -> None:
    for name in ("r1", "r2"):
        (tmp_path / "osworld-runs" / name).mkdir(parents=True)
    replies = iter([subprocess.CompletedProcess([], 1, stdout="", stderr="cannot record: full harness"),
                    subprocess.CompletedProcess([], 0, stdout='{"task": "osw_two00000"}', stderr="")])

    def run(cmd, **kw):
        return next(replies)

    made = osworld.save_recordings([_result("r1", "one00000-x"), _result("r2", "two00000-x")], tmp_path, "py", run=run)
    assert made == 1
    assert not (tmp_path / "recordings" / "osw_one00000.json").exists()
    assert (tmp_path / "recordings" / "osw_two00000.json").is_file()
    assert "no recording for one00000" in capsys.readouterr().out


def test_save_recordings_never_raises_on_bad_output_or_a_hung_record(tmp_path: Path) -> None:
    (tmp_path / "osworld-runs" / "r1").mkdir(parents=True)

    def garbage(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 0, stdout="not json", stderr="")

    def hang(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 300)

    assert osworld.save_recordings([_result("r1")], tmp_path, "py", run=garbage) == 0
    assert osworld.save_recordings([_result("r1")], tmp_path, "py", run=hang) == 0


# --- KAN-361: the newest model of each provider -------------------------------------------------


def test_every_model_label_is_a_registry_profile_and_the_new_ones_are_listed() -> None:
    from operon.agent.backends.model_adapter.registry import load_registry

    assert set(bench_runner.MODEL_LABELS) <= set(load_registry())
    assert {"claude-opus-5-5", "claude-fable-5-2", "gpt-6.2-sol", "gpt-6.3-astra"} <= set(bench_runner.MODEL_LABELS)
    assert bench_runner.MODEL_LABELS["openai-computer-use"] == "GPT computer use"  # the old cell keeps its name
    assert set(bench_runner.GEMINI_MODELS) == {"gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash", "gemini-4-carbon"}


def test_gemini_model_sets_the_desktop_model_and_nothing_else_does(monkeypatch) -> None:
    monkeypatch.setenv("OPERON_DESKTOP_MODEL", "runner-own-model")
    assert osworld.operon_env("http://vm:5000", "/runs", gemini_model="gemini-3.8-flash")["OPERON_DESKTOP_MODEL"] == "gemini-3.8-flash"
    # An empty model is the default Gemini, never the runner's own setting (KAN-361, Fable review on #504).
    assert osworld.operon_env("http://vm:5000", "/runs")["OPERON_DESKTOP_MODEL"] == bench_runner.DEFAULT_GEMINI_MODEL
    assert osworld.operon_env("http://vm:5000", "/runs", gemini_model="")["OPERON_DESKTOP_MODEL"] != "runner-own-model"


def test_main_passes_the_gemini_model_asks_for_its_id_and_labels_the_report(tmp_path, monkeypatch) -> None:
    asked, tasks_ran_with = [], []
    monkeypatch.setenv("OPERON_DESKTOP_MODEL", "runner-own-model")  # the runner's own setting must not leak in

    def fake_run(cmd, env=None, **kw):
        if "-c" in cmd:
            asked.append(env["OPERON_DESKTOP_MODEL"])
            return _Done(stdout=env["OPERON_DESKTOP_MODEL"] + "\n")
        tasks_ran_with.append(env["OPERON_DESKTOP_MODEL"])  # the task's own `operon run` (Codex on #504)
        return _Done()

    monkeypatch.setattr(bench_runner, "checkout_commit", lambda: "f" * 40)
    _stub_task(monkeypatch)
    code = osworld.main(["--osworld-repo", str(tmp_path), "--out", str(tmp_path / "out"), "--operon-python", "operon-py",
                         "--gemini-model", "gemini-3.8-flash"], env_factory=lambda repo: _FakeEnv(), run=fake_run)
    assert code == 0 and asked == ["gemini-3.8-flash"]
    assert tasks_ran_with == ["gemini-3.8-flash"]
    report = _read_report(tmp_path)
    assert report["model_id"] == "gemini-3.8-flash" and report["label"] == "Gemini 3.8 Flash · OSWorld"
    assert report["password_line"] is True  # KAN-540


@pytest.mark.parametrize("extra", [[], ["--gemini-model", "gemini-4-carbon"]])
def test_kan_401_main_gives_the_task_and_the_probe_the_default_endpoints_not_the_shells(tmp_path, monkeypatch, extra) -> None:
    seen = []
    for name in ("OPERON_MODEL_REGISTRY", "GEMINI_API_BASE_URL", "ANTHROPIC_API_BASE_URL", "OPENAI_API_BASE_URL"):
        monkeypatch.setenv(name, "https://inherited-from-the-runner.example/v1")

    def fake_run(cmd, env=None, **kw):
        seen.append(("probe" if "-c" in cmd else "task", env))
        return _Done(stdout="a-model-id\n")

    monkeypatch.setattr(bench_runner, "checkout_commit", lambda: "f" * 40)
    _stub_task(monkeypatch)
    code = osworld.main(["--osworld-repo", str(tmp_path), "--out", str(tmp_path / "out"), "--operon-python", "operon-py", *extra],
                        env_factory=lambda repo: _FakeEnv(), run=fake_run)
    assert code == 0 and {kind for kind, _ in seen} == {"probe", "task"}
    for _kind, env in seen:
        assert env["OPERON_MODEL_REGISTRY"] == "" and env["OPENAI_API_BASE_URL"] == ""
        assert env["GEMINI_API_BASE_URL"] == bench_runner.GEMINI_API_BASE_URL
        assert env["ANTHROPIC_API_BASE_URL"] == bench_runner.ANTHROPIC_API_BASE_URL


@pytest.mark.parametrize(("argv", "message"), [
    (["--gemini-model", "gemini-9"], "--gemini-model must be one of"),
    (["--gemini-model", "gemini-3.8-flash", "--model", "claude-sonnet-5-5"], "--gemini-model is for Gemini runs"),
])
def test_main_refuses_a_wrong_gemini_model_before_anything_runs(tmp_path, capsys, argv, message) -> None:
    with pytest.raises(SystemExit):
        osworld.main(["--osworld-repo", str(tmp_path), *argv], env_factory=lambda r: pytest.fail("a VM was started"))
    err = capsys.readouterr().err
    assert message in err and "Nothing ran." in err


@pytest.mark.parametrize(("extra", "saved"), [
    ([], True),
    (["--gemini-model", "gemini-3.5-flash-lite"], True),
    (["--gemini-model", "gemini-3.5-flash"], False),  # the old name of 3.6 Flash (KAN-510), no longer the default
    (["--gemini-model", "gemini-3.6-flash"], False),
    (["--gemini-model", "gemini-4-carbon"], False),
    (["--gemini-model", "gemini-3.8-flash"], False),
])
def test_recordings_are_saved_only_for_the_default_gemini_model(tmp_path, monkeypatch, extra, saved) -> None:
    # The free replay's expected_score baseline is the default Gemini model (KAN-361), so another model saves none.
    calls = []
    monkeypatch.setattr(bench_runner, "checkout_commit", lambda: "f" * 40)
    _stub_task(monkeypatch)
    monkeypatch.setattr(osworld, "save_recordings", lambda *a, **kw: calls.append(kw) or 0)
    monkeypatch.setenv("OPERON_DESKTOP_MODEL", "runner-own-model")
    code = osworld.main(["--osworld-repo", str(tmp_path), "--out", str(tmp_path / "out"), "--operon-python", "operon-py", *extra],
                        env_factory=lambda repo: _FakeEnv(), run=lambda cmd, env=None, **kw: _Done(stdout="m\n"))
    assert code == 0 and bool(calls) is saved


def test_kan_373_every_model_setting_is_set_not_inherited(monkeypatch) -> None:
    from operon.core.settings import Settings

    for name in ("OPERON_DESKTOP_MODEL", "GEMINI_MODEL", "OPERON_DONE_CHECK_MODEL",
                 "OPERON_INTENT_CHECK", "OPERON_INTENT_CHECK_MODEL", "OPERON_SUBTASK_PLANNER",
                 "OPERON_SUBTASK_PLANNER_MODEL"):
        monkeypatch.setenv(name, "inherited-from-the-runner")
    env = osworld.operon_env("http://vm:5000", "/runs")
    assert env["OPERON_DESKTOP_MODEL"] == env["GEMINI_MODEL"] == bench_runner.DEFAULT_GEMINI_MODEL
    assert env["OPERON_DONE_CHECK_MODEL"] == "gemini-3.5-flash-lite" == bench_runner.DONE_CHECK_MODEL
    assert env["OPERON_INTENT_CHECK"] == "off" and env["OPERON_INTENT_CHECK_MODEL"] == bench_runner.INTENT_CHECK_MODEL
    clean = Settings.from_env({})
    assert clean.done_check_model == env["OPERON_DONE_CHECK_MODEL"]
    assert clean.intent_check_model == env["OPERON_INTENT_CHECK_MODEL"]
    assert env["OPERON_SUBTASK_PLANNER"] == "off" and clean.subtask_planner is False
    assert clean.subtask_planner_model == env["OPERON_SUBTASK_PLANNER_MODEL"] == bench_runner.SUBTASK_PLANNER_MODEL
    chosen = osworld.operon_env("http://vm:5000", "/runs", gemini_model="gemini-4-carbon")
    assert chosen["GEMINI_MODEL"] == chosen["OPERON_DESKTOP_MODEL"] == "gemini-4-carbon"


def test_kan_401_the_registry_and_model_endpoints_are_set_not_inherited(monkeypatch) -> None:
    from operon.core.settings import Settings

    for name in ("OPERON_MODEL_REGISTRY", "GEMINI_API_BASE_URL", "ANTHROPIC_API_BASE_URL", "OPENAI_API_BASE_URL"):
        monkeypatch.setenv(name, "https://inherited-from-the-runner.example/v1")
    clean = Settings.from_env({})
    for kwargs in ({}, {"model": "claude-sonnet-5-5"}, {"gemini_model": "gemini-4-carbon"}):
        env = osworld.operon_env("http://vm:5000", "/runs", **kwargs)
        assert env["OPERON_MODEL_REGISTRY"] == clean.model_registry == ""
        assert env["GEMINI_API_BASE_URL"] == clean.gemini_api_base_url
        assert env["ANTHROPIC_API_BASE_URL"] == clean.anthropic_api_base_url
        assert env["OPENAI_API_BASE_URL"] == clean.openai_api_base_url == ""


def test_kan_510_the_old_model_name_runs_and_is_labelled_as_3_6_flash(tmp_path, monkeypatch) -> None:
    ran_with = []

    def fake_run(cmd, env=None, **kw):
        ran_with.append((env["OPERON_DESKTOP_MODEL"], env["GEMINI_MODEL"]))
        return _Done(stdout=env["OPERON_DESKTOP_MODEL"] + "\n")

    monkeypatch.setattr(bench_runner, "checkout_commit", lambda: "f" * 40)
    monkeypatch.setattr(osworld, "save_recordings", lambda *a, **kw: 0)
    _stub_task(monkeypatch)
    code = osworld.main(["--osworld-repo", str(tmp_path), "--out", str(tmp_path / "out"), "--operon-python", "operon-py",
                         "--gemini-model", "gemini-3.5-flash"], env_factory=lambda repo: _FakeEnv(), run=fake_run)
    assert code == 0 and ran_with and set(ran_with) == {("gemini-3.6-flash", "gemini-3.6-flash")}
    report = _read_report(tmp_path)
    assert report["model_id"] == "gemini-3.6-flash" and report["label"] == "Gemini 3.6 Flash · OSWorld"


def test_kan_515_an_osworld_run_of_only_errors_exits_1_with_its_report_saved(tmp_path, monkeypatch, capsys) -> None:
    _stub_task(monkeypatch)

    def broken(*_: object) -> float:
        raise RuntimeError("no VM")

    monkeypatch.setattr(_FakeEnv, "evaluate", broken)
    code = osworld.main(["--osworld-repo", str(tmp_path), "--out", str(tmp_path / "out")],
                        env_factory=lambda repo: _FakeEnv(), run=lambda *a, **k: _Done())
    assert code == 1 and _read_report(tmp_path)["results"][0]["status"] == "error"
    assert "::error::Every task broke down" in capsys.readouterr().out


def test_kan_515_run_suite_still_returns_0_unless_asked(tmp_path, capsys) -> None:
    """The OSWorld 2.0 child calls ``run_suite`` and must hand its report back with 0."""
    args = argparse.Namespace(out=str(tmp_path), done_check="off", model="", gemini_model="", max_cost_usd=0.0,
                              hybrid="off", running_plan="off", planner="", done_proof="off",
                              exact_task="off")

    def run_task(env, task, **_):
        return bench_runner.error_result(task, "setup error: x", "RuntimeError: x")

    task = {"domain": "chrome", "id": "abcd1234"}
    assert bench_runner.run_suite(osworld.SPEC, args, [task], suite_size=1, model_id=None, env_factory=object,
                                  run_task=run_task) == 0
    assert "::error::" not in capsys.readouterr().out


@pytest.mark.parametrize("name", ["osworld-bench", "osworld-full-bench", "grounding", "mind2web", "webarena", "webgames", "vpi-bench", "waa-bench"])
def test_kan_515_the_workflow_step_fails_when_the_runner_does(name) -> None:
    """GitHub's default shell has no pipefail, so ``| tee`` would hide the runner's exit 1."""
    workflow = Path(__file__).resolve().parents[2] / f".github/workflows/{name}.yml"
    jobs = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]
    # WAA's runner is ``python -m evals.waa`` inside its container, started by ``waa.sh run``.
    runner = re.compile(r"(?:-m evals\.\w+|waa\.sh run)\b[^\n]*\| tee ")
    piped = []
    for job in jobs.values():
        for step in job.get("steps", []):
            script = step.get("run", "").replace("\\\n", " ")  # join continued lines
            found = runner.search(script)
            if found:
                piped.append(script[:found.start()])
    assert piped and all("set -o pipefail" in before for before in piped)


# --- KAN-516: the running plan and the planner model ---------------------------------------------

_PLANNING_VARS = ("OPERON_RUNNING_PLAN", "OPERON_SUBTASK_PLANNER", "OPERON_DONE_PROOF")


def _planning(env: dict[str, str]) -> tuple[str, ...]:
    return tuple(env[name] for name in _PLANNING_VARS)


def test_the_planning_and_proof_switches_are_off_whatever_the_shell_holds(monkeypatch) -> None:
    for name in _PLANNING_VARS:
        monkeypatch.setenv(name, "on")
    envs = [osworld.operon_env("http://vm:5000", "/runs"), osworld_full.operon_env("http://vm:5000", "/runs"),
            bench_runner.desktop_env(osworld_v2.SPEC, "http://vm:5000"), bench_runner.desktop_env(waa.SPEC, "http://vm:5000"),
            bench_runner.benchmark_env("browser", extra={}, runs_root=None, model="", gemini_model="", done_check=False)]
    assert [_planning(env) for env in envs] == [("off", "off", "off")] * 5
    assert not (osworld_full.SPEC.planning or osworld_v2.SPEC.planning or waa.SPEC.planning)


@pytest.mark.parametrize(("kwargs", "expected"), [
    ({"running_plan": True}, ("on", "off", "off")),
    ({"planner": "claude-sonnet-5-5"}, ("off", "on", "off")),
    ({"running_plan": True, "hybrid": True}, ("on", "off", "off")),
    ({"planner": "claude-sonnet-5-5", "hybrid": True}, ("off", "on", "off")),
    ({"done_proof": True}, ("off", "off", "on")),
    ({"done_proof": True, "running_plan": True, "hybrid": True, "done_check": True}, ("on", "off", "on")),
    ({"done_proof": True, "planner": "claude-sonnet-5-5", "model": "claude-opus-5-5"}, ("off", "on", "on")),
])
def test_each_switch_sets_only_its_own_settings_and_operon_reads_them(monkeypatch, kwargs, expected) -> None:
    from operon.core.settings import Settings

    others = {k: v for k, v in kwargs.items() if k not in ("running_plan", "planner", "done_proof")}
    plain = osworld.operon_env("http://vm:5000", "/runs", **others)
    env = osworld.operon_env("http://vm:5000", "/runs", **kwargs)
    changed = {name for name in env if env[name] != plain.get(name)}
    assert changed <= {*_PLANNING_VARS, "OPERON_SUBTASK_PLANNER_MODEL"}
    assert _planning(env) == expected
    settings = Settings.from_env({k: v for k, v in env.items() if k.startswith("OPERON_")})
    assert (settings.running_plan, settings.subtask_planner, settings.done_proof) == tuple(v == "on" for v in expected)
    if "planner" in kwargs:
        assert settings.subtask_planner_model == kwargs["planner"]
    if kwargs.get("hybrid"):
        assert (env["OPERON_TOOLS"], env["OPERON_STRUCTURE"]) == ("all", "on") and env["OPERON_ALLOWED_FILE_ROOTS"]


@pytest.mark.parametrize("planner", list(bench_runner.PLANNER_MODELS))
def test_operon_accepts_every_planner_model_the_runner_offers(planner) -> None:
    from operon.agent.subtask_planner import check_planner_config
    from operon.core.settings import Settings

    env = osworld.operon_env("http://vm:5000", "/runs", planner=planner)
    check_planner_config(Settings.from_env({**env, "ANTHROPIC_API_KEY": "fake-anthropic"}))


@pytest.mark.parametrize(("argv", "expected", "fields", "label"), [
    ([], ("off", "off", "off"), (False, "", False), "Gemini 3.5 Flash-Lite · OSWorld"),
    (["--running-plan", "on", "--done-check", "on"], ("on", "off", "off"), (True, "", False),
     "Gemini 3.5 Flash-Lite · OSWorld · running plan · done check"),
    (["--done-proof", "on"], ("off", "off", "on"), (False, "", True), "Gemini 3.5 Flash-Lite · OSWorld · done proof"),
    (["--done-proof", "on", "--running-plan", "on", "--done-check", "on"], ("on", "off", "on"), (True, "", True),
     "Gemini 3.5 Flash-Lite · OSWorld · running plan · done proof · done check"),
    (["--planner", "claude-fable-5-2"], ("off", "on", "off"), (False, "claude-fable-5-2", False),
     "Gemini 3.5 Flash-Lite · OSWorld · planner Claude Fable 5.2"),
    (["--planner", "claude-opus-5-5", "--hybrid", "on", "--done-check", "on"], ("off", "on", "off"),
     (False, "claude-opus-5-5", False), "Gemini 3.5 Flash-Lite · OSWorld · hybrid · planner Claude Opus 5.5 · done check"),
    (["--planner", "claude-opus-5-5", "--done-proof", "on"], ("off", "on", "on"), (False, "claude-opus-5-5", True),
     "Gemini 3.5 Flash-Lite · OSWorld · planner Claude Opus 5.5 · done proof"),
])
def test_main_gives_the_task_the_switches_labels_them_and_records_only_plain_runs(tmp_path, monkeypatch, argv, expected,
                                                                                  fields, label) -> None:
    for name in _PLANNING_VARS:
        monkeypatch.setenv(name, "on")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-anthropic")
    monkeypatch.setattr(bench_runner, "checkout_commit", lambda: "f" * 40)
    recorded = []
    monkeypatch.setattr(osworld, "save_recordings", lambda *a, **kw: recorded.append(kw) or 0)
    probes, seen = [], {}
    real = osworld.operon_env

    def spy(*a, **kw):
        probes.append(real(*a, **kw))
        return probes[-1]

    monkeypatch.setattr(osworld, "operon_env", spy)
    code, seen = _hybrid_main(tmp_path, monkeypatch, argv, seen=seen)
    assert code == 0 and len(seen["envs"]) == 1 and len(probes) == 2  # the model id probe, then the task
    assert [_planning(env) for env in (*probes, *seen["envs"])] == [expected] * 3
    report = _read_report(tmp_path)
    assert (report["running_plan"], report["planner"], report["done_proof"]) == fields and report["label"] == label
    assert bool(recorded) is (not argv)


@pytest.mark.parametrize("argv", [[], ["--exact-task", "on"]], ids=["off", "on"])
def test_the_exact_task_switch_reaches_the_task_labels_the_run_and_records_nothing_when_on(tmp_path, monkeypatch,
                                                                                           argv) -> None:
    on = bool(argv)
    monkeypatch.setenv("OPERON_EXACT_TASK", "on")  # never inherited
    monkeypatch.setattr(bench_runner, "checkout_commit", lambda: "f" * 40)
    recorded = []
    monkeypatch.setattr(osworld, "save_recordings", lambda *a, **kw: recorded.append(kw) or 0)
    code, seen = _hybrid_main(tmp_path, monkeypatch, argv)
    assert code == 0 and [env["OPERON_EXACT_TASK"] for env in seen["envs"]] == ["on" if on else "off"]
    report = _read_report(tmp_path)
    assert report["exact_task"] is on and report["label"].endswith(" · exact task" if on else "· OSWorld")
    assert bool(recorded) is (not on)


def test_only_the_osworld_lists_have_the_exact_task_switch() -> None:
    assert [spec.exact_task for spec in (osworld.SPEC, osworld_full.SPEC, osworld_v2.SPEC, waa.SPEC, sanity.SPEC,
                                         practice_desktop.SPEC)] == [True, True, False, False, False, False]


@pytest.mark.parametrize(("argv", "key", "message"), [
    (["--planner", "gpt-6.2-sol"], "fake-anthropic", "--planner must be one of"),
    (["--planner", "claude-sonnet-5"], "fake-anthropic", "--planner must be one of"),
    (["--planner", "claude-opus-5-5", "--running-plan", "on"], "fake-anthropic", "cannot run together"),
    (["--planner", "claude-opus-5-5"], "", "--planner needs ANTHROPIC_API_KEY"),
])
def test_a_wrong_planner_choice_is_refused_before_anything_runs(tmp_path, monkeypatch, capsys, argv, key, message) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", key)
    with pytest.raises(SystemExit):
        osworld.main(["--osworld-repo", str(tmp_path), *argv], env_factory=lambda r: pytest.fail("a VM was started"),
                     run=lambda *a, **kw: pytest.fail("a subprocess ran"))
    err = capsys.readouterr().err
    assert message in err and "Nothing ran." in err


@pytest.mark.parametrize("flag", ["--list", "--job-minutes"])
def test_free_commands_stay_free_with_a_planner_and_no_key(monkeypatch, flag) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert osworld.main([flag, "--planner", "claude-opus-5-5", "--running-plan", "on"], env_factory=lambda r: None) == 0


def _planner_call(run_dir: Path, step: int, cost: float | None) -> None:
    folder = run_dir / f"step_{step}"
    folder.mkdir(parents=True)
    (folder / "subtask_planner_1_raw.txt").write_text("{}", encoding="utf-8")
    if cost is not None:
        (folder / "subtask_planner_1_usage.json").write_text(json.dumps({"estimated_cost_usd": cost}), encoding="utf-8")


def test_planner_calls_count_in_the_run_cost_and_a_call_without_usage_is_a_gap(tmp_path) -> None:
    _planner_call(tmp_path / "r1", 1, 0.75)
    _planner_call(tmp_path / "r1", 2, None)
    assert bench_runner.run_cost("r1", tmp_path) == 0.75
    assert bench_runner.run_usage_gaps("r1", tmp_path) == {"steps_without_usage": 1, "unreadable_usage_files": 0}


def test_planner_spend_stops_the_next_task_at_the_cost_cap(tmp_path, monkeypatch) -> None:
    tasks = [{"domain": "chrome", "id": f"abcd000{i}", "instruction": "x"} for i in range(2)]
    _stub_task(monkeypatch)
    monkeypatch.setattr(osworld, "load_subset", lambda *a: tasks)
    monkeypatch.setattr(bench_runner, "checkout_commit", lambda: "f" * 40)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-anthropic")
    run_id = "0123abcd"
    ran = []

    def fake_run(cmd, env=None, **kw):
        if "-c" in cmd:
            return _Done(stdout="m\n")
        ran.append(cmd)
        _planner_call(Path(env["OPERON_RUNS_ROOT"]) / run_id, 1, 2.0)
        return _Done(stdout=f"Run {run_id} started\n")

    assert osworld.main(["--osworld-repo", str(tmp_path), "--out", str(tmp_path / "out"), "--planner",
                         "claude-opus-5-5", "--max-cost-usd", "1"], env_factory=lambda repo: _FakeEnv(), run=fake_run) == 0
    report = _read_report(tmp_path)
    assert len(ran) == 1 and report["budget_stop"]["spent_usd"] == 2.0


def test_kan_507_each_task_is_given_its_cost_cap(tmp_path, monkeypatch) -> None:
    caps: list[float] = []
    monkeypatch.setattr(bench_runner, "task_runner", lambda run, root, cap, hit: caps.append(cap) or run)
    _run_with_option(tmp_path, monkeypatch, "--max-task-cost-usd", "0.5")
    assert caps == [0.5]
