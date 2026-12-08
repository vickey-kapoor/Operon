"""evals/osworld.py --model (KAN-184 follow-up): the environment of a Claude or GPT run, with no network."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

from evals import osworld


def test_a_gemini_run_does_not_inherit_the_runners_backend(monkeypatch) -> None:
    monkeypatch.setenv("OPERON_DESKTOP_BACKEND", "model")
    monkeypatch.setenv("OPERON_MODEL_PROFILE", "claude-sonnet-5-5")
    env = osworld.operon_env("http://vm:5000", "/runs")
    assert env["OPERON_DESKTOP_BACKEND"] == "computer_use" and env["OPERON_MODEL_PROFILE"] == ""
    assert env["OPERON_ENVIRONMENT"] == "osworld" and env["OPERON_DESKTOP_PLATFORM"] == "linux"


@pytest.mark.parametrize("profile", ["claude-sonnet-5-5", "openai-computer-use"])
def test_a_model_run_selects_the_model_backend(profile) -> None:
    env = osworld.operon_env("http://vm:5000", "/runs", profile)
    assert env["OPERON_DESKTOP_BACKEND"] == "model" and env["OPERON_MODEL_PROFILE"] == profile
    assert env["OPERON_OSWORLD_URL"] == "http://vm:5000" and env["OPERON_TOOLS"] == "off"


def test_the_allow_list_names_real_registry_profiles() -> None:
    path = Path(osworld.__file__).parents[1] / "src/operon/agent/backends/model_adapter/models.yaml"
    assert set(osworld.MODEL_LABELS) <= set(yaml.safe_load(path.read_text("utf-8")))


def test_main_passes_the_model_and_records_it(tmp_path, monkeypatch) -> None:
    seen = {}

    class FakeEnv:
        vm_ip, server_port = "1.2.3.4", 5000

        def reset(self, task_config): ...

        def evaluate(self):
            return 1.0

    def fake_run(cmd, env, **kw):
        seen["env"] = env

        class Done:
            returncode, stdout, stderr = 0, "", ""

        return Done()

    task = {"domain": "chrome", "id": "abcd1234", "instruction": "x"}
    monkeypatch.setattr(osworld, "load_subset", lambda *a: [task])
    monkeypatch.setattr(osworld, "task_config", lambda repo, t: {})
    monkeypatch.setattr(osworld, "wait_for_desktop", lambda url: True)
    monkeypatch.setattr(osworld.time, "sleep", lambda s: None)
    code = osworld.main(["--osworld-repo", str(tmp_path), "--model", "claude-sonnet-5-5", "--out", str(tmp_path / "out")],
                        env_factory=lambda repo: FakeEnv(), run=fake_run)
    assert code == 0
    assert seen["env"]["OPERON_MODEL_PROFILE"] == "claude-sonnet-5-5"
    report = json.loads(next((tmp_path / "out").glob("osworld-*.json")).read_text("utf-8"))
    assert report["model"] == "claude-sonnet-5-5" and report["label"] == "Claude Sonnet 5.5 · OSWorld"
    # KAN-287: the dashboard keys the run on this stamp (live_bench format).
    assert re.fullmatch(r"\d{8}T\d{6}Z", report["started_at"])
    assert (report["tasks_planned"], report["complete"], report["budget_stop"]) == (1, True, None)
    assert report["summary"]["mean_seconds"] == report["results"][0]["seconds"]


def test_main_refuses_an_unknown_model(tmp_path, capsys) -> None:
    with pytest.raises(SystemExit):
        osworld.main(["--osworld-repo", str(tmp_path), "--model", "claude-opus-5-5"], env_factory=lambda r: None)
    assert "--model must be one of" in capsys.readouterr().err


def test_the_done_check_is_off_unless_asked_even_if_the_runner_has_it_on(monkeypatch) -> None:
    monkeypatch.setenv("OPERON_DONE_CHECK", "on")
    assert osworld.operon_env("http://vm:5000", "/runs")["OPERON_DONE_CHECK"] == "off"
    assert osworld.operon_env("http://vm:5000", "/runs", done_check=True)["OPERON_DONE_CHECK"] == "on"


def test_main_passes_the_done_check_and_records_it(tmp_path, monkeypatch) -> None:
    seen = {}

    class FakeEnv:
        vm_ip, server_port = "1.2.3.4", 5000

        def reset(self, task_config): ...

        def evaluate(self):
            return 1.0

    def fake_run(cmd, env, **kw):
        seen["env"] = env

        class Done:
            returncode, stdout, stderr = 0, "", ""

        return Done()

    task = {"domain": "chrome", "id": "abcd1234", "instruction": "x"}
    monkeypatch.setattr(osworld, "load_subset", lambda *a: [task])
    monkeypatch.setattr(osworld, "task_config", lambda repo, t: {})
    monkeypatch.setattr(osworld, "wait_for_desktop", lambda url: True)
    monkeypatch.setattr(osworld.time, "sleep", lambda s: None)
    code = osworld.main(["--osworld-repo", str(tmp_path), "--done-check", "on", "--out", str(tmp_path / "out")],
                        env_factory=lambda repo: FakeEnv(), run=fake_run)
    assert code == 0 and seen["env"]["OPERON_DONE_CHECK"] == "on"
    report = json.loads(next((tmp_path / "out").glob("osworld-*.json")).read_text("utf-8"))
    assert report["done_check"] is True and report["label"] == "Gemini · OSWorld · done check"
    assert report["results"][0]["done_checks"] == {}


def test_a_task_result_carries_the_runs_done_check_counts(tmp_path) -> None:
    run_dir = tmp_path / "r1"
    run_dir.mkdir()
    (run_dir / "state.json").write_text(json.dumps({"done_checks": {"checked": 2, "rejected": 1, "accepted": 1}}), "utf-8")
    assert osworld.run_done_checks("r1", tmp_path) == {"checked": 2, "rejected": 1, "accepted": 1}
    assert osworld.run_done_checks("missing", tmp_path) == {} and osworld.run_done_checks(None, tmp_path) == {}


def test_a_cost_cap_stop_is_recorded_as_budget_stop(tmp_path, monkeypatch) -> None:
    class FakeEnv:
        vm_ip, server_port = "1.2.3.4", 5000

        def reset(self, task_config): ...

        def evaluate(self):
            return 1.0

    tasks = [{"domain": "chrome", "id": f"id{i}", "instruction": "x"} for i in range(3)]
    monkeypatch.setattr(osworld, "load_subset", lambda *a: tasks)
    monkeypatch.setattr(osworld, "task_config", lambda repo, t: {})
    monkeypatch.setattr(osworld, "wait_for_desktop", lambda url: True)
    monkeypatch.setattr(osworld.time, "sleep", lambda s: None)
    monkeypatch.setattr(osworld, "run_cost", lambda *a: 2.0)

    class Done:
        returncode, stdout, stderr = 0, "", ""

    osworld.main(["--osworld-repo", str(tmp_path), "--max-cost-usd", "3", "--out", str(tmp_path / "out")],
                 env_factory=lambda repo: FakeEnv(), run=lambda *a, **k: Done())
    report = json.loads(next((tmp_path / "out").glob("osworld-*.json")).read_text("utf-8"))
    assert report["tasks_planned"] == 3 and len(report["results"]) == 2
    assert report["budget_stop"]["tasks_run"] == 2 and report["budget_stop"]["limit_usd"] == 3
    assert report["complete"] is True


def test_a_crash_in_the_task_loop_leaves_the_report_incomplete(tmp_path, monkeypatch) -> None:
    class FakeEnv:
        vm_ip, server_port = "1.2.3.4", 5000

        def reset(self, task_config): ...

    tasks = [{"domain": "chrome", "id": f"id{i}", "instruction": "x"} for i in range(2)]
    monkeypatch.setattr(osworld, "load_subset", lambda *a: tasks)
    monkeypatch.setattr(osworld, "task_config", lambda repo, t: {})

    def interrupted(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(osworld, "run_one", interrupted)
    with pytest.raises(KeyboardInterrupt):
        osworld.main(["--osworld-repo", str(tmp_path), "--out", str(tmp_path / "out")], env_factory=lambda repo: FakeEnv())
    report = json.loads(next((tmp_path / "out").glob("osworld-*.json")).read_text("utf-8"))
    assert report["complete"] is False and report["tasks_planned"] == 2 and report["suite_size"] == 2
