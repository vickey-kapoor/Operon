"""evals/open_model_tasks.py (KAN-527 step 2): the registry file, the run, the server and the table, offline."""

from __future__ import annotations

import asyncio
import json
import shlex
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import yaml
from PIL import Image

from evals import bench_runner
from evals import open_model_speed as speed
from evals import open_model_tasks as tasks
from evals import sanity as s

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "open-model-tasks.yml"


def test_the_profile_is_the_qwen3_vl_one_except_where_it_must_differ(tmp_path: Path) -> None:
    from operon.agent.backends.model_adapter.registry import load_registry

    ours = load_registry(tasks.write_registry(tmp_path))
    assert list(ours) == [tasks.MODEL]
    profile = ours[tasks.MODEL].model_dump()
    shipped = load_registry(Path(tasks.__file__).resolve().parents[1] / "src/operon/agent/backends/model_adapter"
                            / "models.yaml")["qwen3-vl-32b"].model_dump()
    assert profile["image"].pop("max_pixels") == 1280 * 720 and shipped["image"].pop("max_pixels") != 1280 * 720
    differ = {"name", "model", "base_url", "pricing", "notes", "environments"}
    assert {k: v for k, v in profile.items() if k not in differ} == {k: v for k, v in shipped.items() if k not in differ}
    assert profile["base_url"] == f"http://127.0.0.1:{speed.PORT}/v1" and profile["environments"] == ("desktop",)
    assert not any(profile["pricing"].values())


def test_the_run_holds_no_real_key_and_points_at_our_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (*s.KEY_NAMES, "OPENWEIGHT_API_KEY"):
        monkeypatch.setenv(name, "a-real-key")
    env = tasks.operon_env("http://vm", str(tmp_path), tmp_path / "registry.yaml")
    assert env["GEMINI_API_KEY"] == "fake-test-key"
    assert not any(env[n] for n in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENWEIGHT_API_KEY"))
    assert env["OPERON_DESKTOP_BACKEND"] == "model" and env["OPERON_MODEL_PROFILE"] == tasks.MODEL
    assert env["OPERON_MODEL_REGISTRY"] == str(tmp_path / "registry.yaml")
    assert env["OPERON_PLANNER"] == env["OPERON_INTENT_CHECK"] == env["OPERON_DONE_CHECK"] == "off"


def test_the_adapter_runs_the_unpriced_profile_and_its_usage_counts_as_free(tmp_path: Path) -> None:
    from operon.agent.backends.model_adapter.backend import ModelAdapterBackend
    from operon.agent.backends.model_adapter.registry import load_registry
    from operon.agent.backends.model_adapter.transports.openai_compat import (
        OpenAICompatClient,
    )
    from operon.models.capture import CaptureFrame
    from operon.models.common import RunStatus
    from operon.models.state import AgentState
    from operon.store.background_writer import bg_writer

    profile = load_registry(tasks.write_registry(tmp_path))[tasks.MODEL]
    sent: list[dict[str, Any]] = []

    def serve(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        assert str(request.url) == f"http://127.0.0.1:{speed.PORT}/v1/chat/completions"
        assert "authorization" not in request.headers
        call = {"id": "c1", "type": "function", "function": {"name": "click", "arguments": '{"x": 500, "y": 500}'}}
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [call]}}],
            "usage": {"prompt_tokens": 2400, "completion_tokens": 40}})

    client = OpenAICompatClient(profile, transport=httpx.MockTransport(serve))
    backend = ModelAdapterBackend(profile=profile, client=client, environment="desktop",
                                  task_prompt_path=Path(speed.__file__).resolve().parents[1]
                                  / "src/operon/prompts/model_adapter_task_prompt.txt")
    step = tmp_path / "runs" / "r1" / "step_1"
    step.mkdir(parents=True)
    Image.new("RGB", (1920, 1080), "white").save(step / "before.png")

    async def go() -> str:
        state = AgentState(run_id="r1", intent="Open Files.", status=RunStatus.RUNNING)
        perception = await backend.perceive(
            CaptureFrame(artifact_path=str(step / "before.png"), width=1920, height=1080), state)
        decision = await backend.choose_action(state, perception)
        await bg_writer.flush()
        return decision.action.action_type.value

    assert asyncio.run(go()) == "click" and sent[0]["model"] == tasks.MODEL
    assert json.loads((step / "model_usage.json").read_text(encoding="utf-8"))["estimated_cost_usd"] is None
    assert bench_runner.run_cost("r1", tmp_path / "runs") == 0.0
    assert bench_runner.run_usage_gaps("r1", tmp_path / "runs") == {"steps_without_usage": 0,
                                                                     "unreadable_usage_files": 0}


class Docker:
    """A fake ``subprocess.run`` for docker: ``state`` answers inspect; a new ``run -d`` brings the server back."""

    def __init__(self) -> None:
        self.commands: list[list[str]] = []
        self.state = {"Running": True, "ExitCode": 0, "OOMKilled": False}
        self.starts_fail = False

    def __call__(self, command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        self.commands.append(command)
        out = ""
        if command[1] == "inspect":
            out = json.dumps(self.state)
        elif command[1:3] == ["run", "-d"]:
            if self.starts_fail:
                return subprocess.CompletedProcess(command, 125, "", "no such image")
            self.state = {"Running": True, "ExitCode": 0, "OOMKilled": False}
        elif command[1] == "logs":
            out = "the server's last words"
        return subprocess.CompletedProcess(command, 0, out, "")

    def starts(self) -> int:
        return sum(c[1:3] == ["run", "-d"] for c in self.commands)


class Desktop:
    vm_ip, server_port = "localhost", 5000

    def reset(self, task_config: dict) -> dict:
        return {"screenshot": b""}

    def close(self) -> None:
        pass


def operon(on_call=None, *, output: str = "", status: str = "failed", cause: str = "max_steps",
           detail: str = "Step limit reached"):
    """A stand-in for ``operon run`` that saves a run folder with one step."""
    calls: list[list[str]] = []

    def run(cmd, env=None, **kwargs):
        calls.append(cmd)
        assert env["GEMINI_API_KEY"] == "fake-test-key"
        run_id = f"abcdef12-0000-0000-0000-{len(calls):012d}"
        folder = Path(env["OPERON_RUNS_ROOT"]) / run_id
        folder.mkdir(parents=True)
        step = {"step_index": 1, "step_latency_ms": 45000.0, "policy_decision": {"rationale": "I click | it\n" + "x" * 400},
                "executed_action": {"action": {"action_type": "click", "x": 5, "y": 7}, "success": True}}
        (folder / "run.jsonl").write_text(json.dumps(step) + "\n", encoding="utf-8")
        (folder / "state.json").write_text(json.dumps({"status": status, "failure_cause": cause,
                                                       "failure_detail": detail}), encoding="utf-8")
        if on_call:
            on_call(len(calls))
        return SimpleNamespace(returncode=1, stdout=f"Run {run_id} started\n{output}", stderr="")

    return run, calls


@pytest.fixture
def quick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bench_runner, "wait_for_desktop", lambda *a, **k: True)
    monkeypatch.setattr(s, "SETTLE_S", 0)
    monkeypatch.setattr(s.SanityEnv, "reset", lambda self, task_config: setattr(self, "task_id", task_config["id"]) or {})
    monkeypatch.setattr(s.SanityEnv, "evaluate", lambda self: float(self.task_id == "typing"))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)


def run_round(tmp_path: Path, run, docker: Docker, number: int = 1) -> int:
    return tasks.main(["run", "--round", str(number), "--dir", str(tmp_path), "--out", str(tmp_path / "out"),
                       "--osworld-repo", str(tmp_path)],
                      env_factory=lambda repo: Desktop(), run=run, docker=docker, ready=lambda url: True)


def report(tmp_path: Path, number: int = 1) -> dict:
    return tasks.load_reports(tmp_path / "out" / f"round-{number}")[0]


def test_a_round_is_measured_even_when_the_model_fails(tmp_path: Path, quick: None, capsys) -> None:
    run, calls = operon()
    assert run_round(tmp_path, run, Docker()) == 0 and len(calls) == 5
    assert calls[0][calls[0].index("--max-steps") + 1] == "15"
    out = capsys.readouterr().out
    assert "-- typing: pass; running" in out and "-- button: model; running" in out
    step = next(line for line in out.splitlines() if line.startswith("  1. "))
    assert step.startswith("  1. click at (5, 7): I click / it ") and len(step) <= 230
    got = report(tmp_path)
    assert got["model"] == tasks.MODEL and got["benchmark"] == "operon-open-model-tasks"
    assert got["label"].startswith("GUI-Owl 1.5 2B") and got["summary"]["cost_usd"] == 0

    assert run_round(tmp_path, operon()[0], Docker(), 2) == 0
    capsys.readouterr()
    assert tasks.main(["table", str(tmp_path / "out")]) == 0
    text = capsys.readouterr().out
    assert "| task | round 1 | round 2 |" in text and "| typing | pass, 0s, 1 steps |" in text
    assert "| button | FAIL (model), 0s, 1 steps |" in text
    assert "- round 2 button: FAIL (model): Step limit reached" in text
    assert "Passed: 1 of 5, 1 of 5" in text and "Median seconds per step: 45.0" in text and "Cost: $0" in text


@pytest.mark.parametrize("oom", [True, False])
def test_a_dead_server_is_the_setup_and_is_started_again_once(tmp_path: Path, quick: None, oom: bool, capsys) -> None:
    docker = Docker()

    def die(number: int) -> None:
        if number in (2, 3):
            docker.state = {"Running": False, "ExitCode": 137 if oom else 1, "OOMKilled": oom}

    run, calls = operon(die, cause="api_error", detail="ModelTransportError: request failed: ")
    assert run_round(tmp_path, run, docker) == 1
    assert docker.starts() == 1 and len(calls) == 3  # after the second death nothing more runs
    rows = report(tmp_path)["results"]
    assert [tasks.verdict_of(r)[0] for r in rows[1:]] == ["setup"] * 4
    out = capsys.readouterr().out
    assert ("ran out of memory" if oom else "exit 1") in out and "the server's last words" in out
    assert "not restarted a second time" in tasks.table(tmp_path / "out")


@pytest.mark.parametrize(("row", "paused", "verdict"), [
    ({"failure_cause": "api_error", "error": "BackendCompatibilityError: p: request failed: "}, None, "not clear"),
    ({"failure_cause": "api_error", "error": "BackendCompatibilityError: p: HTTP 400: context"}, None, "setup"),
    ({"failure_cause": "cancelled", "error": None}, "Coordinate thrashing", "not clear"),
    ({"failure_cause": "cancelled", "error": None}, None, "setup"),
    ({"failure_cause": "max_steps", "error": None}, None, "model"),
    ({"failure_cause": "timeout", "status": "timed_out", "error": None}, None, "not clear"),
])
def test_why_a_task_failed(row: dict, paused: str | None, verdict: str) -> None:
    full = {"status": "failed", "run_id": "abc", "run_status": "failed", **row}
    assert tasks.judge(full, None, paused)[0] == verdict


def test_a_pause_for_a_person_is_read_from_the_task_log(tmp_path: Path, quick: None) -> None:
    run, _ = operon(output=f"{tasks.PAUSED} Coordinate thrashing detected. Stopping.", status="cancelled",
                    cause="cancelled", detail="")
    assert run_round(tmp_path, run, Docker()) == 0
    row = report(tmp_path)["results"][1]
    assert row["verdict"] == "not clear" and "Coordinate thrashing" in row["why"]


def test_the_pause_words_are_the_ones_the_cli_prints() -> None:
    cli = Path(tasks.__file__).resolve().parents[1] / "src" / "operon" / "cli.py"
    assert tasks.PAUSED in cli.read_text(encoding="utf-8")


def test_serve_waits_for_the_model_or_fails(tmp_path: Path, capsys) -> None:
    docker = Docker()
    args = ["serve", "--dir", str(tmp_path)]
    assert tasks.main(args, docker=docker, ready=lambda url: True) == 0
    started = next(c for c in docker.commands if c[1:3] == ["run", "-d"])
    assert started[started.index("-p") + 1] == f"127.0.0.1:{speed.PORT}:8080" and "--no-cache-prompt" not in started
    docker.starts_fail = True
    assert tasks.main(args, docker=docker, ready=lambda url: True) == 1
    assert "could not measure" in capsys.readouterr().out


def test_a_table_with_no_report_fails(tmp_path: Path) -> None:
    assert tasks.main(["table", str(tmp_path)]) == 1


def test_the_workflow_is_free_and_its_commands_parse() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "secrets." not in text
    job = yaml.safe_load(text)["jobs"]["tasks"]
    assert "environment" not in job
    assert job["strategy"]["matrix"]["round"] == [1, 2, 3]
    assert job["timeout-minutes"] * 60 > len(s.TASKS) * tasks.TASK_TIMEOUT_S
    script = "\n".join(step.get("run", "") for step in job["steps"]).replace("\\\n", " ")
    commands = [line.split("-m evals.open_model_tasks ", 1)[1] for line in script.splitlines()
                if "-m evals.open_model_tasks " in line]
    assert [c.split()[0] for c in commands] == ["serve", "run", "table"]
    for command in commands:
        words = shlex.split(command.replace('"$ROUND"', "1"))
        tasks.build_parser().parse_args(words)
