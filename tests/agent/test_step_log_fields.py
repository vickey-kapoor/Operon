"""run.jsonl is complete and true per step (KAN-177): paths exist, times and source are real."""

from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from evals import replay as rp
from evals.harness import run_scenario
from evals.scenarios import cu_click_then_done, trust_gate_approved
from operon.agent.loop import AgentLoop
from operon.models.logs import ModelDebugArtifacts, PreStepFailureLog, StepLog
from operon.models.usage import ModelUsage
from operon.store.background_writer import bg_writer
from tests.evals.test_replay_models import RESPONSES_TURNS, SETTINGS
from tests.fixtures.run_log import step_rows

_NEW_FIELDS = {"started_at", "finished_at", "step_latency_ms", "model_latency_ms"}


def _run_log_lines(root: Path) -> list[dict]:
    asyncio.run(bg_writer.flush())
    logs = list((root / "runs").glob("*/run.jsonl"))
    assert len(logs) == 1
    return step_rows(logs[0])


def _artifact_paths(entry: dict) -> list[str]:
    paths: list[str] = []
    for key, value in entry.items():
        if key.endswith("_artifact_path") and value:
            paths.append(value)
        if key.endswith("_debug") and isinstance(value, dict):
            paths.extend(v for k, v in value.items() if k.endswith("_artifact_path") and v)
    return paths


@pytest.mark.parametrize("scenario", [cu_click_then_done, trust_gate_approved])
def test_every_step_log_is_complete(tmp_path: Path, scenario) -> None:
    result = asyncio.run(run_scenario(scenario(), root=tmp_path))
    assert result.steps >= 1
    entries = _run_log_lines(tmp_path)
    assert entries

    for entry in entries:
        log = StepLog.model_validate(entry)
        for path in _artifact_paths(entry):
            assert Path(path).exists(), f"step {log.step_index}: {path} does not exist"
        # OwnDoneVerifier makes no model call, so no verification files are named.
        assert log.verification_debug is None
        assert log.started_at is not None and log.finished_at is not None
        assert log.started_at <= log.finished_at
        assert log.step_latency_ms is not None and log.model_latency_ms is not None
        assert 0 <= log.model_latency_ms <= log.step_latency_ms
        assert log.decision_source is not None
        assert log.decision_source.startswith("[LLM] ")
        assert log.decision_source != "[LLM] gemini"
        # The same line as written before these fields existed still loads.
        old = {k: v for k, v in entry.items() if k not in _NEW_FIELDS}
        assert StepLog.model_validate(old).started_at is None


def test_a_paused_step_logs_no_after_screenshot(tmp_path: Path) -> None:
    asyncio.run(run_scenario(trust_gate_approved(), root=tmp_path))
    logs = [StepLog.model_validate(entry) for entry in _run_log_lines(tmp_path)]
    paused = [log for log in logs if (log.executed_action.detail or "").startswith("Paused for user")]
    ran = [log for log in logs if log not in paused]
    assert paused and ran
    # Nothing ran before the pause, so there is no after screenshot to name.
    assert all(log.after_artifact_path is None for log in paused)
    assert all(log.after_artifact_path and Path(log.after_artifact_path).exists() for log in ran)
    # Readers fall back to the before screenshot.
    from operon.api.frontdoor import _screenshot
    from operon.store.replay import render_run_replay

    assert _screenshot(paused[0]) == paused[0].before_artifact_path
    run_id = paused[0].run_id
    assert "after: none" in render_run_replay(run_id, root_dir=tmp_path / "runs")


def test_an_approved_gpt_step_names_the_answer_file_it_saved(tmp_path: Path) -> None:
    """KAN-485: running an approved action makes no model call, so the loop names the step's files itself."""
    turns = copy.deepcopy(RESPONSES_TURNS)
    turns[0]["output"][0]["pending_safety_checks"] = [{"id": "s1", "code": "sensitive", "message": "Sure?"}]
    profile = "openai-computer-use"
    with rp.loop_environment({**SETTINGS, "OPERON_MODEL_PROFILE": profile}):
        run = asyncio.run(rp.run_turns(turns, mode="desktop", intent="Type hello", width=1280, height=800,
                                       root=tmp_path, max_steps=10, fmt="openai_responses", profile=profile))
    assert run.status == "succeeded"
    logs = [StepLog.model_validate(entry) for entry in step_rows(run.run_dir / "run.jsonl")]
    assert [log.executed_action.action.action_type.value for log in logs] == ["wait_for_user", "click", "type", "stop"]
    approved = logs[1]
    assert not (Path(approved.before_artifact_path).parent / "model_raw.json").exists()  # no model call
    for debug in (approved.perception_debug, approved.policy_debug):
        saved = json.loads(Path(debug.parsed_artifact_path).read_text(encoding="utf-8"))
        assert saved["decision"]["action"]["action_type"] == "click"
        assert debug.diagnostics_artifact_path is None  # nothing writes one
        # No model call, so there is no prompt or raw answer to name (KAN-493).
        assert debug.prompt_artifact_path is None and debug.raw_response_artifact_path is None

    for log in logs:
        for debug in (log.perception_debug, log.policy_debug):
            for name, path in debug.model_dump().items():
                if name.endswith("_artifact_path") and path:
                    assert Path(path).exists(), f"step {log.step_index}: {name} {path} does not exist"
    state = json.loads((run.run_dir / "state.json").read_text(encoding="utf-8"))
    model_files = [Path(path) for path in state["artifact_paths"] if Path(path).name.startswith("model_")]
    assert model_files and all(path.exists() for path in model_files)

    from operon.store.replay import render_run_replay

    text = render_run_replay(approved.run_id, root_dir=run.run_dir.parent)
    step = text.split(f"Step {approved.step_index}: ")[1].split("\n\n")[0]
    assert "perception_prompt: none" in step and "policy_raw: none" in step
    assert "None" not in step


def test_a_failed_perceive_step_names_only_files_that_exist(tmp_path: Path, monkeypatch) -> None:
    from evals.harness import FakeComputerUseClient
    from operon.clients.gemini_computer_use import GeminiComputerUseError
    from operon.store.replay import render_run_replay

    async def fail(self, **_kwargs):
        raise GeminiComputerUseError("model unavailable")

    monkeypatch.setattr(FakeComputerUseClient, "generate_turn", fail)
    monkeypatch.setattr(FakeComputerUseClient, "run_step", fail)
    asyncio.run(run_scenario(cu_click_then_done(), root=tmp_path))
    entries = _run_log_lines(tmp_path)
    assert [entry.get("record_type") for entry in entries] == ["pre_step_failure"]
    failure = PreStepFailureLog.model_validate(entries[0])
    # The backend reported no files of its own, so none are named that were never written.
    assert failure.perception_debug is None
    state = json.loads(next((tmp_path / "runs").glob("*/state.json")).read_text(encoding="utf-8"))
    paths = state["artifact_paths"]
    assert failure.before_artifact_path in paths
    assert all(Path(path).is_file() for path in paths)
    names = {Path(path).name for path in paths}
    assert "computer_use_prompt.txt" in names  # what the backend did write before it failed
    assert not names & {"perception_prompt.txt", "perception_raw.txt", "perception_parsed.json"}
    assert "perception: none" in render_run_replay(failure.run_id, root_dir=tmp_path / "runs")
    from operon.api import observer, run_usage

    monkeypatch.setattr(observer, "runs_root", lambda: tmp_path / "runs")
    monkeypatch.setattr(run_usage, "_runs_root", lambda: tmp_path / "runs")
    snapshot = observer.load_run_snapshot(failure.run_id)
    assert snapshot["pre_step_failures"][0]["perception"]["usage"] is None
    assert run_usage.summarize_run_usage(failure.run_id).request_count == 0


def test_old_run_log_lines_still_load() -> None:
    debug = {
        "prompt_artifact_path": "runs/r/step_1/p.txt",
        "raw_response_artifact_path": "runs/r/step_1/raw.txt",
        "parsed_artifact_path": "runs/r/step_1/parsed.json",
    }
    old_failure = {
        "record_type": "pre_step_failure",
        "run_id": "r",
        "step_id": "step_1",
        "step_index": 1,
        "before_artifact_path": "runs/r/step_1/before.png",
        "perception_debug": debug,
        "failure": {
            "category": "pre_step_perception_failed",
            "stage": "perceive",
            "retry_count": 0,
            "terminal": True,
            "recoverable": False,
            "reason": "boom",
        },
        "error_message": "boom",
    }
    loaded = PreStepFailureLog.model_validate(old_failure)
    assert loaded.logged_at is None
    # Every field added to StepLog is optional, so a line written before it still loads.
    for name in ("started_at", "finished_at", "step_latency_ms", "model_latency_ms", "verification_debug"):
        assert not StepLog.model_fields[name].is_required()


def _loop_with_policy(policy) -> AgentLoop:
    loop = AgentLoop.__new__(AgentLoop)
    loop.policy_service = policy
    return loop


def _decision(rule_name: str | None = None):
    return SimpleNamespace(rule_name=rule_name)


def _debug(usage: ModelUsage | None) -> ModelDebugArtifacts:
    return ModelDebugArtifacts(prompt_artifact_path="p", raw_response_artifact_path="r", parsed_artifact_path="j", usage=usage)


def test_decision_source_names_the_real_model() -> None:
    usage = ModelUsage(provider="anthropic", model="some-model", request_kind="policy")
    loop = _loop_with_policy(SimpleNamespace())
    # A leftover rule name does not hide the model (KAN-194).
    assert loop._decision_source(_decision("hint"), _debug(usage)) == "[LLM] anthropic:some-model"
    assert loop._decision_source(_decision(), _debug(usage)) == "[LLM] anthropic:some-model"
    # Combined backends report usage on the perception call.
    assert loop._decision_source(_decision(), _debug(None), _debug(usage)) == "[LLM] anthropic:some-model"
    assert loop._decision_source(_decision(), _debug(None)) == "[LLM] unknown"
    labelled = _loop_with_policy(SimpleNamespace(delegate=SimpleNamespace(model_label="label-x")))
    assert labelled._decision_source(_decision(), _debug(None)) == "[LLM] label-x"


def test_usage_path_dropped_when_no_usage_was_written() -> None:
    service = SimpleNamespace(
        latest_debug_artifacts=lambda: ModelDebugArtifacts(
            prompt_artifact_path="p", raw_response_artifact_path="r", parsed_artifact_path="j", usage_artifact_path="u.json"
        )
    )
    assert AgentLoop._latest_debug_artifacts(service).usage_artifact_path is None
    assert AgentLoop._latest_debug_artifacts(SimpleNamespace()) is None


def test_a_stop_step_logs_no_after_screenshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression for KAN-218: a stop captures no after screenshot, so its row must not name one."""
    from evals import harness

    real_execute = harness.FakeExecutor.execute

    async def execute(self, action):  # like the real executors, a stop takes no after screenshot
        done = await real_execute(self, action)
        return done.model_copy(update={"artifact_path": None}) if action.action_type.value == "stop" else done

    monkeypatch.setattr(harness.FakeExecutor, "execute", execute)
    asyncio.run(run_scenario(cu_click_then_done(), root=tmp_path))
    logs = [StepLog.model_validate(entry) for entry in _run_log_lines(tmp_path)]
    stops = [log for log in logs if log.policy_decision.action.action_type.value == "stop"]
    others = [log for log in logs if log not in stops]
    assert stops and others
    assert all(log.after_artifact_path is None for log in stops)
    # KAN-219: nor may its executed action name the planned after.png.
    assert all(log.executed_action.artifact_path is None for log in stops)
    # A normal step still names an after file that exists.
    assert all(log.after_artifact_path and Path(log.after_artifact_path).exists() for log in others)
    state = json.loads(next((tmp_path / "runs").glob("*/state.json")).read_text(encoding="utf-8"))
    assert not any(p.endswith(f"step_{stops[-1].step_index}/after.png") for p in state["artifact_paths"])


def test_a_step_whose_after_screenshot_cannot_be_moved_keeps_its_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """KAN-434: the action ran, so a failed move loses only the screenshot, never the step."""
    from operon.agent.artifacts import step_artifacts

    real_move = step_artifacts.shutil.move
    broken: list[Path] = []

    def move(source: str, target: str):
        if Path(target).name == "after.png" and not broken:
            broken.append(Path(target))
            Path(target).write_bytes(b"half")  # a disk that fills up part-way
            raise PermissionError(13, "file is in use")
        return real_move(source, target)

    monkeypatch.setattr(step_artifacts.shutil, "move", move)
    result = asyncio.run(run_scenario(cu_click_then_done(), root=tmp_path))

    logs = [StepLog.model_validate(entry) for entry in _run_log_lines(tmp_path)]
    assert len(broken) == 1 and result.steps == len(logs) > 1  # the run went on after the failed move
    first = logs[0]
    assert first.executed_action.success
    assert first.executed_action.detail.endswith("; its after screenshot could not be saved: PermissionError")
    assert first.executed_action.artifact_path is None and first.after_artifact_path is None
    assert not broken[0].exists()  # no half-written picture for a view to show
    state = json.loads(next((tmp_path / "runs").glob("*/state.json")).read_text(encoding="utf-8"))
    assert str(broken[0]) not in state["artifact_paths"]
    assert state["recovered_errors"] == {"save_after_screenshot": 1}
