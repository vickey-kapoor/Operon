"""KAN-478: the step in progress, read from the files its backend really wrote."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from operon.agent.artifacts.step_artifacts import StepArtifactsManager
from operon.api.server import app
from operon.models.common import FailureCategory, LoopStage, StopReason
from operon.models.execution import ExecutedAction, ExecutionTrace
from operon.models.logs import FailureRecord, PreStepFailureLog
from operon.models.usage import ModelUsage
from operon.store.background_writer import bg_writer
from operon.store.run_logger import append_step_log
from tests.agent.test_kan426_saved_files import BACKENDS, _frame, _state, _unreadable

RUN_ID = "run"  # the folder ``_frame`` writes its screenshot in
SEND = {"gemini": "generate_turn", "claude": "generate_turn", "adapter": "chat", "openai": "create"}
SUMMARY = {"gemini": "A form.", "claude": "typing hello", "adapter": "typing hello", "openai": "type {'text': 'hello'}"}
USAGE = ModelUsage(provider="gemini", model="m", request_kind="k", input_tokens=7, output_tokens=3, total_tokens=10)


@pytest.fixture(autouse=True)
def _roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))


def _view(run_id: str) -> dict[str, Any]:
    response = TestClient(app).get(f"/observer/api/run/{run_id}")
    assert response.status_code == 200
    return response.json()


async def _run_backend(name: str, tmp_path: Path) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """One model call of a live run: the backend, the view while the model is answering, and the view after."""
    client_type, make = BACKENDS[name]
    client = client_type("hello")
    client.latest_usage = lambda: USAGE
    state = _state().model_copy(update={"run_id": RUN_ID})
    frame = _frame(tmp_path / "runs")
    run_dir = Path(frame.artifact_path).parents[1]
    (run_dir / "state.json").write_text(state.model_dump_json(), encoding="utf-8")
    during: list[dict[str, Any]] = []
    send = getattr(client, SEND[name])

    async def answer(*args: Any, **kwargs: Any) -> Any:
        await bg_writer.flush()
        during.append(_view(RUN_ID))
        return await send(*args, **kwargs)

    setattr(client, SEND[name], answer)
    backend = make(client)
    await backend.perceive(frame, state)
    await bg_writer.flush()
    return backend, during[0], _view(RUN_ID)


@pytest.mark.parametrize("name", sorted(BACKENDS))
async def test_the_step_in_progress_shows_its_phase_and_screen_details(name: str, tmp_path: Path) -> None:
    _backend, during, after = await _run_backend(name, tmp_path)

    assert during["run"]["current_phase"] == "perceive"
    assert after["run"]["current_phase"] == "execute"
    step = after["current_step"]
    assert step["is_partial"] is True
    assert step["perception"]["summary"] == SUMMARY[name]
    assert step["perception"]["usage"]["total_tokens"] == 10
    assert {"step_index": 1, "event": "perception_requested", "detail": SUMMARY[name]} in after["event_log"]


@pytest.mark.parametrize("name", sorted(BACKENDS))
async def test_a_step_that_failed_before_acting_shows_what_the_model_saw(name: str, tmp_path: Path) -> None:
    backend, _during, _after = await _run_backend(name, tmp_path)
    reason = "the step broke after the model answered"
    append_step_log(
        tmp_path / "runs" / RUN_ID / "run.jsonl",
        PreStepFailureLog(
            run_id=RUN_ID, step_id="step_1", step_index=1,
            before_artifact_path=str(tmp_path / "runs" / RUN_ID / "step_1" / "before.png"),
            perception_debug=backend.latest_debug_artifacts(),
            failure=FailureRecord(
                category=FailureCategory.PRE_STEP_PERCEPTION_FAILED, stage=LoopStage.PERCEIVE, retry_count=0,
                terminal=True, recoverable=False, reason=reason, stop_reason=StopReason.PRE_STEP_PERCEPTION_FAILED,
            ),
            error_message=reason,
        ),
    )

    assert _view(RUN_ID)["pre_step_failures"][0]["perception"]["summary"] == SUMMARY[name]


@pytest.mark.parametrize("name", sorted(BACKENDS))
async def test_a_withheld_answer_still_gives_the_phase(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as patch:
        _unreadable(patch)
        await _run_backend(name, tmp_path)
    after = _view(RUN_ID)

    assert "withheld" in json.dumps([p.read_text(encoding="utf-8") for p in (tmp_path / "runs").rglob("*_parsed.json")])
    assert after["run"]["current_phase"] == "execute"
    assert after["current_step"]["perception"] is None


@pytest.mark.parametrize("name", sorted(BACKENDS))
async def test_an_action_that_failed_shows_what_it_was_and_why(name: str, tmp_path: Path) -> None:
    backend, _during, _after = await _run_backend(name, tmp_path)
    decision = await backend.choose_action(_state().model_copy(update={"run_id": RUN_ID}), None)
    failed = ExecutedAction(
        action=decision.action, success=False, detail="failed",
        execution_trace=ExecutionTrace(
            final_outcome="failure", final_failure_category=FailureCategory.EXECUTION_TARGET_NOT_FOUND
        ),
    )
    StepArtifactsManager(None).persist_execution_trace(RUN_ID, 1, failed)
    await bg_writer.flush()

    after = _view(RUN_ID)
    execution = after["current_step"]["execution"]
    assert after["run"]["current_phase"] == "verify"
    assert (execution["action"]["action_type"], execution["action"]["text"]) == ("type", "hello")
    assert execution["failure_category"] == "execution_target_not_found"
