"""Tests for the run cost and token totals in operon.api.run_usage (KAN-319)."""

from __future__ import annotations

import asyncio
import contextlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from operon.api import frontdoor, observer, run_usage
from operon.api.server import app
from operon.models.common import RunStatus, RunTaskRequest, StepRequest
from operon.models.execution import ExecutedAction
from operon.models.logs import ModelDebugArtifacts, StepLog
from operon.models.perception import ScreenPerception
from operon.models.policy import ActionType, AgentAction, PolicyDecision
from operon.models.recovery import RecoveryDecision, RecoveryStrategy
from operon.models.state import AgentState
from operon.models.usage import ModelUsage
from operon.models.verification import VerificationResult, VerificationStatus
from operon.store.background_writer import bg_writer
from operon.store.run_logger import append_step_log
from tests.fixtures.frontdoor import CLICK_SAVE, build_loop
from tests.fixtures.paths import unique_artifact_dir


def _local_test_dir(name: str) -> Path:
    return unique_artifact_dir(name)


def _write_state(run_dir: Path, state: AgentState) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "state.json").write_text(state.model_dump_json(indent=2), encoding="utf-8")


def _debug(stage: str, step_dir: Path) -> ModelDebugArtifacts:
    parsed_name = "policy_decision.json" if stage == "policy" else "perception_parsed.json"
    return ModelDebugArtifacts(
        prompt_artifact_path=str(step_dir / f"{stage}_prompt.txt"),
        raw_response_artifact_path=str(step_dir / f"{stage}_raw.txt"),
        parsed_artifact_path=str(step_dir / parsed_name),
        retry_log_artifact_path=str(step_dir / "perception_retry_log.txt") if stage == "perception" else None,
        selector_trace_artifact_path=str(step_dir / "selector_trace.json") if stage == "policy" else None,
        diagnostics_artifact_path=str(step_dir / "perception_diagnostics.json") if stage == "perception" else None,
    )


def _usage(provider: str, model: str, request_kind: str, *, total_tokens: int, estimated_cost_usd: float) -> ModelUsage:
    return ModelUsage(
        provider=provider,
        model=model,
        request_kind=request_kind,
        input_tokens=max(total_tokens - 100, 0),
        output_tokens=100,
        total_tokens=total_tokens,
        estimated_cost_usd=estimated_cost_usd,
    )



def test_observer_usage_dashboard_aggregates_run_and_model_costs(monkeypatch) -> None:
    root_dir = _local_test_dir("test-observer-usage") / "runs"
    run_id = "run-usage"
    run_dir = root_dir / run_id
    step_dir = run_dir / "step_1"
    step_dir.mkdir(parents=True, exist_ok=True)
    before_path = step_dir / "before.png"
    after_path = step_dir / "after.png"
    before_path.write_bytes(b"fakepng")
    after_path.write_bytes(b"fakepng")

    perception_debug = _debug("perception", step_dir).model_copy(
        update={
            "usage_artifact_path": str(step_dir / "perception_usage.json"),
            "usage": _usage("gemini", "gemini-3-flash-preview", "image", total_tokens=1200, estimated_cost_usd=0.0012),
        }
    )
    policy_debug = _debug("policy", step_dir).model_copy(
        update={
            "usage_artifact_path": str(step_dir / "policy_usage.json"),
            "usage": _usage("anthropic", "claude-sonnet-5", "text", total_tokens=900, estimated_cost_usd=0.0045),
        }
    )
    verification_debug = ModelDebugArtifacts(
        prompt_artifact_path=str(step_dir / "verification_prompt.txt"),
        raw_response_artifact_path=str(step_dir / "verification_raw.txt"),
        parsed_artifact_path=str(step_dir / "verification_result.json"),
        usage_artifact_path=str(step_dir / "verification_usage.json"),
        usage=_usage("anthropic", "claude-sonnet-5", "image", total_tokens=600, estimated_cost_usd=0.003),
    )
    _write_state(
        run_dir,
        AgentState(
            run_id=run_id,
            intent="Check usage aggregation",
            status=RunStatus.SUCCEEDED,
            step_count=1,
        ),
    )
    append_step_log(
        run_dir / "run.jsonl",
        StepLog(
            run_id=run_id,
            step_id="step_1",
            step_index=1,
            before_artifact_path=str(before_path),
            after_artifact_path=str(after_path),
            perception_debug=perception_debug,
            policy_debug=policy_debug,
            verification_debug=verification_debug,
            perception=ScreenPerception(summary="Observed", page_hint="unknown", capture_artifact_path=str(before_path), visible_elements=[]),
            policy_decision=PolicyDecision(action=AgentAction(action_type=ActionType.WAIT, wait_ms=1000), rationale="Wait.", confidence=0.5, active_subgoal="wait"),
            executed_action=ExecutedAction(action=AgentAction(action_type=ActionType.WAIT, wait_ms=1000), success=True, detail="waited"),
            verification_result=VerificationResult(status=VerificationStatus.SUCCESS, expected_outcome_met=True, stop_condition_met=False, reason="ok"),
            recovery_decision=RecoveryDecision(strategy=RecoveryStrategy.ADVANCE, message="continue"),
        ),
    )

    monkeypatch.setenv("OPERON_RUNS_ROOT", str(root_dir))
    client = TestClient(app)

    snapshot = client.get(f"/observer/api/run/{run_id}")
    assert snapshot.status_code == 200
    assert snapshot.json()["usage"]["request_count"] == 3
    assert snapshot.json()["usage"]["estimated_cost_usd"] == 0.0087

    usage = client.get("/observer/api/usage?limit=10")
    assert usage.status_code == 200
    body = usage.json()
    assert body["summary"]["request_count"] == 3
    assert body["summary"]["by_model"]["gemini-3-flash-preview"]["request_count"] == 1
    assert body["summary"]["by_model"]["claude-sonnet-5"]["request_count"] == 2
    assert body["summary"]["estimated_cost_usd"] == 0.0087


def test_observer_usage_dashboard_deduplicates_combined_backend_calls(monkeypatch) -> None:
    root_dir = _local_test_dir("test-observer-usage-combined") / "runs"
    run_id = "run-usage-combined"
    run_dir = root_dir / run_id
    step_dir = run_dir / "step_1"
    step_dir.mkdir(parents=True, exist_ok=True)
    before_path = step_dir / "before.png"
    after_path = step_dir / "after.png"
    before_path.write_bytes(b"fakepng")
    after_path.write_bytes(b"fakepng")

    shared_usage = _usage("gemini", "gemini-3-flash-preview", "image", total_tokens=777, estimated_cost_usd=0.000777)
    perception_debug = ModelDebugArtifacts(
        prompt_artifact_path=str(step_dir / "combined_prompt.txt"),
        raw_response_artifact_path=str(step_dir / "combined_raw.txt"),
        parsed_artifact_path=str(step_dir / "combined_parsed.json"),
        usage_artifact_path=str(step_dir / "combined_usage.json"),
        usage=shared_usage,
    )
    policy_debug = perception_debug.model_copy()
    _write_state(
        run_dir,
        AgentState(
            run_id=run_id,
            intent="Check combined usage dedupe",
            status=RunStatus.SUCCEEDED,
            step_count=1,
        ),
    )
    append_step_log(
        run_dir / "run.jsonl",
        StepLog(
            run_id=run_id,
            step_id="step_1",
            step_index=1,
            before_artifact_path=str(before_path),
            after_artifact_path=str(after_path),
            perception_debug=perception_debug,
            policy_debug=policy_debug,
            perception=ScreenPerception(summary="Observed", page_hint="unknown", capture_artifact_path=str(before_path), visible_elements=[]),
            policy_decision=PolicyDecision(action=AgentAction(action_type=ActionType.WAIT, wait_ms=1000), rationale="Wait.", confidence=0.5, active_subgoal="wait"),
            executed_action=ExecutedAction(action=AgentAction(action_type=ActionType.WAIT, wait_ms=1000), success=True, detail="waited"),
            verification_result=VerificationResult(status=VerificationStatus.SUCCESS, expected_outcome_met=True, stop_condition_met=False, reason="ok"),
            recovery_decision=RecoveryDecision(strategy=RecoveryStrategy.ADVANCE, message="continue"),
        ),
    )

    monkeypatch.setenv("OPERON_RUNS_ROOT", str(root_dir))
    client = TestClient(app)
    usage = client.get("/observer/api/usage?limit=10")

    assert usage.status_code == 200
    assert usage.json()["summary"]["request_count"] == 1
    assert usage.json()["summary"]["estimated_cost_usd"] == 0.000777


def test_run_usage_counts_an_unlogged_steps_model_usage_once(monkeypatch, tmp_path) -> None:
    """A model-adapter step writes model_usage.json; before the step is logged it is read
    from the step folder, and after it is logged only the log counts it."""
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path))
    step_dir = tmp_path / "run-1" / "step_1"
    step_dir.mkdir(parents=True)
    usage = _usage("openai", "gpt-test", "model", total_tokens=1100, estimated_cost_usd=0.01)
    (step_dir / "model_usage.json").write_text(usage.model_dump_json(), encoding="utf-8")

    monkeypatch.setattr(run_usage, "load_run_replay", lambda run_id, root_dir: [])
    unlogged = run_usage.summarize_run_usage("run-1")
    assert unlogged.request_count == 1
    assert unlogged.estimated_cost_usd == 0.01

    class Logged:
        step_index = 1

    monkeypatch.setattr(run_usage, "load_run_replay", lambda run_id, root_dir: [Logged()])
    monkeypatch.setattr(run_usage, "_entry_usages", lambda entry: [usage])
    logged = run_usage.summarize_run_usage("run-1")
    assert logged.request_count == 1
    assert logged.estimated_cost_usd == 0.01


def test_run_usage_flags_steps_without_usage_and_unreadable_files(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path))
    monkeypatch.setattr(run_usage, "load_run_replay", lambda run_id, root_dir: [])
    run = tmp_path / "run-1"
    (run / "step_1").mkdir(parents=True)
    (run / "step_1" / "computer_use_raw.json").write_text("{}", encoding="utf-8")
    (run / "step_2").mkdir()
    (run / "step_2" / "model_usage.json").write_text("{bad", encoding="utf-8")
    aggregate = run_usage.summarize_run_usage("run-1")
    assert aggregate.steps_without_usage == 1 and aggregate.unreadable_usage_files == 1


def test_an_unlogged_steps_done_check_usage_is_counted(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path))
    monkeypatch.setattr(run_usage, "load_run_replay", lambda run_id, root_dir: [])
    step_dir = tmp_path / "run-1" / "step_1"
    step_dir.mkdir(parents=True)
    usage = _usage("gemini", "gemini-test", "image", total_tokens=110, estimated_cost_usd=0.002)
    (step_dir / "done_check_usage.json").write_text(usage.model_dump_json(), encoding="utf-8")
    total = run_usage.summarize_run_usage("run-1")
    assert total.request_count == 1 and total.estimated_cost_usd == 0.002


def test_observer_reports_the_same_usage_as_run_usage(monkeypatch, tmp_path) -> None:
    """The observer's run list and snapshot take their usage field from run_usage."""
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path))
    run_dir = tmp_path / "run-1"
    step_dir = run_dir / "step_1"
    step_dir.mkdir(parents=True)
    usage = _usage("openai", "gpt-test", "model", total_tokens=1100, estimated_cost_usd=0.01)
    (step_dir / "model_usage.json").write_text(usage.model_dump_json(), encoding="utf-8")
    _write_state(run_dir, AgentState(run_id="run-1", intent="x", status=RunStatus.SUCCEEDED, step_count=1))

    expected = run_usage.summarize_run_usage("run-1").model_dump(mode="json")
    assert expected["request_count"] == 1
    assert observer.load_run_snapshot("run-1")["usage"] == expected
    assert [run["usage"] for run in observer.list_runs() if run["run_id"] == "run-1"] == [expected]


def test_usage_dashboard_rows_carry_the_outcome_and_whether_done_was_checked(monkeypatch, tmp_path) -> None:
    """KAN-237: an unchecked done reads "Model says done" with done_checked False; a checked one reads "Done"."""
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path))

    def verdict(unchecked: bool) -> VerificationResult:
        return VerificationResult(
            status=VerificationStatus.SUCCESS, expected_outcome_met=True, stop_condition_met=True, reason="ok", unchecked=unchecked
        )

    for run_id, unchecked in (("run-unchecked", True), ("run-checked", False)):
        state = AgentState(run_id=run_id, intent="x", status=RunStatus.SUCCEEDED, step_count=1, verification_history=[verdict(unchecked)])
        _write_state(tmp_path / run_id, state)
    rows = {row["run_id"]: row for row in run_usage.usage_dashboard()["runs"]}
    assert rows["run-unchecked"]["outcome"] == "Model says done" and rows["run-unchecked"]["done_checked"] is False
    assert rows["run-checked"]["done_checked"] is True and rows["run-checked"]["outcome"] != "Model says done"


def test_validate_run_id_refuses_a_trailing_newline() -> None:
    import pytest
    from fastapi import HTTPException

    from operon.api.runtime.common import validate_run_id

    with pytest.raises(HTTPException) as err:
        validate_run_id("abc\n")
    assert err.value.status_code == 404
    validate_run_id("run-1_A")


def test_run_usage_adds_every_request_a_step_record_holds(monkeypatch, tmp_path) -> None:
    """KAN-521: a zoomed or retried step is one file holding several requests."""
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path))
    monkeypatch.setattr(run_usage, "load_run_replay", lambda run_id, root_dir: [])
    step_dir = tmp_path / "run-1" / "step_1"
    step_dir.mkdir(parents=True)
    usage = _usage("gemini", "gemini-test", "computer_use", total_tokens=100, estimated_cost_usd=0.01)
    merged = usage.model_copy(update={"request_count": 3})
    (step_dir / "computer_use_usage.json").write_text(merged.model_dump_json(), encoding="utf-8")

    aggregate = run_usage.summarize_run_usage("run-1")

    assert aggregate.request_count == 3 and aggregate.by_model["gemini-test"].request_count == 3
    assert aggregate.estimated_cost_usd == 0.01


def _log_step(run_dir: Path, index: int, usage: ModelUsage | None, **times) -> None:
    step_dir = run_dir / f"step_{index}"
    step_dir.mkdir(parents=True, exist_ok=True)
    wait = AgentAction(action_type=ActionType.WAIT, wait_ms=1000)
    append_step_log(
        run_dir / "run.jsonl",
        StepLog(
            run_id=run_dir.name,
            step_id=f"step_{index}",
            step_index=index,
            before_artifact_path=str(step_dir / "before.png"),
            perception_debug=_debug("perception", step_dir),
            policy_debug=_debug("policy", step_dir).model_copy(update={"usage": usage}),
            perception=ScreenPerception(summary="s", page_hint="unknown", capture_artifact_path="f.png", visible_elements=[]),
            policy_decision=PolicyDecision(action=wait, rationale="Wait.", confidence=0.5, active_subgoal="wait"),
            executed_action=ExecutedAction(action=wait, success=True, detail="waited"),
            verification_result=VerificationResult(status=VerificationStatus.SUCCESS, expected_outcome_met=True, stop_condition_met=False, reason="ok"),
            recovery_decision=RecoveryDecision(strategy=RecoveryStrategy.ADVANCE, message="continue"),
            **times,
        ),
    )


def test_step_parts_add_up_to_the_run_totals(monkeypatch, tmp_path) -> None:
    """KAN-576: each step's time, cost and model, and the calls that belong to no step."""
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path))
    run = tmp_path / "run-1"
    _log_step(run, 1, _usage("gemini", "model-a", "policy", total_tokens=200, estimated_cost_usd=0.01), step_latency_ms=1500)
    started = datetime(2026, 1, 1, tzinfo=timezone.utc)
    _log_step(run, 2, _usage("anthropic", "model-b", "policy", total_tokens=300, estimated_cost_usd=0.02), started_at=started, finished_at=started + timedelta(seconds=4))
    _log_step(run, 3, None)
    (run / "step_3" / "policy_raw.json").write_text("{}", encoding="utf-8")  # a call whose usage was never saved
    planner = _usage("gemini", "model-p", "planner", total_tokens=150, estimated_cost_usd=0.004)
    (run / "planner_usage.json").write_text(planner.model_dump_json(), encoding="utf-8")
    check = _usage("gemini", "model-c", "intent_check", total_tokens=110, estimated_cost_usd=0.001)
    (run / "step_2" / "intent_check_usage.json").write_text(check.model_dump_json(), encoding="utf-8")

    parts = run_usage.usage_by_step("run-1")
    timing = run_usage.step_timing("run-1")
    total = run_usage.summarize_run_usage("run-1")

    assert timing[1] == {"seconds": 1.5, "cost_usd": 0.01, "models": ["model-a"], "calls": 1}
    assert timing[2] == {"seconds": 4.0, "cost_usd": 0.021, "models": ["model-b", "model-c"], "calls": 2}
    assert timing[3] == {"seconds": None, "cost_usd": None, "models": [], "calls": 0}  # a gap is not $0
    assert timing[None] == {"seconds": None, "cost_usd": 0.004, "models": ["model-p"], "calls": 1}
    assert total.estimated_cost_usd == pytest.approx(0.035)
    assert sum(part.estimated_cost_usd for part in parts.values()) == pytest.approx(total.estimated_cost_usd)
    assert sum(part.total_tokens for part in parts.values()) == total.total_tokens == 760
    assert sum(part.request_count for part in parts.values()) == total.request_count == 4
    assert total.steps_without_usage == parts[3].steps_without_usage == 1


def test_a_call_with_no_known_price_reads_as_cost_not_recorded(monkeypatch, tmp_path) -> None:
    """KAN-597: a model with no known price is a gap, not $0; a free call with a price of 0 is not a gap."""
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path))
    run = tmp_path / "run-1"
    _log_step(run, 1, _usage("gemini", "model-a", "policy", total_tokens=200, estimated_cost_usd=0.01))
    unpriced = _usage("gemini", "model-x", "policy", total_tokens=300, estimated_cost_usd=0.0)
    _log_step(run, 2, unpriced.model_copy(update={"estimated_cost_usd": None}))

    timing = run_usage.step_timing("run-1")
    total = run_usage.summarize_run_usage("run-1")
    cost, table = frontdoor._cost_and_step_table("run-1", [], None)

    assert timing[1]["cost_usd"] == 0.01
    assert timing[2]["cost_usd"] is None
    assert run_usage.known_cost(total, 4) is None and run_usage.known_cost(total.by_model["model-x"], 4) is None
    assert run_usage.known_cost(total.by_model["model-a"], 4) == 0.01
    assert cost is None and table is not None and table["total"]["cost_usd"] is None
    assert [row["cost_usd"] for row in table["rows"]] == [0.01, None]
    report = {"outcome": "Done", "intent": "x", "summary": "s", "permission_mode": "ask", "run_dir": "d", "cost_usd": cost}
    assert "cost not recorded" in frontdoor.format_report(report)

    free = tmp_path / "run-2"
    _log_step(free, 1, _usage("gemini", "model-free", "policy", total_tokens=200, estimated_cost_usd=0.0))
    assert run_usage.step_timing("run-2")[1]["cost_usd"] == 0.0
    assert frontdoor._cost_and_step_table("run-2", [], None)[0] == 0.0


def _save_usage(run_dir: Path, step: int, name: str, cost: float) -> ModelUsage:
    usage = _usage("gemini", "model-a", "computer_use", total_tokens=200, estimated_cost_usd=cost)
    (run_dir / f"step_{step}").mkdir(parents=True, exist_ok=True)
    (run_dir / f"step_{step}" / name).write_text(usage.model_dump_json(), encoding="utf-8")
    return usage


@pytest.mark.parametrize("name", ["computer_use_usage.json", "model_usage.json", "done_check_usage.json"])
def test_an_unlogged_middle_step_is_counted_once(monkeypatch, tmp_path, name) -> None:
    """KAN-650: a step stopped after its model turn has no record, and the resumed run logs later steps."""
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path))
    run = tmp_path / "run-1"
    for step, cost in ((1, 0.01), (4, 0.04)):  # logged: the file and the record hold the same call
        _log_step(run, step, _save_usage(run, step, "computer_use_usage.json", cost))
    for step, cost in ((2, 0.02), (3, 0.03), (5, 0.05), (6, 0.06)):  # stopped, twice in a row, in the middle and at the end
        _save_usage(run, step, name, cost)

    timing = run_usage.step_timing("run-1")
    total = run_usage.summarize_run_usage("run-1")

    assert {step: row["cost_usd"] for step, row in timing.items()} == {n: n / 100 for n in range(1, 7)}
    assert total.request_count == 6 and total.estimated_cost_usd == pytest.approx(0.21)


async def test_a_step_cut_off_after_its_model_turn_is_in_the_resumed_runs_total(monkeypatch, tmp_path) -> None:
    """KAN-650, over the real loop: the cut-off step used up its number, so the run goes on with the next one."""
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path))
    loop, executor = build_loop(monkeypatch, tmp_path, [CLICK_SAVE] * 3)
    run_id = (await loop.start_run(RunTaskRequest(intent="Look", start_url="https://example.com"))).run_id
    perceive, execute = loop.perception_service.perceive, executor.execute
    saved: list[ModelUsage] = []

    async def perceive_and_save(screenshot, state):
        saved.append(_save_usage(tmp_path / run_id, state.step_count + 1, "computer_use_usage.json", 0.01))
        return await perceive(screenshot, state)

    def debug() -> ModelDebugArtifacts:
        path = tmp_path / run_id / f"step_{len(saved)}" / "computer_use_usage.json"
        return _debug("perception", path.parent).model_copy(update={"usage": saved[-1], "usage_artifact_path": str(path)})

    async def cut_off_in_step_two(action):
        if len(saved) == 2:
            raise asyncio.CancelledError
        return await execute(action)

    monkeypatch.setattr(loop.perception_service, "perceive", perceive_and_save)
    monkeypatch.setattr(loop.perception_service, "latest_debug_artifacts", debug)
    monkeypatch.setattr(executor, "execute", cut_off_in_step_two)

    await loop.step_run(StepRequest(run_id=run_id))
    with pytest.raises(asyncio.CancelledError):
        await loop.step_run(StepRequest(run_id=run_id))
    await loop.step_run(StepRequest(run_id=run_id))
    await bg_writer.flush()

    logged = [entry.step_index for entry in run_usage.load_entries(run_id) if isinstance(entry, StepLog)]
    total = run_usage.summarize_run_usage(run_id)
    assert logged == [1, 3]
    assert total.request_count == 3 and total.estimated_cost_usd == pytest.approx(0.03)


@pytest.mark.parametrize("cut_off", [False, True])
async def test_a_step_that_reuses_the_last_look_counts_only_its_own_call(monkeypatch, tmp_path, cut_off) -> None:
    """KAN-692, over the real loop: after a failed WAIT on a still screen the look is reused, and the step's model
    call comes with the decision. Its record must not name the earlier step's call too, cut off or not."""
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(tmp_path))
    wait = AgentAction(action_type=ActionType.WAIT, wait_ms=1)
    loop, executor = build_loop(monkeypatch, tmp_path, [wait, CLICK_SAVE])
    run_id = (await loop.start_run(RunTaskRequest(intent="Look", start_url="https://example.com"))).run_id
    look, choose, execute = loop.perception_service.perceive, loop.policy_service.choose_action, executor.execute
    capture = loop.capture_service.capture
    called: list[int] = []  # the step of each model call
    undecided: list[int] = []  # a look whose decision was not taken yet, as the computer-use backends keep it

    def call_model(step: int) -> None:
        _save_usage(tmp_path / run_id, step, "computer_use_usage.json", 0.01)
        called.append(step)
        undecided.append(step)

    async def perceive(screenshot, state):
        call_model(state.step_count + 1)
        return await look(screenshot, state)

    async def choose_action(state, perception):
        if not undecided:  # the look was reused
            call_model(state.step_count)
        undecided.clear()
        return await choose(state, perception)

    def debug() -> ModelDebugArtifacts:
        path = tmp_path / run_id / f"step_{called[-1]}" / "computer_use_usage.json"
        usage = ModelUsage.model_validate_json(path.read_text(encoding="utf-8"))
        return _debug("perception", path.parent).model_copy(update={"usage": usage, "usage_artifact_path": str(path)})

    async def capture_moving_in_step_two(*args, **kwargs):
        frame = await capture(*args, **kwargs)
        return frame.model_copy(update={"visual_velocity": 0.5}) if cut_off and len(called) == 1 else frame

    async def execute_cut_off_in_step_two(action):
        if cut_off and len(called) == 2:
            raise asyncio.CancelledError
        return await execute(action)

    monkeypatch.setattr(loop.perception_service, "perceive", perceive)
    monkeypatch.setattr(loop.perception_service, "latest_debug_artifacts", debug)
    monkeypatch.setattr(loop.policy_service, "choose_action", choose_action)
    monkeypatch.setattr(loop.policy_service, "latest_debug_artifacts", debug)
    monkeypatch.setattr(loop.capture_service, "capture", capture_moving_in_step_two)
    monkeypatch.setattr(executor, "execute", execute_cut_off_in_step_two)
    reused = []
    reuse = loop._maybe_reuse_prior_perception

    def reuse_and_note(state, frame):
        if (prior := reuse(state, frame)) is not None:
            reused.append(state.step_count + 1)
        return prior

    monkeypatch.setattr(loop, "_maybe_reuse_prior_perception", reuse_and_note)

    for step in (1, 2, 3):
        with pytest.raises(asyncio.CancelledError) if cut_off and step == 2 else contextlib.nullcontext():
            await loop.step_run(StepRequest(run_id=run_id))
    await bg_writer.flush()

    total = run_usage.summarize_run_usage(run_id)
    assert called == [1, 2, 3]
    assert reused == [3 if cut_off else 2]
    assert total.request_count == 3 and total.estimated_cost_usd == pytest.approx(0.03)
    for entry in (e for e in run_usage.load_entries(run_id) if isinstance(e, StepLog)):
        for debug_files in (entry.perception_debug, entry.policy_debug):
            assert Path(debug_files.raw_response_artifact_path).parent.name == f"step_{entry.step_index}"
