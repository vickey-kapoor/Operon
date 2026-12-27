"""KAN-433: a stored secret the model typed is masked in ``state.json``, ``run.jsonl`` and the step traces.

Only the saved copy changes: memory, the executor and what the model reads keep the raw value."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from operon.agent.done_proof import read_rows as read_run_rows
from operon.agent.efficiency import compute_efficiency, run_efficiency
from operon.agent.policy.progress_tracker import action_signature, subgoal_signature
from operon.agent.policy.thin import OwnDoneVerifier
from operon.agent.policy.trust_gate import TrustGate
from operon.core import secret_text, vault
from operon.models.common import RunStatus, StepRequest
from operon.models.execution import ExecutedAction, ToolOutput
from operon.models.logs import ModelDebugArtifacts, StepLog
from operon.models.perception import ScreenPerception
from operon.models.policy import ActionType, AgentAction, PolicyDecision
from operon.models.progress import ProgressState
from operon.models.recovery import RecoveryDecision, RecoveryStrategy
from operon.models.state import AgentState
from operon.models.verification import VerificationResult, VerificationStatus
from operon.store import checkpoints
from operon.store.background_writer import bg_writer
from operon.store.masked import run_row_json, state_json
from operon.store.run_store import FileBackedRunStore
from tests.fixtures.frontdoor import build_loop
from tests.fixtures.run_log import step_rows

VALUE = "Zq7" + "Xk9pw" + "Lm2"  # built from pieces so no scan reads it as a key
OFF = TrustGate(enabled=False)
TYPE = AgentAction(action_type=ActionType.TYPE, text=f"login {VALUE}", x=1, y=1)


@pytest.fixture(autouse=True)
def _stored_secret(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    vault.set_secret("pw", VALUE)


def _unreadable(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(self, *args, **kwargs):
        raise vault.SecretError("unreadable")

    monkeypatch.setattr(secret_text.Masker, "needles", fail)


async def _saved(root: Path, run_id: str) -> dict[str, str]:
    """state.json, run.jsonl and every step's traces, by name."""
    await bg_writer.flush()
    run = root / run_id
    paths = [run / "state.json", run / "run.jsonl", *run.glob("step_*/*_trace.json")]
    return {p.relative_to(run).as_posix(): p.read_text(encoding="utf-8") for p in paths if p.is_file()}


def _leaks(files: dict[str, str]) -> list[str]:
    return [name for name, text in files.items() if VALUE.lower() in text.lower()]


async def _step(monkeypatch, root: Path, action: AgentAction, **executor_fields):
    loop, executor = build_loop(monkeypatch, root, [action], gate=OFF)
    if executor_fields:

        async def execute(planned: AgentAction) -> ExecutedAction:
            executor.executed.append(planned)
            return ExecutedAction(action=planned, success=True, **executor_fields)

        executor.execute = execute
    run_id = loop.run_store.create_run("Fill in the form").run_id
    await loop.step_run(StepRequest(run_id=run_id))
    return loop, executor, run_id


CASES = {
    "type": (TYPE, {}),
    "batch child": (
        AgentAction(action_type=ActionType.BATCH, actions=[AgentAction(action_type=ActionType.CLICK, x=1, y=1), TYPE]),
        {},
    ),
    "tool args and outputs": (
        AgentAction(
            action_type=ActionType.TOOL, tool="note", text=f"note {VALUE}",
            tool_args={"body": VALUE, "nested": [{"password": "hunter-two"}]},
        ),
        {"detail": f"wrote {VALUE}", "tool_outputs": [ToolOutput(tool="note", ok=True, output=f"saved {VALUE}")]},
    ),
}


@pytest.mark.parametrize("name", CASES)
async def test_a_typed_secret_is_in_no_saved_file_and_stays_raw_in_memory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    action, fields = CASES[name]
    loop, executor, run_id = await _step(monkeypatch, tmp_path, action, **({"detail": "ok", **fields}))

    files = await _saved(tmp_path, run_id)

    assert {"state.json", "run.jsonl", "step_1/progress_trace.json"} <= set(files)
    assert not _leaks(files) and "hunter-two" not in "".join(files.values())
    assert "[secret]" in files["state.json"] and "[secret]" in files["run.jsonl"]
    assert executor.executed == [action]
    state = await loop.run_store.get_run(run_id)
    assert state is not None and state.action_history[-1].action == action
    assert AgentState.model_validate_json(files["state.json"]).action_history
    assert StepLog.model_validate_json(json.dumps(step_rows(tmp_path / run_id / "run.jsonl")[0]))


async def test_a_page_dialog_and_a_subgoal_are_masked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    loop, executor = build_loop(monkeypatch, tmp_path, [TYPE], gate=OFF)
    executor.pop_last_dialog_message = lambda run_id: f"Alert: {VALUE} is weak"
    choose = loop.policy_service.choose_action

    async def with_subgoal(*args, **kwargs) -> PolicyDecision:
        return (await choose(*args, **kwargs)).model_copy(update={"active_subgoal": f"enter {VALUE}!"})

    loop.policy_service.choose_action = with_subgoal
    run_id = loop.run_store.create_run("Fill in the form").run_id
    await loop.step_run(StepRequest(run_id=run_id))

    files = await _saved(tmp_path, run_id)

    assert not _leaks(files) and "Alert: [secret] is weak" in files["state.json"]
    state = await loop.run_store.get_run(run_id)
    assert state is not None and VALUE in state.observation_history[-1].summary


async def test_a_hand_over_row_is_masked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ask = AgentAction(action_type=ActionType.WAIT_FOR_USER, text=f"Is {VALUE} the right password?")
    _loop, executor, run_id = await _step(monkeypatch, tmp_path, ask)

    files = await _saved(tmp_path, run_id)

    assert executor.executed == [] and not _leaks(files)
    row = step_rows(tmp_path / run_id / "run.jsonl")[0]
    assert row["executed_action"]["handed_over"] and "[secret]" in row["executed_action"]["detail"]


@pytest.mark.parametrize("name", CASES)
async def test_an_unreadable_secret_withholds_the_text_and_the_files_still_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    _unreadable(monkeypatch)
    action, fields = CASES[name]
    _loop, _executor, run_id = await _step(monkeypatch, tmp_path, action, **({"detail": "ok", **fields}))

    files = await _saved(tmp_path, run_id)

    assert not _leaks(files) and "withheld" in files["state.json"]
    assert AgentState.model_validate_json(files["state.json"]).action_history
    assert StepLog.model_validate_json(json.dumps(step_rows(tmp_path / run_id / "run.jsonl")[0]))


async def test_a_restarted_run_loads_and_takes_its_next_step(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _loop, _executor, run_id = await _step(monkeypatch, tmp_path, TYPE)
    await bg_writer.flush()

    loop, executor = build_loop(monkeypatch, tmp_path, [TYPE], gate=OFF)
    response = await loop.step_run(StepRequest(run_id=run_id))

    assert response.step_count == 2 and executor.executed == [TYPE]
    assert not _leaks(await _saved(tmp_path, run_id))


@pytest.mark.parametrize("typed, proven", [(f"login {VALUE}", True), ("something never typed", False)])
async def test_a_resumed_run_proves_its_done_against_the_masked_log(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, typed: str, proven: bool
) -> None:
    monkeypatch.setenv("OPERON_DONE_PROOF", "on")
    loop, _executor = build_loop(monkeypatch, tmp_path, [TYPE], gate=OFF)
    loop.verifier_service = OwnDoneVerifier()
    run_id = loop.run_store.create_run("Fill in the form").run_id
    await loop.step_run(StepRequest(run_id=run_id))
    await bg_writer.flush()

    done = AgentAction(action_type=ActionType.STOP, text=f'I typed "{typed}" in step 1.')
    loop, _executor = build_loop(monkeypatch, tmp_path, [done], gate=OFF)
    loop.verifier_service = OwnDoneVerifier()
    await loop.step_run(StepRequest(run_id=run_id))

    record = json.loads((tmp_path / run_id / "step_2" / "done_proof.json").read_text(encoding="utf-8"))
    assert record["proven"] is proven, record["findings"]


@pytest.mark.parametrize("quote", ['"', "\u2019"], ids=["double quote", "curly apostrophe"])
async def test_a_done_proof_finding_holds_no_piece_of_a_quoted_secret(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, quote: str
) -> None:
    head, tail = "Kv8" + "Rd2mq", "Hs5" + "Wn7cj"
    secret = head + quote + tail
    vault.set_secret("quoted", secret)
    monkeypatch.setenv("OPERON_DONE_PROOF", "on")
    done = AgentAction(action_type=ActionType.STOP, text=f'I typed "{secret}" in step 1.')
    other = AgentAction(action_type=ActionType.TYPE, text="something else", x=1, y=1)
    loop, _executor = build_loop(monkeypatch, tmp_path, [other, done], gate=OFF)
    loop.verifier_service = OwnDoneVerifier()
    run_id = loop.run_store.create_run("Fill in the form").run_id
    await loop.step_run(StepRequest(run_id=run_id))
    await loop.step_run(StepRequest(run_id=run_id))

    files = await _saved(tmp_path, run_id)
    files["done_proof.json"] = (tmp_path / run_id / "step_2" / "done_proof.json").read_text(encoding="utf-8")

    assert not json.loads(files["done_proof.json"])["proven"]
    assert not [name for name, text in files.items() if head in text or tail in text]


@pytest.mark.parametrize("quote", ["", '"', "\u2019"], ids=["plain", "double quote", "curly apostrophe"])
async def test_an_unbroken_run_proves_a_done_that_quotes_the_typed_secret(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, quote: str
) -> None:
    secret = "Kv8" + "Rd2mq" + quote + "Hs5"
    vault.set_secret("quoted", secret)
    monkeypatch.setenv("OPERON_DONE_PROOF", "on")
    typed = AgentAction(action_type=ActionType.TYPE, text=secret, x=1, y=1)
    done = AgentAction(action_type=ActionType.STOP, text=f'I typed "{secret}" in step 1.')
    loop, _executor = build_loop(monkeypatch, tmp_path, [typed, done], gate=OFF)
    loop.verifier_service = OwnDoneVerifier()
    run_id = loop.run_store.create_run("Fill in the form").run_id
    await loop.step_run(StepRequest(run_id=run_id))
    await loop.step_run(StepRequest(run_id=run_id))

    record = json.loads((tmp_path / run_id / "step_2" / "done_proof.json").read_text(encoding="utf-8"))
    assert record["proven"], record["findings"]


async def test_an_unbroken_run_does_not_prove_one_secret_typed_and_another_claimed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    claimed = "Kv8" + "Rd2mq" + "Hs5"
    vault.set_secret("claimed", claimed)
    monkeypatch.setenv("OPERON_DONE_PROOF", "on")
    done = AgentAction(action_type=ActionType.STOP, text=f'I typed "{claimed}" in step 1.')
    loop, _executor = build_loop(monkeypatch, tmp_path, [TYPE, done], gate=OFF)
    loop.verifier_service = OwnDoneVerifier()
    run_id = loop.run_store.create_run("Fill in the form").run_id
    await loop.step_run(StepRequest(run_id=run_id))
    await loop.step_run(StepRequest(run_id=run_id))

    files = await _saved(tmp_path, run_id)
    files["done_proof.json"] = (tmp_path / run_id / "step_2" / "done_proof.json").read_text(encoding="utf-8")
    record = json.loads(files["done_proof.json"])

    assert not record["proven"] and "claimed typed" in record["note"]
    assert not _leaks(files) and not [name for name, text in files.items() if claimed in text]


# ── the writers ───────────────────────────────────────────────────────────


def _debug() -> ModelDebugArtifacts:
    return ModelDebugArtifacts(prompt_artifact_path="p", raw_response_artifact_path="r", parsed_artifact_path="d")


def _row(action: AgentAction) -> StepLog:
    return StepLog(
        run_id="r", step_id="step_1", step_index=1, before_artifact_path="/x/before.png",
        perception_debug=_debug(), policy_debug=_debug(),
        perception=ScreenPerception(summary="A form", page_hint="checkout_page", capture_artifact_path="/x/before.png"),
        policy_decision=PolicyDecision(action=action, rationale="r", confidence=0.5, active_subgoal="s"),
        executed_action=ExecutedAction(action=action, success=True, detail="ok"),
        verification_result=VerificationResult(
            status=VerificationStatus.SUCCESS, expected_outcome_met=True, stop_condition_met=False, reason="ok"
        ),
        recovery_decision=RecoveryDecision(strategy=RecoveryStrategy.ADVANCE, message="m"),
        progress_state=ProgressState(repeated_action_count={"click|xy:0:0|": 2}),
        action_channels={"pixels": 1},
        started_at="2026-01-02T03:04:05.000006Z", step_latency_ms=1.5,
    )


def test_a_row_and_a_state_with_nothing_to_mask_are_written_byte_for_byte() -> None:
    row = _row(AgentAction(action_type=ActionType.TYPE, text="hello", x=1, y=1))
    state = AgentState(
        run_id="r", intent="t", status=RunStatus.RUNNING, observation_history=[row.perception],
        action_history=[row.executed_action], verification_history=[row.verification_result],
        progress_state=row.progress_state, started_at=row.started_at,
    )

    assert run_row_json(row) == row.model_dump_json()
    assert state_json(state) == state.model_dump_json()
    assert state_json(state, indent=2) == state.model_dump_json(indent=2)


FAMILIES = [
    AgentAction(action_type=ActionType.TYPE, text=VALUE, x=1, y=1, press_enter=True),
    AgentAction(action_type=ActionType.NAVIGATE, url=f"https://a.test/?q={VALUE}"),
    AgentAction(action_type=ActionType.PRESS_KEY, key=VALUE),
    AgentAction(action_type=ActionType.HOTKEY, key=VALUE),
    AgentAction(action_type=ActionType.CLICK, x=1, y=1, modifiers=["shift"], target_element_id=VALUE),
    AgentAction(action_type=ActionType.BATCH, actions=[AgentAction(action_type=ActionType.TYPE, text=VALUE)]),
    AgentAction(action_type=ActionType.TOOL, tool="note", text=VALUE, tool_args={"body": VALUE}),
]


@pytest.mark.parametrize("readable", [True, False])
@pytest.mark.parametrize("action", FAMILIES, ids=lambda a: a.action_type.value)
def test_every_kind_of_action_saves_masked_and_loads(monkeypatch, readable: bool, action: AgentAction) -> None:
    if not readable:
        _unreadable(monkeypatch)

    saved = run_row_json(_row(action))

    assert VALUE not in saved
    loaded = StepLog.model_validate_json(saved)
    assert loaded.executed_action.action.action_type is action.action_type
    assert loaded.executed_action.action.modifiers == action.modifiers
    assert loaded.action_channels == {"pixels": 1} and loaded.before_artifact_path == "/x/before.png"


@pytest.mark.parametrize("readable", [True, False])
@pytest.mark.parametrize("stored", ["secret", "pw", VALUE])
def test_a_placeholder_survives_the_mask(monkeypatch, stored: str, readable: bool) -> None:
    vault.set_secret("other", stored)
    if not readable:
        _unreadable(monkeypatch)
    action = AgentAction(action_type=ActionType.TYPE, text="{{secret:pw}}", x=1, y=1)

    saved = json.loads(run_row_json(_row(action)))

    assert vault.action_uses_secret(saved["executed_action"]["action"])
    assert vault.action_uses_secret(saved["policy_decision"]["action"])


def test_a_masking_bug_withholds_the_text(monkeypatch) -> None:
    def boom(*args):
        raise RuntimeError("bug")

    monkeypatch.setattr("operon.store.masked.clean_text", boom)

    saved = run_row_json(_row(TYPE))

    assert VALUE not in saved and "withheld" in saved


def test_marking_a_run_interrupted_rewrites_it_masked(tmp_path: Path) -> None:
    store = FileBackedRunStore(tmp_path / "runs")
    state = store.create_run("Fill in the form")
    state.action_history.append(ExecutedAction(action=TYPE, success=True, detail="ok"))
    path = tmp_path / "runs" / state.run_id / "state.json"
    path.write_text(state.model_dump_json(), encoding="utf-8")  # as saved before KAN-433
    os.utime(path, (0, 0))
    (path.parent / "owner.json").unlink(missing_ok=True)  # the process that made it is gone

    assert checkpoints.mark_interrupted_runs(tmp_path / "runs") == [state.run_id]

    assert VALUE not in path.read_text(encoding="utf-8")


# ── signatures and their readers ──────────────────────────────────────────


@pytest.mark.parametrize("readable", [True, False])
def test_a_signature_hides_the_secret_and_still_tells_texts_apart(monkeypatch, readable: bool) -> None:
    other = "Qm4" + "Tt8vb" + "Nc6"
    vault.set_secret("other", other)
    if not readable:
        _unreadable(monkeypatch)

    def sign(value: str) -> tuple[str, str]:
        action = AgentAction(action_type=ActionType.TYPE, text=f"login {value}", x=1, y=1)
        return action_signature(action), subgoal_signature(f"type {value}, then go")

    assert sign(VALUE) == sign(VALUE)
    assert all(a != b for a, b in zip(sign(VALUE), sign(other), strict=True))
    assert not any(v.lower() in part.lower() for v in (VALUE, other) for part in (*sign(VALUE), *sign(other)))


def test_a_signature_of_a_secret_with_a_lone_surrogate_is_made() -> None:
    assert VALUE.lower() not in subgoal_signature(f"type {VALUE}\ud800")


def test_a_signature_with_no_secret_is_unchanged() -> None:
    action = AgentAction(action_type=ActionType.TYPE, text=" Hello There ", x=60, y=1)

    assert action_signature(action) == "type|xy:50:0|hello there"
    assert subgoal_signature("Open the Page!") == "open_the_page"


@pytest.mark.parametrize("text, repeats", [("[secret]", 0), (secret_text.WITHHELD, 0), ("{{secret:pw}}", 1)])
def test_two_masked_actions_are_not_judged_a_repeat(text: str, repeats: int) -> None:
    row = {"executed_action": {"action": {"action_type": "type", "text": text}, "success": True}}

    assert compute_efficiency([row, row])["wasted_repeat"] == repeats


LONG = ("Jd4" + "Mn8qs") * 13 + "Vb6w"  # 108 characters
BROKE = "Stopped after typing at least 108 of 114 characters: the run was stopped"


def _cut_type(text: str, *, batch: bool, legacy: bool) -> dict:
    """The saved, reloaded row of a type that stopped after 108 characters."""
    typed = AgentAction(action_type=ActionType.TYPE, text=text)
    action = typed
    fields: dict = {"detail": BROKE} if legacy else {"detail": "stopped", "typed_prefix_chars": 108}
    if batch:
        action = AgentAction(action_type=ActionType.BATCH, actions=[typed])
        fields["batch_failed_index"] = 0
        fields["detail"] = f"Batch failed on type: {fields['detail']}"
    row = _row(action)
    row.executed_action = ExecutedAction(action=action, success=False, **fields)
    return json.loads(run_row_json(row))


def _confirmed(row: dict) -> list[str]:
    actions, _steps = read_run_rows([row])
    return [a.text for a in actions if a.action_type == "type"]


@pytest.mark.parametrize("batch, legacy", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("lead", ["", "hello "])
def test_a_count_of_sent_characters_stops_at_the_mask(lead: str, batch: bool, legacy: bool) -> None:
    assert len(LONG) == 108
    vault.set_secret("long", LONG)
    row = _cut_type(lead + LONG + "UNSENT", batch=batch, legacy=legacy)

    assert "[secret]UNSENT" in json.dumps(row)
    assert _confirmed(row) == [lead]


@pytest.mark.parametrize("batch, legacy", [(False, False), (True, False), (False, True), (True, True)])
def test_a_count_on_unmasked_text_is_unchanged(batch: bool, legacy: bool) -> None:
    text = "a" * 108 + "UNSENT"

    assert _confirmed(_cut_type(text, batch=batch, legacy=legacy)) == ["a" * 108]


def test_two_different_stored_secrets_are_not_a_repeat_or_a_revisit(tmp_path: Path) -> None:
    from PIL import Image

    other = "Qm4" + "Tt8vb" + "Nc6"
    vault.set_secret("other", other)
    lines = []
    for index, value in enumerate((VALUE, other), start=1):
        after = tmp_path / f"step_{index}" / "after.png"
        after.parent.mkdir()
        Image.new("L", (64, 64), 128).save(after)
        row = _row(AgentAction(action_type=ActionType.TYPE, text=value, x=1, y=1))
        row.step_index = index
        row.verification_result.status = VerificationStatus.UNCERTAIN
        lines.append(run_row_json(row))
    (tmp_path / "run.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    score = run_efficiency(tmp_path)

    assert (score["total_steps"], score["wasted_repeat"], score["wasted_revisit"]) == (2, 0, 0)


def test_a_run_whose_step_log_is_masked_is_not_recorded(tmp_path: Path) -> None:
    from evals.replay import RecordingError, record_run
    from tests.evals.test_replay import real_run

    real_run(tmp_path)
    run_dir = next((tmp_path / "runs").iterdir())
    log = run_dir / "run.jsonl"
    log.write_text(log.read_text(encoding="utf-8").replace('"text":"hello"', '"text":"[secret]"'), encoding="utf-8")

    with pytest.raises(RecordingError, match="step log"):
        record_run(run_dir, task="t", mode="desktop")
