"""KAN-553 review: the rewrite that masks typed values keeps every file loadable and touches only Operon's records,
and what the model and the loop read is never changed by a typed value."""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

import pytest

from operon.agent.policy.progress_tracker import action_signature, subgoal_signature
from operon.agent.structure.runner import _clean
from operon.core import secret_text
from operon.core.run_logging import RunLogFileHandler
from operon.models.common import RunStatus
from operon.models.memory import MemoryOutcome, MemoryRecord
from operon.models.policy import ActionType, AgentAction, PolicyDecision
from operon.models.state import AgentState, PendingApproval
from operon.store import masked
from operon.store.masked import scrub_typed_secrets, state_json

# Built from pieces so no scan reads it as a key.
WORD = "plum" + "Harbor" + "-77x"
CARD = "4111 1111" + " 1111 1111"


@pytest.fixture(autouse=True)
def _fresh_masker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(secret_text, "_MASKER", secret_text.Masker())


def _register(value: str = WORD) -> None:
    secret_text.register_typed_secret(value)


def test_only_operons_records_are_rewritten(tmp_path: Path) -> None:
    _register()
    others = [tmp_path / "files" / "notes.txt", tmp_path / "files" / "deep" / "a.json", tmp_path / "other" / "b.log"]
    records = [tmp_path / "plan.json", tmp_path / "step_1" / "raw.txt"]
    for path in [*others, *records]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f'"{WORD}"', encoding="utf-8")

    scrub_typed_secrets(tmp_path, ended=True)

    assert [p.read_text(encoding="utf-8") for p in others] == [f'"{WORD}"'] * 3
    assert all(WORD not in p.read_text(encoding="utf-8") for p in records)


@pytest.mark.parametrize("word", ["auto", "waiting", "running", "batch", "browser"])
def test_a_password_that_is_an_enum_word_leaves_the_state_loadable(tmp_path: Path, word: str) -> None:
    _register(word)
    state = AgentState(
        run_id="r", intent="do it", status=RunStatus.PENDING, permission_mode="auto", plan_review="waiting",
        interrupted_from=RunStatus.RUNNING, environment="browser", retry_counts={f"open the page:{word}": 2, word: 1},
        hitl_message=f"typed {word}",
    )
    path = tmp_path / "state.json"
    path.write_text(state.model_dump_json(), encoding="utf-8")

    scrub_typed_secrets(tmp_path, ended=True)

    loaded = AgentState.model_validate_json(path.read_text(encoding="utf-8"))
    assert (loaded.permission_mode, loaded.plan_review, loaded.interrupted_from) == ("auto", "waiting", RunStatus.RUNNING)
    assert loaded.retry_counts == state.retry_counts
    assert loaded.hitl_message == "typed [secret]"


@pytest.mark.parametrize("word", ["none", "content", "click"])
def test_a_password_that_is_an_enum_word_leaves_a_row_loadable(tmp_path: Path, word: str) -> None:
    _register(word)
    decision = PolicyDecision(
        action=AgentAction(action_type=ActionType.CLICK, x=1, y=1), rationale=word + " it", confidence=0.5,
        active_subgoal="s",
    )
    path = tmp_path / "run.jsonl"
    path.write_text(decision.model_dump_json() + "\n", encoding="utf-8")

    scrub_typed_secrets(tmp_path, ended=True)

    loaded = PolicyDecision.model_validate_json(path.read_text(encoding="utf-8"))
    assert loaded.rationale == "[secret] it"
    assert loaded.action.action_type is ActionType.CLICK and loaded.expected_change is decision.expected_change


def test_what_a_resume_works_from_is_kept_until_the_run_ends(tmp_path: Path) -> None:
    _register()
    state = AgentState(
        run_id="r", intent=WORD, status=RunStatus.WAITING_FOR_USER, work_folder=f"/w/{WORD}",
        task_files=[f"/w/{WORD}.pdf"], pending_approval=PendingApproval(start_url=f"https://a.test/{WORD}"),
        hitl_message=WORD,
    )
    path = tmp_path / "state.json"
    path.write_text(state.model_dump_json(), encoding="utf-8")

    scrub_typed_secrets(tmp_path, ended=False)

    loaded = AgentState.model_validate_json(path.read_text(encoding="utf-8"))
    assert loaded.work_folder == state.work_folder and loaded.task_files == state.task_files
    assert loaded.pending_approval is not None and loaded.pending_approval.start_url == f"https://a.test/{WORD}"
    assert loaded.intent == WORD and loaded.hitl_message == "[secret]"


@pytest.mark.parametrize("status", [RunStatus.PENDING, RunStatus.SUCCEEDED])
def test_a_typed_value_inside_a_file_digest_leaves_it_as_it_was(tmp_path: Path, status: RunStatus) -> None:
    digest = "12:" + "0f9c4417ab" * 6 + "d2e1"
    _register("9c4417ab0f")
    state = AgentState(
        run_id="r", intent="do it", status=status, task_files=[f"/w/{WORD}.pdf"], task_file_digests=[digest],
    )
    _register()
    path = tmp_path / "state.json"
    path.write_text(state_json(state, indent=2), encoding="utf-8")

    scrub_typed_secrets(tmp_path, ended=status is RunStatus.SUCCEEDED)

    loaded = AgentState.model_validate_json(path.read_text(encoding="utf-8"))
    assert loaded.task_file_digests == [digest]
    # The name stays only while the run can be resumed: an ended run keeps no typed text (KAN-553).
    assert (loaded.task_files == state.task_files) is (status is RunStatus.PENDING)


def test_a_memory_row_at_its_cap_still_loads(tmp_path: Path) -> None:
    _register("abcd")  # shorter than its mask
    record = MemoryRecord(
        key="k" * 96 + "abcd", benchmark="b", hint="h" * 296 + "abcd", outcome=MemoryOutcome.FAILURE,
        subgoal="s" * 196 + "abcd",
    )
    path = tmp_path / "memory.jsonl"
    path.write_text(record.model_dump_json() + "\n", encoding="utf-8")

    scrub_typed_secrets(None, (path,), ended=True)

    text = path.read_text(encoding="utf-8")
    assert "abcd" not in text
    MemoryRecord.model_validate_json(text)


def test_newlines_stay_as_they_were(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _register()
    real = Path.write_text

    def as_on_windows(self, data, encoding=None, errors=None, newline=None):
        return real(self, data, encoding=encoding, errors=errors, newline="\r\n")

    monkeypatch.setattr(Path, "write_text", as_on_windows)
    paths = [tmp_path / name for name in ("a.txt", "b.json", "c.jsonl", "d.log")]
    for path in paths:
        path.write_bytes(f'{{"t": "{WORD}"}}\r\n'.encode())

    scrub_typed_secrets(tmp_path, ended=True)

    assert [p.read_bytes() for p in paths] == [b'{"t": "[secret]"}\r\n'] * 4


def test_a_line_logged_during_the_rewrite_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _register()
    log = tmp_path / "operon.log"
    log.write_text(f"typed {WORD}\n", encoding="utf-8")
    record = logging.LogRecord("operon", logging.INFO, "f", 1, "a late line", None, None)
    record.run_log_dir, record.run_id, record.step = tmp_path, "r", 1
    writer = threading.Thread(target=RunLogFileHandler().emit, args=(record,))
    real = masked._cleaned_bytes

    def while_another_thread_logs(path, data, needles, **kwargs):
        writer.start()
        writer.join(0.3)  # with the lock held it waits here; without it the line lands and is truncated away
        return real(path, data, needles, **kwargs)

    monkeypatch.setattr(masked, "_cleaned_bytes", while_another_thread_logs)

    scrub_typed_secrets(tmp_path, ended=True)
    writer.join(5)

    text = log.read_text(encoding="utf-8")
    assert "a late line" in text and WORD not in text


def test_one_bad_file_does_not_stop_the_rest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _register()
    (tmp_path / "surrogate.json").write_text(f'{{"a": "\\ud800 {WORD}"}}', encoding="utf-8")
    (tmp_path / "corrupt.json").write_text(f'{{"a": "{WORD}', encoding="utf-8")
    (tmp_path / "broken.txt").write_text(WORD, encoding="utf-8")
    (tmp_path / "fine.txt").write_text(WORD, encoding="utf-8")
    real = masked._cleaned_bytes

    def fails_on_one(path, data, needles, **kwargs):
        if path.name == "broken.txt":
            raise RuntimeError("cannot")
        return real(path, data, needles, **kwargs)

    monkeypatch.setattr(masked, "_cleaned_bytes", fails_on_one)

    scrub_typed_secrets(tmp_path, ended=True)

    for path in tmp_path.iterdir():
        assert WORD not in path.read_text(encoding="utf-8"), path.name
    assert (tmp_path / "broken.txt").read_text(encoding="utf-8").strip() == secret_text.WITHHELD


def test_a_typed_value_changes_nothing_the_model_or_the_loop_reads() -> None:
    action = AgentAction(action_type=ActionType.TYPE, text="test", x=1, y=1)
    text = f"run the test suite, card {CARD}"
    before = (action_signature(action), subgoal_signature("Run the test"), _clean(text, 200))

    _register("test")

    assert (action_signature(action), subgoal_signature("Run the test"), _clean(text, 200)) == before
    assert secret_text.masked_for_model(text) == text
    assert secret_text.cut_without_fragment(text, 500) == text
    assert secret_text.mask_then_cut(text, len(text) - 2) == text[:-2].split(" 4111")[0] + " "
    assert "test" not in secret_text.saved_text(text) and CARD not in secret_text.saved_text(text)


def _head(text: str, limit: int) -> str:
    return secret_text.masked_head(text, limit, 4096)


@pytest.mark.parametrize("cut", [secret_text.cut_without_fragment, secret_text.mask_then_cut, _head])
def test_a_cut_never_leaves_half_a_typed_value(cut) -> None:
    _register()

    assert cut("a" * 10 + WORD + " tail", 14) == "a" * 10
    assert cut("a" * 10 + WORD + " tail", 10 + len(WORD)) == "a" * 10 + WORD


def test_the_planner_report_and_the_persons_words_are_not_rewritten() -> None:
    from operon.agent.loop import AgentLoop, _remember_person_instruction
    from operon.models.plan import SubtaskPlannerState

    _register("test")
    planner = SubtaskPlannerState()
    AgentLoop._keep_report(planner, "the test passed")
    state = AgentState(run_id="r", intent="i", status=RunStatus.PENDING)
    _remember_person_instruction(state, "run the test again")

    assert planner.reports[-1].report == "the test passed"
    assert state.person_instructions == ["run the test again"]


def test_a_saved_loop_signature_holds_no_typed_value() -> None:
    _register()
    signature = action_signature(AgentAction(action_type=ActionType.TYPE, text=WORD, x=1, y=1))
    subgoal = subgoal_signature(f"Type {WORD} in")
    state = AgentState(run_id="r", intent="i", status=RunStatus.PENDING)
    state.progress_state.recent_actions = [signature]
    state.progress_state.latest_subgoal_signature = subgoal

    saved = state_json(state)

    assert WORD.lower() not in saved.lower() and "plumharbor" not in saved
    assert json.loads(saved)["progress_state"]["recent_actions"][0].startswith("type|")


def _state(**fields):
    from operon.models.state import AgentState

    return AgentState(run_id="r", intent=fields.pop("intent", "task"), status=fields.pop("status", RunStatus.RUNNING), **fields)


def test_a_key_made_of_typed_text_is_masked_and_field_names_stay() -> None:
    from operon.agent.policy.progress_tracker import subgoal_signature

    secret_text.register_typed_secret("sunflower77")
    secret_text.register_typed_secret("checked")  # also a counter's key
    state = _state(done_checks={"checked": 1})
    state.progress_state.subgoal_completion_page_signatures[subgoal_signature("Type sunflower77")] = "page"
    saved = state_json(state)
    assert "sunflower77" not in saved
    assert json.loads(saved)["done_checks"] == {"checked": 1}


def test_tool_arguments_have_no_structural_exemption(tmp_path: Path) -> None:
    secret_text.register_typed_secret("sunflower77")
    secret_text.register_typed_secret("4821")
    log = tmp_path / "run.jsonl"
    log.write_text(json.dumps({"tool_args": {"status": "sunflower77", "file_path": "sunflower77", "pin": 4821}}) + "\n")
    scrub_typed_secrets(tmp_path, ended=True)
    saved = log.read_text()
    assert "sunflower77" not in saved and "4821" not in saved


@pytest.mark.parametrize("status", [RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELLED])
def test_an_ended_run_keeps_no_card_number_with_nothing_typed(status: RunStatus) -> None:
    card = "4111 1111" + " 1111 1111"
    fields = {
        "intent": f"pay with {card}", "start_url": f"https://x.test/?card={card.replace(' ', '')}",
        "person_instructions": [f"use {card}"], "pause_reason": f"Type {card}?",
    }
    assert "1111" not in state_json(_state(status=status, **fields))
    assert card in state_json(_state(**fields))  # a run that can resume works from its task text


def test_a_card_in_a_loop_signature_is_masked() -> None:
    from operon.agent.policy.progress_tracker import subgoal_signature

    assert "1111" not in subgoal_signature("Type 4111 1111" + " 1111 1111")


@pytest.mark.parametrize("text", ["1234", 'value="1234"'])
def test_a_cut_leaves_no_part_of_a_short_value(text: str) -> None:
    secret_text.register_typed_secret("1234")
    end = text.index("1234") + 3
    assert secret_text.mask_then_cut(text, end) == text[: end - 3]
    assert secret_text.masked_head(text, end, 10) == text[: end - 3]
    assert secret_text.cut_without_fragment(text, end) == text[: end - 3]


def test_a_cut_inside_other_digits_is_not_moved_for_a_short_value() -> None:
    secret_text.register_typed_secret("1234")
    assert secret_text.mask_then_cut("id 912345", 7) == "id 9123"


def test_a_typed_value_never_breaks_a_secret_placeholder(tmp_path: Path) -> None:
    from operon.api.run_export import _saved_decision_typed_secret, secret_step_indexes
    from operon.core import vault

    secret_text.register_typed_secret("secret")
    action = {"action_type": "type", "text": "{{secret:LOGIN}}"}
    row = {"step_index": 1, "policy_decision": {"action": action}, "note": "the secret word"}
    (tmp_path / "run.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (tmp_path / "step_1").mkdir()
    (tmp_path / "step_1" / "policy_decision.json").write_text(json.dumps({"action": action}), encoding="utf-8")

    scrub_typed_secrets(tmp_path, ended=True)

    assert "the [secret] word" in (tmp_path / "run.jsonl").read_text(encoding="utf-8")
    assert secret_step_indexes(tmp_path) == {1}
    assert _saved_decision_typed_secret(tmp_path / "step_1")
    text = "type {{secret:LOGIN}} and {{ secret:secret }} now"
    kept = "type {{secret:LOGIN}} and {{ secret:[secret] }} now"
    assert secret_text.saved_text(text) == kept
    assert secret_text.mask_typed(text, secret_text.typed_needles()) == kept
    assert secret_text.safe_end(text, len("type {{sec")) == len("type {{sec")  # the marker is no secret to keep whole
    assert "{{secret:LOGIN}}" in state_json(_state(status=RunStatus.SUCCEEDED, intent="use {{secret:LOGIN}}"))
    for text in ("{{secret:A}}", "x {{ secret: B C }} y {{secret:}}{{secret:D}}", "{{secret: \n}}", "{secret:E}"):
        spans = [m.span() for m in secret_text._PLACEHOLDER.finditer(text)]
        assert spans == [m.span() for m in vault._PLACEHOLDER.finditer(text)]
    assert r"\s*?" not in secret_text._PLACEHOLDER.pattern and r"\s*\}" not in secret_text._PLACEHOLDER.pattern
