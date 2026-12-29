"""KAN-331: a saved done admits a gap, or claims an action the run log does not show."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from operon.agent.backends.model_adapter.backend import GAVE_UP_PREFIX
from operon.agent.done_proof import (
    GAVE_UP_PREFIX as DONE_PROOF_PREFIX,
)
from operon.agent.done_proof import (
    DoneFinding,
    DoneProof,
    LoggedAction,
    check_done,
    iter_runs,
    load_rows,
    main,
    read_run,
    unproven_note,
)
from operon.agent.subtask_planner import REPORTED_REASON
from operon.models.common import FailureCategory
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction
from operon.models.verification import VerificationResult, VerificationStatus
from operon.store.run_logger import append_step_log
from tests.fixtures.batches import batch, failed_batch, stopped_batch, untyped
from tests.fixtures.step_rows import step_row


def _row(
    step_index: int,
    *,
    rationale: str,
    policy_action: dict[str, Any] | None = None,
    executed: dict[str, Any] | None = None,
    earlier: list[dict[str, Any]] | None = None,
    record_type: str | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "step_index": step_index,
        "run_id": "inside-the-file",
        "policy_decision": {
            "rationale": rationale,
            "action": policy_action or {"action_type": "click"},
        },
        "executed_action": {
            "action": executed or {"action_type": "click"},
            "success": True,
            "detail": "ran",
        },
    }
    if earlier is not None:
        row["earlier_attempts"] = [
            {"action": action, "success": False, "detail": "retried"} for action in earlier
        ]
    if record_type is not None:
        row["record_type"] = record_type
    return row


def _done(
    step_index: int,
    rationale: str,
    *,
    text: str | None = None,
    executed: dict[str, Any] | None = None,
) -> dict[str, Any]:
    action: dict[str, Any] = {"action_type": "stop"}
    if text is not None:
        action["text"] = text
    # The done step's own executed action is the stop. A stop is not a logged action.
    return _row(
        step_index,
        rationale=rationale,
        policy_action=action,
        executed=executed if executed is not None else {"action_type": "stop"},
    )


def _write(run_dir: Path, rows: list[dict[str, Any]]) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row) for row in rows]
    (run_dir / "run.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return run_dir


def test_a_done_that_admits_the_nov25_gaps_is_unproven(tmp_path: Path) -> None:
    rationale = (
        "I didn't get to open the list, and I didn't re-check slides 18 and 19. "
        "I did not check any publication details."
    )
    proof = read_run(_write(tmp_path / "nov25", [_done(3, rationale)]))
    assert proof is not None
    assert proof.proven is False
    assert [(finding.kind, finding.detail) for finding in proof.findings] == [
        ("admitted_gap", "I didn't get to open the list"),
        ("admitted_gap", "I didn't re-check slides 18 and 19"),
        ("admitted_gap", "I did not check any publication details"),
    ]


def test_a_screen_sentence_with_a_save_hotkey_is_proven(tmp_path: Path) -> None:
    run = _write(
        tmp_path / "saved",
        [
            _row(1, rationale="act", executed={"action_type": "hotkey", "key": "Control+s"}),
            _done(2, "The screen shows the file saved."),
        ],
    )
    proof = read_run(run)
    assert proof is not None
    assert proof.findings == ()
    assert proof.proven is True
    assert proof.step_index == 2
    assert proof.run_id == "saved"


@pytest.mark.parametrize(
    "message",
    [
        "The screen shows the list open and every slide checked.",
        "I didn't need to open the old file; the new list is already saved.",
        'Slide 2 shows the right-aligned title "Note".',
        "Slide 2 shows the right-aligned title “Note”.",
        "The screen shows lines 2-10 indented by one additional tab in VS Code.",
        "The screen shows the file saved.",
        "I wasn't supposed to open the old file.",
        "I was not meant to open the file.",
        "I didn't intend to check the list.",
    ],
)
def test_these_sentences_are_not_admitted_gaps(message: str) -> None:
    assert check_done(message, []) == ()


@pytest.mark.parametrize(
    "message",
    [
        "could not open the list",
        "I was not able to check the last slide",
        "without checking the last page",
        "The box was left unchecked.",
        "I didn't get to.",
        "I didn’t get to open the list",
        "I didn't really think it was time to open the file.",
    ],
)
def test_admitted_gap_phrases(message: str) -> None:
    findings = check_done(message, [])
    assert findings
    assert all(finding.kind == "admitted_gap" for finding in findings)


def test_a_gap_verb_more_than_six_words_after_a_negation_is_not_a_gap() -> None:
    message = "I didn't really think it was the time to open the file."
    assert check_done(message, []) == ()


def test_a_long_gap_clause_is_collapsed_and_truncated() -> None:
    message = "I   didn't\tcheck   " + ("word " * 80)
    findings = check_done(message, [])
    assert len(findings) == 1
    assert findings[0].kind == "admitted_gap"
    assert "  " not in findings[0].detail
    assert "\t" not in findings[0].detail
    assert len(findings[0].detail) == 200


def test_a_negated_open_is_a_gap_and_not_an_unlogged_claim() -> None:
    findings = check_done("I didn't get to open the list.", [])
    assert [finding.kind for finding in findings] == ["admitted_gap"]
    opened = check_done("I didn't opened the file.", [])
    assert [finding.kind for finding in opened] == ["admitted_gap"]


def test_a_negated_typed_claim_is_not_unlogged() -> None:
    assert check_done("I didn't typed the title.", []) == ()
    assert check_done("I did not type the title.", []) == ()
    assert check_done("I never typed the title.", []) == ()


def test_seeing_no_errors_is_not_an_admitted_gap() -> None:
    saved = check_done(
        "I saved the file without seeing any errors.",
        [LoggedAction("hotkey", key="ctrl+s")],
    )
    assert saved == ()
    checked = check_done("I checked the result and could not see any errors.", [])
    assert checked == ()
    assert check_done("I didn't see any issues.", []) == ()
    still = check_done("I could not see the file.", [])
    assert still and still[0].kind == "admitted_gap"
    assert check_done("without checking the last page", [])


def test_a_dot_in_a_url_or_filename_does_not_end_the_sentence() -> None:
    typed = check_done(
        'I opened https://example.com and typed "hello".',
        [LoggedAction("navigate")],
    )
    assert typed == (DoneFinding("unlogged_action", 'claimed typed "hello"'),)
    saved = check_done("I opened report.txt and saved it.", [LoggedAction("navigate")])
    assert saved == (DoneFinding("unlogged_action", "claimed saved"),)
    split = check_done("I opened the file. I typed the title.", [LoggedAction("click")])
    assert split == (DoneFinding("unlogged_action", "claimed typed"),)


def test_without_before_a_verb_is_not_a_claim() -> None:
    findings = check_done("I clicked the button without having typed the title.", [])
    assert [finding.detail for finding in findings] == ["claimed clicked"]


def test_one_sentence_can_admit_a_gap_and_claim_an_unlogged_action() -> None:
    message = "I opened the file but didn't check the last page."
    findings = check_done(message, [])
    assert [finding.kind for finding in findings] == ["admitted_gap", "unlogged_action"]
    assert findings[1].detail == "claimed opened"
    logged = check_done(message, [LoggedAction("click")])
    assert [finding.kind for finding in logged] == ["admitted_gap"]


def test_i_typed_the_title_needs_a_type_action() -> None:
    clicks = [LoggedAction("click"), LoggedAction("double_click")]
    unlogged = check_done("I typed the title", clicks)
    assert unlogged == (DoneFinding("unlogged_action", "claimed typed"),)
    proven = check_done("I typed the title", [LoggedAction("type", text="title")])
    assert proven == ()
    we_typed = check_done("We typed the title", [LoggedAction("type", text="anything")])
    assert we_typed == ()


def test_a_quoted_type_must_match_the_logged_text() -> None:
    world = check_done('I typed "hello"', [LoggedAction("type", text="world")])
    assert world == (DoneFinding("unlogged_action", 'claimed typed "hello"'),)
    contained = check_done('I typed "hello"', [LoggedAction("type", text="say hello now")])
    assert contained == ()
    curly = check_done("I typed “Hello”", [LoggedAction("type", text="say hello now")])
    assert curly == ()
    missing_case = check_done('I typed "Hello"', [LoggedAction("type", text="world")])
    assert missing_case == (DoneFinding("unlogged_action", 'claimed typed "Hello"'),)


def test_a_quoted_field_name_is_not_the_typed_text() -> None:
    hello = [LoggedAction("type", text="hello")]
    assert check_done('I typed "hello" into the "Search" field.', hello) == ()
    assert check_done('I entered "Alice" in the "Name" box.', [LoggedAction("type", text="Alice")]) == ()
    label = check_done('I typed "hello" into the "Search" field.', [LoggedAction("type", text="Search")])
    assert label == (DoneFinding("unlogged_action", 'claimed typed "hello"'),)
    both = check_done('I typed "hello" and "world".', hello)
    assert both == (DoneFinding("unlogged_action", 'claimed typed "world"'),)


def test_i_saved_needs_a_save_key() -> None:
    clicks = check_done("I saved the file.", [LoggedAction("click")])
    assert clicks == (DoneFinding("unlogged_action", "claimed saved"),)
    hotkey = check_done("I saved the file.", [LoggedAction("hotkey", key="Control+s")])
    assert hotkey == ()
    press = check_done("I saved the file.", [LoggedAction("press_key", key="ctrl+S")])
    assert press == ()
    command = check_done("I saved the file.", [LoggedAction("hotkey", key="Command+s")])
    assert command == ()
    shifted = check_done("I saved the file.", [LoggedAction("hotkey", key="ctrl+shift+s")])
    assert shifted == ()
    unlogged = DoneFinding("unlogged_action", "claimed saved")
    assert check_done("I saved the file.", [LoggedAction("hotkey", key="Escape")]) == (unlogged,)
    assert check_done("I saved the file.", [LoggedAction("press_key", key="Backspace")]) == (unlogged,)
    assert check_done("I saved the file.", [LoggedAction("hotkey", key="Shift+Tab")]) == (unlogged,)
    assert check_done("I saved the file.", [LoggedAction("press_key", key="s")]) == (unlogged,)
    assert check_done("I saved the file.", [LoggedAction("hotkey", key="Shift+s")]) == (unlogged,)


@pytest.mark.parametrize(
    ("message", "action", "proven", "detail"),
    [
        ("I opened the file.", LoggedAction("click"), True, None),
        ("I clicked the button.", LoggedAction("right_click"), True, None),
        ("I pressed the key.", LoggedAction("press_key", key="Enter"), True, None),
        ("I selected the row.", LoggedAction("double_click"), True, None),
        ("I double-clicked the icon.", LoggedAction("triple_click"), True, None),
        ("I opened the file.", LoggedAction("type", text="x"), False, "claimed opened"),
        ("I entered the name.", LoggedAction("type", text="a"), True, None),
        ("I wrote the note.", LoggedAction("type", text="a"), True, None),
        ("I pasted the line.", LoggedAction("type", text="a"), True, None),
        ("I launched the app.", LoggedAction("launch_app"), True, None),
        ("I launched the app.", LoggedAction("click"), False, "claimed launched"),
        ("I scrolled the page.", LoggedAction("scroll"), True, None),
        ("I dragged the slider.", LoggedAction("drag"), True, None),
        ("I navigated to the site.", LoggedAction("navigate"), True, None),
        ("I navigated to the site.", LoggedAction("click"), False, "claimed navigated"),
    ],
)
def test_claim_verbs_match_their_action_family(
    message: str, action: LoggedAction, proven: bool, detail: str | None
) -> None:
    findings = check_done(message, [action])
    if proven:
        assert findings == ()
    else:
        assert findings == (DoneFinding("unlogged_action", detail or ""),)


def test_batch_children_count_as_logged_actions(tmp_path: Path) -> None:
    batch = {
        "action_type": "batch",
        "actions": [
            {"action_type": "stop"},
            {
                "action_type": "batch",
                "actions": [{"action_type": "type", "text": "say hello now", "tool": None}],
            },
        ],
    }
    proof = read_run(
        _write(
            tmp_path / "batch",
            [_row(1, rationale="act", executed=batch), _done(2, 'I typed "hello".')],
        )
    )
    assert proof is not None
    assert proof.proven is True


def _batch_of_click_then_type() -> dict[str, Any]:
    return {
        "action_type": "batch",
        "actions": [
            {"action_type": "click"},
            {"action_type": "type", "text": "hello"},
        ],
    }


def _run_batch(
    tmp_path: Path,
    name: str,
    *,
    success: bool | None,
    batch_failed_index: int,
    message: str,
    earlier: bool = False,
) -> Any:
    record: dict[str, Any] = {
        "action": _batch_of_click_then_type(),
        "detail": "ran",
        "batch_failed_index": batch_failed_index,
    }
    if success is not None:
        record["success"] = success
    if earlier:
        row = _row(1, rationale="act", executed={"action_type": "click"})
        row["earlier_attempts"] = [record]
    else:
        row = _row(1, rationale="act", executed={"action_type": "click"})
        row["executed_action"] = record
    return read_run(_write(tmp_path / name, [row, _done(2, message)]))


def test_a_failed_batch_does_not_count_children_that_never_ran(tmp_path: Path) -> None:
    unlogged = (DoneFinding("unlogged_action", 'claimed typed "hello"'),)
    stopped_first = _run_batch(
        tmp_path, "index0", success=False, batch_failed_index=0, message='I typed "hello".'
    )
    assert stopped_first is not None
    assert stopped_first.findings == unlogged
    stopped_on_type = _run_batch(
        tmp_path, "index1", success=False, batch_failed_index=1, message='I typed "hello".'
    )
    assert stopped_on_type is not None
    assert stopped_on_type.findings == unlogged
    click_ran = _run_batch(
        tmp_path,
        "click-ran",
        success=False,
        batch_failed_index=1,
        message="I clicked the button.",
    )
    assert click_ran is not None
    assert click_ran.proven is True
    type_ran = _run_batch(
        tmp_path, "success", success=True, batch_failed_index=1, message='I typed "hello".'
    )
    assert type_ran is not None
    assert type_ran.proven is True
    missing_success = _run_batch(
        tmp_path,
        "no-success",
        success=None,
        batch_failed_index=1,
        message='I typed "hello".',
    )
    assert missing_success is not None
    assert missing_success.findings == unlogged


def test_an_earlier_attempt_batch_ignores_children_that_never_ran(tmp_path: Path) -> None:
    proof = _run_batch(
        tmp_path,
        "earlier",
        success=False,
        batch_failed_index=0,
        message='I typed "hello".',
        earlier=True,
    )
    assert proof is not None
    assert proof.findings == (DoneFinding("unlogged_action", 'claimed typed "hello"'),)
    ran = _run_batch(
        tmp_path,
        "earlier-ran",
        success=True,
        batch_failed_index=1,
        message='I typed "hello".',
        earlier=True,
    )
    assert ran is not None
    assert ran.proven is True


def test_earlier_attempts_count_as_logged_actions(tmp_path: Path) -> None:
    proof = read_run(
        _write(
            tmp_path / "retry",
            [
                _row(
                    1,
                    rationale="act",
                    executed={"action_type": "click"},
                    earlier=[{"action_type": "type", "text": "the title"}],
                ),
                _done(2, "I typed the title."),
            ],
        )
    )
    assert proof is not None
    assert proof.proven is True


def test_a_gave_up_stop_is_not_a_done(tmp_path: Path) -> None:
    rationale = f"{GAVE_UP_PREFIX}could not open the list"
    proof = read_run(_write(tmp_path / "gaveup", [_done(4, rationale)]))
    assert proof is None


def test_run_end_and_pre_step_failure_rows_are_skipped(tmp_path: Path) -> None:
    rows = [
        _row(
            1,
            rationale="I typed the title.",
            executed={"action_type": "type", "text": "the title"},
            record_type="run_end",
        ),
        _row(
            2,
            rationale="act",
            executed={"action_type": "type", "text": "hidden"},
            record_type="pre_step_failure",
        ),
        _done(3, "I typed the title."),
        _row(
            9,
            rationale="Model gave up: ignored",
            policy_action={"action_type": "stop"},
            executed={"action_type": "type", "text": "the title"},
            record_type="run_end",
        ),
    ]
    proof = read_run(_write(tmp_path / "ended", rows))
    assert proof is not None
    assert proof.proven is False
    assert proof.findings == (DoneFinding("unlogged_action", "claimed typed"),)
    assert proof.step_index == 3


def test_the_last_done_step_is_the_one_that_is_checked(tmp_path: Path) -> None:
    rows = [
        _row(1, rationale="act", executed={"action_type": "type", "text": "title"}),
        _done(2, "I didn't check the list."),
        _done(5, "The screen shows the file saved."),
    ]
    proof = read_run(_write(tmp_path / "last", rows))
    assert proof is not None
    assert proof.step_index == 5
    assert proof.message == "The screen shows the file saved."
    assert proof.proven is True


def test_a_subtask_report_is_not_the_runs_done_or_give_up(tmp_path: Path) -> None:
    def reported(step_index: int, rationale: str) -> dict[str, Any]:
        row = _done(step_index, rationale)
        row["verification_result"] = {"status": "uncertain", "reason": f"{REPORTED_REASON}; the planner gave the next one."}
        return row

    assert read_run(_write(tmp_path / "only", [reported(1, "I didn't check the list.")])) is None
    rows = [_done(2, "The screen shows the file saved."), reported(3, GAVE_UP_PREFIX + "no list")]
    proof = read_run(_write(tmp_path / "after", rows))
    assert proof is not None and proof.step_index == 2


def _sent_back_done(step_index: int, rationale: str) -> dict[str, Any]:
    row = _done(step_index, rationale)
    row["verification_result"] = {"status": "uncertain", "stop_condition_met": False, "reason": "Sent back."}
    return row


@pytest.mark.parametrize("ending", [[], [{"record_type": "run_end", "in_step": True, "status": "failed"}]])
def test_a_sent_back_done_is_not_the_runs_done(tmp_path: Path, ending: list[dict[str, Any]]) -> None:
    rows = [_sent_back_done(1, "I didn't check the list."), *ending]
    assert read_run(_write(tmp_path / "sent-back", rows)) is None


def test_a_later_accepted_done_wins_over_a_sent_back_one(tmp_path: Path) -> None:
    rows = [_sent_back_done(1, "I didn't check the list."), _done(2, "The screen shows the file saved.")]
    proof = read_run(_write(tmp_path / "later", rows))
    assert proof is not None and proof.step_index == 2 and proof.proven is True


def test_a_done_answer_beside_the_rationale_is_checked(tmp_path: Path) -> None:
    proof = read_run(
        _write(
            tmp_path / "answer",
            [_done(1, "I can finish now.", text="I did not check the publication details.")],
        )
    )
    assert proof is not None
    assert proof.proven is False
    assert [finding.kind for finding in proof.findings] == ["admitted_gap"]
    assert "did not check the publication details" in proof.findings[0].detail


def test_a_done_answer_already_in_the_rationale_is_not_repeated(tmp_path: Path) -> None:
    rationale = "I can finish now. I did not check the publication details."
    proof = read_run(
        _write(
            tmp_path / "once",
            [_done(1, rationale, text="I did not check the publication details.")],
        )
    )
    assert proof is not None
    assert proof.message == rationale
    assert [finding.kind for finding in proof.findings] == ["admitted_gap"]
    assert proof.message.count("did not check the publication details") == 1


def test_the_done_wrapper_is_stripped_from_the_message(tmp_path: Path) -> None:
    wrapped = "Model says done (not checked; graders decide): I didn't check the list"
    from_rationale = read_run(_write(tmp_path / "wrap-rationale", [_done(1, wrapped)]))
    assert from_rationale is not None
    assert from_rationale.message == "I didn't check the list"
    assert from_rationale.findings[0].kind == "admitted_gap"
    from_text = read_run(
        _write(tmp_path / "wrap-text", [_done(1, "   ", text=wrapped)])
    )
    assert from_text is not None
    assert from_text.message == "I didn't check the list"


def test_read_run_requires_run_jsonl(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_run(tmp_path)


def test_iter_runs_reads_a_run_folder_or_its_children(tmp_path: Path) -> None:
    one = _write(tmp_path / "only", [_done(1, "The screen shows the file saved.")])
    assert iter_runs(one) == [one]
    parent = tmp_path / "runs"
    parent.mkdir()
    first = _write(parent / "b-run", [_done(1, "The screen shows the file saved.")])
    second = _write(parent / "a-run", [_done(1, "I didn't check the list.")])
    (parent / "memory").mkdir()
    (parent / "notes.txt").write_text("skip", encoding="utf-8")
    assert iter_runs(parent) == [second, first]
    assert iter_runs(parent / "memory") == []


def test_invalid_json_does_not_abort_the_sibling(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "run.jsonl").write_text("{", encoding="utf-8")
    _write(
        tmp_path / "good",
        [
            _row(1, rationale="act", executed={"action_type": "hotkey", "key": "Control+s"}),
            _done(2, "The screen shows the file saved."),
        ],
    )
    (tmp_path / "memory").mkdir()
    code = main([str(tmp_path)])
    output = capsys.readouterr().out
    assert code == 0
    assert "ERROR" in output
    assert "bad" in output
    assert "OK good step 2" in output
    assert output.strip().splitlines()[-1] == "dones=1 flagged=0 ok=1 no_done=0"


def test_cli_reports_flags_no_done_and_exits_when_nothing_was_found(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(tmp_path / "gap", [_done(4, "could not open the list")])
    _write(tmp_path / "gaveup", [_done(1, f"{GAVE_UP_PREFIX}stuck")])
    code = main([str(tmp_path / "gap"), str(tmp_path / "gaveup"), str(tmp_path / "missing")])
    output = capsys.readouterr().out
    assert code == 0
    assert "FLAG gap step 4: admitted_gap: could not open the list" in output
    assert "NO-DONE gaveup" in output
    assert "ERROR" in output and "missing" in output
    assert output.strip().splitlines()[-1] == "dones=1 flagged=1 ok=0 no_done=1"
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main([str(empty)]) == 2
    summary = capsys.readouterr().out.strip().splitlines()[-1]
    assert summary == "dones=0 flagged=0 ok=0 no_done=0"


def test_gave_up_prefix_matches_the_backend_constant() -> None:
    assert DONE_PROOF_PREFIX == GAVE_UP_PREFIX
    assert DONE_PROOF_PREFIX == "Model gave up: "


def test_unproven_note_lists_findings() -> None:
    findings = (
        DoneFinding("admitted_gap", "didn't check the list"),
        DoneFinding("unlogged_action", 'claimed typed "hello"'),
    )
    note = unproven_note(findings)
    assert note == (
        "Unproven done: admitted a gap (didn't check the list); "
        'claimed an action the log does not show (claimed typed "hello")'
    )
    assert "replaced" not in note
    assert "retried" not in note
    assert unproven_note(()) == ""


def test_a_stop_action_itself_is_not_a_logged_action(tmp_path: Path) -> None:
    proof = read_run(_write(tmp_path / "stop", [_done(1, "I clicked the button.")]))
    assert proof is not None
    assert proof.findings == (DoneFinding("unlogged_action", "claimed clicked"),)


def test_a_fresh_look_skip_of_a_batch_counts_no_child(tmp_path: Path) -> None:
    executed = {
        "action": {
            "action_type": "batch",
            "actions": [
                {"action_type": "click", "x": 10, "y": 20},
                {"action_type": "type", "text": "hello", "x": 10, "y": 20},
            ],
        },
        "success": False,
        "detail": "screen_changed: nothing was clicked",
        "failure_category": "stale_target_before_action",
    }
    proof = read_run(
        _write(
            tmp_path / "stale-batch",
            [_executed_row(1, executed), _done(2, 'I clicked the button and typed "hello".')],
        )
    )
    assert proof is not None
    assert {finding.detail for finding in proof.findings} == {"claimed clicked", 'claimed typed "hello"'}


def test_a_contracted_subject_is_still_a_claim() -> None:
    assert check_done("I've typed the title.", []) == (DoneFinding("unlogged_action", "claimed typed"),)
    assert check_done("We've saved the file.", []) == (DoneFinding("unlogged_action", "claimed saved"),)


def test_a_curly_apostrophe_in_typed_text_matches_the_log() -> None:
    curly = "It\u2019s ready"
    assert check_done(f'I typed "{curly}".', [LoggedAction("type", text=curly)]) == ()


def test_a_coordinate_type_counts_as_the_focus_click(tmp_path: Path) -> None:
    executed = {
        "action": {"action_type": "type", "text": "hello", "x": 100, "y": 200},
        "success": True,
        "detail": "typed",
    }
    proof = read_run(
        _write(tmp_path / "focus", [_executed_row(1, executed), _done(2, 'I clicked the field and typed "hello".')])
    )
    assert proof is not None and proof.findings == ()


def test_an_apostrophe_inside_single_quotes_stays_quoted() -> None:
    text = "don't stop. I did not check the list"
    assert check_done(f"I typed '{text}'.", [LoggedAction("type", text=text)]) == ()


def test_a_single_quoted_type_keeps_its_punctuation() -> None:
    wrong = check_done("I typed 'hello.txt'.", [LoggedAction("type", text="wrong")])
    assert wrong == (DoneFinding("unlogged_action", "claimed typed \"hello.txt\""),)
    quoted_gap = check_done(
        "I typed 'hello. I did not check the list'.",
        [LoggedAction("type", text="hello. I did not check the list")],
    )
    assert quoted_gap == ()


def test_a_structure_type_before_a_refusal_still_counts(tmp_path: Path) -> None:
    executed = {
        "action": {
            "action_type": "tool",
            "tool": "act_on_controls",
            "tool_args": {
                "actions": [
                    {"id": "a1", "op": "type", "value": "hello"},
                    {"id": "a2", "op": "click"},
                ]
            },
        },
        "success": False,
        "detail": "a2 is no longer on the screen; nothing was sent",
        "tool_outputs": [
            {
                "tool": "act_on_controls",
                "ok": False,
                "output": "a1 type: ok\na2 click: FAILED - nothing was sent",
            }
        ],
    }
    proof = _read_claim(tmp_path / "partial-tool", executed, 'I typed "hello".')
    assert proof.findings == ()


def test_a_terminal_failure_drops_the_earlier_done(tmp_path: Path) -> None:
    rows = [
        _row(1, rationale="act", executed={"action_type": "click"}),
        _done(2, "I clicked the button."),
        {"record_type": "run_end", "run_id": "budget", "step_index": 2, "status": "failed",
         "stop_reason": "max_step_limit_reached", "message": "Step limit reached after 2 steps."},
    ]
    assert read_run(_write(tmp_path / "budget", rows)) is None


def _run_end(**fields) -> dict:
    return {"record_type": "run_end", "run_id": "r", "step_index": 2, "status": "failed", "message": "ended", **fields}


def test_a_steps_own_end_row_keeps_its_done(tmp_path: Path) -> None:
    """KAN-257: every ending writes a run_end row, a step's own ending included."""
    rows = [
        _row(1, rationale="act", executed={"action_type": "click"}),
        _done(2, "I clicked the button."),
        _run_end(in_step=True),
    ]
    proof = read_run(_write(tmp_path / "step-end", rows))
    assert proof is not None and proof.step_index == 2 and proof.proven is True


def test_a_cancel_outside_any_step_still_clears_the_done(tmp_path: Path) -> None:
    rows = [
        _row(1, rationale="act", executed={"action_type": "click"}),
        _done(2, "I clicked the button."),
        _run_end(status="cancelled", in_step=False),
    ]
    assert read_run(_write(tmp_path / "cancelled", rows)) is None


def test_an_old_run_end_without_the_field_keeps_the_old_meaning(tmp_path: Path) -> None:
    rows = [_done(1, "I clicked."), _run_end(step_index=1)]
    assert "in_step" not in rows[1]
    assert read_run(_write(tmp_path / "old", rows)) is None


def test_a_quoted_negation_does_not_cancel_the_next_claim() -> None:
    findings = check_done(
        'I typed "I did not check" and clicked the button.',
        [LoggedAction("type", text="I did not check")],
    )
    assert findings == (DoneFinding("unlogged_action", "claimed clicked"),)


def test_a_type_stopped_between_chunks_keeps_only_the_sent_prefix(tmp_path: Path) -> None:
    text = "hello-unsent"
    detail = f"Stopped after typing at least 5 of {len(text)} characters: the run was stopped"
    executed = {
        "action": {"action_type": "type", "text": text},
        "success": False,
        "detail": detail,
        "failure_category": "execution_error",
    }
    suffix = _read_claim(tmp_path / "suffix", executed, 'I typed "unsent".')
    prefix = _read_claim(tmp_path / "prefix", executed, 'I typed "hello".')
    assert suffix.findings == (DoneFinding("unlogged_action", 'claimed typed "unsent"'),)
    assert prefix.findings == ()
    row = _row(1, rationale="act", executed={"action_type": "click"})
    row["executed_action"] = {"action": {"action_type": "click"}, "success": True, "detail": "clicked"}
    row["earlier_attempts"] = [executed]
    attempt = read_run(_write(tmp_path / "earlier", [row, _done(2, 'I typed "unsent".')]))
    assert attempt is not None and attempt.findings == (DoneFinding("unlogged_action", 'claimed typed "unsent"'),)


def test_typed_batch_fields_are_read_before_the_detail_text(tmp_path: Path) -> None:
    """KAN-344: the typed fields decide; the detail text is only the fallback for old run files."""
    text = "hello-unsent"
    executed = {
        "action": {"action_type": "type", "text": text},
        "success": False,
        "detail": "VM refused type: no count in this wording",
        "failure_category": "execution_error",
        "typed_prefix_chars": 5,
    }
    prefix = _read_claim(tmp_path / "prefix", executed, 'I typed "hello".')
    suffix = _read_claim(tmp_path / "suffix", executed, 'I typed "unsent".')
    assert prefix.findings == ()
    assert suffix.findings == (DoneFinding("unlogged_action", 'claimed typed "unsent"'),)
    secret = {**executed, "typed_prefix_chars": 0}
    none_of_it = _read_claim(tmp_path / "secret", secret, 'I typed "hello".')
    assert none_of_it.findings == (DoneFinding("unlogged_action", 'claimed typed "hello"'),)


def test_an_osworld_prefix_counts_characters_after_crlf_is_folded(tmp_path: Path) -> None:
    from operon.environments.osworld import type_pieces

    text = ("a\r\n" * 800) + "HELLO\r\n" + ("b\r\n" * 200) + "UNSENT\r\n" + ("c\r\n" * 800)
    normalized = text.replace("\r\n", "\n")
    pieces = type_pieces(normalized)
    sent = len(pieces[0])
    assert "HELLO" in pieces[0] and "HELLO" not in text[:sent]
    assert "UNSENT" not in pieces[0]
    detail = f"Stopped after typing at least {sent} of {len(normalized)} characters: the run was stopped"
    executed = {
        "action": {"action_type": "type", "text": text},
        "success": False,
        "detail": detail,
        "failure_category": "execution_error",
    }
    hello = _read_claim(tmp_path / "hello", executed, 'I typed "HELLO".')
    unsent = _read_claim(tmp_path / "unsent", executed, 'I typed "UNSENT".')
    assert hello.findings == ()
    assert unsent.findings == (DoneFinding("unlogged_action", 'claimed typed "UNSENT"'),)
    batch = {
        "action": {"action_type": "batch", "actions": [{"action_type": "type", "text": text}]},
        "success": False,
        "detail": f"Batch failed on type: {detail}",
        "failure_category": "execution_error",
        "batch_failed_index": 0,
    }
    batched = _read_claim(tmp_path / "batch", batch, 'I typed "HELLO".')
    missed = _read_claim(tmp_path / "batch-miss", batch, 'I typed "UNSENT".')
    assert batched.findings == ()
    assert missed.findings == (DoneFinding("unlogged_action", 'claimed typed "UNSENT"'),)


def test_a_negation_stops_at_but_for_a_later_claim() -> None:
    saved = check_done("I did not click but saved the file.", [])
    assert saved == (DoneFinding("unlogged_action", "claimed saved"),)
    typed = check_done('I didn\'t click but typed "hello".', [])
    assert typed == (DoneFinding("unlogged_action", 'claimed typed "hello"'),)
    denied = check_done("I clicked but did not save the file.", [])
    assert any(item.kind == "admitted_gap" for item in denied)
    assert all(item.detail != "claimed saved" for item in denied)
    assert any(item.detail == "claimed clicked" for item in denied)


def test_a_secret_type_stopped_between_chunks_does_not_keep_the_suffix(tmp_path: Path) -> None:
    text = "{{secret:NAME}}-UNSENT"
    detail = "Stopped after typing part of the text: the run was stopped"
    executed = {
        "action": {"action_type": "type", "text": text},
        "success": False,
        "detail": detail,
        "failure_category": "execution_error",
    }
    suffix = _read_claim(tmp_path / "suffix", executed, 'I typed "UNSENT".')
    assert suffix.findings == (DoneFinding("unlogged_action", 'claimed typed "UNSENT"'),)
    batch = {
        "action": {"action_type": "batch", "actions": [{"action_type": "type", "text": text}]},
        "success": False,
        "detail": f"Batch failed on type: {detail}",
        "failure_category": "execution_error",
        "batch_failed_index": 0,
    }
    batched = _read_claim(tmp_path / "batch", batch, 'I typed "UNSENT".')
    assert batched.findings == (DoneFinding("unlogged_action", 'claimed typed "UNSENT"'),)


def test_not_only_but_also_still_checks_the_actions() -> None:
    message = "I have not only opened the file but also saved it."
    both = check_done(message, [])
    assert both == (
        DoneFinding("unlogged_action", "claimed opened"),
        DoneFinding("unlogged_action", "claimed saved"),
    )
    opened = check_done(message, [LoggedAction("navigate")])
    assert opened == (DoneFinding("unlogged_action", "claimed saved"),)
    done = check_done(message, [LoggedAction("navigate"), LoggedAction("hotkey", key="ctrl+s")])
    assert done == ()
    denied = check_done("I have not opened the file.", [LoggedAction("navigate")])
    assert denied and denied[0].kind == "admitted_gap"


def test_not_only_but_also_is_not_an_admitted_gap() -> None:
    message = "I have not only opened the file but also reviewed every page."
    findings = check_done(message, [LoggedAction("navigate")])
    assert findings == ()
    bare = check_done("I have not opened the file.", [])
    assert any(item.kind == "admitted_gap" for item in bare)
    later = check_done(
        message + " I did not check the appendix.",
        [LoggedAction("navigate")],
    )
    assert any(item.kind == "admitted_gap" for item in later)


def test_a_finished_type_with_enter_counts_the_keypress(tmp_path: Path) -> None:
    text = "hello"
    done = 'I typed "hello" and pressed Enter.'
    finished = {
        "action": {"action_type": "type", "text": text, "press_enter": True},
        "success": True,
        "detail": f"Typed '{text}'",
    }
    proof = _read_claim(tmp_path / "enter", finished, done)
    assert proof.findings == ()
    plain = {
        "action": {"action_type": "type", "text": text},
        "success": True,
        "detail": f"Typed '{text}'",
    }
    missing = _read_claim(tmp_path / "plain", plain, done)
    assert missing.findings == (DoneFinding("unlogged_action", "claimed pressed"),)
    long = "hello-unsent"
    stopped = {
        "action": {"action_type": "type", "text": long, "press_enter": True},
        "success": False,
        "detail": f"Stopped after typing at least 5 of {len(long)} characters: the run was stopped",
        "failure_category": "execution_error",
    }
    interrupted = _read_claim(tmp_path / "stopped", stopped, done)
    assert interrupted is not None
    assert DoneFinding("unlogged_action", "claimed pressed") in interrupted.findings
    dialog = {
        "action": {"action_type": "type", "text": text, "press_enter": True},
        "success": True,
        "detail": "Stopped before typing: the page asked a question",
    }
    asked = _read_claim(tmp_path / "dialog", dialog, "I pressed Enter.")
    assert asked.findings == (DoneFinding("unlogged_action", "claimed pressed"),)
    earlier = _row(1, rationale="act", executed={"action_type": "scroll"})
    earlier["executed_action"] = {"action": {"action_type": "scroll"}, "success": True, "detail": "scrolled"}
    earlier["earlier_attempts"] = [finished]
    kept = read_run(_write(tmp_path / "earlier", [earlier, _done(2, done)]))
    assert kept is not None and kept.findings == ()
    batch = {
        "action": {
            "action_type": "batch",
            "actions": [{"action_type": "type", "text": text, "press_enter": True}],
        },
        "success": True,
        "detail": "ran",
    }
    batched = _read_claim(tmp_path / "batch", batch, done)
    assert batched.findings == ()


def test_a_failed_batch_type_keeps_only_the_sent_prefix(tmp_path: Path) -> None:
    text = "hello-unsent"
    detail = (
        f"Batch failed on type: Stopped after typing at least 5 of {len(text)} characters: "
        "the run was stopped"
    )
    executed = {
        "action": {
            "action_type": "batch",
            "actions": [{"action_type": "type", "text": text, "press_enter": True}],
        },
        "success": False,
        "detail": detail,
        "failure_category": "execution_error",
        "batch_failed_index": 0,
    }
    prefix = _read_claim(tmp_path / "prefix", executed, 'I typed "hello".')
    suffix = _read_claim(tmp_path / "suffix", executed, 'I typed "unsent".')
    pressed = _read_claim(tmp_path / "enter", executed, "I pressed Enter.")
    assert prefix.findings == ()
    assert suffix.findings == (DoneFinding("unlogged_action", 'claimed typed "unsent"'),)
    assert pressed.findings == (DoneFinding("unlogged_action", "claimed pressed"),)
    earlier = _row(1, rationale="act", executed={"action_type": "scroll"})
    earlier["executed_action"] = {"action": {"action_type": "scroll"}, "success": True, "detail": "scrolled"}
    earlier["earlier_attempts"] = [executed]
    attempt = read_run(_write(tmp_path / "earlier", [earlier, _done(2, 'I typed "hello".')]))
    assert attempt is not None and attempt.findings == ()
    with_click = {
        "action": {
            "action_type": "batch",
            "actions": [
                {"action_type": "click"},
                {"action_type": "type", "text": text, "press_enter": True},
            ],
        },
        "success": False,
        "detail": detail,
        "failure_category": "execution_error",
        "batch_failed_index": 1,
    }
    both = read_run(
        _write(tmp_path / "click", [_executed_row(1, with_click), _done(2, 'I clicked it and typed "hello".')])
    )
    assert both is not None and both.findings == ()


def test_a_batch_type_a_dialog_stopped_keeps_only_the_focus_click(tmp_path: Path) -> None:
    typed_then_asked = {
        "action": {
            "action_type": "batch",
            "actions": [{"action_type": "type", "text": "hello", "press_enter": True}],
        },
        "success": True,
        "detail": "Batch stopped after type: the page asked a question (type:ok)",
        "batch_failed_index": 0,
    }
    sent = read_run(
        _write(
            tmp_path / "sent",
            [_executed_row(1, typed_then_asked), _done(2, 'I typed "hello" and pressed Enter.')],
        )
    )
    assert sent is not None and sent.findings == ()
    before = {
        "action": {
            "action_type": "batch",
            "actions": [{"action_type": "type", "text": "hello", "press_enter": True, "x": 10, "y": 20}],
        },
        "success": True,
        "detail": (
            "Batch stopped after type: the page asked a question; "
            "Stopped before typing: the page asked a question (type:ok)"
        ),
        "batch_failed_index": 0,
    }
    click = _read_claim(tmp_path / "click", before, "I clicked the field.")
    typed = _read_claim(tmp_path / "typed", before, 'I typed "hello".')
    assert click.findings == ()
    assert typed.findings == (DoneFinding("unlogged_action", 'claimed typed "hello"'),)
    no_point = {
        "action": {
            "action_type": "batch",
            "actions": [{"action_type": "type", "text": "hello", "press_enter": True}],
        },
        "success": True,
        "detail": before["detail"],
        "batch_failed_index": 0,
    }
    dropped = read_run(
        _write(tmp_path / "dropped", [_executed_row(1, no_point), _done(2, 'I typed "hello" and pressed Enter.')])
    )
    assert dropped is not None
    assert DoneFinding("unlogged_action", 'claimed typed "hello"') in dropped.findings
    assert DoneFinding("unlogged_action", "claimed pressed") in dropped.findings


def test_a_negation_stops_before_but_or_and() -> None:
    saved = [LoggedAction("hotkey", key="ctrl+s")]
    assert check_done("I did not change the title but saved the file.", saved) == ()
    assert check_done("I didn't delete anything and saved the file.", saved) == ()
    still = check_done("I did not check the file but saved it.", saved)
    assert any(item.kind == "admitted_gap" for item in still)
    both = check_done("I did not check and I did not save.", [])
    assert any(item.kind == "admitted_gap" for item in both)


def test_a_present_tense_inability_is_a_gap() -> None:
    am_not = check_done("I am not able to verify the final result.", [])
    contracted = check_done("I'm not able to open the list.", [])
    assert am_not and am_not[0].kind == "admitted_gap"
    assert contracted and contracted[0].kind == "admitted_gap"


def test_a_negated_left_unchecked_is_not_a_gap() -> None:
    assert check_done("Nothing was left unchecked.", []) == ()
    assert check_done("No slides were left unchecked.", []) == ()
    still = check_done("The box was left unchecked.", [])
    assert still and still[0].kind == "admitted_gap"


def test_a_later_give_up_drops_the_earlier_done(tmp_path: Path) -> None:
    click = {"action_type": "click"}
    rows = [
        _row(1, rationale="act", executed=click),
        _done(2, "I clicked the button."),
        _done(3, f"{GAVE_UP_PREFIX}stuck"),
    ]
    assert read_run(_write(tmp_path / "gave-up", rows)) is None


def test_a_comma_list_keeps_the_subject_for_later_claims() -> None:
    findings = check_done(
        "I clicked the button, typed the title, and saved the file.",
        [LoggedAction("click")],
    )
    assert findings == (
        DoneFinding("unlogged_action", "claimed typed"),
        DoneFinding("unlogged_action", "claimed saved"),
    )


def test_a_nested_batch_keeps_the_tool_it_ran(tmp_path: Path) -> None:
    write = {
        "action_type": "tool",
        "tool": "write_file",
        "tool_args": {"path": "note.txt", "content": "hello"},
    }
    executed = {
        "action": {"action_type": "batch", "actions": [{"action_type": "batch", "actions": [write]}]},
        "success": True,
        "detail": "Executed batch: batch:ok",
        "tool_outputs": [{"tool": "write_file", "ok": True, "output": "Wrote 5 bytes to note.txt"}],
    }
    wrote = _read_claim(tmp_path / "wrote", executed, 'I wrote "hello" to the file.')
    assert wrote.findings == ()
    click = {
        "action_type": "tool",
        "tool": "act_on_controls",
        "tool_args": {"actions": [{"id": "a1", "op": "click"}]},
    }
    structure = {
        "action": {"action_type": "batch", "actions": [{"action_type": "batch", "actions": [click]}]},
        "success": True,
        "detail": "Executed batch: batch:ok",
        "tool_outputs": [{"tool": "act_on_controls", "ok": True, "output": "a1 click: ok"}],
    }
    clicked = _read_claim(tmp_path / "clicked", structure, "I clicked it.")
    assert clicked.findings == ()
    failed_inner = {
        "action": {
            "action_type": "batch",
            "actions": [
                {
                    "action_type": "batch",
                    "actions": [
                        write,
                        {"action_type": "tool", "tool": "read_file", "tool_args": {"path": "missing"}},
                    ],
                }
            ],
        },
        "success": False,
        "detail": "Batch failed on batch: Batch failed on tool: missing",
        "batch_failed_index": 0,
        "tool_outputs": [{"tool": "write_file", "ok": True, "output": "Wrote 5 bytes to note.txt"}],
    }
    partial = read_run(
        _write(tmp_path / "partial", [_executed_row(1, failed_inner), _done(2, 'I wrote "hello" to the file.')])
    )
    assert partial is not None and partial.findings == ()
    unread = read_run(
        _write(tmp_path / "unread", [_executed_row(1, failed_inner), _done(2, 'I wrote "world" to the file.')])
    )
    assert unread is not None and unread.findings == (DoneFinding("unlogged_action", 'claimed wrote "world"'),)


def test_a_dialog_in_a_nested_batch_does_not_count_the_later_type(tmp_path: Path) -> None:
    executed = {
        "action": {
            "action_type": "batch",
            "actions": [
                {
                    "action_type": "batch",
                    "actions": [
                        {"action_type": "click", "x": 1, "y": 2},
                        {"action_type": "type", "text": "hello"},
                    ],
                }
            ],
        },
        "success": True,
        "detail": "Batch stopped after batch: the page asked a question; inner batch stopped at 0 (batch:ok)",
        "batch_failed_index": 0,
    }
    clicked = _read_claim(tmp_path / "click", executed, "I clicked the button.")
    typed = _read_claim(tmp_path / "typed", executed, 'I typed "hello".')
    assert clicked.findings == ()
    assert typed.findings == (DoneFinding("unlogged_action", 'claimed typed "hello"'),)


def test_a_dialog_three_batches_deep_does_not_count_the_later_type(tmp_path: Path) -> None:
    executed = {
        "action": {
            "action_type": "batch",
            "actions": [
                {
                    "action_type": "batch",
                    "actions": [
                        {
                            "action_type": "batch",
                            "actions": [
                                {"action_type": "click", "x": 1, "y": 2},
                                {"action_type": "type", "text": "hello"},
                            ],
                        }
                    ],
                }
            ],
        },
        "success": True,
        "detail": (
            "Batch stopped after batch: the page asked a question"
            "; inner batch stopped at 0; inner batch stopped at 0 (batch:ok)"
        ),
        "batch_failed_index": 0,
    }
    clicked = _read_claim(tmp_path / "click", executed, "I clicked the button.")
    typed = _read_claim(tmp_path / "typed", executed, 'I typed "hello".')
    assert clicked.findings == ()
    assert typed.findings == (DoneFinding("unlogged_action", 'claimed typed "hello"'),)


def test_a_nested_batch_type_keeps_the_focus_click_and_enter(tmp_path: Path) -> None:
    typed = {
        "action_type": "type",
        "text": "hello",
        "x": 100,
        "y": 200,
        "press_enter": True,
    }
    executed = {
        "action": {"action_type": "batch", "actions": [{"action_type": "batch", "actions": [typed]}]},
        "success": True,
        "detail": "Executed batch: batch:ok",
    }
    proof = read_run(
        _write(
            tmp_path / "both",
            [_executed_row(1, executed), _done(2, 'I clicked the field and typed "hello" and pressed Enter.')],
        )
    )
    assert proof is not None and proof.findings == ()
    enter_only = {
        "action": {"action_type": "batch", "actions": [{"action_type": "batch", "actions": [
            {"action_type": "type", "text": "hello", "press_enter": True},
        ]}]},
        "success": True,
        "detail": "Executed batch: batch:ok",
    }
    pressed = read_run(
        _write(tmp_path / "enter", [_executed_row(1, enter_only), _done(2, 'I typed "hello" and pressed Enter.')])
    )
    assert pressed is not None and pressed.findings == ()


def test_a_successful_write_file_counts_as_saved(tmp_path: Path) -> None:
    executed = {
        "action": {
            "action_type": "tool",
            "tool": "write_file",
            "tool_args": {"path": "note.txt", "content": "hello"},
        },
        "success": True,
        "detail": "write_file: ran",
        "tool_outputs": [{"tool": "write_file", "ok": True, "output": "Wrote 5 bytes to note.txt"}],
    }
    saved = _read_claim(tmp_path / "saved", executed, "I saved the file.")
    assert saved.findings == ()
    failed = {
        "action": executed["action"],
        "success": False,
        "detail": "write_file failed",
        "tool_outputs": [{"tool": "write_file", "ok": False, "output": "refused"}],
    }
    not_saved = _read_claim(tmp_path / "failed", failed, "I saved the file.")
    assert not_saved.findings == (DoneFinding("unlogged_action", "claimed saved"),)


def test_a_successful_write_file_is_a_typed_claim(tmp_path: Path) -> None:
    executed = {
        "action": {
            "action_type": "tool",
            "tool": "write_file",
            "tool_args": {"path": "note.txt", "content": "hello"},
        },
        "success": True,
        "detail": "write_file: ran",
        "tool_outputs": [{"tool": "write_file", "ok": True, "output": "Wrote 5 bytes to note.txt"}],
    }
    proof = _read_claim(tmp_path / "wrote", executed, 'I wrote "hello" to the file.')
    assert proof.findings == ()


def test_a_failed_structure_batch_keeps_the_controls_that_ran(tmp_path: Path) -> None:
    executed = {
        "action": {
            "action_type": "batch",
            "actions": [
                {
                    "action_type": "tool",
                    "tool": "act_on_controls",
                    "tool_args": {
                        "actions": [
                            {"id": "a1", "op": "type", "value": "hello"},
                            {"id": "a2", "op": "click"},
                        ]
                    },
                }
            ],
        },
        "success": False,
        "detail": "Batch failed on tool",
        "batch_failed_index": 0,
        "tool_outputs": [
            {"tool": "act_on_controls", "ok": False, "output": "a1 type: ok\na2 click: FAILED - missing"}
        ],
    }
    proof = _read_claim(tmp_path / "partial", executed, 'I typed "hello".')
    assert proof.findings == ()


def test_a_gap_inside_typed_quotes_is_not_an_admission() -> None:
    typed = [LoggedAction("type", text="I did not check the list")]
    assert check_done('I typed "I did not check the list".', typed) == ()
    unchecked = [LoggedAction("type", text="left unchecked")]
    assert check_done('I typed "left unchecked".', unchecked) == ()
    still = check_done("I did not check the list.", typed)
    assert still and still[0].kind == "admitted_gap"


def test_a_structure_type_keeps_the_value_that_was_sent(tmp_path: Path) -> None:
    executed = {
        "action": {
            "action_type": "tool",
            "tool": "act_on_controls",
            "tool_args": {"actions": [{"id": "a1", "op": "type", "value": "hello"}]},
        },
        "success": True,
        "detail": "acted",
        "tool_outputs": [{"tool": "act_on_controls", "ok": True, "output": "a1 type: ok"}],
    }
    proof = _read_claim(tmp_path / "typed", executed, 'I typed "hello".')
    assert proof.findings == ()
    batch = {
        "action": {
            "action_type": "batch",
            "actions": [
                {"action_type": "click"},
                {
                    "action_type": "tool",
                    "tool": "act_on_controls",
                    "tool_args": {"actions": [{"id": "a2", "op": "type", "value": "hello"}]},
                },
            ],
        },
        "success": True,
        "detail": "ran",
        "tool_outputs": [{"tool": "act_on_controls", "ok": True, "output": "a2 type: ok"}],
    }
    nested = _read_claim(tmp_path / "batch", batch, 'I typed "hello".')
    assert nested.findings == ()


def test_a_verb_inside_typed_quotes_is_not_its_own_claim() -> None:
    typed = check_done('I typed "clicked".', [LoggedAction("type", text="clicked")])
    assert typed == ()
    other = check_done(
        'I typed "clicked".',
        [LoggedAction("type", text="something else"), LoggedAction("click")],
    )
    assert other == (DoneFinding("unlogged_action", 'claimed typed "clicked"'),)


def test_a_quote_after_another_verb_is_not_part_of_the_type_claim() -> None:
    message = 'I typed "hello" and clicked "Save"'
    both = [LoggedAction("type", text="hello"), LoggedAction("click")]
    assert check_done(message, both) == ()
    typed_only = check_done(message, [LoggedAction("type", text="hello")])
    assert typed_only == (DoneFinding("unlogged_action", "claimed clicked"),)


def test_a_structure_click_and_type_satisfy_the_claim() -> None:
    actions = [
        LoggedAction("tool", tool="act_on_controls"),
        LoggedAction("click"),
        LoggedAction("type"),
    ]
    assert check_done("I clicked the button and typed the name", actions) == ()
    assert check_done('I typed "hello"', [LoggedAction("type")]) == (
        DoneFinding("unlogged_action", 'claimed typed "hello"'),
    )


def _executed_row(step_index: int, executed: dict[str, Any]) -> dict[str, Any]:
    """A log row whose ``executed_action`` is the record itself, not only its action."""
    row = _row(step_index, rationale="act")
    row["executed_action"] = executed
    return row


def _read_claim(run_dir: Path, executed: dict[str, Any], claim: str) -> DoneProof:
    rows = [_executed_row(1, executed), _done(2, claim)]
    proof = read_run(_write(run_dir, rows))
    assert proof is not None, claim
    return proof


@pytest.mark.parametrize("batch", [False, True], ids=["standalone", "batch"])
def test_an_old_row_of_a_refused_type_counts_no_text(tmp_path: Path, batch: bool) -> None:
    # KAN-432: saved before typed_prefix_chars, so only the detail says the VM refused it.
    action: dict[str, Any] = {"action_type": "type", "text": "hello", "x": 10, "y": 20}
    executed: dict[str, Any] = {"action": action, "success": False, "detail": "VM refused type: {'status': 'error'}"}
    if batch:
        executed["action"] = {"action_type": "batch", "actions": [action]}
        executed["detail"] = f"Batch failed on type: {executed['detail']}"
        executed["batch_failed_index"] = 0
    typed = _read_claim(tmp_path / "typed", executed, 'I typed "hello".')
    assert typed.findings == (DoneFinding("unlogged_action", 'claimed typed "hello"'),)
    assert _read_claim(tmp_path / "clicked", executed, "I clicked the field.").findings == ()


_NOTHING_CONFIRMED = {
    "count_zero": ("OSWorld VM gave no good answer, the type may have partly run: timed out", 0),
    "secret_part_way": ("Stopped after typing part of the text: the run was stopped", 0),
    "old_row": ("Stopped after typing part of the text: the run was stopped", None),
}


@pytest.mark.parametrize("case", list(_NOTHING_CONFIRMED))
@pytest.mark.parametrize("shape", ["standalone", "batch", "nested"])
def test_a_type_with_no_text_confirmed_is_not_a_type(tmp_path: Path, shape: str, case: str) -> None:
    # KAN-438: it used to stay as an empty type action, so an unquoted claim passed.
    detail, count = _NOTHING_CONFIRMED[case]
    action: dict[str, Any] = {"action_type": "type", "text": "hello", "x": 10, "y": 20}
    executed: dict[str, Any] = {"action": action, "success": False, "detail": detail}
    if count is not None:
        executed["typed_prefix_chars"] = count
    if shape != "standalone":
        executed["action"] = {"action_type": "batch", "actions": [action]}
        executed["detail"] = f"Batch failed on type: {detail}"
        executed["batch_failed_index"] = 0
    if shape == "nested":
        executed["action"] = {"action_type": "batch", "actions": [executed["action"]]}
        executed["detail"] = f"Batch failed on batch: {executed['detail']}; inner batch failed at 0"
    typed = _read_claim(tmp_path / "typed", executed, "I typed the text.")
    assert typed.findings == (DoneFinding("unlogged_action", "claimed typed"),)
    assert _read_claim(tmp_path / "clicked", executed, "I clicked the field.").findings == ()
    if count is not None:
        sent = {**executed, "typed_prefix_chars": 5}
        assert _read_claim(tmp_path / "sent", sent, "I typed the text.").findings == ()


@pytest.mark.parametrize("batch", [False, True], ids=["standalone", "batch"])
@pytest.mark.parametrize("count", [5, None], ids=["count", "old_row"])
def test_a_part_sent_type_masked_from_its_start_is_still_typing(tmp_path: Path, count: int | None, batch: bool) -> None:
    # KAN-438 with KAN-433: the saved copy shows none of the text, but 5 characters were confirmed.
    detail = "Stopped after typing at least 5 of 12 characters: the run was stopped"
    action: dict[str, Any] = {"action_type": "type", "text": "[secret]-more"}
    executed: dict[str, Any] = {"action": action, "success": False, "detail": detail, "typed_prefix_chars": count}
    if batch:
        executed["action"] = {"action_type": "batch", "actions": [action]}
        executed["detail"] = f"Batch failed on type: {detail}"
        executed["batch_failed_index"] = 0
    assert _read_claim(tmp_path / "typed", executed, "I typed the text.").findings == ()
    quoted = _read_claim(tmp_path / "quoted", executed, 'I typed "more".')
    assert quoted.findings == (DoneFinding("unlogged_action", 'claimed typed "more"'),)


def test_a_structure_act_that_ran_is_read_from_the_tool_output(tmp_path: Path) -> None:
    executed = {
        "action": {"action_type": "tool", "tool": "act_on_controls"},
        "success": True,
        "detail": "acted",
        "tool_outputs": [
            {
                "tool": "act_on_controls",
                "ok": True,
                "output": "a1 click: ok\na2 type: ok\na3 select: FAILED - missing\nNot run: a4.",
            }
        ],
    }
    proof = read_run(
        _write(
            tmp_path / "structure",
            [_executed_row(1, executed), _done(2, "I clicked it and typed the name.")],
        )
    )
    assert proof is not None
    assert proof.findings == ()
    failed = read_run(
        _write(
            tmp_path / "failed-type",
            [
                _executed_row(
                    1,
                    {
                        "action": {"action_type": "tool", "tool": "act_on_controls"},
                        "success": False,
                        "detail": "a2 type: FAILED",
                        "tool_outputs": [{"tool": "act_on_controls", "ok": False, "output": "a2 type: FAILED - missing"}],
                    },
                ),
                _done(2, "I typed the name."),
            ],
        )
    )
    assert failed is not None
    assert failed.findings == (DoneFinding("unlogged_action", "claimed typed"),)


def test_a_dialog_on_the_focus_click_does_not_count_as_typing(tmp_path: Path) -> None:
    executed = {
        "action": {"action_type": "type", "text": "hello", "x": 100, "y": 200},
        "success": True,
        "detail": "Stopped before typing: the page asked a question",
    }
    typed = _read_claim(tmp_path / "dialog", executed, 'I typed "hello".')
    clicked = _read_claim(tmp_path / "dialog-click", executed, "I clicked the field.")
    assert typed.findings == (DoneFinding("unlogged_action", 'claimed typed "hello"'),)
    assert clicked.findings == ()


def test_opened_accepts_a_navigation_or_a_launch() -> None:
    assert check_done("I opened the website.", [LoggedAction("navigate")]) == ()
    assert check_done("I opened Notepad.", [LoggedAction("launch_app")]) == ()
    assert check_done("I opened the dialog.", [LoggedAction("click")]) == ()
    assert check_done("I clicked the link.", [LoggedAction("navigate")]) == (
        DoneFinding("unlogged_action", "claimed clicked"),
    )


def test_a_type_that_failed_after_the_keys_were_sent_keeps_the_focus_click(tmp_path: Path) -> None:
    executed = {
        "action": {"action_type": "type", "text": "hello", "x": 10, "y": 20, "press_enter": True},
        "success": False,
        "detail": "type ran but Enter failed: enter exploded",
        "failure_category": "execution_error",
    }
    proof = read_run(
        _write(tmp_path / "clicked", [_executed_row(1, executed), _done(2, 'I clicked the field and typed "hello".')])
    )
    assert proof is not None and proof.findings == ()
    refused = {
        "action": {"action_type": "type", "text": "hello", "x": 10, "y": 20},
        "success": False,
        "detail": "type failed: unknown secret NAME",
        "failure_category": "execution_error",
    }
    secret = read_run(
        _write(tmp_path / "secret", [_executed_row(1, refused), _done(2, "I clicked the field.")])
    )
    assert secret is not None and secret.findings == (DoneFinding("unlogged_action", "claimed clicked"),)


def test_a_desktop_type_that_broke_off_counts_the_focus_click_and_no_text(tmp_path: Path) -> None:
    # KAN-428: since KAN-416 "Type failed:" means the text was not, or only partly, sent.
    action = {"action_type": "type", "text": "hello", "x": 10, "y": 20, "press_enter": True}
    detail = "Type failed: clipboard is locked"
    failed = {"success": False, "failure_category": "execution_error"}
    alone = {"action": action, "detail": detail, **failed}
    batch = {
        "action": {"action_type": "batch", "actions": [action]},
        "detail": f"Batch failed on type: {detail}",
        "batch_failed_index": 0,
        **failed,
    }
    nested = {
        "action": {"action_type": "batch", "actions": [{"action_type": "batch", "actions": [action]}]},
        "detail": f"Batch failed on batch: Batch failed on type: {detail}; inner batch failed at 0",
        "batch_failed_index": 0,
        **failed,
    }
    for name, executed in (("alone", alone), ("batch", batch), ("nested", nested)):
        assert _read_claim(tmp_path / name / "quote", executed, 'I typed "hello".').findings == (
            DoneFinding("unlogged_action", 'claimed typed "hello"'),
        )
        assert _read_claim(tmp_path / name / "plain", executed, "I typed the name.").findings == (
            DoneFinding("unlogged_action", "claimed typed"),
        )
        assert _read_claim(tmp_path / name / "click", executed, "I clicked the field.").findings == ()
    no_point = {"action": {"action_type": "type", "text": "hello", "press_enter": True}, "detail": detail, **failed}
    assert _read_claim(tmp_path / "enter", no_point, "I pressed Enter.").findings == (
        DoneFinding("unlogged_action", "claimed pressed"),
    )


def test_a_desktop_type_that_broke_off_forgets_the_copied_text(tmp_path: Path) -> None:
    # The broken type may have put its own text on the clipboard before it failed.
    copied = {"action": {"action_type": "write_clipboard", "text": "hello"}, "success": True, "detail": "Copied"}
    broke = {
        "action": {"action_type": "type", "text": "world"},
        "success": False,
        "detail": "Type failed: paste failed",
        "failure_category": "execution_error",
    }
    paste = {"action": {"action_type": "hotkey", "key": "ctrl+v"}, "success": True, "detail": "Pressed"}
    done = 'I pasted "hello".'
    kept = read_run(_write(tmp_path / "kept", [_executed_row(1, copied), _executed_row(2, paste), _done(3, done)]))
    assert kept is not None and kept.findings == ()
    rows = [_executed_row(1, copied), _executed_row(2, broke), _executed_row(3, paste), _done(4, done)]
    lost = read_run(_write(tmp_path / "lost", rows))
    assert lost is not None and lost.findings == (DoneFinding("unlogged_action", 'claimed pasted "hello"'),)


# One row per case of the old refusal tests. Each row id starts with the old test name
# (CLAUDE.md Lessons names them); "-after_..." rows are that test's "still counts" case.
def _act(kind: str, detail: str, cat: str = "execution_error", **fields: Any) -> dict[str, Any]:
    return {"action": {"action_type": kind, **fields}, "success": False, "detail": detail, "failure_category": cat}


def _unlogged(what: str) -> tuple[DoneFinding, ...]:
    return (DoneFinding("unlogged_action", what),)


_HELD = "only shift, ctrl, alt or the Windows/command key can be held during a {}; got 'f4'"
_NOGOOD = "OSWorld VM gave no good answer, the {} may have partly run: timed out"
_TYPED, _CLICK = 'I typed "hello".', "I clicked the button."
_PREFIX = "OSWorld VM unreachable after typing at least 5 of 12 characters: refused"
_P = pytest.param
_REFUSED = "test_a_refused_click_or_type_does_not_prove_the_claim"
_HELDKEY = "test_a_held_key_that_is_not_a_modifier_is_not_a_click"
_BLOCKED = "test_a_blocked_navigate_or_launch_is_not_evidence"


@pytest.mark.parametrize(
    ("executed", "claim", "expected"),
    [
        _P(_act("click", "screen_changed: nothing was clicked", "stale_target_before_action"), _CLICK, _unlogged("claimed clicked"), id=f"{_REFUSED}-skipped_click"),
        _P(_act("type", "type failed: unknown secret NAME", text="hello"), _TYPED, _unlogged('claimed typed "hello"'), id=f"{_REFUSED}-secret_type"),
        _P(_act("click", "the click landed off the button"), _CLICK, (), id=f"{_REFUSED}-landed_click_counts"),
        _P(_act("click", _HELD.format("click"), x=10, y=20, modifiers=["f4"]), _CLICK, _unlogged("claimed clicked"), id=_HELDKEY),
        _P(_act("drag", _HELD.format("drag"), x=10, y=20, modifiers=["f4"]), "I dragged it.", _unlogged("claimed dragged"), id=f"{_HELDKEY}-drag"),
        _P(_act("scroll", _HELD.format("scroll"), x=10, y=20, modifiers=["f4"]), "I scrolled the page.", _unlogged("claimed scrolled"), id=f"{_HELDKEY}-scroll"),
        _P(_act("click", "Click failed: the pointer moved after the click", x=10, y=20), _CLICK, (), id=f"{_HELDKEY}-after_click_counts"),
        _P(_act("click", "click skipped: coord (10, 20) is outside all monitor bounds", x=10, y=20), _CLICK, _unlogged("claimed clicked"), id="test_a_click_outside_the_monitors_is_not_a_click"),
        _P(_act("click", "visual servo: blank region at (10, 20); target may have shifted", "execution_target_not_found", x=10, y=20), _CLICK, _unlogged("claimed clicked"), id="test_a_visual_servo_refusal_is_not_a_click"),
        _P(_act("hotkey", "alt+f4 is blocked for safety \u2014 use the stop action instead of closing windows", key="alt+f4"), "I pressed Alt+F4.", _unlogged("claimed pressed"), id="test_a_blocked_hotkey_is_not_a_press"),
        _P(_act("hotkey", "Hotkey failed: the key was already up", key="ctrl+s"), "I pressed Ctrl+S.", (), id="test_a_blocked_hotkey_is_not_a_press-after_press_counts"),
        _P(_act("type", "OSWorld VM unreachable: refused", text="hello"), _TYPED, _unlogged('claimed typed "hello"'), id="test_an_osworld_connect_error_sent_no_input"),
        _P(_act("type", _NOGOOD.format("type"), text="hello"), _TYPED, (), id="test_an_osworld_connect_error_sent_no_input-no_good_answer_counts"),
        _P(_act("type", _PREFIX, text="hello-unsent"), _TYPED, (), id="test_an_osworld_connect_error_sent_no_input-sent_prefix_counts"),
        _P(_act("type", _PREFIX, text="hello-unsent"), 'I typed "unsent".', _unlogged('claimed typed "unsent"'), id="test_an_osworld_connect_error_sent_no_input-unsent_suffix_is_not_typed"),
        _P(_act("navigate", "navigate is not supported on an OSWorld machine", url="https://example.com"), "I navigated to the website.", _unlogged("claimed navigated"), id="test_an_unsupported_osworld_action_is_not_evidence"),
        _P(_act("click", _NOGOOD.format("click"), x=1, y=2), _CLICK, (), id="test_an_unsupported_osworld_action_is_not_evidence-no_good_answer_counts"),
        _P(_act("type", "Run environment unreachable: refused", text="hello"), _TYPED, _unlogged('claimed typed "hello"'), id="test_a_remote_request_that_never_ran_is_not_evidence"),
        _P(_act("type", "Run environment gave no good answer, the type may have partly run: timed out", text="hello"), _TYPED, (), id="test_a_remote_request_that_never_ran_is_not_evidence-no_good_answer_counts"),
        _P(_act("click", "Batch failed on click: Run environment unreachable: refused") | {"action": {"action_type": "batch", "actions": [{"action_type": "click", "x": 1, "y": 2}]}, "batch_failed_index": 0}, _CLICK, _unlogged("claimed clicked"), id="test_a_remote_request_that_never_ran_is_not_evidence-batch"),
        _P(_act("navigate", "navigate blocked: only http and https links can be opened (got 'file:')", url="file:///tmp/x"), "I navigated to the page.", _unlogged("claimed navigated"), id=_BLOCKED),
        _P(_act("launch_app", "native browser executor only supports launch_app for browser", text="Notepad"), "I launched Notepad.", _unlogged("claimed launched"), id=f"{_BLOCKED}-launch"),
        _P(_act("launch_app", "launched 'notepad' but it exited with code 1; the app may not be installed", "execution_target_not_found", text="Notepad"), "I launched Notepad.", (), id=f"{_BLOCKED}-ran_counts"),
    ],
)
def test_a_refusal_before_input_is_not_evidence(tmp_path: Path, executed: dict[str, Any], claim: str, expected: tuple[DoneFinding, ...]) -> None:
    assert _read_claim(tmp_path / "run", executed, claim).findings == expected


def test_a_type_three_batches_deep_still_counts_when_a_later_hotkey_is_blocked(tmp_path: Path) -> None:
    executed = {
        "action": {
            "action_type": "batch",
            "actions": [
                {
                    "action_type": "batch",
                    "actions": [
                        {
                            "action_type": "batch",
                            "actions": [
                                {"action_type": "type", "text": "hello"},
                                {"action_type": "hotkey", "key": "alt+f4"},
                            ],
                        }
                    ],
                }
            ],
        },
        "success": False,
        "detail": (
            "Batch failed on batch: Batch failed on batch: Batch failed on hotkey: "
            "alt+f4 is blocked for safety — use the stop action instead of closing windows"
            "; inner batch failed at 1; inner batch failed at 0"
        ),
        "failure_category": "execution_error",
        "batch_failed_index": 0,
    }
    typed = _read_claim(tmp_path / "typed", executed, 'I typed "hello".')
    pressed = _read_claim(tmp_path / "pressed", executed, "I pressed Alt+F4.")
    assert typed.findings == ()
    assert pressed.findings == (DoneFinding("unlogged_action", "claimed pressed"),)


def test_a_batch_child_that_failed_after_input_still_counts(tmp_path: Path) -> None:
    typed = {
        "action": {
            "action_type": "batch",
            "actions": [{"action_type": "type", "text": "hello", "press_enter": True}],
        },
        "success": False,
        "detail": "Batch failed on type: type ran but Enter failed: enter exploded",
        "failure_category": "execution_error",
        "batch_failed_index": 0,
    }
    sent = _read_claim(tmp_path / "sent", typed, 'I typed "hello".')
    pressed = _read_claim(tmp_path / "enter", typed, "I pressed Enter.")
    assert sent.findings == ()
    assert pressed.findings == (DoneFinding("unlogged_action", "claimed pressed"),)
    secret = {
        "action": {"action_type": "batch", "actions": [{"action_type": "type", "text": "hello"}]},
        "success": False,
        "detail": "Batch failed on type: type failed: unknown secret NAME",
        "failure_category": "execution_error",
        "batch_failed_index": 0,
    }
    refused = _read_claim(tmp_path / "secret", secret, 'I typed "hello".')
    assert refused.findings == (DoneFinding("unlogged_action", 'claimed typed "hello"'),)
    click = {
        "action": {"action_type": "batch", "actions": [{"action_type": "click", "x": 10, "y": 20}]},
        "success": False,
        "detail": "Batch failed on click: Click failed: the pointer moved after the click",
        "failure_category": "execution_error",
        "batch_failed_index": 0,
    }
    moved = _read_claim(tmp_path / "click", click, "I clicked the button.")
    assert moved.findings == ()
    bounds = {
        "action": {"action_type": "batch", "actions": [{"action_type": "click", "x": 10, "y": 20}]},
        "success": False,
        "detail": "Batch failed on click: click skipped: coord (10, 20) is outside all monitor bounds",
        "failure_category": "execution_error",
        "batch_failed_index": 0,
    }
    outside = _read_claim(tmp_path / "bounds", bounds, "I clicked the button.")
    assert outside.findings == (DoneFinding("unlogged_action", "claimed clicked"),)
    earlier = _row(1, rationale="act", executed={"action_type": "scroll"})
    earlier["executed_action"] = {"action": {"action_type": "scroll"}, "success": True, "detail": "scrolled"}
    earlier["earlier_attempts"] = [typed]
    attempt = read_run(_write(tmp_path / "earlier", [earlier, _done(2, 'I typed "hello".')]))
    assert attempt is not None and attempt.findings == ()


def test_a_type_before_a_blocked_hotkey_in_a_nested_batch_counts(tmp_path: Path) -> None:
    executed = {
        "action": {
            "action_type": "batch",
            "actions": [
                {
                    "action_type": "batch",
                    "actions": [
                        {"action_type": "type", "text": "hello"},
                        {"action_type": "hotkey", "key": "alt+f4"},
                    ],
                }
            ],
        },
        "success": False,
        "detail": (
            "Batch failed on batch: Batch failed on hotkey: "
            "alt+f4 is blocked for safety — use the stop action instead of closing windows"
            "; inner batch failed at 1"
        ),
        "failure_category": "execution_error",
        "batch_failed_index": 0,
    }
    typed = _read_claim(tmp_path / "typed", executed, 'I typed "hello".')
    pressed = _read_claim(tmp_path / "pressed", executed, "I pressed Alt+F4.")
    assert typed.findings == ()
    assert pressed.findings == (DoneFinding("unlogged_action", "claimed pressed"),)


def test_a_failed_batch_clipboard_write_is_not_a_copy(tmp_path: Path) -> None:
    failed = {
        "action": {
            "action_type": "batch",
            "actions": [{"action_type": "write_clipboard", "text": "hello"}],
        },
        "success": False,
        "detail": "Batch failed on write_clipboard: Write clipboard failed: no clipboard",
        "failure_category": "execution_error",
        "batch_failed_index": 0,
    }
    paste = {
        "action": {"action_type": "hotkey", "key": "ctrl+v"},
        "success": True,
        "detail": "Pressed hotkey 'ctrl+v'",
    }
    done = 'I pasted "hello".'
    proof = read_run(
        _write(tmp_path / "failed", [_executed_row(1, failed), _executed_row(2, paste), _done(3, done)])
    )
    assert proof is not None and proof.findings == (DoneFinding("unlogged_action", 'claimed pasted "hello"'),)
    kept = {
        "action": {
            "action_type": "batch",
            "actions": [
                {"action_type": "write_clipboard", "text": "hello"},
                {"action_type": "hotkey", "key": "ctrl+v"},
            ],
        },
        "success": False,
        "detail": "Batch failed on hotkey: Hotkey failed: the key went up late",
        "failure_category": "execution_error",
        "batch_failed_index": 1,
    }
    sent = _read_claim(tmp_path / "kept", kept, done)
    assert sent.findings == ()


def test_a_clipboard_paste_counts_as_typed_text(tmp_path: Path) -> None:
    copy = {
        "action": {"action_type": "write_clipboard", "text": "hello"},
        "success": True,
        "detail": "Copied to clipboard: 'hello'",
    }
    paste = {
        "action": {"action_type": "hotkey", "key": "ctrl+v"},
        "success": True,
        "detail": "Pressed hotkey 'ctrl+v'",
    }
    done = 'I pasted "hello" into the editor.'
    proof = read_run(
        _write(tmp_path / "pasted", [_executed_row(1, copy), _executed_row(2, paste), _done(3, done)])
    )
    assert proof is not None and proof.findings == ()
    other = read_run(
        _write(
            tmp_path / "other",
            [_executed_row(1, copy), _executed_row(2, paste), _done(3, 'I pasted "world" into the editor.')],
        )
    )
    assert other is not None and other.findings == (DoneFinding("unlogged_action", 'claimed pasted "world"'),)
    copied_only = _read_claim(tmp_path / "copy", copy, done)
    assert copied_only.findings == (DoneFinding("unlogged_action", 'claimed pasted "hello"'),)
    failed = {**copy, "success": False, "detail": "Write clipboard failed: no clipboard"}
    not_copied = read_run(
        _write(tmp_path / "failed", [_executed_row(1, failed), _executed_row(2, paste), _done(3, done)])
    )
    assert not_copied is not None and not_copied.findings == (
        DoneFinding("unlogged_action", 'claimed pasted "hello"'),
    )
    typed = {
        "action": {"action_type": "type", "text": "world"},
        "success": True,
        "detail": "Typed 'world'",
    }
    stale = read_run(
        _write(
            tmp_path / "stale",
            [
                _executed_row(1, copy),
                _executed_row(2, typed),
                _executed_row(3, paste),
                _done(4, 'I pasted "hello".'),
            ],
        )
    )
    assert stale is not None and stale.findings == (DoneFinding("unlogged_action", 'claimed pasted "hello"'),)
    retry = _row(1, rationale="act", executed={"action_type": "scroll"})
    retry["earlier_attempts"] = [copy]
    retry["executed_action"] = paste
    retried = read_run(_write(tmp_path / "retry", [retry, _done(2, done)]))
    assert retried is not None and retried.findings == ()
    copied_over = {
        "action": {"action_type": "hotkey", "key": "ctrl+c"},
        "success": True,
        "detail": "Pressed hotkey 'ctrl+c'",
    }
    cut = {
        "action": {"action_type": "hotkey", "key": "ctrl+x"},
        "success": True,
        "detail": "Pressed hotkey 'ctrl+x'",
    }
    for name, shortcut in (("copied-over", copied_over), ("cut", cut)):
        replaced = read_run(
            _write(
                tmp_path / name,
                [_executed_row(1, copy), _executed_row(2, shortcut), _executed_row(3, paste), _done(4, done)],
            )
        )
        assert replaced is not None and replaced.findings == (
            DoneFinding("unlogged_action", 'claimed pasted "hello"'),
        )


def test_a_focus_click_dialog_three_batches_deep_counts_neither_the_type_nor_the_later_save(tmp_path: Path) -> None:
    from operon.executor import batch_detail
    from operon.models.execution import ExecutedAction
    from operon.models.policy import ActionType, AgentAction

    def child(kind: str) -> AgentAction:
        if kind == "batch":
            return AgentAction(action_type=ActionType.BATCH, actions=[AgentAction(action_type=ActionType.CLICK, x=1, y=2)])
        return AgentAction(action_type=ActionType.TYPE, text="hello")

    # inner[type, ctrl+s]: the type's focus click opened a dialog before any text was sent.
    stopped_type = ExecutedAction(
        action=child("type"), success=True, detail="Stopped before typing: the page asked a question",
        stopped_before_typing=True,
    )
    inner = ExecutedAction(
        action=child("batch"), success=True, **batch_detail.batch_stop_fields(child("type"), stopped_type, 0, [])
    )
    middle = ExecutedAction(
        action=child("batch"), success=True, **batch_detail.batch_stop_fields(child("batch"), inner, 0, [])
    )
    outer = batch_detail.batch_stop_fields(child("batch"), middle, 0, ["batch:ok"])
    assert outer["inner_stopped_indexes"] == [0, 0]  # not collapsed to one index

    executed = {
        "action": {
            "action_type": "batch",
            "actions": [{
                "action_type": "batch",
                "actions": [{
                    "action_type": "batch",
                    "actions": [
                        {"action_type": "type", "text": "hello"},
                        {"action_type": "hotkey", "keys": "ctrl+s"},
                    ],
                }],
            }],
        },
        "success": True,
        **outer,
    }
    typed = _read_claim(tmp_path / "typed", executed, 'I typed "hello".')
    saved = _read_claim(tmp_path / "saved", executed, "I saved the file.")
    assert typed.findings == (DoneFinding("unlogged_action", 'claimed typed "hello"'),)
    assert saved.findings == (DoneFinding("unlogged_action", "claimed saved"),)


def _keyed(key: str) -> AgentAction:
    return AgentAction(action_type=ActionType.PRESS_KEY, key=key)


def _typed(text: str = "hello") -> AgentAction:
    return AgentAction(action_type=ActionType.TYPE, text=text, x=10, y=20)


def _nested_stop() -> ExecutedAction:
    """[a, [b, type (stopped before typing), c], d]."""
    inner = batch(_keyed("b"), _typed(), _keyed("c"))
    return stopped_batch(batch(_keyed("a"), inner, _keyed("d")), 1, stopped_batch(inner, 1, untyped(inner.actions[1])))


def _names(leaves: list[Any]) -> list[str]:
    return [leaf["key"] if isinstance(leaf, dict) else leaf.key for leaf in leaves]


def test_ran_leaves_follows_a_nested_dialog_stop() -> None:
    from operon.agent.done_proof import ran_leaves

    executed = _nested_stop()
    assert executed.batch_failed_index == 1 and executed.inner_stopped_indexes == [1]

    got = ran_leaves(executed)

    assert [leaf.action_type for leaf in got.ran] == [ActionType.PRESS_KEY, ActionType.PRESS_KEY, ActionType.TYPE]
    assert (got.unrun, got.untyped) == (2, True)


def test_ran_leaves_reads_three_levels_of_stops_and_failures() -> None:
    from operon.agent.done_proof import ran_leaves

    deep = batch(_keyed("c"), _keyed("d"), _keyed("e"))
    middle = batch(_keyed("b"), deep, _keyed("f"))
    outer = batch(_keyed("a"), middle, _keyed("g"))

    stopped = stopped_batch(outer, 1, stopped_batch(middle, 1, stopped_batch(deep, 1)))
    failed = failed_batch(outer, 1, failed_batch(middle, 1, failed_batch(deep, 1)))

    assert _names(ran_leaves(stopped).ran) == ["a", "b", "c", "d"] and ran_leaves(stopped).unrun == 3
    assert _names(ran_leaves(failed).ran) == ["a", "b", "c"] and ran_leaves(failed).unrun == 4
    assert not ran_leaves(stopped).untyped and not ran_leaves(failed).untyped


def test_ran_leaves_names_the_leaf_a_failed_batch_stopped_on() -> None:
    from operon.agent.done_proof import ran_leaves

    deep = batch(_keyed("c"), _keyed("d"))
    middle = batch(_keyed("b"), deep)
    outer = batch(_keyed("a"), middle, _keyed("e"))
    failed = failed_batch(outer, 1, failed_batch(middle, 1, failed_batch(deep, 1)))

    assert ran_leaves(failed).unfinished.key == "d"
    assert ran_leaves(failed.model_dump(mode="json")).unfinished["key"] == "d"
    assert ran_leaves(stopped_batch(outer, 0)).unfinished is None
    # A nested batch with no deeper index does not say which of its actions it was.
    assert ran_leaves(failed_batch(outer, 1)).unfinished is None


def test_ran_leaves_reads_a_saved_row_like_the_object() -> None:
    from operon.agent.done_proof import ran_leaves

    executed = _nested_stop()
    saved = ran_leaves(executed.model_dump(mode="json"))
    live = ran_leaves(executed)

    assert [leaf["action_type"] for leaf in saved.ran] == [leaf.action_type.value for leaf in live.ran]
    assert (saved.unrun, saved.untyped) == (live.unrun, live.untyped)


def test_ran_leaves_reads_an_old_row_with_only_the_detail_text() -> None:
    from operon.agent.done_proof import ran_leaves

    row = _nested_stop().model_dump(mode="json")
    for field in ("inner_stopped_indexes", "stopped_before_typing"):
        del row[field]

    got = ran_leaves(row)

    assert len(got.ran) == 3 and got.unrun == 2 and got.untyped


def test_ran_leaves_of_a_skipped_or_single_action() -> None:
    from operon.agent.done_proof import ran_leaves

    skipped = ExecutedAction(
        action=_keyed("a"), success=False, detail="skipped", failure_category=FailureCategory.STALE_TARGET_BEFORE_ACTION
    )
    failed = ExecutedAction(action=_keyed("a"), success=False, detail="nope")

    assert ran_leaves(skipped) == ([], 1, False, None)
    assert ran_leaves(failed) == ([failed.action], 0, False, None)
    assert ran_leaves(untyped(_typed())).untyped


@pytest.mark.parametrize("depth", [0, 1, 2])
def test_a_failed_upload_that_clicked_proves_the_click(tmp_path: Path, depth: int) -> None:
    action = AgentAction(action_type=ActionType.UPLOAD_FILE, x=10, y=20, text="/tmp/f.txt")
    result = ExecutedAction(
        action=action,
        success=False,
        detail="upload_file failed: the upload control was clicked, but the file may not have been chosen: gone",
        failure_category=FailureCategory.EXECUTION_ERROR,
    )
    for _ in range(depth):
        action = batch(action)
        result = failed_batch(action, 0, result)
    rows = [_executed_row(1, result.model_dump(mode="json")), _done(2, "I clicked the upload button.")]
    proof = read_run(_write(tmp_path / "upload", rows))
    assert proof is not None and proof.findings == ()


@pytest.mark.parametrize("depth", [0, 1, 2])
def test_a_key_press_that_failed_after_its_click_proves_only_the_click(tmp_path: Path, depth: int) -> None:
    action = AgentAction(action_type=ActionType.PRESS_KEY, x=10, y=20, key="ctrl+s")
    result = ExecutedAction(
        action=action,
        success=False,
        detail="press_key failed: the point was clicked, but the key may not have been pressed: gone",
        failure_category=FailureCategory.EXECUTION_ERROR,
    )
    for _ in range(depth):
        action = batch(action)
        result = failed_batch(action, 0, result)
    row = _executed_row(1, result.model_dump(mode="json"))
    clicked = read_run(_write(tmp_path / "click", [row, _done(2, "I clicked the field.")]))
    assert clicked is not None and clicked.findings == ()
    saved = read_run(_write(tmp_path / "save", [row, _done(2, "I saved the file.")]))
    assert saved is not None and saved.findings != ()


def _log_a_done_with_an_odd_line_mark(run_dir: Path) -> str:
    mark = "Saved one\u2028two\u2029three\x85four"  # KAN-503: str.splitlines() cuts here
    action = AgentAction(action_type=ActionType.STOP, text=mark)
    row = step_row(ExecutedAction(action=action, success=True, detail=mark))
    passed = VerificationResult(
        status=VerificationStatus.SUCCESS, expected_outcome_met=True, stop_condition_met=True, reason="done"
    )
    said = row.policy_decision.model_copy(update={"rationale": mark})
    append_step_log(run_dir / "run.jsonl", row.model_copy(update={"verification_result": passed, "policy_decision": said}))
    return mark


def test_load_rows_keeps_a_row_whose_text_holds_an_odd_line_mark(tmp_path: Path) -> None:
    mark = _log_a_done_with_an_odd_line_mark(tmp_path)
    [row] = load_rows(tmp_path / "run.jsonl")
    assert row["executed_action"]["detail"] == mark


def test_read_run_reads_a_row_whose_text_holds_an_odd_line_mark(tmp_path: Path) -> None:
    mark = _log_a_done_with_an_odd_line_mark(tmp_path)
    proof = read_run(tmp_path)
    assert proof is not None and proof.message == mark
