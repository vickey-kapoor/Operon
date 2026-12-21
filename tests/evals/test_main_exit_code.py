"""``python -m evals`` exit code: fail on false success, crash or an unlabelled miss."""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest import mock

import pytest

from evals.__main__ import exit_code


def _pair(outcome: str, expected: str = "success", known_issue: str | None = None):
    scenario = SimpleNamespace(
        accepts=lambda o: o == expected, known_issue=known_issue
    )
    return scenario, SimpleNamespace(outcome=outcome)


@pytest.mark.parametrize(
    "pairs",
    [
        pytest.param([_pair("success")], id="test_all_correct_passes"),
        pytest.param(
            [_pair("success"), _pair("failure", known_issue="RFC 0003")], id="test_labelled_known_miss_passes"
        ),
    ],
)
def test_a_run_with_no_unlabelled_problem_passes(pairs) -> None:
    assert exit_code(pairs) == 0


@pytest.mark.parametrize(
    "pairs",
    [
        pytest.param([_pair("failure")], id="test_unlabelled_miss_fails"),
        pytest.param([_pair("false_success", known_issue="RFC")], id="test_false_success_fails_even_if_labelled"),
        pytest.param([_pair("crash", known_issue="RFC")], id="test_crash_fails"),
    ],
)
def test_a_run_with_an_unlabelled_miss_or_a_worse_outcome_fails(pairs) -> None:
    assert exit_code(pairs) == 1


def test_scorecard_flag_writes_the_free_scorecard_and_keeps_the_exit_code(tmp_path, monkeypatch) -> None:
    """KAN-246: ``--scorecard PATH`` writes the file from the real scenarios and replays; the exit code is unchanged."""
    import json
    import logging

    from evals import scorecard
    from evals.__main__ import main

    monkeypatch.setenv("GITHUB_RUN_ID", "42")
    monkeypatch.setattr(logging.root.manager, "disable", logging.root.manager.disable)
    path = tmp_path / "free-scorecard.json"
    before = {name: os.environ.get(name) for name in ("GEMINI_API_KEY", "OPERON_STRICT_ERRORS")}
    # main() sets these process-wide for a command-line run: patch.dict puts the whole environment back
    # (monkeypatch.delenv on an unset name registers no undo, so a value main() set would leak).
    with mock.patch.dict(os.environ):
        assert main(["--scorecard", str(path)]) == 0
    assert {name: os.environ.get(name) for name in before} == before
    card = scorecard.load(path)
    assert card["scenarios"]["total"] >= 1 and card["replays"]["total"] >= 1 and card["run_id"] == 42
    # The scripted client now sends the real screenshot, so the image size is measured.
    assert card["scenarios"]["image_bytes_per_call"] > 1000 and card["scenarios"]["tools_chars"] > 0
    assert json.loads(path.read_text(encoding="utf-8"))["schema"] == "operon-free-scorecard"


def test_scorecard_flag_without_a_path_fails(capsys) -> None:
    from evals.__main__ import main

    assert main(["--scorecard"]) == 2
