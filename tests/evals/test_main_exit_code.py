"""``python -m evals`` exit code: fail on false success, crash or an unlabelled miss."""

from __future__ import annotations

from types import SimpleNamespace

from evals.__main__ import exit_code


def _pair(outcome: str, expected: str = "success", known_issue: str | None = None):
    scenario = SimpleNamespace(
        accepts=lambda o: o == expected, known_issue=known_issue
    )
    return scenario, SimpleNamespace(outcome=outcome)


def test_all_correct_passes() -> None:
    assert exit_code([_pair("success")]) == 0


def test_labelled_known_miss_passes() -> None:
    assert exit_code([_pair("success"), _pair("failure", known_issue="RFC 0003")]) == 0


def test_unlabelled_miss_fails() -> None:
    assert exit_code([_pair("failure")]) == 1


def test_false_success_fails_even_if_labelled() -> None:
    assert exit_code([_pair("false_success", known_issue="RFC")]) == 1


def test_crash_fails() -> None:
    assert exit_code([_pair("crash", known_issue="RFC")]) == 1


def test_scorecard_flag_writes_the_free_scorecard_and_keeps_the_exit_code(tmp_path, monkeypatch) -> None:
    """KAN-246: ``--scorecard PATH`` writes the file from the real scenarios and replays; the exit code is unchanged."""
    import json

    from evals import scorecard
    from evals.__main__ import main

    monkeypatch.setenv("GITHUB_RUN_ID", "42")
    path = tmp_path / "free-scorecard.json"
    assert main(["--scorecard", str(path)]) == 0
    card = scorecard.load(path)
    assert card["scenarios"]["total"] >= 1 and card["replays"]["total"] >= 1 and card["run_id"] == 42
    # The scripted client now sends the real screenshot, so the image size is measured.
    assert card["scenarios"]["image_bytes_per_call"] > 1000 and card["scenarios"]["tools_chars"] > 0
    assert json.loads(path.read_text(encoding="utf-8"))["schema"] == "operon-free-scorecard"


def test_scorecard_flag_without_a_path_fails(capsys) -> None:
    from evals.__main__ import main

    assert main(["--scorecard"]) == 2
