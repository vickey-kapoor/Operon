"""Canonical architecture docs and comments match the current tree."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def test_architecture_doc_matches_the_current_loop_capture_and_hybrid_tools() -> None:
    text = _read("docs/architecture.md")
    assert "Last refreshed: 2026-11-19" not in text
    assert "about 3,000 lines" not in text
    assert "there is no GPU capture path" not in text
    assert "OPERON_CAPTURE_BACKEND" in text
    assert "environments/" in text
    assert "once they exist and are switched on" not in text
    assert "OPERON_STRUCTURE" in text
    assert "Gemini computer-use backends" in text


def test_architecture_docs_test_does_not_pin_the_loop_line_count() -> None:
    """Every edit to loop.py moved its line count and failed the docs test, so the exact count is not pinned (the needles are split so this test does not match itself)."""
    source = Path(__file__).read_text(encoding="utf-8")
    assert "loop" + "_lines" not in source
    assert "formatted" + "} lines" not in source


def test_rfc_0004_status_says_structure_tools_are_built() -> None:
    text = _read("docs/rfcs/0004-hybrid-structure-tools.md")
    assert "no code yet" not in text
    assert "OPERON_STRUCTURE" in text
    assert "Implemented behind" in text


def test_readme_does_not_describe_structure_tools_as_future_work() -> None:
    text = _read("README.md")
    assert "will also be able to pick screen-structure tools" not in text
    assert "OPERON_STRUCTURE" in text


def test_runtime_comments_do_not_describe_the_old_browser_only_retrying_loop() -> None:
    assert "browser-only agent" not in _read("src/operon/api/server.py")
    assert "in-step retries" not in _read("src/operon/agent/loop.py")
    assert "once, no retry" in _read("src/operon/agent/loop.py")


_UNUSED_DOC_IMAGES = (
    "docs/assets/claude-vs-gemini-benchmark.png",
    "docs/assets/osworld/operon-osworld-result.png",
    "docs/assets/live-view/1-agent-working.png",
    "docs/assets/live-view/2-you-in-control.png",
    "docs/assets/live-view/3-result.png",
    "docs/assets/desktop-v01/1-home.png",
    "docs/assets/desktop-v01/2-live-run.png",
    "docs/assets/desktop-v01/3-run-recording.png",
)


def test_architecture_doc_does_not_say_the_loop_still_handles_legacy_verification_states() -> None:
    text = _read("docs/architecture.md")
    assert "The loop still handles them" not in text
    assert "are handled by the loop but no verifier" not in text
    assert "no longer handles them" in text
    assert "PENDING" in text
    assert "STABLE_WAIT" in text
    assert "PROGRESSING_STABLE" in text


def test_architecture_doc_does_not_claim_thin_harness_runs_take_reset_side_effects() -> None:
    text = _read("docs/architecture.md")
    assert "applies CONTEXT_RESET and SESSION_RESET side effects" not in text
    assert "The recovery manager only chooses the strategy" not in text
    assert "ThinRecovery never chooses them" in text
    assert "ThinRecovery returns" in text
    assert "STOP" in text and "ADVANCE" in text
    assert "retry ladder" in text
    assert "KAN-183" in text
    assert "RecoveryManager" in text
    assert "CONTEXT_RESET" in text
    assert "SESSION_RESET" in text
    assert "tests inject" in text


def test_secrets_doc_does_not_mention_the_full_harness() -> None:
    text = _read("docs/secrets.md")
    assert "thin and full harness" not in text
    assert "in the thin harness" in text


def test_force_fresh_perception_description_names_the_hand_back_setter() -> None:
    text = _read("src/operon/models/state.py")
    assert "no-progress recovery rule" not in text
    assert "visual perturbation" not in text
    assert "hand-back after a takeover" in text
    assert "force_fresh_perception" in text


def test_loop_settle_comment_does_not_name_retired_verification_states() -> None:
    text = _read("tests/agent/test_loop.py")
    assert "STABLE_WAIT / PENDING" not in text
    assert "settle, change-note and expect-check tests" in text


def test_unused_doc_images_are_gone() -> None:
    for rel in _UNUSED_DOC_IMAGES:
        assert not (ROOT / rel).exists(), rel


def test_eval_expansion_plan_does_not_use_the_old_tests_eval_paths() -> None:
    text = _read("docs/eval-expansion-plan.md")
    assert "tests/eval/" not in text
    assert "evals/scenarios.py" in text
    assert "evals/live_tasks.py" in text
    assert "evals/desktop_tasks.py" in text
