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
