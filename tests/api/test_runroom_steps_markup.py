"""The Run room step log (KAN-390) reads only the server's masked step fields and never builds HTML."""

from __future__ import annotations

import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2] / "src" / "operon" / "api" / "runroom"
_JS = (_ROOT / "runroom.js").read_text(encoding="utf-8")
_CSS = (_ROOT / "runroom.css").read_text(encoding="utf-8")


def test_the_log_reads_the_masked_step_fields() -> None:
    for name in ("label", "thought", "tools", "screenshot_url", "environment_block", "channel"):
        assert re.search(rf"\bs\.{name}\b", _JS), name
    assert "recent_steps" in _JS and "/report" in _JS and "timeline" in _JS
    assert "run.plan" in _JS
    for text in ("Safe, no approval needed", "Needed your approval", "Thought", "Waiting for you", "PLAN"):
        assert text in _JS, text


def test_the_log_never_reads_an_unmasked_step_key() -> None:
    # `why`, `detail`, `text` and `action` carry unmasked or raw text; the page must not touch them on a step.
    for name in ("why", "detail", "text", "action", "screenshot"):
        assert not re.search(rf"\bs\.{name}\b", _JS), name
        assert not re.search(rf"\bstep\.{name}\b", _JS), name


def test_the_page_still_builds_no_html() -> None:
    for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"):
        assert banned not in _JS


def test_the_card_colours_are_the_specified_ones() -> None:
    for colour in ("#DCFCE7", "#166534", "#FFEDD5", "#9A3412", "#E3E6EB", "#FAFBFC", "#5B6270", "#EEF1F5"):
        assert colour in _CSS, colour


def test_the_big_picture_uses_the_step_feed_not_the_artifact_route() -> None:
    load = _JS[_JS.index("function loadShot"):_JS.index("function updateLiveView")]
    assert "/observer/api/artifact" not in load
    assert "latest_screenshot" not in _JS
    assert "screenshot_url" in load or "lastShotUrl" in load


def test_the_stop_row_shows_the_answer_field() -> None:
    assert re.search(r"\bs\.answer\b", _JS)
    assert "Final answer: " in _JS and "step-answer" in _JS
