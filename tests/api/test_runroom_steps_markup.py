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
    for text in ("Safe, no approval needed", "Needed your approval", "Thought", "Waiting for you"):
        assert text in _JS, text
    # The plan is folded under the task; its closed line says how much is done.
    assert 'setText($("plan-count"), "Plan ' in _JS and 'id="run-plan"' in (_ROOT / "index.html").read_text(encoding="utf-8")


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


def test_the_approval_reason_keeps_repeated_spaces() -> None:
    # A command or a path with two spaces must not be shown with one (KAN-486).
    rule = re.search(r"^\.approve-why \{([^}]*)\}", _CSS, re.M)
    assert rule and "white-space: pre-wrap" in rule.group(1)


def test_a_cost_under_half_a_cent_is_never_shown_as_zero() -> None:
    import json
    import shutil
    import subprocess

    import pytest

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    start = _JS.index("function costText")
    body = _JS[start:_JS.index("function statusLine")]
    script = body + "console.log(JSON.stringify([0.001, 0.0049, 0.005, 0, 0.5, null].map(costText)));"
    out = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=60, check=True, encoding="utf-8")
    assert json.loads(out.stdout) == ["<$0.01", "<$0.01", "$0.01", "$0.00", "$0.50", "cost not recorded"]


def test_a_step_cost_under_a_cent_shows_its_size() -> None:
    import json
    import shutil
    import subprocess

    import pytest

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    body = _JS[_JS.index("function costText"):_JS.index("function statusLine")]
    body += _JS[_JS.index("function stepCostText"):_JS.index("function stepTimes")]
    script = body + "console.log(JSON.stringify([0.0012, 0.0049, 0.00004, 0.01, 0, 0.5, null].map(stepCostText)));"
    out = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=60, check=True, encoding="utf-8")
    assert json.loads(out.stdout) == ["$0.0012", "$0.0049", "<$0.0001", "$0.01", "$0.00", "$0.50", "cost not recorded"]


def test_a_failed_tool_card_says_tried_not_ran() -> None:
    import json
    import shutil
    import subprocess

    import pytest

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    body = _JS[_JS.index("function toolCard"):_JS.index("function buildRow")]
    stub = """
    var RESULT_SHORT = 300, lines = [];
    function el(tag, cls, text) {
      if (cls === "tool-ran") lines.push(text);
      return { appendChild: function () {}, setAttribute: function () {}, addEventListener: function () {} };
    }
    """
    calls = '[false, true, null].forEach(function (ok) { toolCard({ name: "run_shell", ran: "ls", ok: ok }); });'
    script = stub + body + calls + "console.log(JSON.stringify(lines));"
    out = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=60, check=True, encoding="utf-8")
    assert json.loads(out.stdout) == ["run_shell tried: ls", "run_shell ran: ls", "run_shell ran: ls"]
    assert "s.tools" in _JS[_JS.index("function rowSig"):_JS.index("function loadThumb")]  # a changed ok redraws
