"""KAN-395 end to end: with OPERON_SHORT_CONTEXT on, a long run is sent condensed and logged whole.

The real loop and browser with the real Gemini HTTP client; the model API is a script that records each request.
Free: the model is a script."""

from __future__ import annotations

import asyncio
import json

import pytest

from operon.models.common import RunStatus

from .harness import api_call, api_text, count_inline_images, run_script
from .site import grid_point

pytestmark = pytest.mark.browser_e2e


def test_a_long_run_is_sent_condensed_and_logged_whole(monkeypatch, tmp_path, site, app) -> None:
    monkeypatch.setenv("OPERON_SHORT_CONTEXT", "on")
    point = grid_point("form_submit")
    script = [api_call("hover_at", x=point["x"], y=point["y"] + 10 * n) for n in range(8)]
    script += [api_call("click_at", **point), api_text("The task is complete.")]
    result = asyncio.run(
        run_script(tmp_path, "Send the form", [], start_url=site.url("/t/form"), api=script, max_steps=14)
    )

    assert result.status is RunStatus.SUCCEEDED
    requests = [request["contents"] for request in result.api.requests]
    assert len(requests) == 10
    last = requests[-1]
    assert "Operon condensed the first" in json.dumps(last[0]) and "Send the form" in json.dumps(last[0])
    assert 3 <= sum(1 for content in last if content["role"] == "model") <= 5
    assert count_inline_images(result.api.requests[-1]) <= 5
    steps = result.trace()
    assert len(steps) == 10 and all(row["executed_action"]["success"] for row in steps[:-1])
