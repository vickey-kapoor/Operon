"""Drift check: every model client the loop builds is named by replay's refusal list (KAN-407)."""

from __future__ import annotations

import ast
from pathlib import Path

from evals import replay as rp


def test_every_loop_side_model_client_has_an_entry_in_the_unrecorded_calls_list() -> None:
    loop_source = Path(__file__).resolve().parents[2] / "src" / "operon" / "agent" / "loop.py"
    tree = ast.parse(loop_source.read_text(encoding="utf-8"))
    built = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", None))
        in {"GeminiHttpClient", "AnthropicHttpClient"}
    ]
    # The planner, the done check, the intent check and the planner model each build one. A new loop-side model call is a new
    # setting a recording does not capture: add it to ``_UNRECORDED_MODEL_CALLS`` in evals/replay.py.
    assert len(built) == len(rp._UNRECORDED_MODEL_CALLS), (built, sorted(rp._UNRECORDED_MODEL_CALLS))
