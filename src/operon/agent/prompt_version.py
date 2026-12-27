"""A fingerprint of the instruction texts the model is sent, saved with each run (KAN-578).

It tells runs with the same prompts from runs with changed ones. Only static text goes in: the templates,
the instructions written in Python and the tool declarations. Nothing about one run (task, step, hints,
screenshot), so two runs with the same code and settings get the same value.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from operon.core.settings import get_settings


def tool_text(declarations: Any) -> str:
    """Tool or function declarations as one order-stable text."""
    return json.dumps(declarations, sort_keys=True, ensure_ascii=False)


def helper_texts() -> dict[str, str]:
    """The prompts of the model calls beside the backend (planners, checks, zoom), flags on or off."""
    # Imported here: the backends import this module, and some of these modules import the backends.
    from operon.agent import done_check, hitl, intent_check, planner, subtask_planner
    from operon.agent.actions import zoom
    from operon.agent.perception.expect_check import EXPECT_INSTRUCTION
    from operon.clients.gemini import _VERTEX_SYSTEM_INSTRUCTION

    texts = {
        "helper.plan": planner.PLAN_PROMPT,
        "helper.subtask_planner": subtask_planner.SUBTASK_PLANNER_PROMPT,
        "helper.done_check": done_check.DONE_CHECK_PROMPT,
        "helper.intent_check": intent_check.INTENT_CHECK_PROMPT,
        "helper.hitl_context": hitl._CONTEXT_PROMPT,
        "helper.zoom": zoom.ZOOM_PROMPT,
        "helper.expect": EXPECT_INSTRUCTION,
    }
    if get_settings().use_vertex:
        texts["helper.vertex_system"] = _VERTEX_SYSTEM_INSTRUCTION
    return texts


def prompt_fingerprint(backend: Any) -> str | None:
    """16 hex characters over the backend's and the helpers' texts; None when the backend reports none."""
    own = backend.prompt_texts()
    if not own:
        return None
    canonical = json.dumps({**helper_texts(), **own}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8", errors="replace")).hexdigest()[:16]
