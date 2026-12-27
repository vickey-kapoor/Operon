"""Rationales an older run saved when the model gave no reason (KAN-346).

Every reader of a saved run goes through here (the API views through ``operon.api.legacy_rationale``, a follow-up
task's account through ``operon.agent.follow_up``), so none shows a model profile name or a stand-in text as if it
were the model's words (the KAN-237 lesson)."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# The sentence old runs saved when Gemini wrote no reason or summary (KAN-346, KAN-359).
STAND_IN_SENTENCE = "Computer Use step evaluated."

LEGACY_RATIONALES = frozenset({
    "computer_use",
    "Task complete.",
    "No action proposed.",
    "The model asked for confirmation.",
    STAND_IN_SENTENCE,
})


def legacy_rationales() -> frozenset[str]:
    """Rationales that older runs saved when the model gave no reason: a model profile name
    (what the adapters stored before KAN-346) and the stand-in texts. Not the model's words."""
    try:
        from operon.agent.backends.model_adapter.registry import (
            ModelRegistryError,
            load_registry,
        )

        return LEGACY_RATIONALES | frozenset(load_registry())
    except (ModelRegistryError, OSError, ImportError, TypeError, ValueError):
        logger.debug("model registry unreadable for old rationales", exc_info=True)
        return LEGACY_RATIONALES


def shown_rationale(rationale: str, placeholders: frozenset[str] | None = None) -> str:
    """The model's own words, or "" when ``rationale`` is a saved stand-in."""
    stand_ins = legacy_rationales() if placeholders is None else placeholders
    return "" if rationale in stand_ins else rationale
