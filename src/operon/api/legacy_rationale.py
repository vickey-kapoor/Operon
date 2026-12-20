"""Rationales an older run saved when the model gave no reason (KAN-346).

Every view of a run (the front door's steps, the observer's plan) goes through here, so none shows
a model profile name or a stand-in text as if it were the model's words (the KAN-237 lesson)."""

from __future__ import annotations

import logging

from operon.agent.running_plan import saved_words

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


def said_summary(summary: object) -> str:
    """A saved perception summary as the model's own words: an old run's leading stand-in
    sentence ("Computer Use step evaluated. Tool call: x.") is dropped (KAN-359). Old run files hold raw JSON, so
    anything that is not text (None, a number, a list, a dict) is not the model's words and gives ""."""
    if not isinstance(summary, str):
        return ""
    text = saved_words(summary)  # KAN-388: a saved summary may hold the model's PLAN block, whatever the flag is now
    stripped = text.strip()
    if stripped.startswith(STAND_IN_SENTENCE):
        return stripped[len(STAND_IN_SENTENCE):].strip()
    return text
