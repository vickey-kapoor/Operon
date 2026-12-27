"""Rationales and summaries an older run saved when the model gave no reason (KAN-346).

Every view of a run (the front door's steps, the observer's plan) goes through here. The rationale rule itself is in
``operon.agent.legacy_rationale``, which a follow-up task's account also reads."""

from __future__ import annotations

from operon.agent.legacy_rationale import (
    LEGACY_RATIONALES,
    STAND_IN_SENTENCE,
    legacy_rationales,
    shown_rationale,
)
from operon.agent.running_plan import saved_words
from operon.core.untrusted import unmark

__all__ = ["LEGACY_RATIONALES", "STAND_IN_SENTENCE", "legacy_rationales", "said_summary", "shown_rationale"]


def said_summary(summary: object) -> str:
    """A saved perception summary as the model's own words: an old run's leading stand-in
    sentence ("Computer Use step evaluated. Tool call: x.") is dropped (KAN-359). Old run files hold raw JSON, so
    anything that is not text (None, a number, a list, a dict) is not the model's words and gives "".
    The marks a page dialog's text carries for the model are taken out (KAN-570)."""
    if not isinstance(summary, str):
        return ""
    text = unmark(saved_words(summary))  # KAN-388: a saved summary may hold the model's PLAN block, whatever the flag is now
    stripped = text.strip()
    if stripped.startswith(STAND_IN_SENTENCE):
        return stripped[len(STAND_IN_SENTENCE):].strip()
    return text
