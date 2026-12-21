"""Joining a model reply's text parts (KAN-388)."""

from __future__ import annotations

from operon.core.settings import get_settings


def join_text_parts(parts: list[str]) -> str:
    """A reply's text parts joined: with newlines when ``OPERON_RUNNING_PLAN`` is on, so a PLAN block that arrives
    as its own part starts its own line; with a space, as before, when it is off."""
    return ("\n" if get_settings().running_plan else " ").join(parts)
