"""Joining a model reply's text parts (KAN-388)."""

from __future__ import annotations

import re
from typing import Any

from operon.core.running_plan_switch import running_plan_on

_SURROGATE = re.compile("[\ud800-\udfff]")


def whole_characters(text: str) -> str:
    """``text`` with a split surrogate pair joined and a lone half replaced by U+FFFD: such text can neither be
    saved as UTF-8 nor go in most model fields (KAN-652). Text without one is returned as it is."""
    if not _SURROGATE.search(text):
        return text
    return text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")


def whole_strings(value: Any) -> Any:
    """``value`` with every string in its lists and dicts made whole (``whole_characters``)."""
    if isinstance(value, str):
        return whole_characters(value)
    if isinstance(value, list):
        return [whole_strings(item) for item in value]
    if isinstance(value, dict):
        return {key: whole_strings(item) for key, item in value.items()}
    return value


def join_text_parts(parts: list[str]) -> str:
    """A reply's text parts joined: with newlines when ``OPERON_RUNNING_PLAN`` is on, so a PLAN block that arrives
    as its own part starts its own line; with a space, as before, when it is off."""
    return whole_characters(("\n" if running_plan_on() else " ").join(parts))
