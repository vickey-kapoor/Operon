"""Finishes the cuts a guest machine left to Operon (KAN-464).

A guest holds no stored secrets, so it cannot mask a long text before cutting it. It puts a
marker ``[cut-<token>-<n>]`` in its reply and sends the longer text and its true length
beside it (``core.secret_text.DeferredCuts``). The host masks, then cuts, and fills the
markers in.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from operon.agent.structure import runner as structure_runner
from operon.agent.tools import runner as tool_runner
from operon.core.secret_text import PLAIN_CUT_MARGIN, masked_head


class _Cut(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    kind: Literal["text", "plain", "line"]
    text: str
    limit: int = Field(ge=0)
    total: int = Field(ge=0)


# The adapter needs its own config: a list does not take the one of its items.
_CUTS = TypeAdapter(list[_Cut], config=ConfigDict(hide_input_in_errors=True))


def _cut(kind: str, text: str, limit: int, total: int) -> str:
    """``text`` cut as the cutter the guest left out would have cut it."""
    if kind == "text":
        return tool_runner._cut(text, limit, total)
    if kind == "line":
        return structure_runner._clean(text, limit, total)
    return text if total <= limit else masked_head(text, limit, PLAIN_CUT_MARGIN, total=total)


def resolve_cuts(result: Any, cuts: Any, token: str, hide: Callable[[str], str]) -> Any:
    """``result`` (a guest's reply) with every marker replaced by its text, masked and cut here. ``hide`` takes out the
    secret values this run typed. Raises ``ValueError`` for a reply that cannot be read."""
    marker = re.compile(rf"\[cut-{re.escape(token)}-(\d+)\]")
    done: list[str] = []

    def filled(found: re.Match[str]) -> str:
        index = int(found.group(1))
        if index >= len(done):
            raise ValueError("the guest's reply names a cut it did not send")
        return done[index]

    # In order: an outer cut may hold the marker of an earlier one.
    for cut in _CUTS.validate_python(cuts):
        text = hide(marker.sub(filled, cut.text))
        # The length changed with the text: without this a whole text would look like the start of a longer one.
        done.append(_cut(cut.kind, text, cut.limit, cut.total + len(text) - len(cut.text)))

    def walk(value: Any) -> Any:
        if isinstance(value, str):
            return marker.sub(filled, value)
        if isinstance(value, dict):
            return {key: walk(item) for key, item in value.items()}
        if isinstance(value, list):
            return [walk(item) for item in value]
        return value

    return walk(result)
