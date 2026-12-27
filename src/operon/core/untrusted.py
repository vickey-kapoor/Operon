"""Marks text fetched from web pages as untrusted before a model reads it (KAN-564).

Each fetch gets its own random id, so the page cannot write the closing mark that ends it.
"""

from __future__ import annotations

import re
import secrets

_TAG = "untrusted_web_content"
_ANY_TAG = re.compile(rf"(</?)({_TAG})", re.IGNORECASE)
# Any id: masking can rewrite one, and that mark must be closed too.
_OPENING = re.compile(rf'<{_TAG} id="([^"<>]*)">')


def _closing(ident: str) -> str:
    return f'</{_TAG} id="{ident}">'


def defuse(text: str) -> str:
    """``text`` from a page with every mark written in it altered, so none of them is read as a tag."""
    return _ANY_TAG.sub(r"\1quoted_\2", text)


def wrap(text: str) -> str:
    """``text`` (already passed through ``defuse``) between an opening and a closing mark with a new id."""
    ident = secrets.token_hex(8)
    return f'<{_TAG} id="{ident}">\n{text}\n{_closing(ident)}'


def close_open_marks(text: str) -> str:
    """``text`` (after a cut) with the closing mark added for every opening mark the cut left unclosed."""
    for opened in _OPENING.finditer(text):
        closing = _closing(opened[1])
        if closing not in text[opened.end() :]:
            text = f"{text} {closing}"
    return text
