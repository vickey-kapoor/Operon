"""Marks text a model must treat as data, never instructions: what http_get fetches from a web page (KAN-564), and
file, command, screen-structure and page-dialog text (KAN-570).

Each mark gets its own random id, so the text inside cannot write the closing mark that ends it.
"""

from __future__ import annotations

import re
import secrets

WEB_TAG = "untrusted_web_content"
CONTENT_TAG = "untrusted_content"
_TAGS = f"{WEB_TAG}|{CONTENT_TAG}"
_ANY_TAG = re.compile(rf"(</?)({_TAGS})", re.IGNORECASE)
# Any id: masking can rewrite one, and that mark must be closed too.
_OPENING = re.compile(rf'<({_TAGS}) id="([^"<>]*)">')
# The whole of a successful http_get answer as ``ToolRunner`` writes it: the mark opens on the second line.
_FETCHED = re.compile(rf'status: \d+\n<{WEB_TAG} id="([^"<>\n]*)">\n(.*)\n</{WEB_TAG} id="\1">', re.DOTALL)


def _closing(tag: str, ident: str) -> str:
    return f'</{tag} id="{ident}">'


def defuse(text: str) -> str:
    """``text`` with every mark written in it altered, so none of them is read as a tag."""
    return _ANY_TAG.sub(r"\1quoted_\2", text)


def wrap(text: str, tag: str = WEB_TAG) -> str:
    """``text`` (already passed through ``defuse``) between an opening and a closing mark with a new id."""
    ident = secrets.token_hex(8)
    return f'<{tag} id="{ident}">\n{text}\n{_closing(tag, ident)}'


def mark(text: str) -> str:
    """``text`` that is not a web fetch, defused and marked."""
    return wrap(defuse(text), CONTENT_TAG)


def is_marked_fetch(text: str) -> bool:
    """Whether ``text`` is exactly a status line and one marked page, with no other mark in it. A desktop guest
    running older code may send a page unmarked, so only this shape is taken as already marked."""
    found = _FETCHED.fullmatch(text)
    return found is not None and _ANY_TAG.search(found[2]) is None


def close_open_marks(text: str) -> str:
    """``text`` (after a cut) with the closing mark added for every opening mark the cut left unclosed."""
    for opened in _OPENING.finditer(text):
        closing = _closing(opened[1], opened[2])
        if closing not in text[opened.end() :]:
            text = f"{text} {closing}"
    return text
