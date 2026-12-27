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
# The marks ``wrap`` writes, each with the line break it adds (a cut record's closing mark has a space instead).
_MARK_LINE = re.compile(rf'<(?:{_TAGS}) id="[^"<>]*">\n?|[\n ]?</(?:{_TAGS}) id="[^"<>]*">')
# The focus guard's refusal holds two window titles, which a web page can set.
_STOLEN = re.compile(r"focus_stolen: (.*?) took focus from (.*)(?=; re-observing)", re.DOTALL)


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


def unmark(text: str) -> str:
    """``text`` as a person reads it: every mark taken out, what was inside kept."""
    return _MARK_LINE.sub("", text)


def mark_focus_titles(detail: str) -> str:
    """A failed action's detail for the model, the two window titles of a ``focus_stolen`` refusal marked. The
    saved detail stays as it is, for the person. A detail that lost its end is marked from the first title on."""
    marked, found = _STOLEN.subn(lambda m: f"focus_stolen: {mark(m[1])} took focus from {mark(m[2])}", detail)
    if found:
        return marked
    head, stolen, rest = detail.partition("focus_stolen: ")
    return f"{head}{stolen}{mark(rest)}" if stolen else detail


def close_open_marks(text: str) -> str:
    """``text`` (after a cut) with the closing mark added for every opening mark the cut left unclosed."""
    for opened in _OPENING.finditer(text):
        closing = _closing(opened[1], opened[2])
        if closing not in text[opened.end() :]:
            text = f"{text} {closing}"
    return text
