"""Shared helpers for the merge-gate scripts (KAN-345).

``pr_gate.py``, ``backup_review.py`` and ``post_review_check.py`` used to keep their own copies of the marker
parser, the Codex "completed review" lookup, the login and positive-id checks and the ``gh`` subprocess wrappers.
They live here once. Stdlib only, no network of its own: the one ``gh`` runner is the only place a script starts
the GitHub CLI (a test keeps it that way).

Where the old copies differed, this module takes the stricter, fail-closed side: comment bodies are always
HTML-unescaped before a marker is looked for (the Codex summary hides its state behind entities), a login must be a
string on a dict ``user``, an id must be a real positive ``int`` (never a bool or a digit string), and every marker
object in a comment is read, not only the first one.
"""

from __future__ import annotations

import html
import json
import subprocess
from collections.abc import Iterable, Iterator
from typing import Any

CODEX_BOT = "chatgpt-codex-connector[bot]"
CODEX_MARKER = "codex-review-state"
BACKUP_BOT = "github-actions[bot]"
BACKUP_MARKER = "operon-backup-review:v1"
GH_TIMEOUT_S = 60


def positive_id(value: object) -> int | None:
    """A positive int. ``bool`` is an ``int`` in Python and is never an id."""
    if type(value) is int and value > 0:
        return value
    return None


def login(comment: object) -> str | None:
    """The author login of a comment object, or None when it is not a string on a dict ``user``."""
    if not isinstance(comment, dict):
        return None
    user = comment.get("user")
    if not isinstance(user, dict):
        return None
    name = user.get("login")
    return name if isinstance(name, str) else None


def markers(body: object, marker: str) -> list[dict[str, Any]]:
    """Every JSON object that follows ``marker`` in ``body``, in order.

    The body is HTML-unescaped first (once). A marker whose JSON does not decode is skipped; a non-object is ignored.
    """
    text = html.unescape(body if isinstance(body, str) else "")
    found: list[dict[str, Any]] = []
    search = 0
    while True:
        idx = text.find(marker, search)
        if idx < 0:
            break
        brace = text.find("{", idx + len(marker))
        if brace < 0:
            break
        try:
            obj, end = json.JSONDecoder().raw_decode(text[brace:])
        except ValueError:
            search = idx + len(marker)
            continue
        if isinstance(obj, dict):
            found.append(obj)
        search = brace + max(end, 1)
    return found


def comment_markers(comment: object, marker: str, bot: str | None = None) -> list[dict[str, Any]]:
    """The marker objects in one comment. With ``bot``, only a comment written by that login counts."""
    if not isinstance(comment, dict):
        return []
    if bot is not None and login(comment) != bot:
        return []
    return markers(comment.get("body"), marker)


def json_arrays(text: str) -> list[Any] | None:
    """One JSON array, or several concatenated arrays (``gh api --paginate``), as one list. None when not arrays."""
    decoder = json.JSONDecoder()
    items: list[Any] = []
    idx = 0
    length = len(text)
    found = False
    while idx < length:
        while idx < length and text[idx].isspace():
            idx += 1
        if idx >= length:
            break
        try:
            obj, idx = decoder.raw_decode(text, idx)
        except ValueError:
            return None
        if not isinstance(obj, list):
            return None
        items.extend(obj)
        found = True
    return items if found else None


def _worst_review(group: list[dict[str, Any]]) -> dict[str, Any]:
    """One review out of several markers of one commit in one comment, the one that stops a merge the most."""
    for review in group:
        if review.get("status") == "completed" and review.get("has_unresolved_findings") is not False:
            return review
    for review in group:
        if review.get("status") != "completed":
            return review
    return group[0]


def iter_codex_reviews(comments: Iterable[Any]) -> Iterator[dict[str, Any]]:
    """The ``code_review`` objects in Codex-bot comments, in comment order.

    A comment that holds several markers for the same commit fails closed (KAN-345): a later clean marker must not
    hide findings or an unfinished review before it, so only the worst of them is yielded for that commit.
    """
    for comment in comments:
        groups: dict[str, list[dict[str, Any]]] = {}
        for obj in comment_markers(comment, CODEX_MARKER, CODEX_BOT):
            review = obj.get("code_review")
            if isinstance(review, dict):
                sha = review.get("commit_sha")
                groups.setdefault(sha.lower() if isinstance(sha, str) else "", []).append(review)
        for group in groups.values():
            yield _worst_review(group)


def sha_is(sha: object, head: str) -> bool:
    """Whether ``sha`` names ``head``, ignoring letter case. An empty head matches nothing."""
    return isinstance(sha, str) and bool(head) and sha.lower() == head.lower()


def completed_codex_review(comments: Iterable[Any], head: str) -> dict[str, Any] | None:
    """The newest completed Codex review of ``head``, or None.

    A later in-progress summary of the same head must not erase a completed review, and a review of another
    commit never counts.
    """
    found: dict[str, Any] | None = None
    for review in iter_codex_reviews(comments):
        if sha_is(review.get("commit_sha"), head) and review.get("status") == "completed":
            found = review
    return found


def run_gh(args: list[str], *, timeout: int = GH_TIMEOUT_S) -> subprocess.CompletedProcess[bytes] | None:
    """Run ``gh <args>`` and return the finished process, or None when it could not start or timed out.

    The only place a gate script starts the GitHub CLI. One attempt, no retry (the old copies had none either).
    Nothing is logged: output can hold a token-bearing URL.
    """
    try:
        return subprocess.run(["gh", *args], capture_output=True, timeout=timeout, check=False)  # noqa: S603, S607
    except (OSError, subprocess.SubprocessError):
        return None


def gh_bytes(args: list[str], *, timeout: int = GH_TIMEOUT_S) -> bytes | None:
    """Stdout bytes of a successful ``gh`` call, else None."""
    proc = run_gh(args, timeout=timeout)
    if proc is None or proc.returncode != 0:
        return None
    return proc.stdout


def gh_text(args: list[str], *, timeout: int = GH_TIMEOUT_S) -> str | None:
    """Stdout of a successful ``gh`` call as UTF-8 text, else None."""
    out = gh_bytes(args, timeout=timeout)
    if out is None:
        return None
    try:
        return out.decode("utf-8")
    except UnicodeError:
        return None


def gh_json(args: list[str], *, timeout: int = GH_TIMEOUT_S) -> Any:
    """Stdout of a successful ``gh`` call parsed as JSON, else None (empty output is None too)."""
    text = gh_text(args, timeout=timeout)
    if text is None or not text.strip():
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None
