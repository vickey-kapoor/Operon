"""KAN-622: a model's answer as plain text for the phone page and the terminal. Only for showing it.

A port of ``shownAnswer`` and ``unmarked`` in ``runroom/runroom.js``; keep the two alike. The shared examples
in ``tests/api/answer_text_examples.json`` test both.

Taking the marks off can put a secret back together (``correct *horse* battery``), so a view calls
``plain_answer`` and not ``shown_answer``, and words sent with their marks for a page to take off go through
``safe_to_unmark`` first (KAN-634).
"""

from __future__ import annotations

import re
import unicodedata

from operon.core.secret_text import mask_for_api

# JavaScript's ``\s``, which is not Python's: it has U+FEFF and lacks U+001C-U+001F and U+0085.
_SPACE = "\t\n\v\f\r \u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
_SPACE_CHAR = re.compile(f"[{_SPACE}]")
# Spaces, dashes, and CJK, kana, hangul and fullwidth characters: a mark may start or end beside them.
_EDGE = re.compile(
    f"[{_SPACE}\u2013\u2014\u1100-\u11ff\u3000-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]"
)
_FENCE = re.compile(r" {0,3}(`{3,})")
# "# of items" counts something: not a heading. JavaScript's \b is ASCII.
_HEADING = re.compile(rf"^ {{0,3}}#{{1,6}}[ \t]+(?=[^{_SPACE}])(?![Oo]f(?![A-Za-z0-9_]))")
_MARKS = "*_`"
_BEFORE = "([{\"'\u201c\u2018"
_AFTER = ".,;:!?)]}\"'\u201d\u2019\u2026%"
_NOT_AFTER_OPEN = re.compile(f"[{_SPACE}.,;:!?/)\\]}}\u201d\u2019]")
_NOT_BEFORE_CLOSE = re.compile(f"[{_SPACE}([{{\u201c\u2018]")


def plain_answer(text: str | None) -> str:
    """The model's words as a view shows them: secrets masked, marks off, and masked again."""
    return mask_for_api(shown_answer(mask_for_api(text))) or ""


def safe_to_unmark(text: str) -> str:
    """``text`` for a view that sends it with its marks and masks it as before: unchanged, unless taking the marks
    off would put a secret together, and then masked, without them."""
    plain = shown_answer(mask_for_api(text))
    masked = mask_for_api(plain) or ""
    return masked if masked != plain else text


def shown_answer(text: str | None) -> str:
    """``text`` without the model's paired markdown marks, line by line; fenced code stays."""
    fence = 0
    shown = []
    for line in str(text or "").split("\n"):
        ticks = _FENCE.match(line)
        if fence:
            if ticks and len(ticks[1]) >= fence:
                fence = 0
        elif ticks:
            fence = len(ticks[1])
        else:
            line = _unmarked(_HEADING.sub("", line, count=1))
        shown.append(line)
    return "\n".join(shown)


def _unmarked(line: str) -> str:
    """One line without its paired *, _ and ` marks."""
    if not any(mark in line for mark in _MARKS):
        return line
    n = len(line)
    # opens[i]: a mark at i has nothing before it that makes it part of a word. closes[i]: the same after.
    opens = [True] * (n + 1)
    closes = [True] * (n + 1)
    for i in range(1, n + 1):
        c = line[i - 1]
        opens[i] = bool(_EDGE.match(c)) or ((c in _MARKS or c in _BEFORE) and opens[i - 1])
    for i in range(n - 1, -1, -1):
        c = line[i]
        closes[i] = bool(_EDGE.match(c)) or ((c in _MARKS or c in _AFTER) and closes[i + 1])
    # How many letters or digits, and how many spaces, come before each place.
    words, spaces = [0], [0]
    for c in line:
        words.append(words[-1] + (unicodedata.category(c)[0] in "LN"))
        spaces.append(spaces[-1] + bool(_SPACE_CHAR.match(c)))
    runs: list[tuple[str, int, int]] = []  # the mark, where its run starts and where it ends
    i = 0
    while i < n:
        c, j = line[i], i + 1
        if c in _MARKS:
            while j < n and line[j] == c:
                j += 1
            runs.append((c, i, j))
        i = j
    pairs: dict[int, int] = {}  # the next run of backticks of each length
    later: dict[int, int] = {}
    for i in range(len(runs) - 1, -1, -1):
        mark, at, end = runs[i]
        if mark != "`":
            continue
        if end - at in later:
            pairs[i] = later[end - at]
        later[end - at] = i
    drop: set[int] = set()
    opened: list[tuple[str, int, int]] = []
    by_kind: dict[str, list[int]] = {}
    i = -1
    while i + 1 < len(runs):
        i += 1
        mark, at, end = runs[i]
        size = end - at
        if mark == "`":
            if size > 2 or not opens[at] or i not in pairs:
                continue
            _, last_at, last_end = runs[pairs[i]]
            if closes[last_end] and words[last_at] > words[end]:
                drop.update(range(at, end), range(last_at, last_end))
            i = pairs[i]  # what stands between code marks is shown as it is
            continue
        if size > 3:  # "****1234" is not bold
            continue
        before = line[at - 1] if at else ""
        after = line[end : end + 1]
        quoted = before in ('"', "'") and before == after
        same = by_kind.setdefault(mark * size, [])
        if same and closes[end] and not _NOT_BEFORE_CLOSE.match(before) and not quoted:
            depth = same[-1]
            _, first_at, first_end = opened[depth]
            while len(opened) > depth:  # marks opened inside stay as they are
                by_kind[opened.pop()[0]].pop()
            if words[at] > words[first_end] and (mark != "_" or spaces[at] > spaces[first_end]):
                drop.update(range(first_at, first_end), range(at, end))
        elif opens[at] and after and not _NOT_AFTER_OPEN.match(after) and not quoted:
            same.append(len(opened))
            opened.append((mark * size, at, end))
    return "".join(c for i, c in enumerate(line) if i not in drop)
