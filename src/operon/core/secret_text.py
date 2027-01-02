"""Mask secrets in text (KAN-103): stored vault values, secret settings and common key shapes.

Shared by the cleaned run export (``operon.api.run_export``) and the HITL webhook, which leaves
the machine too. It lives in ``core`` because the agent package may not import the API.
"""

from __future__ import annotations

import base64
import bisect
import contextlib
import contextvars
import html
import json
import logging
import os
import re
import threading
import urllib.parse
from collections.abc import Callable, Iterable, Iterator
from typing import Any

# This module imports only the standard library at load time, so the eval dashboard import (which has no Operon install
# and no pydantic) can load it by file path and still apply the shape rules. The vault and the settings are imported
# inside the functions that need them. ``REDACTED`` must equal ``vault.REDACTED`` (a test checks it).
REDACTED = "[secret]"
# What a saved file holds in place of a text when the stored secrets cannot be read to mask it.
WITHHELD = "(withheld: the secrets could not be read to mask this text)"


def _redact(text: str, needles: Iterable[str]) -> str:
    """``text`` with each literal needle replaced, longest first."""
    for needle in sorted({n for n in needles if n}, key=len, reverse=True):
        text = text.replace(needle, REDACTED)
    return text


# Shapes of secrets that are not stored anywhere Operon can look them up. A backslash may come before a quote, for a
# header written inside escaped JSON (`{\"Authorization\": \"Basic ...\"}`).
# Header names whose whole value is a credential. One set feeds both the text rules and the JSON walk, so they cannot
# drift apart (a parsed JSON file splits a name from its value, so only the walk can catch it there).
SENSITIVE_HEADERS = frozenset(
    {"authorization", "proxy-authorization", "x-api-key", "api-key", "x-auth-token", "cookie", "set-cookie"}
)
_COOKIE_NAMES = frozenset({"cookie", "set-cookie"})
# JSON keys (exact names, any case) whose whole value is a credential. `token_count` and the like are not these.
SENSITIVE_JSON_KEYS = frozenset(
    {"password", "passwd", "api_key", "apikey", "access_token", "refresh_token", "id_token", "client_secret", "secret", "token"}
)


# `re.ASCII` keeps `\s` to ASCII, but a header value may be separated by a no-break or other Unicode space, which must
# end a value and separate a name from it too (or "Authorization:\xa0Bearer tok" leaks the token).
_SPACES = r"\s\xa0\u1680\u2000-\u200b\u202f\u205f\u3000"


def _wide(pattern: str) -> str:
    """``pattern`` with every ``\\s`` widened to the Unicode spaces above, inside a class or outside one."""
    out: list[str] = []
    in_class = False
    i = 0
    while i < len(pattern):
        char = pattern[i]
        if char == "\\" and i + 1 < len(pattern):
            if pattern[i + 1] == "s":
                out.append(_SPACES if in_class else "[" + _SPACES + "]")
            else:
                out.append(pattern[i : i + 2])
            i += 2
            continue
        if char == "[" and not in_class:
            in_class = True
        elif char == "]" and in_class:
            in_class = False
        out.append(char)
        i += 1
    return "".join(out)


def _header_rule(names: Iterable[str], value: str) -> re.Pattern[str]:
    alternation = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    return re.compile(
        _wide(r"""(?i)(?<![A-Za-z0-9])((?:""" + alternation + r""")\\?["']?\s*[:=]\s*\\?["']?)""" + value), re.ASCII
    )


# An Authorization header can hold any scheme (Negotiate, Digest, AWS4-HMAC-SHA256, NTLM, ApiKey, ...) with several
# parts, so the whole value is masked: to the closing quote when the value starts with one, else to the end of the line.
_AUTHZ_NAMES = frozenset({"authorization", "proxy-authorization"})
# A quoted value runs to its closing quote, and may hold escaped quotes: `"Digest username=\\"bob\\", response=\\"x\\""`.
# The opening quote may itself be escaped (a header inside a JSON string, any number of levels), so the closing quote is
# the same backslashes plus quote that opened it, not preceded by another backslash. Each character is consumed once and
# the pattern needs no closing quote, so there is no backtracking (linear).
_QUOTED_HEADER_NAMES = "|".join(
    re.escape(n) for n in sorted(SENSITIVE_HEADERS | _AUTHZ_NAMES, key=len, reverse=True)
)
_AUTHZ_QUOTED = re.compile(
    _wide(
        r"""(?i)(?<![A-Za-z0-9])((?:""" + _QUOTED_HEADER_NAMES + r""")\\*["']?\s*[:=]\s*(\\*)(["']))"""
        r"""(?:(?!(?<!\\)\2\3)[^\r\n])+"""
    ),
    re.ASCII,
)
_AUTHZ_LINE = re.compile(
    _wide(r"""(?i)(?<![A-Za-z0-9])((?:authorization|proxy-authorization)\\*["']?\s*[:=][ \t\xa0]*)(?![ \t\xa0])(?!\\*["'])[^\r\n]+"""),
    re.ASCII,
)
# The other credential headers hold one token; a scheme word may come first.
_AUTH_HEADER = _header_rule(SENSITIVE_HEADERS - _COOKIE_NAMES, r"""(?:(?:bearer|basic|token)\s+)?[^\s"',;\\]+""")
# Every pattern here is ASCII (`re.ASCII`), so `\w`, `\s`, `\b` and ignore-case never match a non-ASCII character that a
# lookbehind (which names ASCII classes) does not exclude: a lookbehind must exclude every character its body can match,
# or a crafted text such as "eyJé" * 50000 rescans to the end from every start (verifier on #507).
# Only `name=value` pairs joined by `;` (no whitespace inside a pair), so prose after "cookie:" is left alone. A cookie
# name is an RFC token (no `:`, `=`, `;` or space) and a value holds no `;`, so each pair splits in one way (linear).
_COOKIE_PAIR = r"""[A-Za-z0-9!#$%&*+.^_`|~-]+=[^;\s"'\\]*"""
_COOKIE_HEADER = _header_rule(_COOKIE_NAMES, _COOKIE_PAIR + r"(?:;[ \t]*" + _COOKIE_PAIR + r")*;?")
# A bare cookie value after a `Cookie:` header at the start of a line (no `name=`): one token with no space in it, alone
# on the line, so "cookie: consent banner dismissed" is prose and stays.
_COOKIE_LINE = re.compile(_wide(r"(?im)^([ \t]*(?:set-)?cookie[ \t]*:[ \t]*)[^\s]+[ \t]*(?=\r?$)"), re.ASCII)
_QUERY_SECRET = re.compile(
    _wide(r"""(?i)([?&;](?:key|api_key|apikey|token|access_token|refresh_token|id_token|client_secret|password|pwd|sig|code)=)[^&\s"'#\\?;]+"""), re.ASCII
)
_BEARER = re.compile(_wide(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), re.ASCII)
# A Basic value on its own (the header form is covered by the Authorization rule): base64 of at least 12 characters that
# ends the token and is not plain lower-case prose, so "the basic toString method" and "basic iPhone12 mode" stay.
_BASIC = re.compile(
    _wide(r"(?i:\b(basic\s+))(?=[A-Za-z0-9+/]*(?:[0-9+/]|[a-z][A-Z]))[A-Za-z0-9+/]{12,}={0,2}(?![A-Za-z0-9+/=])"), re.ASCII
)
# Every regex below starts with a lookbehind that stops a match from restarting inside a run of its own characters, so
# a crafted long text cannot make the scan quadratic (verifier on #507).
_USERINFO = re.compile(
    _wide(r"(?i)(?<![a-z0-9+.-])\b([a-z][a-z0-9+.-]*://)[^/\s:@\"'\\]+:[^/\s@\"'\\]*@"), re.ASCII
)
_KEY_SHAPES = re.compile(
    r"(?<![A-Za-z0-9])(?:AIza[0-9A-Za-z_-]{35}|sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}"
    r"|github_pat_[A-Za-z0-9_]{30,}|xox[abprs]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16}(?![A-Za-z0-9])"
    r"|ya29\.[A-Za-z0-9_-]{20,})",
    re.ASCII,
)
_AWS_SECRET = re.compile(
    _wide(r"""(?i)(?<![A-Za-z0-9])(aws_secret_access_key\\?["']?\s*[:=]\s*\\?["']?)[^\s"',;\\]+"""), re.ASCII
)
# `curl -u user:pass` and `--user user:pass`: only the user:pass form, so a lone `-u` flag in prose is left alone.
# The flag must start the text or follow whitespace: the body takes `=`, `-` and letters, so a wider guard lets "-u=-u=..."
# restart at every `-u` (quadratic).
_CURL_USER = re.compile(_wide(r"(?<![^\s])((?:-u|--user)(?:[ \t]+|=))[^\s:]+:[^\s]+"), re.ASCII)
# A private key block. The body is base64 (no `-`), so a later BEGIN line cannot be rescanned from an earlier one.
_PEM = re.compile(
    r"-----BEGIN [A-Z ]{0,30}PRIVATE KEY-----[A-Za-z0-9+/=\s]*(?:-----END [A-Z ]{0,30}PRIVATE KEY-----)?", re.ASCII
)
# A JWT may not start inside a run of its own characters, or "eyJ-eyJ-..." would rescan to the end from every "eyJ".
_JWT = re.compile(r"(?<![\w-])eyJ[\w-]+\.[\w-]+\.[\w-]+", re.ASCII)


# Payment card numbers (KAN-553), with no field known. One run of 13 to 19 digits, or the printed groups (4-4-4-4,
# Amex 4-6-5, Diners 4-6-4) with one separator. It may not be part of a longer word, id or decimal number. Every
# repeat is bounded, so the scan is linear. ``_is_card`` then asks for a real issuer prefix, its length and Luhn.
_CARD = re.compile(
    r"(?<![A-Za-z0-9_])(?<![0-9]\.)(?<![A-Za-z0-9]-)"
    r"(?:\d{4}([ -])\d{4}\1\d{4}\1\d{4}(?:\1\d{1,3})?|\d{4}([ -])\d{6}\2\d{4,5}|\d{13,19})"
    r"(?![A-Za-z0-9_])(?!\.\d)(?!-[A-Za-z0-9])",
    re.ASCII,
)
# (first prefix, last prefix, lengths): Visa, Mastercard, Amex, Diners, JCB, Discover, UnionPay, Maestro.
_CARD_ISSUERS: tuple[tuple[int, int, tuple[int, ...]], ...] = (
    (4, 4, (13, 16, 19)),
    (51, 55, (16,)),
    (2221, 2720, (16,)),
    (34, 34, (15,)),
    (37, 37, (15,)),
    (300, 305, (14, 16, 19)),
    (36, 36, (14, 16, 19)),
    (38, 39, (14, 16, 19)),
    (3528, 3589, (16, 17, 18, 19)),
    (6011, 6011, (16, 17, 18, 19)),
    (644, 649, (16, 17, 18, 19)),
    (65, 65, (16, 17, 18, 19)),
    (62, 62, (16, 17, 18, 19)),
    (50, 50, (16, 17, 18, 19)),
    (56, 58, (16, 17, 18, 19)),
    (67, 67, (16, 17, 18, 19)),
)


def _is_card(number: str) -> bool:
    """Whether ``number`` (digits, maybe spaces or dashes) is a payment card number: issuer, length and Luhn."""
    digits = number.replace(" ", "").replace("-", "")
    if not any(
        len(digits) in lengths and first <= int(digits[: len(str(first))]) <= last
        for first, last, lengths in _CARD_ISSUERS
    ):
        return False
    total = sum(sum(divmod(int(d) * (1 + i % 2), 10)) for i, d in enumerate(reversed(digits)))
    return total % 10 == 0


def _card_end(match: re.Match[str]) -> int:
    """How much of a ``_CARD`` match is a card number (0: none). Four groups and a short fifth one that together
    are no card may be a card with other digits, such as its CVV, after a space: then only the four groups are."""
    number = match.group()
    if _is_card(number):
        return len(number)
    # 19 characters are the four groups. After a dash the rest reads as part of an id, as everywhere in ``_CARD``.
    if match.group(1) == " " and len(number) > 19 and _is_card(number[:19]):
        return 19
    return 0


def mask_cards(text: str) -> str:
    """``text`` with every payment card number replaced by ``[secret]``."""

    def replace(match: re.Match[str]) -> str:
        end = _card_end(match)
        return REDACTED + match.group()[end:] if end else match.group()

    return _CARD.sub(replace, text)


def _is_short_typed(value: str) -> bool:
    """A CVV or a PIN: masked only where it is a whole value, or everywhere it appears it would wreck ids, times and
    coordinates."""
    return len(value) < 4 or (len(value) == 4 and value.isdigit())


_MAX_PATTERN_VALUE = 1024
# ``encoded_pattern`` takes any number of zeros in an entity, so an encoded copy has no longest form until a run of
# them is cut to this many (or the longest run a stored secret itself holds, ``_entity_zeros``); then one character is at
# most ``&#x`` + the zeros + 6 hex digits + ``;``.
_ENTITY_ZEROS = 7
_ENTITY_CHARS_BESIDE_ZEROS = 10
_PADDED_ENTITY = re.compile(r"(&#[xX]?)(0+)")
_ZERO_RUN = re.compile(r"0+")
# Encoded copies that overlap are searched for only for a short value (its pattern source is about 40 characters per
# value character): each search costs up to the match length, so the total stays text length times about 70.
_OVERLAP_PATTERN_SOURCE = 3000


def encoded_pattern(value: str) -> re.Pattern[str]:
    """One regex for ``value`` as a browser or library may have written it into a URL.

    Each character matches itself or its ``%XX`` form (either hex case, from its UTF-8 bytes), and a space also
    matches ``+``. Python's ``quote`` and a browser differ on ``! * ' ( )``, so a fixed list of forms is not enough.
    Linear time: a plain concatenation of per-character alternations, no nested quantifiers."""
    parts: list[str] = []
    for char in value:
        percent = "".join(f"%{byte:02x}" for byte in char.encode("utf-8"))
        alternatives = [re.escape(char), f"(?i:{percent})", f"(?i:&#x0*{ord(char):x};)", f"&#0*{ord(char)};"]
        if char == " ":
            alternatives.append(r"\+")
        parts.append("(?:" + "|".join(alternatives) + ")")
    return re.compile("".join(parts))


# ``vault``'s placeholder, written without its two ``\s*`` beside the name, which made the search polynomial (a test
# checks both find the same spans; this module loads without ``vault``). Its ``{{secret:`` and
# ``}}`` are never masked, only its name: a saved step must still say that it typed a secret, also when a value typed
# into a field is the word "secret".
_PLACEHOLDER = re.compile(r"\{\{\s*secret:([^{}]*)\}\}")


def _outside_markers(spans: list[tuple[int, int]], text: str) -> list[tuple[int, int]]:
    """``spans`` without the parts that fall on a placeholder's ``{{secret:`` or ``}}``."""
    marks: list[tuple[int, int]] = []
    for match in _PLACEHOLDER.finditer(text):
        marks += [(match.start(), match.start(1)), (match.end(1), match.end())]
    if not marks:
        return spans
    ends = [end for _start, end in marks]
    out: list[tuple[int, int]] = []
    for start, end in spans:
        for at in range(bisect.bisect_right(ends, start), len(marks)):
            mark_start, mark_end = marks[at]
            if mark_start >= end:
                break
            if mark_start > start:
                out.append((start, mark_start))
            start = mark_end
        if start < end:
            out.append((start, end))
    return out


class Needles(list[str]):
    """The literal needles, plus a pattern per stored value for its encoded forms."""

    patterns: list[re.Pattern[str]]
    # Every literal and every encoded pattern of every stored value in ONE alternation, so a text is scanned once and
    # the leftmost match wins. Replacing the short value "1234" first would break up the longer "PIN1234!?" before its
    # own (encoded) match ran, leaving a fragment of it behind.
    combined: re.Pattern[str] | None
    # Short typed values (KAN-553): masked only as a whole text or a whole quoted string.
    short: frozenset[str] = frozenset()
    # The card number shape rule applies to records and views, never to text the model or the loop reads.
    cards: bool = True
    short_quoted: re.Pattern[str] | None = None

    def __init__(
        self,
        items: Iterable[str] = (),
        patterns: Iterable[re.Pattern[str]] = (),
        combined: re.Pattern[str] | None = None,
    ) -> None:
        super().__init__(items)
        self.combined = combined
        self.patterns = list(patterns)
        self._tail_cache: dict[str, list[tuple[int, str]]] = {}

    def __repr__(self) -> str:  # never the values: a log or a traceback must not print them
        return f"<Needles n={len(self)}>"

    def _tails(self, needle: str) -> list[tuple[int, str]]:
        """``(shift, tail)`` pairs: a copy of ``needle`` that overlaps one at ``h`` starts at ``h + shift`` exactly when the
        text after ``h + len(needle)`` begins with ``tail``. Only the smallest period and the periods past
        ``len - period`` count (any other overlap is a multiple of the smallest, by Fine and Wilf)."""
        cached = self._tail_cache.get(needle)
        if cached is None:
            m = len(needle)
            prefix = [0] * m
            for i in range(1, m):
                b = prefix[i - 1]
                while b and needle[i] != needle[b]:
                    b = prefix[b - 1]
                prefix[i] = b + (needle[i] == needle[b])
            borders: list[int] = []
            b = prefix[-1] if m else 0
            while b:
                borders.append(b)
                b = prefix[b - 1]
            smallest = m - borders[0] if borders else m
            cached = [(m - b, needle[b:]) for b in borders if m - b == smallest or m - b > m - smallest]
            self._tail_cache[needle] = cached
        return cached

    def _occurrences(self, text: str, needle: str) -> list[tuple[int, int]]:
        """The spans of every copy of ``needle`` in ``text``, overlapping ones too, without testing every start: a copy
        that overlaps a known one sits a period of the needle away, so each is one short ``startswith``. Linear for a
        periodic needle. Copies that overlap are returned as one run."""
        spans: list[tuple[int, int]] = []
        m = len(needle)
        floor = 0
        run: list[int] = []  # [start, end] of the run being built
        at = text.find(needle)
        while at != -1:
            stack = [at]
            seen = {at}
            while stack:
                h = stack.pop()
                floor = max(floor, h + m)
                if run and run[0] <= h < run[1]:
                    run[1] = max(run[1], h + m)
                else:
                    if run:
                        spans.append((run[0], run[1]))
                    run = [h, h + m]
                for shift, tail in self._tails(needle):
                    nxt = h + shift
                    if nxt not in seen and text.startswith(tail, h + m):
                        seen.add(nxt)
                        stack.append(nxt)
            at = text.find(needle, floor)
        if run:
            spans.append((run[0], run[1]))
        return spans

    def mask_short(self, text: str) -> str:
        """``text`` with a short typed value masked where it is the whole text, or a whole quoted string in it."""
        if self.short_quoted is None:
            return text
        return REDACTED if text in self.short else self.short_quoted.sub(REDACTED, text)

    def short_spans(self, text: str) -> list[tuple[int, int]]:
        """Where ``mask_short`` would mask ``text``."""
        if self.short_quoted is None:
            return []
        return [(0, len(text))] if text in self.short else [m.span() for m in self.short_quoted.finditer(text)]

    def set_short(self, values: Iterable[str]) -> None:
        self.short = frozenset(values)
        if not self.short:
            return
        forms = {form for value in self.short for form in _quoted_forms(value)}
        alternation = "|".join(re.escape(form) for form in sorted(forms, key=len, reverse=True))
        # The closing quote may be escaped (a JSON string inside a JSON string). Bounded, so linear.
        self.short_quoted = re.compile(r"""(?<=["'])(?:""" + alternation + r""")(?=\\{0,8}["'])""")

    def spans(self, text: str) -> list[tuple[int, int]]:
        """Where ``text`` holds a needle, overlapping matches too. The common text with no match costs one scan."""
        if self.combined is None or self.combined.search(text) is None:
            return []
        spans = [m.span() for m in self.combined.finditer(text)]
        for needle in self:
            spans.extend(self._occurrences(text, needle))
        for pattern in self.patterns:
            spans.extend(m.span() for m in pattern.finditer(text))
            if len(pattern.pattern) <= _OVERLAP_PATTERN_SOURCE:  # a short value: also the copies that overlap another
                found = pattern.search(text)
                while found is not None:
                    spans.append(found.span())
                    found = pattern.search(text, found.start() + 1)
        return _outside_markers(spans, text)

    def mask(self, text: str) -> str:
        """``text`` with every occurrence of every needle masked: the union of all matches, overlapping ones merged, so
        no value hides another's overlap (``ab`` and ``bcdefgh`` in ``abcdefgh`` leave nothing), as a longest-first
        replace did."""
        spans = sorted(self.spans(text))
        if not spans:
            return text
        out: list[str] = []
        last = 0
        start, end = spans[0]
        for next_start, next_end in spans[1:]:
            if next_start < end:
                end = max(end, next_end)
                continue
            out.extend((text[last:start], REDACTED))
            last = end
            start, end = next_start, next_end
        out.extend((text[last:start], REDACTED, text[end:]))
        return "".join(out)


def _env_secret_values() -> list[str]:
    """The values of the settings in ``SECRET_VARIABLES`` (read through the settings object)."""
    from operon.core.settings import SECRET_VARIABLES, get_settings

    settings = get_settings()
    values: list[str] = []
    for field_name, env_name in type(settings).env_names().items():
        if env_name not in SECRET_VARIABLES:
            continue
        value = getattr(settings, field_name)
        if isinstance(value, dict):
            # Headers (KAN-496): mask each value, not the dict's repr. A short one such as "1" would mask everything.
            items: Iterable[Any] = [v for v in value.values() if len(v) >= 6]
        else:
            items = value if isinstance(value, (tuple, list)) else (value,)
        for item in items:
            if item:
                text = str(item)
                values.append(text)
                # A key saved with a trailing newline is also printed without it (KAN-626). A short copy would
                # mask ordinary text, so it needs the 6 characters a header value does.
                if (bare := text.strip()) != text and len(bare) >= 6:
                    values.append(bare)
    return values


def _lower_hex(text: str) -> str:
    return re.sub(r"%[0-9A-F]{2}", lambda m: m.group().lower(), text)


def _repr_forms(value: str) -> list[str]:
    """``value`` as Python shows it inside a quoted string literal, for each quote style: a ``python3 -c`` traceback on
    Python 3.13+ can show the source line, where ``pa"ss\\word`` appears as ``pa"ss\\\\word`` or ``pa\\"ss\\\\word``."""
    return ["".join("\\" + c if c == quote else repr(c)[1:-1] for c in value) for quote in ("'", '"')]


def _json_forms(value: str) -> set[str]:
    """``value`` as it reads inside a JSON string, also JSON inside JSON up to 3 levels deep (KAN-504). Each level
    may have been written with either ``ensure_ascii``, which differs for non-ASCII text."""
    forms: set[str] = set()
    level = {value}
    for _ in range(3):
        level = {json.dumps(form, ensure_ascii=ascii_only)[1:-1] for form in level for ascii_only in (True, False)}
        forms |= level
    return forms


def _quoted_forms(value: str) -> set[str]:
    """``value`` as JSON and Python reprs write it, also one inside the other (KAN-689): its JSON forms, the reprs of
    it and of those (a traceback can show a JSON text as a string literal), and the reprs and JSON forms of its
    reprs."""
    plain = {value, *_json_forms(value)}
    reprs = {repr(value)[1:-1], *_repr_forms(value)}
    forms = plain | reprs
    for form in plain | reprs:
        forms |= {repr(form)[1:-1], *_repr_forms(form)}
    for form in reprs:
        forms |= _json_forms(form)
    return forms


def _pattern_chunks(value: str) -> list[str]:
    """The pieces of ``value`` that each get a pattern for their encoded forms. One pattern for a 20 KB value would
    cost text length times 20 KB per scan, so a long value is cut into pieces (KAN-464). The last piece is its LAST
    ``_MAX_PATTERN_VALUE`` characters, never a tiny rest that would mask ordinary text."""
    size = _MAX_PATTERN_VALUE
    if len(value) <= size:
        return [value] if value else []
    return [value[start : start + size] for start in range(0, len(value) - size, size)] + [value[-size:]]


def _with_joined_spaces(values: Iterable[str]) -> Iterator[str]:
    """Each value, and after one with a double space, tab, line break or outer space also the form it has in a text
    whose whitespace was joined with ``" ".join(text.split())`` (KAN-610). A joined form under 6 characters would mask
    ordinary text, as in ``_env_secret_values``, so it is left out."""
    for value in values:
        yield value
        joined = " ".join(value.split())
        if joined != value and len(joined) >= 6:
            yield joined


def build_needles(values: Iterable[str]) -> Needles:
    """The needles for exactly ``values``, also with their whitespace joined: each also JSON-escaped, URL-encoded,
    HTML-escaped, as a repr and in base64."""
    needles: set[str] = set()
    patterns: dict[str, re.Pattern[str]] = {}
    ranked: list[tuple[int, str]] = []  # (how long a match of it can be, regex source), for the one-pass alternation
    for value in _with_joined_spaces(values):
        raw = value.encode("utf-8")
        # base64 of a very short value would mask ordinary text by chance
        b64 = (base64.b64encode(raw).decode(), base64.urlsafe_b64encode(raw).decode()) if len(value) >= 6 else ()
        forms = (
            *_quoted_forms(value),  # the value itself too
            urllib.parse.quote(value, safe=""),
            urllib.parse.quote_plus(value),
            _lower_hex(urllib.parse.quote(value, safe="")),
            _lower_hex(urllib.parse.quote_plus(value)),
            html.escape(value),
            html.escape(value).replace("&#x27;", "&#39;"),  # the other common HTML form of an apostrophe
            *b64,
            *(item.rstrip("=") for item in b64),
        )
        needles.update(form for form in forms if form)
        for chunk in _pattern_chunks(value):
            patterns[chunk] = encoded_pattern(chunk)
    ordered = sorted(needles, key=len, reverse=True)
    ranked = [(len(n), re.escape(n)) for n in ordered]
    ranked += [(len(chunk), pattern.pattern) for chunk, pattern in patterns.items()]
    ranked.sort(key=lambda item: item[0], reverse=True)  # stable: at one start the longest value is tried first
    combined = re.compile("|".join(source for _length, source in ranked)) if ranked else None
    return Needles(ordered, sorted(patterns.values(), key=lambda p: len(p.pattern), reverse=True), combined)


def _record_forms(values: Iterable[str]) -> set[str]:
    """Typed values as records may also hold them: a saved loop signature is lower-cased, and a subgoal's has each
    run of punctuation as one ``_``."""
    forms: set[str] = set()
    for value in values:
        forms.add(value)
        if _is_short_typed(value):
            continue
        for form in (value.lower(), "_".join(re.findall(r"[^\W_]+", value.lower()))):
            if not _is_short_typed(form):
                forms.add(form)
    return forms


def secret_needles(stored: list[str] | None = None, *, strict: bool = False, typed: bool = True) -> Needles:
    """Every literal value to mask: the vault's (read from disk unless ``stored`` has them) and the secret settings'.

    ``strict`` raises ``SecretError`` when a stored value cannot be read, instead of leaving it out."""
    from operon.core import vault

    values = vault.stored_secret_values(strict=strict) if stored is None else stored
    known = _record_forms(default_masker().typed_values()) if typed else set()
    needles = build_needles([*values, *_env_secret_values(), *(v for v in known if not _is_short_typed(v))])
    needles.set_short(v for v in known if _is_short_typed(v))
    needles.cards = typed
    return needles


def mask_values(value: Any, secret_values: Iterable[str]) -> Any:
    """``value`` (a string, or a nested dict or list of them) with each of exactly these values masked, in every form
    ``build_needles`` knows. No vault read and no generic shape rules: for a caller that knows which values it used."""
    values = tuple(sorted({v for v in secret_values if v}))
    if not values:
        return value
    return _mask_nested(value, build_needles(values))


def _mask_nested(value: Any, needles: Needles) -> Any:
    if isinstance(value, str):
        return needles.mask(value)
    if isinstance(value, dict):
        return {k: _mask_nested(v, needles) for k, v in value.items()}
    if isinstance(value, list):
        return [_mask_nested(v, needles) for v in value]
    return value


def _as_needles(needles: Iterable[str]) -> Needles:
    return needles if isinstance(needles, Needles) else Needles(needles)


def clean_text(text: str, needles: Iterable[str]) -> str:
    """``text`` with known secret values and generic secret shapes replaced by ``[secret]``."""
    if isinstance(needles, Needles) and needles.combined is not None:
        text = needles.mask(text)  # every occurrence of every value, overlaps merged
    else:
        text = _redact(text, needles)
        for pattern in getattr(needles, "patterns", ()):
            text = pattern.sub(REDACTED, text)
    text = _AUTHZ_QUOTED.sub(lambda m: m.group(1) + REDACTED, text)
    text = _AUTHZ_LINE.sub(lambda m: m.group(1) + REDACTED, text)
    text = _AUTH_HEADER.sub(lambda m: m.group(1) + REDACTED, text)
    text = _AWS_SECRET.sub(lambda m: m.group(1) + REDACTED, text)
    text = _CURL_USER.sub(lambda m: m.group(1) + REDACTED, text)
    text = _PEM.sub(REDACTED, text)
    text = _COOKIE_HEADER.sub(lambda m: m.group(1) + REDACTED, text)
    text = _COOKIE_LINE.sub(lambda m: m.group(1) + REDACTED, text)
    text = _QUERY_SECRET.sub(lambda m: m.group(1) + REDACTED, text)
    text = _BEARER.sub(lambda m: m.group(1) + REDACTED, text)
    text = _BASIC.sub(lambda m: m.group(1) + REDACTED, text)
    text = _USERINFO.sub(lambda m: m.group(1) + REDACTED + "@", text)
    text = _JWT.sub(REDACTED, text)
    text = _KEY_SHAPES.sub(REDACTED, text)
    if not isinstance(needles, Needles):
        return mask_cards(text)
    return needles.mask_short(mask_cards(text) if needles.cards else text)


def _numeric_needles(wanted: set[str]) -> set[float]:
    numbers: set[float] = set()
    for item in wanted:
        try:
            number = float(item)
        except ValueError:
            continue
        if number == number and number not in (float("inf"), float("-inf")):
            numbers.add(number)
    return numbers


def _float_in(value: float, numbers: set[float]) -> bool:
    try:
        return value == value and float(value) in numbers
    except OverflowError:  # an integer with over 300 digits has no float form, so it equals no float needle
        return False


def _clean_json_value(
    value: object,
    needles: list[str],
    wanted: set[str],
    numbers: set[float] | None = None,
    clean: Callable[[str, Iterable[str]], str] = clean_text,
) -> object:
    """Walk parsed JSON and mask text inside string values and keys only.

    A number that equals a secret becomes the string ``[secret]`` (the type changes, the JSON
    stays valid and the value is hidden). The whole value of a key named in ``SENSITIVE_HEADERS`` (any letter case) is masked.
    """
    if isinstance(value, str):
        return clean(value, needles)
    if isinstance(value, bool) or value is None:
        return value
    if numbers is None:
        numbers = _numeric_needles(wanted)
    if isinstance(value, (int, float)):
        # 4821.0 is the secret 4821 too: compare as numbers as well as text
        same = str(value) in wanted or json.dumps(value) in wanted or _float_in(value, numbers)
        card = isinstance(value, int) and 10**12 <= value < 10**19 and _is_card(str(value))
        return REDACTED if same or card else value
    if isinstance(value, list):
        if len(value) == 2 and isinstance(value[0], str) and value[0].strip().lower() in SENSITIVE_HEADERS:
            # a header stored as a [name, value] pair
            return [clean_text(value[0], needles), REDACTED if value[1] is not None and not isinstance(value[1], bool) else value[1]]
        return [_clean_json_value(item, needles, wanted, numbers, clean) for item in value]
    if isinstance(value, dict):
        out: dict[str, object] = {}
        lowered = {str(k).lower(): k for k in value}
        name = value.get(lowered.get("name", "name"))
        # a header stored HAR-style as {"name": ..., "value": ...}, in any letter case
        har = isinstance(name, str) and name.strip().lower() in SENSITIVE_HEADERS and "value" in lowered
        for key, item in value.items():
            # A short typed value equal to a field name ("x", "id") must not rename the field.
            clean_key = key if key in getattr(needles, "short", ()) else clean_text(key, needles)
            sensitive = key.strip().lower() in SENSITIVE_HEADERS or key.strip().lower() in SENSITIVE_JSON_KEYS or (har and key.lower() == "value")
            if sensitive and item is not None and not isinstance(item, bool):
                out[clean_key] = REDACTED
            else:
                out[clean_key] = _clean_json_value(item, needles, wanted, numbers, clean)
        return out
    return value


def _clean_json_document(text: str, needles: list[str], indent: int | None) -> str | None:
    """The cleaned, re-serialized document, or None when ``text`` is not one JSON document."""
    try:
        parsed = json.loads(text)
        wanted = {n for n in needles if n}
        return json.dumps(_clean_json_value(parsed, needles, wanted), indent=indent)
    except (ValueError, OverflowError, RecursionError):  # not JSON, or too deep or too big to walk: clean it as plain text
        return None


def clean_json_text(text: str, needles: Iterable[str]) -> str:
    """Clean one JSON document knowing its serialization (KAN-103).

    Masking happens after parsing, so a numeric secret never breaks the document and a secret with
    quotes, backslashes or non-ASCII characters is found whatever way it was escaped. A text that
    does not parse gets the plain-text redaction.
    """
    needle_list = _as_needles(needles)
    indent = 2 if "\n" in text.strip() else None
    cleaned = _clean_json_document(text, needle_list, indent)
    return clean_text(text, needle_list) if cleaned is None else cleaned


def clean_jsonl_text(text: str, needles: Iterable[str]) -> str:
    """Clean a JSON Lines text one line at a time; a line that does not parse gets the plain-text redaction."""
    needle_list = _as_needles(needles)
    lines: list[str] = []
    for line in text.split("\n"):
        if not line.strip():
            lines.append(line)
            continue
        cleaned = _clean_json_document(line, needle_list, None)
        lines.append(clean_text(line, needle_list) if cleaned is None else cleaned)
    return "\n".join(lines)


class Masker:
    """The one place text is masked: ``mask(text)`` and ``mask_json(value)`` (KAN-376).

    The needles are rebuilt only when the vault or a secret setting changed, so a caller masking many lines (the run log)
    pays one cheap look at the vault folder per call instead of a read and decrypt of every secret. The vault is read
    whether or not ``OPERON_SECRETS`` is on, since values may have been stored earlier.

    The cache holds the secret values in this process's memory (as the vault reads do while they are used). A needle
    set built while a value could not be read is never cached. So while a value stays unreadable, every call re-reads the
    vault and the run log withholds every line: a permanently corrupt entry withholds the whole log until it is fixed or
    removed."""

    def __init__(self, *, typed: bool = True) -> None:
        # ``model`` masks what the model or a loop decision reads: the same, without the typed values and the card
        # number rule, which only records and views get (KAN-553).
        self._with_typed = typed
        self.model: Masker = type(self)(typed=False) if typed else self
        self._lock = threading.Lock()
        self._local = threading.local()  # set while this thread is inside needles()
        self._key: object = None
        self._needles = Needles()
        # What was typed into password and card fields in this process (KAN-553). Memory only: never written, never
        # printed. Replaced, never changed in place, so a reader needs no lock (and ``_lock`` is held while the
        # needles are built).
        self._typed: frozenset[str] = frozenset()
        self._typed_lock = threading.Lock()
        self.typed_version = 0

    def __repr__(self) -> str:
        return "<Masker>"

    def register_typed(self, value: str) -> None:
        """Mask ``value`` from now on. Nothing to add for an empty text or a ``{{secret:NAME}}`` placeholder."""
        stripped = value.strip()
        if not stripped or "{{secret:" in value or value == REDACTED:
            return
        forms = {stripped, value.strip("\r\n\t")}
        digits = stripped.replace(" ", "").replace("-", "")
        if digits.isdigit() and _is_card(digits):
            # The model may write the number elsewhere with or without its spaces.
            forms.add(digits)
            forms.add(" ".join(digits[i : i + 4] for i in range(0, len(digits), 4)))
        with self._typed_lock:
            if not forms <= self._typed:
                self._typed = self._typed | forms
                self.typed_version += 1

    def typed_values(self) -> frozenset[str]:
        return self._typed

    def forget_typed(self) -> None:
        """Drop the typed values, so one test's password does not mask the next test's text."""
        with self._typed_lock:
            self._typed = frozenset()
            self.typed_version += 1

    def needles(self, stored: list[str] | None = None, *, strict: bool = True) -> Needles:
        """The current needles. A caller that already read the vault passes ``stored``: those are used as they are
        (nothing is read or cached), so one export reads the vault once.

        An unreadable stored value raises ``SecretError`` (``strict``, the default: a caller that writes a file must
        fail closed), or with ``strict=False`` is left out of an uncached set, as the vault's own reads do.

        A call made while this thread is already reading the needles (something logged or printed from in there)
        raises ``SecretError`` whatever ``strict`` is, so the caller withholds instead of deadlocking."""
        from operon.core import vault

        if stored is not None:
            return secret_needles(stored, typed=self._with_typed)
        if getattr(self._local, "reading", False):
            raise vault.SecretError("the secrets are already being read on this thread")
        self._local.reading = True
        try:
            return self._current(strict)
        finally:
            self._local.reading = False

    def _current(self, strict: bool) -> Needles:
        from operon.core import vault

        signature = vault.signature()
        # taken before the read: a write (or a typed value registered) during it rebuilds next time
        typed_version = default_masker().typed_version if self._with_typed else None
        key = (signature, tuple(_env_secret_values()), typed_version)
        readable = all(isinstance(entry[3], str) for entry in signature)  # a file the signature could not read
        with self._lock:
            if key == self._key:
                return self._needles
            try:
                built = secret_needles(strict=True, typed=self._with_typed)
            except vault.SecretError:
                self._key = None  # never keep what was built around a gap
                if strict:
                    raise
                return secret_needles(typed=self._with_typed)
            self._needles = built
            self._key = key if readable else None  # a key made around a read error equals nothing, so it is not kept
            return built

    def mask(self, text: str) -> str:
        return clean_text(text, self.needles())

    def mask_json(self, value: object) -> object:
        from operon.core import vault

        def clean(text: str, known: Iterable[str]) -> str:  # a {{secret:NAME}} placeholder stays readable (KAN-441)
            return vault.mask_outside_placeholders(text, lambda part: clean_text(part, known))

        needles = self.needles()
        return _clean_json_value(value, needles, {n for n in needles if n}, clean=clean)


_MASKER = Masker()


def default_masker() -> Masker:
    """The shared masker (one cache for the whole process)."""
    return _MASKER


# KAN-552: an empty file a step leaves in its folder when its screen shows something private. On disk at once,
# so a crash cannot lose it.
PRIVATE_MARKER = "private_screen"
_STEP_FOLDER: contextvars.ContextVar[str | None] = contextvars.ContextVar("operon_step_folder", default=None)


@contextlib.contextmanager
def step_folder_scope(folder: str) -> Iterator[None]:
    """``folder`` is the step being run: ``mark_private_step`` marks it, also from tasks and threads started here."""
    token = _STEP_FOLDER.set(folder)
    try:
        yield
    finally:
        _STEP_FOLDER.reset(token)


# A guest machine has no step folder: it watches its own call and reports a private screen in its reply.
_PRIVATE_SEEN: contextvars.ContextVar[list[bool] | None] = contextvars.ContextVar("operon_private_seen", default=None)
# The screenshots a step's batch children left in the artifact folders, one path per line.
STEP_FRAMES = "step_frames"


@contextlib.contextmanager
def private_screen_watch() -> Iterator[list[bool]]:
    """The list is non-empty afterwards when something inside called ``mark_private_step``."""
    seen: list[bool] = []
    token = _PRIVATE_SEEN.set(seen)
    try:
        yield seen
    finally:
        _PRIVATE_SEEN.reset(token)


def note_step_frame(path: str | None) -> None:
    """Remember a batch child's screenshot, which the next child's replaces and nothing else names, so a private
    step's can be deleted. Never raises."""
    folder = _STEP_FOLDER.get()
    if folder is None or not path:
        return
    try:
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, STEP_FRAMES), "a", encoding="utf-8") as frames:
            frames.write(path + "\n")
    except OSError as exc:
        logging.getLogger(__name__).warning("could not note a step screenshot: %s", type(exc).__name__)


def mark_private_step() -> None:
    """Remember that the running step's screen is private. Never raises: it must not fail the type."""
    seen = _PRIVATE_SEEN.get()
    if seen is not None:
        seen.append(True)
    folder = _STEP_FOLDER.get()
    if folder is None:
        return
    try:
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, PRIVATE_MARKER), "w", encoding="utf-8"):
            pass
    except OSError as exc:
        logging.getLogger(__name__).warning("could not mark a private step: %s", type(exc).__name__)


def register_typed_secret(value: str) -> None:
    """``value`` was typed into a password or card field: every record masks it from now on (KAN-553), and the
    step is marked as private (KAN-552)."""
    mark_private_step()
    default_masker().register_typed(value)


def typed_needles() -> Needles:
    """The needles for the typed values alone, for rewriting records written before they were known."""
    known = _record_forms(default_masker().typed_values())
    needles = build_needles(v for v in known if not _is_short_typed(v))
    needles.set_short(v for v in known if _is_short_typed(v))
    return needles


def mask_typed(text: str, needles: Needles) -> str:
    """``text`` with only the typed values masked (no other rule)."""
    return needles.mask_short(needles.mask(text))


_ERROR_NOT_SHOWN = "The request failed. The error text is not shown."


def error_for_api(error: BaseException | str) -> str:
    """An error text as an API answer or event may show it (KAN-430): masked, and never empty, since a client
    that tests ``if error`` would take an empty one for a success."""
    return mask_for_api(str(error)) or _ERROR_NOT_SHOWN


def mask_for_api(text: str | None) -> str | None:
    """A saved text as an API view may show it (KAN-409): masked whole, ``None`` stays ``None``, and withheld
    (empty) when a stored secret cannot be read."""
    if text is None:
        return None
    from operon.core import vault

    try:
        return _MASKER.mask(text)
    except vault.SecretError:
        return ""


# What a run answer shows for a task text that cannot be shown: a stored secret could not be read, so the
# whole text is withheld. ``RunResponse.intent`` must not be empty, and this holds none of the task's text.
INTENT_WITHHELD = "(task text withheld: a stored secret could not be read)"


def intent_for_api(intent: str) -> str:
    """The task text a ``RunResponse`` may show (KAN-424): ``mask_for_api`` of the saved intent, and a fixed
    non-empty placeholder when that is empty (a stored secret could not be read). Only the answer is masked: the
    saved ``state.intent`` the model reads is unchanged."""
    return mask_for_api(intent) or INTENT_WITHHELD


def saved_text(text: str) -> str:
    """``text`` as it may be written to disk (KAN-426): masked, or ``WITHHELD`` when the secrets cannot be read."""
    from operon.core import vault

    try:
        return default_masker().mask(text)
    except (vault.SecretError, OSError):
        return WITHHELD


def saved_json(value: object, *, indent: int | None = None) -> str:
    """``value`` as a JSON file may hold it (KAN-426): masked inside its strings, so it stays valid JSON, or
    ``{"withheld": WITHHELD}`` when the secrets cannot be read."""
    from operon.core import vault

    try:
        # A round trip first: a tuple or a non-string key is walked as the JSON it will be written as.
        masked = default_masker().mask_json(json.loads(json.dumps(value)))
    except (vault.SecretError, OSError):
        masked = {"withheld": WITHHELD}
    return json.dumps(masked, indent=indent)


def loop_text(text: str) -> str:
    """Like ``saved_text`` for text the model or a loop decision reads: stored secrets and secret shapes masked, or
    ``WITHHELD``, and nothing for what was typed into a password or card field (KAN-553)."""
    from operon.core import vault

    try:
        return default_masker().model.mask(text)
    except (vault.SecretError, OSError):
        return WITHHELD


def _typed_spans(text: str) -> list[tuple[int, int]]:
    """Where ``text`` holds a typed value or a card number. A short value counts only where ``mask_short`` masks it:
    part of one would be left readable."""
    spans = [(m.start(), m.start() + end) for m in _CARD.finditer(text) if (end := _card_end(m))]
    needles = typed_needles()
    return spans + needles.spans(text) + needles.short_spans(text)


def safe_end(text: str, limit: int) -> int:
    """``limit``, moved back to the start of a typed value or card number that a cut there would leave half: no record
    of the cut text could mask a half, also one that markdown marks split (KAN-634). Nothing is rewritten."""
    limit = max(0, min(limit, len(text)))
    typed = default_masker().typed_values()
    window = text[: limit + 10 * max(map(len, typed), default=0) + 40]  # 10: a value as entities
    spans = _typed_spans(window)
    kept = [i for i, char in enumerate(window) if char not in "*_`"]
    if typed and len(kept) < len(window):  # as a view shows it, with the marks off
        kept.append(len(window))  # a span ends where the next letter starts, so its closing marks are inside it
        spans += [(kept[a], kept[b]) for a, b in _typed_spans("".join(window[i] for i in kept[:-1]))]
    for start, end in sorted(spans, reverse=True):
        if start < limit < end:
            limit = start
    return limit


def says_more_than_secrets(masked: str) -> bool:
    """Whether a masked text still holds a letter or digit besides the marks that stand for secrets."""
    return re.search(r"\w", " ".join(masked.split(REDACTED))) is not None


def mask_then_cut(text: str, limit: int) -> str:
    """``text`` cut to ``limit``: unchanged when it fits, else masked before the cut, so a secret across the
    cut leaves no fragment the masker would no longer match (``WITHHELD`` when the secrets cannot be read)."""
    if len(text) <= limit:
        return text
    masked = loop_text(text)
    return masked[: safe_end(masked, limit)]


# How much past its limit a guest sends of a text ``cut_without_fragment`` would cut there.
PLAIN_CUT_MARGIN = 100_000


class DeferredCuts:
    """The cuts a guest machine leaves to Operon (KAN-464). The guest has no stored secrets, so it cannot mask a text
    before cutting it: it puts a marker in the reply and sends the longer text and its true length here instead.
    ``token`` is new for every request, so text on the guest cannot write a marker."""

    # Not a dataclass: the eval dashboard loads this file by path, outside ``sys.modules``, where a dataclass fails.
    def __init__(self, token: str) -> None:
        self.token = token
        self.items: list[dict[str, Any]] = []


DEFERRED_CUTS: contextvars.ContextVar[DeferredCuts | None] = contextvars.ContextVar("operon_deferred_cuts", default=None)


def deferred_cut(kind: str, text: str, limit: int, total: int, send: int) -> str | None:
    """The marker to use instead of cutting ``text`` here, or None to cut it here. ``send`` characters of the text go
    to Operon. A short text that holds a marker is deferred too: filled in, it can pass the limit."""
    cuts = DEFERRED_CUTS.get()
    if cuts is None or (total <= limit and f"[cut-{cuts.token}-" not in text):
        return None
    cuts.items.append({"kind": kind, "text": text[:send], "limit": limit, "total": total})
    return f"[cut-{cuts.token}-{len(cuts.items) - 1}]"


def cut_without_fragment(text: str, limit: int) -> str:
    """Like ``mask_then_cut``, for a cut the model reads (a plan step, the task note): when the secrets cannot
    be read the text is cut as it is, never replaced by the withheld line. Every saved copy of it is withheld
    then anyway."""
    marker = deferred_cut("plain", text, limit, len(text), limit + PLAIN_CUT_MARGIN)
    if marker is not None:
        return marker
    if len(text) <= limit:
        return text
    masked = masked_for_model(text)
    return masked[: safe_end(masked, limit)]


def masked_for_model(text: str) -> str:
    """``text`` masked for a caller about to cut what the model reads: as it is, never the withheld line, when
    the secrets cannot be read."""
    masked = loop_text(text)
    return text if masked == WITHHELD else masked


def _readable_needles() -> Needles:
    """The stored secrets' needles, none when they cannot be read (``masked_for_model`` then masks nothing either)."""
    from operon.core import vault

    try:
        return default_masker().model.needles()
    except (vault.SecretError, OSError):
        return Needles()


def _entity_zeros(needles: Iterable[str]) -> int:
    """How many zeros a shortened run keeps: never fewer than the longest run in a needle, or a secret that itself
    holds a padded entity would be changed into text the masker no longer knows (Codex on #609)."""
    return max([_ENTITY_ZEROS, *(len(run) for needle in needles for run in _ZERO_RUN.findall(needle))])


def collapse_padded_entities(text: str, needles: Needles | None = None) -> str:
    """``text`` with each long run of zeros after ``&#`` or ``&#x`` shortened, a cut-off entity's too. A stored
    secret, literal or encoded, is masked the same either way. Linear time."""
    keep = _entity_zeros(_readable_needles() if needles is None else needles)
    return _PADDED_ENTITY.sub(lambda m: m.group(1) + m.group(2)[:keep], text)


def longest_secret(needles: Needles | None = None) -> int:
    """A bound on the longest match in a text ``collapse_padded_entities`` went over, 0 when there is no secret or
    they cannot be read: the longest needle, or the longest entity for each character of the longest piece that has a
    pattern for its encoded forms (no needle is shorter than its value). A cut through a window of a huge text drops at
    least this much of its end (KAN-449); of a value too long for one pattern, only the piece cut in half stays
    unmasked there."""
    if needles is None:
        needles = _readable_needles()
    longest = max(map(len, needles), default=0)
    return max(longest, min(longest, _MAX_PATTERN_VALUE) * (_entity_zeros(needles) + _ENTITY_CHARS_BESIDE_ZEROS))


def masked_head(
    text: str,
    limit: int,
    margin: int,
    *,
    total: int | None = None,
    clean: Callable[[str], str] = masked_for_model,
    needles: Needles | None = None,
) -> str:
    """The first ``limit`` characters of ``text``, masked before the cut so no stored secret is left half. Only a
    window of ``limit + margin`` characters is masked. ``total`` is the true length when ``text`` is only the start of a
    longer one. ``needles`` are the ones ``clean`` masks with, when the caller already holds them."""
    partial = total is not None and len(text) < total
    text = collapse_padded_entities(text, needles)  # so the margin can bound an encoded secret
    margin = max(margin, longest_secret(needles), max(map(len, default_masker().typed_values()), default=0))
    window = text[: limit + margin]
    masked = clean(window)
    end = limit
    if partial or len(window) < len(text):
        # A secret across the window's own end is left half, unmasked, in its last characters: never show those.
        end = min(limit, max(0, len(masked) - margin))
    return masked[: safe_end(masked, end)]
