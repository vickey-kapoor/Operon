"""Mask secrets in text (KAN-103): stored vault values, secret settings and common key shapes.

Shared by the cleaned run export (``operon.api.run_export``) and the HITL webhook, which leaves
the machine too. It lives in ``core`` because the agent package may not import the API.
"""

from __future__ import annotations

import html
import json
import re
import urllib.parse
from collections.abc import Iterable

from operon.core import vault
from operon.core.settings import SECRET_VARIABLES, get_settings

# Shapes of secrets that are not stored anywhere Operon can look them up.
_AUTH_HEADER = re.compile(r"""(?i)(authorization["']?\s*[:=]\s*["']?)(?:(?:bearer|basic|token)\s+)?[^\s"',;\\]+""")
_BEARER = re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]{8,}")
_USERINFO = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)[^/\s:@\"'\\]+:[^/\s@\"'\\]*@")
_KEY_SHAPES = re.compile(
    r"(?<![A-Za-z0-9])(?:AIza[0-9A-Za-z_-]{35}|sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}"
    r"|github_pat_[A-Za-z0-9_]{30,}|xox[abprs]-[A-Za-z0-9-]{10,})"
)


def _env_secret_values() -> list[str]:
    """The values of the settings in ``SECRET_VARIABLES`` (read through the settings object)."""
    settings = get_settings()
    values: list[str] = []
    for field_name, env_name in type(settings).env_names().items():
        if env_name not in SECRET_VARIABLES:
            continue
        value = getattr(settings, field_name)
        items = value if isinstance(value, (tuple, list)) else (value,)
        values.extend(str(item) for item in items if item)
    return values


def secret_needles() -> list[str]:
    """Every literal value to mask, each also JSON-escaped, URL-encoded (percent and plus forms) and HTML-escaped."""
    needles: set[str] = set()
    for value in [*vault.stored_secret_values(), *_env_secret_values()]:
        forms = (
            value,
            json.dumps(value)[1:-1],
            urllib.parse.quote(value, safe=""),
            urllib.parse.quote_plus(value),
            html.escape(value),
            html.escape(value).replace("&#x27;", "&#39;"),  # the other common HTML form of an apostrophe
            repr(value)[1:-1],  # a Python repr(); a value with both quote kinds escapes one of them
        )
        needles.update(form for form in forms if form)
    return sorted(needles, key=len, reverse=True)


def clean_text(text: str, needles: Iterable[str]) -> str:
    """``text`` with known secret values and generic secret shapes replaced by ``[secret]``."""
    text = vault.redact(text, needles)
    text = _AUTH_HEADER.sub(lambda m: m.group(1) + vault.REDACTED, text)
    text = _BEARER.sub(lambda m: m.group(1) + vault.REDACTED, text)
    text = _USERINFO.sub(lambda m: m.group(1) + vault.REDACTED + "@", text)
    return _KEY_SHAPES.sub(vault.REDACTED, text)


_AUTH_KEY = re.compile(r"(?i)^authorization$")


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


def _clean_json_value(value: object, needles: list[str], wanted: set[str], numbers: set[float] | None = None) -> object:
    """Walk parsed JSON and mask text inside string values and keys only.

    A number that equals a secret becomes the string ``[secret]`` (the type changes, the JSON
    stays valid and the value is hidden). The value of an ``authorization`` key is masked whole.
    """
    if isinstance(value, str):
        return clean_text(value, needles)
    if isinstance(value, bool) or value is None:
        return value
    if numbers is None:
        numbers = _numeric_needles(wanted)
    if isinstance(value, (int, float)):
        # 4821.0 is the secret 4821 too: compare as numbers as well as text
        same = str(value) in wanted or json.dumps(value) in wanted or (value == value and float(value) in numbers)
        return vault.REDACTED if same else value
    if isinstance(value, list):
        return [_clean_json_value(item, needles, wanted, numbers) for item in value]
    if isinstance(value, dict):
        out: dict[str, object] = {}
        for key, item in value.items():
            clean_key = clean_text(key, needles)
            if _AUTH_KEY.match(key) and isinstance(item, (str, int, float)) and not isinstance(item, bool):
                out[clean_key] = vault.REDACTED
            else:
                out[clean_key] = _clean_json_value(item, needles, wanted, numbers)
        return out
    return value


def _clean_json_document(text: str, needles: list[str], indent: int | None) -> str | None:
    """The cleaned, re-serialized document, or None when ``text`` is not one JSON document."""
    try:
        parsed = json.loads(text)
    except ValueError:
        return None
    wanted = {n for n in needles if n}
    return json.dumps(_clean_json_value(parsed, needles, wanted), indent=indent)


def clean_json_text(text: str, needles: Iterable[str]) -> str:
    """Clean one JSON document knowing its serialization (KAN-103).

    Masking happens after parsing, so a numeric secret never breaks the document and a secret with
    quotes, backslashes or non-ASCII characters is found whatever way it was escaped. A text that
    does not parse gets the plain-text redaction.
    """
    needle_list = list(needles)
    indent = 2 if "\n" in text.strip() else None
    cleaned = _clean_json_document(text, needle_list, indent)
    return clean_text(text, needle_list) if cleaned is None else cleaned


def clean_jsonl_text(text: str, needles: Iterable[str]) -> str:
    """Clean a JSON Lines text one line at a time; a line that does not parse gets the plain-text redaction."""
    needle_list = list(needles)
    lines: list[str] = []
    for line in text.split("\n"):
        if not line.strip():
            lines.append(line)
            continue
        cleaned = _clean_json_document(line, needle_list, None)
        lines.append(clean_text(line, needle_list) if cleaned is None else cleaned)
    return "\n".join(lines)
