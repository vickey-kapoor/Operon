"""Mask secrets in text (KAN-103): stored vault values, secret settings and common key shapes.

Shared by the cleaned run export (``operon.api.run_export``) and the HITL webhook, which leaves
the machine too. It lives in ``core`` because the agent package may not import the API.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable

from operon.core import vault
from operon.core.settings import SECRET_VARIABLES, get_settings

# Shapes of secrets that are not stored anywhere Operon can look them up.
_AUTH_HEADER = re.compile(r"""(?i)(authorization["']?\s*[:=]\s*["']?)(?:(?:bearer|basic|token)\s+)?[^\s"',;\\]+""")
_BEARER = re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]{8,}")
_USERINFO = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)[^/\s:@\"'\\]+:[^/\s@\"'\\]*@")
_KEY_SHAPES = re.compile(
    r"AIza[0-9A-Za-z_-]{35}|sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|xox[abprs]-[A-Za-z0-9-]{10,}"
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
    """Every literal value to mask, each also in its JSON-escaped form."""
    needles: set[str] = set()
    for value in [*vault.stored_secret_values(), *_env_secret_values()]:
        needles.add(value)
        escaped = json.dumps(value)[1:-1]
        if escaped != value:
            needles.add(escaped)
    return sorted(needles, key=len, reverse=True)


def clean_text(text: str, needles: Iterable[str]) -> str:
    """``text`` with known secret values and generic secret shapes replaced by ``[secret]``."""
    text = vault.redact(text, needles)
    text = _AUTH_HEADER.sub(lambda m: m.group(1) + vault.REDACTED, text)
    text = _BEARER.sub(lambda m: m.group(1) + vault.REDACTED, text)
    text = _USERINFO.sub(lambda m: m.group(1) + vault.REDACTED + "@", text)
    return _KEY_SHAPES.sub(vault.REDACTED, text)
