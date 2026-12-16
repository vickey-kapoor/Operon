"""Every model-adapter format says the navigate action takes an http or https URL (KAN-357).

The Claude navigate tool (src/operon/clients/anthropic_computer_use.py) is not covered here; its
wording is KAN-359.
"""

from __future__ import annotations

import re

from operon.agent.backends.model_adapter import openai_native
from operon.agent.backends.model_adapter.formats import neutral_tools, opencua, ui_tars


def _says_http_or_https(text: str) -> bool:
    return bool(re.search(r"\bhttp\b", text, re.IGNORECASE) and re.search(r"\bhttps\b", text, re.IGNORECASE))


def test_neutral_tools_navigate_names_http_and_https() -> None:
    (tool,) = [t for t in neutral_tools.neutral_tools("browser") if t["function"]["name"] == "navigate"]
    assert _says_http_or_https(tool["function"]["description"])


def test_openai_navigate_names_http_and_https() -> None:
    (tool,) = [t for t in openai_native._custom_tools("browser") if t["name"] == "navigate"]
    assert _says_http_or_https(tool["description"])


def test_ui_tars_navigate_names_http_and_https() -> None:
    assert _says_http_or_https(ui_tars._EXTRA["browser"])


def test_opencua_navigate_names_http_and_https() -> None:
    assert _says_http_or_https(opencua._EXTRA["browser"])
