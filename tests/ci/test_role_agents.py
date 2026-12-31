"""KAN-653: each agent has a first name.

Drift check: it only reads the agent files' frontmatter.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

AGENTS = Path(__file__).resolve().parents[2] / ".claude" / "agents"

AGENT_NAMES = {"scanner": "Finn", "coder": "Cody", "lookalike": "Mira", "verifier": "Vera", "reviewer": "Rhea"}


def _frontmatter(name: str) -> dict[str, str]:
    text = (AGENTS / f"{name}.md").read_text(encoding="utf-8")
    match = re.match(r"---\n(.*?)\n---\n", text, re.S)
    assert match, f"{name}.md needs frontmatter"
    fm = dict(line.split(":", 1) for line in match.group(1).splitlines())
    return {k: v.strip() for k, v in fm.items()}


@pytest.mark.parametrize("name", AGENT_NAMES)
def test_agent_carries_its_first_name(name: str) -> None:
    fm = _frontmatter(name)
    assert fm["name"] == name
    assert fm["description"].startswith(f"{AGENT_NAMES[name]}, ")
