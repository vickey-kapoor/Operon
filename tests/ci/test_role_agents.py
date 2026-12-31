"""KAN-653: a named helper for each role.

Drift check: it only reads the agent files' frontmatter and looks for a few words in their text.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

AGENTS = Path(__file__).resolve().parents[2] / ".claude" / "agents"

NEW = {
    "triage": ("Tara", {"Read", "Grep", "Glob", "Bash"}),
    "researcher": ("Ravi", {"Read", "Grep", "Glob", "WebSearch", "WebFetch"}),
    "specwriter": ("Sofia", {"Read", "Grep", "Glob", "Bash"}),
    "performance": ("Penny", {"Read", "Grep", "Glob", "Bash"}),
    "lander": ("Lana", {"Read", "Grep", "Glob", "Bash"}),
}
OLD = {"scanner": "Finn", "coder": "Cody", "lookalike": "Mira", "verifier": "Vera", "reviewer": "Rhea"}


def _read(name: str) -> tuple[dict[str, str], str]:
    text = (AGENTS / f"{name}.md").read_text(encoding="utf-8")
    match = re.match(r"---\n(.*?)\n---\n", text, re.S)
    assert match, f"{name}.md needs frontmatter"
    fm = dict(line.split(":", 1) for line in match.group(1).splitlines())
    return {k: v.strip() for k, v in fm.items()}, text[match.end() :]


@pytest.mark.parametrize("name", NEW)
def test_new_helper_has_its_name_and_tools(name: str) -> None:
    first, expected = NEW[name]
    fm, _ = _read(name)
    assert fm["name"] == name
    assert fm["description"].startswith(f"{first}, ")
    tools = {t.strip() for t in fm["tools"].split(",")}
    assert tools == expected
    assert not tools & {"Edit", "Write", "NotebookEdit"}


@pytest.mark.parametrize(
    ("name", "model", "omits"),
    [
        ("triage", "haiku", "true"),
        ("researcher", "sonnet", "true"),
        ("performance", "sonnet", "true"),
        ("specwriter", "opus", None),
        ("lander", "sonnet", None),
    ],
)
def test_new_helper_has_its_cost_settings(name: str, model: str, omits: str | None) -> None:
    fm, _ = _read(name)
    assert fm["model"] == model
    assert fm.get("omitClaudeMd") == omits


def test_lander_never_merges() -> None:
    assert "You never merge" in _read("lander")[1]


def test_performance_never_starts_a_paid_run() -> None:
    assert "You never start a paid run" in _read("performance")[1]


@pytest.mark.parametrize("name", OLD)
def test_old_agent_carries_its_first_name(name: str) -> None:
    fm, _ = _read(name)
    assert fm["name"] == name
    assert fm["description"].startswith(f"{OLD[name]}, ")
