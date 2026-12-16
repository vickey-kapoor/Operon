"""KAN-242: the look-alike reviewer exists, has no edit tools, and the pipeline names it."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AGENT = ROOT / ".claude" / "agents" / "lookalike.md"
SKILL = ROOT / ".claude" / "skills" / "pipeline" / "SKILL.md"


def _frontmatter() -> dict[str, str]:
    text = AGENT.read_text(encoding="utf-8")
    match = re.match(r"---\n(.*?)\n---\n", text, re.S)
    assert match, "lookalike.md needs frontmatter"
    return dict(line.split(":", 1) for line in match.group(1).splitlines())


def test_lookalike_agent_has_the_search_tools_and_no_edit_tools() -> None:
    assert AGENT.is_file()
    fm = _frontmatter()
    assert fm["name"].strip() == "lookalike"
    tools = {t.strip() for t in fm["tools"].split(",")}
    assert tools == {"Read", "Grep", "Glob", "Bash"}


def test_pipeline_skill_runs_the_lookalike_agent() -> None:
    """Drift check: only looks for the agent's name and the PR-body label in the skill text."""
    text = SKILL.read_text(encoding="utf-8")
    assert "`lookalike`" in text
    assert "Look-alike:" in text
