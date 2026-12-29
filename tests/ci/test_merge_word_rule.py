"""KAN-336: what an agent does right before it merges a needs-vickey PR by hand.

Since 2026-12-21 (Vickey: "needs-vickey can be merged too without me") the comment quotes her standing OK, not a "merge"
for that one PR. A drift check: the rule text must stay in each place an agent reads about merging. Offline.
"""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RULE = (
    "post a one-line comment on the PR that quotes Vickey's standing OK "
    '("needs-vickey can be merged too without me", 2026-12-21) '
    "and links the verifier PASS, the Fable PASS and the green run for that head"
)
OLD_RULES = (
    "quoting Vickey's \"merge\" for that PR",
    "still waits for Vickey's own merge",
    "Vickey decides needs-vickey PRs",
)
FILES = (
    "docs/merging.md",
    "docs/CLAUDE-CODE-REFERENCE.md",
    "docs/local-playbook.md",
    ".claude/skills/pipeline/SKILL.md",
)


@pytest.mark.parametrize("name", FILES)
def test_the_merge_word_rule_is_stated(name: str) -> None:
    text = (ROOT / name).read_text(encoding="utf-8")
    assert RULE in text, name
    for old in OLD_RULES:
        assert old not in text, f"{name}: {old}"
