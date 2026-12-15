"""KAN-336: the rule that an agent quotes Vickey's "merge" on the PR before merging a needs-vickey PR by hand.

A drift check: the rule text must stay in each place an agent reads about merging. Offline.
"""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RULE = 'post a one-line comment on the PR quoting Vickey\'s "merge" for that PR (its number, where and when she said it)'
FILES = (
    "CLAUDE.md",
    "docs/CLAUDE-CODE-REFERENCE.md",
    "docs/local-playbook.md",
    ".claude/skills/pipeline/SKILL.md",
)


@pytest.mark.parametrize("name", FILES)
def test_the_merge_word_rule_is_stated(name: str) -> None:
    assert RULE in (ROOT / name).read_text(encoding="utf-8"), name
