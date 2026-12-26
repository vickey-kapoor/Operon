"""CLAUDE.md is sent to the model in every session and every subagent, so its size is a running cost. Offline."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAX_ROOT_BYTES = 20_000
MAX_FOLDER_BYTES = 12_000
_IMPORT = re.compile(r"^\s*(?:[-*] )?@[\w./~-]+\.md\b", re.MULTILINE)


def _too_big(name: str, size: int) -> bool:
    return size > (MAX_ROOT_BYTES if name == "CLAUDE.md" else MAX_FOLDER_BYTES)


def _claude_files() -> dict[str, Path]:
    folders = [ROOT, *(ROOT / d for d in ("src", "scripts", "evals", "tests", "docs", ".github", "infra", "dashboard"))]
    found = [ROOT / "CLAUDE.md"]
    for folder in folders[1:]:
        found += [p for p in folder.rglob("CLAUDE.md") if "node_modules" not in p.parts]
    return {p.relative_to(ROOT).as_posix(): p for p in found}


def test_claude_md_files_stay_small_and_import_nothing() -> None:
    files = _claude_files()
    assert "CLAUDE.md" in files and "evals/CLAUDE.md" in files
    for name, path in files.items():
        assert not _too_big(name, len(path.read_bytes())), f"{name} is too long: move detail to docs/ or docs/lessons/"
        assert not _IMPORT.search(path.read_text(encoding="utf-8")), f"{name} imports a file, which loads it every time"


def test_the_size_check_can_fail() -> None:
    assert _too_big("CLAUDE.md", MAX_ROOT_BYTES + 1) and _too_big("evals/CLAUDE.md", MAX_FOLDER_BYTES + 1)
    assert _IMPORT.search("text\n\n@docs/local-playbook.md\n")
    assert not _IMPORT.search("see `docs/local-playbook.md` and @codex review")


def test_every_file_claude_md_points_to_exists() -> None:
    text = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    named = set(re.findall(r"`(docs/[\w./-]+\.md)`", text))
    assert "docs/merging.md" in named and "docs/lessons/agent.md" in named
    for name in named:
        assert (ROOT / name).is_file(), name


def test_the_shared_settings_compact_long_sessions() -> None:
    settings = json.loads((ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))
    assert 100_000 <= settings["autoCompactWindow"] <= 300_000
