"""CLAUDE.md is sent to the model in every session and every subagent, so its size is a running cost. Offline."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAX_ROOT_BYTES = 20_000
MAX_FOLDER_BYTES = 12_000
_IMPORT = re.compile(r"(?<![\w`/.])@[\w./~-]+\.md\b")


def _too_big(name: str, size: int) -> bool:
    return size > (MAX_ROOT_BYTES if name == "CLAUDE.md" else MAX_FOLDER_BYTES)


def _claude_files() -> dict[str, Path]:
    skip = {"node_modules", ".venv", ".git", "worktrees"}
    found = [p for p in ROOT.rglob("CLAUDE.md") if not skip & set(p.relative_to(ROOT).parts)]
    return {p.relative_to(ROOT).as_posix(): p for p in found}


def test_claude_md_files_stay_small_and_import_nothing() -> None:
    files = _claude_files()
    assert "CLAUDE.md" in files and "evals/CLAUDE.md" in files
    for name, path in files.items():
        assert not _too_big(name, len(path.read_bytes())), f"{name} is too long: move detail to docs/ or docs/lessons/"
        assert not _IMPORT.search(path.read_text(encoding="utf-8")), f"{name} imports a file, which loads it every time"


def test_claude_md_files_keep_lf_line_endings_on_windows() -> None:
    # The sizes above are bytes on disk, and a CRLF checkout adds one byte a line (#795).
    command = ["git", "check-attr", "eol", "--", *_claude_files()]
    lines = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    assert lines and all(line.endswith(": eol: lf") for line in lines), lines


def test_the_size_check_can_fail() -> None:
    assert _too_big("CLAUDE.md", MAX_ROOT_BYTES + 1) and _too_big("evals/CLAUDE.md", MAX_FOLDER_BYTES + 1)
    assert _IMPORT.search("text\n\n@docs/local-playbook.md\n") and _IMPORT.search("read @docs/local-playbook.md first")
    assert not _IMPORT.search("see `docs/local-playbook.md` and @codex review")


def test_claude_md_keeps_the_rules_that_must_always_load() -> None:
    text = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    assert "No paid run without Vickey's explicit OK" in text and "`auto-work-paused`" in text


def test_every_file_claude_md_points_to_exists() -> None:
    text = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    named = set(re.findall(r"`(docs/[\w./-]+\.md)`", text))
    assert "docs/merging.md" in named and "docs/lessons/agent.md" in named
    for name in named:
        assert (ROOT / name).is_file(), name
