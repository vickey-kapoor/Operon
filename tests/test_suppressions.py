"""KAN-367: no dead or blanket suppression comments.

A ``noqa`` for a rule CI does not run, or a ``type: ignore`` that mypy never checks or that
hides nothing, looks like a safety net and is not one. CI's lint command selects its rules on
the command line, which overrides pyproject, so these tests run the wider check themselves.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Built from pieces so this file never contains the comment form it forbids.
TYPE_IGNORE = re.compile(r"#\s*type:\s*" + "ignore")


def _mypy_config() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["mypy"]


RUFF_COMMAND = re.compile(r"\bruff\s+check\b")
# A command named bandit, not the file names .bandit-baseline.json or bandit.json.
BANDIT_COMMAND = re.compile(r"(?<![\w./-])bandit(?:==\S+)?(?=\s|$)")


def _logical_lines(text: str) -> list[str]:
    """Join lines that end in a backslash with the next one, as the shell does."""
    joined: list[str] = []
    pending = ""
    for raw in text.splitlines():
        line = raw.strip()
        if line.endswith("\\"):
            pending += line[:-1].rstrip() + " "
            continue
        joined.append(pending + line)
        pending = ""
    if pending:
        joined.append(pending.strip())
    return joined


def _workflow_lines(pattern: re.Pattern[str], folder: Path | None = None) -> list[tuple[str, str]]:
    folder = folder or ROOT / ".github" / "workflows"
    found = []
    for path in sorted([*folder.glob("*.yml"), *folder.glob("*.yaml")]):
        for line in _logical_lines(path.read_text(encoding="utf-8")):
            if pattern.search(line):
                found.append((path.name, line))
    return found


def test_workflow_helper_joins_continued_lines_and_reads_yaml_files(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text(
        "run: uv run ruff check src \\\n  --select E,F --ignore E501\n"
        "run: uvx bandit==1.9.4 \\\n  -r evals\n"
        "run: uvx bandit -r src -b .bandit-baseline.json > $T/bandit.json\n"
        "name: Python code (bandit)\n  bandit:\n",
        encoding="utf-8",
    )
    ruff = _workflow_lines(RUFF_COMMAND, tmp_path)
    assert ruff == [("a.yaml", "run: uv run ruff check src --select E,F --ignore E501")]
    bandit = _workflow_lines(BANDIT_COMMAND, tmp_path)
    assert [line for _, line in bandit] == [
        "run: uvx bandit==1.9.4 -r evals",
        "run: uvx bandit -r src -b .bandit-baseline.json > $T/bandit.json",
    ]
    assert re.findall(r"\s-r\s+(\S+)", bandit[0][1]) == ["evals"]  # the scope check would fire on it


def test_the_bandit_pattern_matches_exactly_the_two_security_commands() -> None:
    lines = _workflow_lines(BANDIT_COMMAND)
    assert [n for n, _ in lines] == ["security.yml", "security.yml"]


def test_ci_lint_selection_is_the_one_this_guard_extends() -> None:
    lines = _workflow_lines(RUFF_COMMAND)
    assert lines, "no workflow runs ruff check any more: update this guard (KAN-367)"
    for name, line in lines:
        assert "--select E,F,W,I --ignore E501" in line, (
            f"{name}: a ruff command with another selection: update test_no_unused_or_blanket_noqa (KAN-367): {line}"
        )


def test_every_bandit_command_scans_src_only() -> None:
    lines = _workflow_lines(BANDIT_COMMAND)
    assert lines, "no workflow runs bandit any more: update this guard (KAN-367)"
    for name, line in lines:
        assert re.findall(r"\s-r\s+(\S+)", line) == ["src"], (
            f"{name}: bandit scans more than src: update test_no_nosec_where_bandit_does_not_look (KAN-367): {line}"
        )


def test_no_unused_or_blanket_noqa() -> None:
    result = subprocess.run(
        [
            sys.executable, "-m", "ruff", "check", "src", "tests", "evals", "scripts",
            "--select", "E,F,W,I,RUF100,PGH004", "--ignore", "E501",
            "--output-format", "concise", "--no-cache",
        ],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, (
        result.stdout + result.stderr + "\ndelete the noqa: a noqa for a rule CI doesn't run hides nothing (KAN-367)"
    )


def test_no_type_ignore_outside_mypy_files() -> None:
    checked = [ROOT / p for p in _mypy_config()["files"]]
    offenders = []
    for top in ("src", "tests", "evals", "scripts"):
        for path in (ROOT / top).rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            if any(path == c or c in path.parents for c in checked):
                continue
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if TYPE_IGNORE.search(line):
                    offenders.append(f"{path.relative_to(ROOT).as_posix()}:{number}")
    assert not offenders, (
        "mypy does not check these files, so the comment hides nothing; delete it (KAN-367): " + ", ".join(offenders)
    )


def test_mypy_warns_on_unused_ignores() -> None:
    config = _mypy_config()
    assert config.get("warn_unused_ignores") is True
    assert "ignore-without-code" in config.get("enable_error_code", [])


def _python_files() -> list[Path]:
    return [
        p
        for top in ("src", "tests", "evals", "scripts")
        for p in (ROOT / top).rglob("*.py")
        if "__pycache__" not in p.parts
    ]


def test_no_type_ignore_lists_the_unused_ignore_code() -> None:
    """``unused-ignore`` in an ignore's code list hides the warning that finds dead ones."""
    pattern = re.compile(r"#\s*type:\s*" + r"ignore\[[^\]]*unused-ignore")
    offenders = [
        f"{p.relative_to(ROOT).as_posix()}:{n}"
        for p in _python_files()
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
        if pattern.search(line)
    ]
    assert not offenders, "drop the ignore or narrow the type instead (KAN-367): " + ", ".join(offenders)


def test_no_nosec_where_bandit_does_not_look() -> None:
    pattern = re.compile(r"#.*" + "no" + "sec")
    offenders = [
        f"{p.relative_to(ROOT).as_posix()}:{n}"
        for p in _python_files()
        if "src" not in p.relative_to(ROOT).parts[:1]
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
        if pattern.search(line)
    ]
    assert not offenders, "bandit scans only src, so this comment hides nothing (KAN-367): " + ", ".join(offenders)


def test_only_the_season_hashed_file_is_exempt_from_the_dead_noqa_check() -> None:
    ruff = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["ruff"]["lint"]
    assert ruff.get("per-file-ignores") == {"evals/fixture_site.py": ["RUF100"]}, (
        "a new exemption needs a reason like the season-hash one (KAN-367)"
    )
