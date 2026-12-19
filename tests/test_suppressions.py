"""KAN-367: no dead or blanket suppression comments.

A ``noqa`` for a rule CI does not run, or a ``type: ignore`` that mypy never checks or that
hides nothing, looks like a safety net and is not one. CI's lint command selects its rules on
the command line, which overrides pyproject, so these tests run the wider check themselves.
"""

from __future__ import annotations

import io
import re
import subprocess
import sys
import tokenize
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Built from pieces so this file never contains the comment form it forbids.
TYPE_IGNORE = re.compile(r"#\s*type:\s*" + "ignore")


# Pieces again, so the forbidden words never sit in a comment of this file.
NOSEC = re.compile("no" + "sec")
UNUSED_IGNORE_CODE = re.compile(r"#\s*type:\s*" + r"ignore\[[^\]]*unused-ignore")
MYPY_COMMENT = re.compile(r"#\s*" + "my" + r"py:")
# A suppression comment listing any dead-noqa rule silences the very check that finds dead ones.
NOQA_NAMING_THE_CHECK = re.compile(r"\b" + "no" + r"qa\b.*\b(?:RUF100|RUF102|PGH004)\b", re.IGNORECASE)


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _mypy_config() -> dict:
    return _pyproject()["tool"]["mypy"]


def _comments(text: str) -> list[tuple[int, str]]:
    """Real comments only (line, text); a ``#`` inside a string is not one."""
    return [
        (tok.start[0], tok.string)
        for tok in tokenize.generate_tokens(io.StringIO(text).readline)
        if tok.type == tokenize.COMMENT
    ]


def _file_level_type_ignore(text: str) -> int | None:
    """Line of a type-ignore comment that comes before any code (it silences the whole file)."""
    skip = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.ENCODING}
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.COMMENT and TYPE_IGNORE.search(tok.string):
            return tok.start[0]
        if tok.type not in skip:
            return None
    return None


RUFF_COMMAND = re.compile(r"\bruff\s+check\b")
# A command named mypy, not mypy.ini, a job key "mypy:" or a step name such as "Run mypy". A pinned
# version (mypy==1.19) or a shell operator right after it (mypy;true, mypy&&x) is still the command (KAN-387).
MYPY_COMMAND = re.compile(r"(?<![\w./-])mypy(?![\w.-]|:(?:\s|$))")
# The two forms CI runs (ci.yml); any other flag (--config-file, --exclude, --no-warn-unused-ignores)
# could switch off what test_mypy_warns_on_unused_ignores pins.
ALLOWED_MYPY_RUN = re.compile(r"(?:- )?run: uv run mypy(?: --platform (?:win32|linux))?")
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
            if not line.startswith("#") and pattern.search(line):
                found.append((path.name, line))
    return found


def test_workflow_helper_joins_continued_lines_and_reads_yaml_files(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text(
        "run: uv run ruff check src \\\n  --select E,F --ignore E501\n"
        "run: uvx bandit==1.9.4 \\\n  -r evals\n"
        "run: uvx bandit -r src -b .bandit-baseline.json > $T/bandit.json\n"
        "name: Python code (bandit)\n  bandit:\n"
        "# run bandit -r evals here\n",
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


def _mypy_runs(folder: Path | None = None) -> list[tuple[str, str]]:
    return [(n, line) for n, line in _workflow_lines(MYPY_COMMAND, folder) if not re.match(r"(?:- )?name:", line)]


def test_every_mypy_command_uses_the_pinned_config() -> None:
    lines = _mypy_runs()
    assert lines, "no workflow runs mypy any more: update this guard (KAN-367)"
    for name, line in lines:
        assert ALLOWED_MYPY_RUN.fullmatch(line), (
            f"{name}: a mypy command with extra flags can turn off the unused-ignore check;"
            f" update test_mypy_warns_on_unused_ignores (KAN-367): {line}"
        )


def test_the_mypy_command_finder_sees_flags_on_continued_lines(tmp_path: Path) -> None:
    (tmp_path / "a.yml").write_text(
        "- name: Run mypy\n  run: uv run mypy \\\n    --no-warn-unused-ignores\n"
        "  run: uv run mypy --platform win32\n  run: cat mypy.ini\n",
        encoding="utf-8",
    )
    lines = [line for _, line in _mypy_runs(tmp_path)]
    assert lines == ["run: uv run mypy --no-warn-unused-ignores", "run: uv run mypy --platform win32"]
    assert not ALLOWED_MYPY_RUN.fullmatch(lines[0])
    assert ALLOWED_MYPY_RUN.fullmatch(lines[1])


def test_the_mypy_command_finder_sees_a_pinned_version_and_shell_operators(tmp_path: Path) -> None:
    """KAN-387: ``uvx mypy==1.19`` and ``uv run mypy;true`` are mypy commands the allowed form refuses."""
    (tmp_path / "a.yml").write_text(
        "  run: uvx mypy==1.19 --no-warn-unused-ignores\n  run: uv run mypy;true\n"
        "  run: uv run mypy&&echo ok\n  run: uv run mypy\n"
        "  mypy:\n  run: rm -rf .mypy_cache mypy.ini mypy-report\n",
        encoding="utf-8",
    )
    lines = [line for _, line in _mypy_runs(tmp_path)]
    assert lines == [
        "run: uvx mypy==1.19 --no-warn-unused-ignores",
        "run: uv run mypy;true",
        "run: uv run mypy&&echo ok",
        "run: uv run mypy",
    ]
    assert [bool(ALLOWED_MYPY_RUN.fullmatch(line)) for line in lines] == [False, False, False, True]


def test_every_bandit_command_scans_src_only() -> None:
    lines = _workflow_lines(BANDIT_COMMAND)
    assert lines, "no workflow runs bandit any more: update this guard (KAN-367)"
    for name, line in lines:
        assert re.findall(r"\s-r\s+(\S+)", line) == ["src"], (
            f"{name}: bandit scans more than src: update test_no_nosec_comments (KAN-367): {line}"
        )


# CI's rules plus the dead (RUF100), unknown-code (RUF102, KAN-387) and blanket (PGH004) noqa checks.
NOQA_CHECK_RULES = "E,F,W,I,RUF100,RUF102,PGH004"


def test_no_unused_or_blanket_noqa() -> None:
    result = subprocess.run(
        [
            sys.executable, "-m", "ruff", "check", "src", "tests", "evals", "scripts",
            "--select", NOQA_CHECK_RULES, "--ignore", "E501",
            "--output-format", "concise", "--no-cache",
        ],
        cwd=ROOT, capture_output=True, encoding="utf-8", errors="replace", check=False,
    )
    assert result.returncode == 0, (
        result.stdout + result.stderr + "\nfix each finding. For RUF100, RUF102 or PGH004, delete the dead, unknown"
        " or blanket noqa: a noqa for a rule CI doesn't run hides nothing (KAN-367, KAN-387)."
        " scripts/ is linted here though CI's lint skips it"
    )


def test_the_noqa_check_refuses_an_unknown_code(tmp_path: Path) -> None:
    """KAN-387: a noqa naming a code ruff does not know (``XYZ999``, pylint's ``C0103``) hides nothing."""
    noqa = "no" + "qa"
    (tmp_path / "a.py").write_text(
        f"x = 1  # {noqa}: XYZ999\ny = 2  # {noqa}: WPS421, C0103\nz = 3\n", encoding="utf-8"
    )
    result = subprocess.run(
        [
            sys.executable, "-m", "ruff", "check", "a.py", "--isolated",
            "--select", NOQA_CHECK_RULES, "--ignore", "E501",
            "--output-format", "concise", "--no-cache",
        ],
        cwd=tmp_path, capture_output=True, encoding="utf-8", errors="replace", check=False,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert result.stdout.count("RUF102") == 2, result.stdout


def test_no_type_ignore_outside_mypy_files() -> None:
    checked = [ROOT / p for p in _mypy_config()["files"]]
    offenders = []
    for top in ("src", "tests", "evals", "scripts"):
        for path in (ROOT / top).rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            if any(path == c or c in path.parents for c in checked):
                continue
            for number, comment in _comments(path.read_text(encoding="utf-8")):
                if TYPE_IGNORE.search(comment):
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


def _offenders(files: list[Path], pattern: re.Pattern[str]) -> list[str]:
    return [
        f"{p.relative_to(ROOT).as_posix()}:{n}"
        for p in files
        for n, comment in _comments(p.read_text(encoding="utf-8"))
        if pattern.search(comment)
    ]


def test_no_noqa_names_the_dead_noqa_check() -> None:
    offenders = _offenders(_python_files(), NOQA_NAMING_THE_CHECK)
    assert not offenders, (
        "a noqa that lists RUF100 or PGH004 hides itself from the dead-noqa check; delete it (KAN-367): "
        + ", ".join(offenders)
    )


def test_no_type_ignore_lists_the_unused_ignore_code() -> None:
    """``unused-ignore`` in an ignore's code list hides the warning that finds dead ones."""
    offenders = _offenders(_python_files(), UNUSED_IGNORE_CODE)
    assert not offenders, "drop the ignore or narrow the type instead (KAN-367): " + ", ".join(offenders)


def test_no_nosec_comments() -> None:
    """Outside src bandit never looks, so a nosec hides nothing; inside src a finding is accepted
    in .bandit-baseline.json, where review sees it, and a nosec with the wrong test id hides nothing."""
    offenders = _offenders(_python_files(), NOSEC)
    assert not offenders, (
        "drop the comment; accept a real bandit finding in .bandit-baseline.json instead (KAN-367): "
        + ", ".join(offenders)
    )


def test_no_file_level_mypy_comments() -> None:
    offenders = _offenders(_python_files(), MYPY_COMMENT)
    assert not offenders, "a file-level mypy comment can turn off the unused-ignore check (KAN-367): " + ", ".join(offenders)


def test_no_file_level_type_ignore_in_mypys_files() -> None:
    checked = [ROOT / p for p in _mypy_config()["files"]]
    offenders = [
        p.relative_to(ROOT).as_posix()
        for p in _python_files()
        if any(p == c or c in p.parents for c in checked)
        and _file_level_type_ignore(p.read_text(encoding="utf-8")) is not None
    ]
    assert not offenders, "a type-ignore before any code silences the whole file (KAN-367): " + ", ".join(offenders)


def test_the_comment_readers_see_real_comments_only() -> None:
    marker = "type: " + "ignore"
    assert _comments(f'x = "# {marker}"\ny = 1  # {marker}[misc]\n') == [(2, f"# {marker}[misc]")]
    assert _file_level_type_ignore(f"# {marker}\nimport os\n") == 1
    assert _file_level_type_ignore(f"# header\n\nimport os  # {marker}\n") is None
    assert _file_level_type_ignore(f'"""doc"""\n# {marker}\n') is None
    assert _offenders_in_text(f"# {'no' + 'sec'} B101\n", NOSEC) == [1]
    assert _offenders_in_text(f's = "{"no" + "sec"}"\n', NOSEC) == []
    assert _offenders_in_text("# my" + "py: ignore-errors\n", MYPY_COMMENT) == [1]
    assert _offenders_in_text(f"x = 1  # {marker}[a, unused-ignore]\n", UNUSED_IGNORE_CODE) == [1]
    noqa = "no" + "qa"
    assert _offenders_in_text(f"x = 1  # {noqa}: N802, RUF100\n", NOQA_NAMING_THE_CHECK) == [1]
    assert _offenders_in_text(f"# ruff: {noqa}: PGH004\n", NOQA_NAMING_THE_CHECK) == [1]
    assert _offenders_in_text(f"x = 1  # {noqa}: F401\n", NOQA_NAMING_THE_CHECK) == []
    assert _offenders_in_text(f's = "# {noqa}: RUF100"\n', NOQA_NAMING_THE_CHECK) == []


def _offenders_in_text(text: str, pattern: re.Pattern[str]) -> list[int]:
    return [n for n, comment in _comments(text) if pattern.search(comment)]


def test_mypy_overrides_cannot_turn_the_ignore_checks_off() -> None:
    config = _mypy_config()
    banned = {"warn_unused_ignores", "disable_error_code", "ignore_errors"}
    assert not {"disable_error_code", "ignore_errors"} & config.keys(), "turns off checks for every file (KAN-367)"
    for override in config.get("overrides", []):
        assert not banned & override.keys(), f"a mypy override turns off an ignore check (KAN-367): {override}"
    # Any other key could narrow what mypy checks (exclude, follow_imports, ...), making ignores there dead.
    assert set(config) - {"overrides"} == {
        "python_version",
        "files",
        "ignore_missing_imports",
        "warn_unused_configs",
        "warn_unused_ignores",
        "enable_error_code",
    }, "a new [tool.mypy] key can narrow what mypy checks; review it against this guard (KAN-367)"


# mypy reads mypy.ini or .mypy.ini instead of pyproject.toml, and setup.cfg when pyproject.toml has
# no mypy section; ruff uses the config file nearest each source file. Any of them could replace
# the settings the tests above pin.
_OTHER_CONFIG_NAMES = {"mypy.ini", ".mypy.ini", "setup.cfg", "ruff.toml", ".ruff.toml", "pyproject.toml"}


def _other_config_files(tracked: list[str]) -> list[str]:
    return sorted(p for p in tracked if p.rsplit("/", 1)[-1] in _OTHER_CONFIG_NAMES and p != "pyproject.toml")


_SKIPPED_DIRS = {".git", ".venv", "node_modules", "__pycache__", ".claude"}


def _project_files(root: Path = ROOT) -> list[str]:
    """Tracked files; outside a git checkout (an exported copy), every file under root instead."""
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return sorted(
            p.relative_to(root).as_posix()
            for p in root.rglob("*")
            if p.is_file() and not _SKIPPED_DIRS & set(p.relative_to(root).parts[:-1])
        )
    return [p for p in out.stdout.decode("utf-8", "replace").split("\0") if p]


def test_the_no_git_fallback_lists_files_and_still_finds_a_nested_config(tmp_path: Path) -> None:
    """KAN-387: in an exported copy with no git, the walk still sees a nested ruff.toml and skips tool folders."""
    for name in (
        "pyproject.toml", "src/ruff.toml", "src/a.py", "mypy.ini",
        ".venv/lib/setup.cfg", "node_modules/x/pyproject.toml", ".claude/ruff.toml", "a/__pycache__/m.pyc",
    ):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("", encoding="utf-8")
    # A .git file that is not a repository makes git fail, as in an export that kept a stray .git.
    (tmp_path / ".git").write_text("gitdir: /nowhere\n", encoding="utf-8")
    files = _project_files(tmp_path)
    assert files == [".git", "mypy.ini", "pyproject.toml", "src/a.py", "src/ruff.toml"]
    assert _other_config_files(files) == ["mypy.ini", "src/ruff.toml"]


def test_the_no_git_fallback_runs_when_git_is_missing(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "ruff.toml").write_text("", encoding="utf-8")

    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", no_git)
    assert _project_files(tmp_path) == ["ruff.toml"]


def test_no_other_mypy_or_ruff_config_file() -> None:
    tracked = _project_files()
    assert tracked, "no files listed, so this check cannot see the tree (KAN-367)"
    assert _other_config_files(tracked) == [], (
        "a mypy.ini, setup.cfg, ruff.toml or nested pyproject.toml overrides the settings pinned here (KAN-367)"
    )


def test_other_config_file_finder_sees_nested_and_root_files() -> None:
    tracked = ["pyproject.toml", "src/ruff.toml", "mypy.ini", "evals/pyproject.toml", "docs/ruff.md", ".ruff.toml"]
    assert _other_config_files(tracked) == [".ruff.toml", "evals/pyproject.toml", "mypy.ini", "src/ruff.toml"]


def test_only_the_season_hashed_file_is_exempt_from_the_dead_noqa_check() -> None:
    ruff = _pyproject()["tool"]["ruff"]
    lint = ruff["lint"]
    assert lint.get("per-file-ignores") == {"evals/fixture_site.py": ["RUF100"]}, (
        "a new exemption needs a reason like the season-hash one (KAN-367)"
    )
    # Any other key could exempt files (exclude, extend-exclude, extend-per-file-ignores) or rules.
    assert set(ruff) == {"target-version", "lint"}, "a new [tool.ruff] key can hide files from the check (KAN-367)"
    assert set(lint) == {"select", "ignore", "extend-select", "per-file-ignores", "isort"}, (
        "a new [tool.ruff.lint] key can exempt files or rules from the check (KAN-367)"
    )
    assert lint["ignore"] == ["E501"], "ignoring another rule hides noqa uses of it (KAN-367)"
