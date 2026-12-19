"""Guard for the gate scripts' shared code (KAN-345).

A static check over the source, so a copy-paste of the old gh wrapper or marker parser fails here with a message
that names the one place to use instead.

Drift check, not a security check: it catches an honest copy-paste, not a determined one. It reads a ``gh`` argv only
when it is a literal (a list, a tuple or a string); a variable argv is not judged, because ``red_test_check.py``
legitimately runs git and pytest that way.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
_SUBPROCESS_CALLS = {"run", "Popen", "check_output", "check_call", "call", "getoutput", "getstatusoutput"}


def _trees(folder: Path, *, skip: Path | None = None) -> list[tuple[Path, ast.AST]]:
    return [
        (path, ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
        for path in sorted(folder.rglob("*.py"))
        if path != skip
    ]


def _starts_gh(node: ast.Call) -> bool:
    """Whether a subprocess call's argv (a list or tuple, or a string) names ``gh``."""
    for arg in node.args[:1]:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            return arg.value.split()[:1] == ["gh"]
        if isinstance(arg, (ast.List, ast.Tuple)) and arg.elts:
            first = arg.elts[0]
            return isinstance(first, ast.Constant) and first.value == "gh"
    return False


def _subprocess_names(tree: ast.AST) -> tuple[set[str], set[str]]:
    """``(module aliases, call names)``: ``import subprocess as sp`` and ``from subprocess import run as r``."""
    modules = {"subprocess"}
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {a.asname or a.name for a in node.names if a.name == "subprocess"}
        elif isinstance(node, ast.ImportFrom) and node.module == "subprocess":
            names |= {a.asname or a.name for a in node.names if a.name in _SUBPROCESS_CALLS}
    return modules, names


def _gh_calls(tree: ast.AST) -> list[int]:
    modules, names = _subprocess_names(tree)
    lines: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        via_module = (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id in modules
            and func.attr in _SUBPROCESS_CALLS
        )
        bare = isinstance(func, ast.Name) and func.id in names
        if (via_module or bare) and _starts_gh(node):
            lines.append(node.lineno)
    return lines


def _raw_decode_calls(tree: ast.AST) -> list[int]:
    return [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "raw_decode"
    ]


def test_only_gate_common_starts_gh_or_decodes_markers() -> None:
    home = SCRIPTS / "gate_common.py"
    assert home.exists()
    found: list[str] = []
    for path, tree in _trees(SCRIPTS, skip=home):
        found += [f"{path.name}:{n} starts gh itself" for n in _gh_calls(tree)]
        found += [f"{path.name}:{n} calls raw_decode itself" for n in _raw_decode_calls(tree)]
    assert not found, (
        "scripts/gate_common.py holds the one gh runner (run_gh, gh_text, gh_json, gh_bytes) and the one marker "
        "parser (markers, comment_markers, json_arrays); use them instead of: " + "; ".join(found)
    )


def test_the_guard_sees_a_copied_helper() -> None:
    bad = ast.parse(
        "import subprocess, json\n"
        "subprocess.run(['gh', 'api', 'x'])\n"
        "json.JSONDecoder().raw_decode('{}')\n"
        "subprocess.run(['git', 'log'])\n"
    )
    assert _gh_calls(bad) == [2]
    assert _raw_decode_calls(bad) == [3]


def test_the_guard_sees_an_imported_or_aliased_subprocess_call() -> None:
    bad = ast.parse(
        "from subprocess import run, Popen as P\n"
        "import subprocess as sp\n"
        "run(['gh', 'api', 'x'])\n"
        "P(('gh', 'pr'))\n"
        "sp.check_output('gh api y')\n"
        "run(['git', 'log'])\n"
        "run(argv)\n"
    )
    assert _gh_calls(bad) == [3, 4, 5]


# Scripts that are copied out of main and run alone, with no other file of scripts/ beside them: the verifier session
# copies post_review_check.py (docs/verifier-app.md), red-test.yml copies red_test_check.py, and the PC verifier's
# setup copies run_pc_verifier.py into the verifier user's profile (KAN-379). None may import gate_common or another
# script, or every post (or every red test, or every verifier pass) would crash before doing anything.
RUN_ALONE = ("post_review_check.py", "red_test_check.py", "run_pc_verifier.py")


def test_scripts_that_are_copied_alone_still_run_alone(tmp_path: Path) -> None:
    import subprocess
    import sys

    for name in RUN_ALONE:
        alone = tmp_path / name
        alone.write_text((SCRIPTS / name).read_text(encoding="utf-8"), encoding="utf-8")
        done = subprocess.run(
            [sys.executable, "-I", str(alone), "--help"], capture_output=True, text=True, timeout=60, cwd=tmp_path
        )
        assert done.returncode == 0, (
            f"scripts/{name} is copied out of main and run alone, so it must not import another script "
            f"(gate_common included); it failed alone:\n{done.stderr[-2000:]}"
        )
