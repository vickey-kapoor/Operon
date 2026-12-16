"""Guard for the gate scripts' shared code (KAN-345).

A static check over the source, so a copy-paste of the old gh wrapper or marker parser fails here with a message
that names the one place to use instead.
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


def _gh_calls(tree: ast.AST) -> list[int]:
    lines: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        owner = node.func.value
        if isinstance(owner, ast.Name) and owner.id == "subprocess" and node.func.attr in _SUBPROCESS_CALLS:
            if _starts_gh(node):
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
