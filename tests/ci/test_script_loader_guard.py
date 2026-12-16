"""Guard for the shared script loader (KAN-348)."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "tests"
LOADER_HOME = TESTS / "ci" / "conftest.py"


def _trees() -> list[tuple[Path, ast.AST]]:
    return [
        (path, ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
        for path in sorted(TESTS.rglob("*.py"))
        if path != LOADER_HOME
    ]


def _loader_calls(tree: ast.AST) -> list[int]:
    return [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Attribute) and node.func.attr == "spec_from_file_location")
            or (isinstance(node.func, ast.Name) and node.func.id == "spec_from_file_location")
        )
    ]


def test_scripts_are_loaded_only_through_the_shared_loader() -> None:
    # tests/ci/conftest.py is the one legitimate caller: it is the shared loader. Nothing else loads a file by path.
    found = [f"{p.relative_to(ROOT)}:{n}" for p, t in _trees() for n in _loader_calls(t)]
    assert not found, (
        "load scripts with `from tests.ci.conftest import load_script` (tests/ci/conftest.py), not "
        "importlib.util.spec_from_file_location: " + ", ".join(found)
    )


def test_the_loader_returns_one_module_per_script() -> None:
    from tests.ci.conftest import load_script

    first = load_script("pr_gate")
    assert load_script("pr_gate") is first
    private = load_script("pr_gate", fresh=True)
    assert private is not first
    assert load_script("pr_gate") is first
