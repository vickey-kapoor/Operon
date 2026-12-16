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


# Every way a test could load a script file by path instead of through the shared loader.
LOADER_NAMES = frozenset({"spec_from_file_location", "run_path", "SourceFileLoader", "SourcelessFileLoader", "ExtensionFileLoader"})


def _loader_calls(tree: ast.AST) -> list[int]:
    """Lines that call or build a by-path loader: ``spec_from_file_location``, ``runpy.run_path`` and the file loaders
    (``SourceFileLoader`` ... also reached as ``importlib.machinery.X``)."""
    found: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else None
            if name in LOADER_NAMES:
                found.append(node.lineno)
        elif isinstance(node, ast.ImportFrom) and any(alias.name in LOADER_NAMES for alias in node.names):
            found.append(node.lineno)  # `from runpy import run_path` then an aliased call is still caught here
    return found


def test_every_by_path_loader_is_caught() -> None:
    sources = [
        "import importlib.util\nimportlib.util.spec_from_file_location('m', 'p')",
        "from importlib.util import spec_from_file_location\nspec_from_file_location('m', 'p')",
        "import runpy\nrunpy.run_path('p')",
        "from runpy import run_path\nrun_path('p')",
        "from importlib.machinery import SourceFileLoader\nSourceFileLoader('m', 'p').load_module()",
        "import importlib.machinery\nimportlib.machinery.SourceFileLoader('m', 'p')",
        "import importlib.machinery as im\nim.SourcelessFileLoader('m', 'p')",
    ]
    for source in sources:
        assert _loader_calls(ast.parse(source)), source
    assert not _loader_calls(ast.parse("import importlib\nimportlib.import_module('x')"))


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
