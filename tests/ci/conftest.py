"""One loader for the gate scripts under ``scripts/`` (KAN-348).

Each script is executed once, under its own file name (``pr_gate``, ``backup_review`` ...), and every test file
that asks for it gets the same module object. Before this, seven files each ran their own importlib block under
clashing names, so a script that imports another (``gate_common``) could end up loaded twice.

A test that changes a module global uses ``monkeypatch`` (it is undone after the test). A test that needs a fresh,
private copy calls ``load_script(name, fresh=True)``: that copy is not registered in ``sys.modules``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
_loaded: dict[str, ModuleType] = {}


def load_script(name: str, *, fresh: bool = False) -> ModuleType:
    """The module for ``scripts/<name>.py``, loaded once. ``fresh=True`` returns a private, unregistered copy."""
    if not fresh and name in _loaded:
        return _loaded[name]
    path = SCRIPTS / f"{name}.py"
    # A script that another script imported (``gate_common``) is already in sys.modules: reuse that one.
    known = sys.modules.get(name)
    if not fresh and known is not None and getattr(known, "__file__", None) == str(path):
        _loaded[name] = known
        return known
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, path
    # The scripts import each other by file name, as they do when run as plain files (scripts/ is sys.path[0]).
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    module = importlib.util.module_from_spec(spec)
    if not fresh:
        sys.modules[name] = module
        _loaded[name] = module
    spec.loader.exec_module(module)
    return module
