"""Which of the OSWorld 2.1 "offline" tasks can we run at first? A free check, no model call (KAN-497).

The task files are gated on Hugging Face and secret (publishing them would leak the benchmark), while this
repo and its Actions logs are public. So everything printed here is a task number, a count or one of the
fixed reason words below: never task text, code, dataset file names, exception messages or tracebacks.
The files are read into memory, checked against the released hashes and read with `ast` only; nothing from
a task or from the OSWorld checkout is imported or run.

A task is left out for now when it needs something we do not have yet (REASONS), or when a static read
cannot be sure (`unclear`, also counted by why: UNCLEAR). Which OSWorld functions reach a model, a website, GitLab or Moodle is worked
out from the checkout's own code, not listed by hand, and so is which of its helpers pick what to run from a
name they are given (`Index.open`). A call to one of those, a setup step, or a port of the machine must be
readable from the task file itself, or the task is `unclear`.

The written pick rule, fixed before anyone read a task so nobody chooses easy ones: of the tasks that can
run, sort the numbers by sha256("osworld-v2.1:<number>") in hex (number as in the offline list, e.g. "007")
and take the first five.

    HF_TOKEN=... python -m evals.osworld_v2_tasks --osworld-repo DIR
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import http.client
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

from evals.osworld_free import CONTAINER_PORTS  # the ports the Docker desktop forwards

RELEASE = "osworld-v2.1"
CODE_COMMIT = "3d778a3c9a34a079316f70df023b166700445792"
TASKS_REPO = "xlangai/osworld_v2_tasks"
TASKS_COMMIT = "0a1aadad95aa79b00b3783e717d865089ab06e26"
ASSETS_REPO = "xlangai/osworld_v2_assets_gated"
ASSETS_COMMIT = "384b3834faba5700a7b589e6cc181490c9808949"
HASHES_SHA256 = "c54d428329be5ca72742a6becd49ee83cf739df5dea429bba182e1f3f21badfb"
FIRST_TASKS = 5

HUB = "https://huggingface.co"
TIMEOUT_S = 30
TRIES = 4
MAX_TREE_PAGES = 100
MAX_PAGE_BYTES = 20_000_000

REASONS = ("website", "gitlab", "moodle", "ai_model", "windows", "phases", "machine", "ports", "unclear")
# Why a task is `unclear`, one word group per kind of thing a static read cannot follow.
UNCLEAR = (
    "syntax", "empty", "dynamic code", "dynamic getattr", "environment read", "unknown import", "unknown name",
    "passes a module", "unusual setting", "unknown metric", "unknown setup step", "unknown port",
)

_CONTROLLERS = "desktop_env.controllers."
_EVALUATORS = "desktop_env.evaluators."
# Modules that are themselves the thing we lack; every name in them counts.
_SEED_MODULES = {
    _CONTROLLERS + "website": "website",
    _EVALUATORS + "getters.state": "website",  # reads a hosted website's /api/state
    _CONTROLLERS + "gitlab": "gitlab",
    "gitlab": "gitlab",
    _CONTROLLERS + "moodle": "moodle",
    _EVALUATORS + "model_client": "ai_model",
    _EVALUATORS + "backends": "ai_model",
    "desktop_env.user_simulator": "ai_model",
    **{
        name: "ai_model"
        for name in (
            "openai", "anthropic", "google.genai", "google.generativeai", "litellm", "dashscope", "zhipuai",
            "groq", "together", "cohere", "mistralai", "mm_agents",
        )
    },
}
_SEED_STRINGS = (
    ("hku.icu", "website"),
    ("WEBSITE_HOST_SUFFIX", "website"),
    ("api.openai.com", "ai_model"),
    ("api.anthropic.com", "ai_model"),
    ("generativelanguage.googleapis", "ai_model"),
)
_OURS = ("desktop_env", "evaluation_examples")
_METHOD_CLASSES = ("SetupController", "DesktopEnv")  # one method reaching a website must not taint the class
_ENV_ALLOWED = {"OSWORLD_FILE_BASE_URL", "HOME", "TMPDIR"}
_INSTANCE_TYPES = (None, "t3.medium", "t3.large")
_MACHINE_ATTRS = ("platform", "image", "instance_type", "volume_size", "user_simulator")
_PORT_RE = re.compile(r":(3000|8000)(?!\d)")

# The parameters of a checkout helper whose value picks which function runs.
_METRIC_PARAMS = ("metric_name", "metric_names")
_SPEC_PARAMS = ("result_spec", "result_specs", "expected_spec", "expected_specs", "spec")
_PORT_ATTRS = ("server_port", "chromium_port", "vnc_port", "vlc_port")  # the desktop's own, all forwarded
_MUTATORS = ("append", "extend", "insert", "update", "pop", "remove", "clear", "setdefault", "reverse", "sort")
# An address that stands for the machine (the checkout swaps 0.0.0.0 for it), written in one string.
_ADDRESS_PORT_RE = re.compile(r"(?:(?<![\d.])0\.0\.0\.0|\{vm_ip\}):(\d+)")
_ADDRESS_NO_PORT_RE = re.compile(r"://(?:0\.0\.0\.0|\{vm_ip\})(?![:\d.])")

Key = tuple[str, str]  # (module, "name" or "Class.method")


class Stopped(Exception):
    """A failure whose message is made only of our own words and numbers, so it may be printed."""


# --- the checkout: what reaches a model or a hosted service -------------------------------------------


def _seed(module: str) -> set[str]:
    parts = module.split(".")
    return {_SEED_MODULES[p] for i in range(len(parts)) if (p := ".".join(parts[: i + 1])) in _SEED_MODULES}


def _type_checking(node: ast.AST) -> bool:
    if not isinstance(node, ast.If):
        return False
    test = node.test
    return getattr(test, "id", getattr(test, "attr", "")) == "TYPE_CHECKING"


def _children(node: ast.AST) -> Iterator[ast.AST]:
    """The child nodes that run: no annotations and no `if TYPE_CHECKING:` body."""
    if isinstance(node, ast.If) and _type_checking(node):
        yield from node.orelse
        return
    for name, value in ast.iter_fields(node):
        if name in ("annotation", "returns"):
            continue
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, ast.AST):
                yield item


def _walk(node: ast.AST) -> Iterator[ast.AST]:
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(_children(current))


@dataclass
class Module:
    name: str
    package: str
    tree: ast.Module
    imports: dict[str, tuple[str, ...]] = field(default_factory=dict)  # alias -> (module,) or (module, name)
    defs: dict[str, list[ast.AST]] = field(default_factory=dict)  # "name" or "Class.method" -> nodes


def _import_bindings(node: ast.AST, package: str) -> Iterator[tuple[str, tuple[str, ...], str]]:
    """(local alias, target, full module path it names) for one import statement."""
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.asname:
                yield alias.asname, (alias.name,), alias.name
            else:
                root = alias.name.split(".")[0]
                yield root, (root,), alias.name
    elif isinstance(node, ast.ImportFrom):
        base = node.module or ""
        if node.level:
            parts = package.split(".")[: len(package.split(".")) - node.level + 1]
            base = ".".join(parts + ([base] if base else []))
        for alias in node.names:
            yield alias.asname or alias.name, (base, alias.name), base


def _parse_module(name: str, is_package: bool, source: bytes) -> Module:
    module = Module(name, name if is_package else name.rpartition(".")[0], ast.parse(source))
    stack: list[ast.AST] = [module.tree]
    while stack:  # module level, including inside if/try, but not inside functions or classes
        node = stack.pop(0)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias, target, _full in _import_bindings(node, module.package):
                module.imports[alias] = target
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            module.defs.setdefault(node.name, []).append(node)
        elif isinstance(node, ast.ClassDef):
            methods = [n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            for method in methods:
                module.defs.setdefault(f"{node.name}.{method.name}", []).append(method)
            rest: list[ast.AST] = [n for n in node.body if n not in methods]
            module.defs.setdefault(node.name, []).extend(rest + list(node.bases) + list(node.decorator_list))
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for assigned in targets:
                for item in ast.walk(assigned):
                    if isinstance(item, ast.Name):
                        module.defs.setdefault(item.id, []).append(node)
        else:
            stack[:0] = list(_children(node))
    return module


@dataclass
class Scan:
    reasons: set[str] = field(default_factory=set)
    edges: set[Key] = field(default_factory=set)
    unclear: set[str] = field(default_factory=set)  # words from UNCLEAR


class Index:
    """The checkout's functions and classes, and what each one reaches."""

    def __init__(self, repo: Path) -> None:
        self.modules: dict[str, Module] = {}
        files = sorted((repo / "desktop_env").rglob("*.py"))
        files += sorted((repo / "evaluation_examples").glob("*.py"))
        files += sorted((repo / "evaluation_examples" / "task_class").glob("*.py"))
        for path in files:
            if re.fullmatch(r"task_\d+\.py", path.name):
                continue
            parts = list(path.relative_to(repo).with_suffix("").parts)
            is_package = parts[-1] == "__init__"
            if is_package:
                parts.pop()
            name = ".".join(parts)
            self.modules[name] = _parse_module(name, is_package, path.read_bytes())
        for name in list(self.modules):  # a folder without __init__.py is still importable
            while "." in name:
                name = name.rpartition(".")[0]
                if name not in self.modules:
                    self.modules[name] = Module(name, name, ast.Module(body=[], type_ignores=[]))
        if not self.modules:
            raise Stopped("the OSWorld checkout has no desktop_env code")
        self.open: set[Key] = set()  # helpers that choose what to run in a way a static read cannot follow
        self.tainted = self._fixpoint()
        self.string_names = self._string_names()

    def resolve(self, module: str, name: str, seen: frozenset[Key] = frozenset()) -> tuple[str, ...] | None:
        """What `module.name` is: (module,), (module, symbol), or None when the checkout does not have it."""
        if f"{module}.{name}" in self.modules:
            return (f"{module}.{name}",)
        found = self.modules.get(module)
        if found is None or (module, name) in seen:
            return None
        if name in found.defs:
            return (module, name)
        target = found.imports.get(name)
        if target is None:
            return None
        if len(target) == 1:
            return target
        owner, symbol = target[0], target[1]
        if owner.split(".")[0] not in _OURS:
            return target
        return self.resolve(owner, symbol, seen | {(module, name)})

    def scan(self, nodes: list[ast.AST], module: str, package: str, bindings: dict[str, tuple[str, ...]],
             cls: str = "") -> Scan:
        """What these statements reach. `unclear` is only used for a task file."""
        out = Scan()
        local = dict(bindings)
        everything = [n for node in nodes for n in _walk(node)]
        for node in everything:
            for alias, target, full in _import_bindings(node, package):
                local[alias] = target
                out.reasons |= _seed(full)
                if len(target) == 2:
                    out.reasons |= _seed(".".join(target))
                if full.split(".")[0] not in _OURS:
                    continue
                if len(target) == 1:
                    if full not in self.modules:
                        out.unclear.add("unknown import")
                    continue
                found = self.resolve(target[0], target[1]) if target[0] in self.modules else None
                if found is None:
                    if not _seed(target[0]):
                        out.unclear.add("unknown import")
                else:
                    self._use(out, found)
        stack = list(nodes)
        while stack:
            node = stack.pop()
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr":
                if len(node.args) >= 2 and (reached := self._chain(out, node.args[0], module, local, cls)):
                    name = node.args[1]
                    if len(reached) == 1 and reached[0].split(".")[0] in _OURS:
                        if isinstance(name, ast.Constant) and isinstance(name.value, str):
                            self._member(out, reached[0], name.value)
                        else:
                            out.unclear.add("dynamic getattr")
                    stack.extend(node.args[1:])
                    continue
            if isinstance(node, (ast.Name, ast.Attribute)):
                reached = self._chain(out, node, module, local, cls)
                if reached is not None:
                    # A whole OSWorld module passed around: what gets used from it cannot be seen.
                    if len(reached) == 1 and reached[0].split(".")[0] in _OURS:
                        out.unclear.add("passes a module")
                    continue
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                out.reasons |= {reason for text, reason in _SEED_STRINGS if text in node.value}
            stack.extend(_children(node))
        return out

    def _use(self, out: Scan, target: tuple[str, ...]) -> None:
        out.reasons |= _seed(target[0])
        if len(target) == 2:
            out.edges.add((target[0], target[1]))

    def _member(self, out: Scan, module: str, name: str) -> tuple[str, ...]:
        found = self.resolve(module, name)
        if found is None:
            if not (_seed(module) or name.startswith("__")):
                out.unclear.add("unknown name")
            return (module, name)
        self._use(out, found)
        return found

    def _chain(self, out: Scan, node: ast.expr | ast.AST, module: str, bindings: dict[str, tuple[str, ...]],
               cls: str) -> tuple[str, ...] | None:
        """Follow `a.b.c` from an imported or module-level name. None when the root is neither."""
        names: list[str] = []
        while isinstance(node, ast.Attribute):
            names.insert(0, node.attr)
            node = node.value
        if not isinstance(node, ast.Name):
            return None
        root = node.id
        found = self.modules.get(module)
        if root == "self" and cls and names and found and f"{cls}.{names[0]}" in found.defs:
            out.edges.add((module, f"{cls}.{names[0]}"))
            return (module, f"{cls}.{names[0]}")
        target: tuple[str, ...]
        if root in bindings:
            target = bindings[root]
            if len(target) == 2:
                target = self.resolve(target[0], target[1]) or target
        elif found and root in found.defs:
            target = (module, root)
        else:
            return None
        self._use(out, target)
        for name in names:
            if len(target) == 1 and target[0].split(".")[0] in _OURS:
                target = self._member(out, target[0], name)
            elif len(target) == 1:
                target = (f"{target[0]}.{name}",)
                out.reasons |= _seed(target[0])
            else:
                owner = self.modules.get(target[0])
                method = f"{target[1]}.{name}"
                if owner and method in owner.defs:
                    out.edges.add((target[0], method))
                break
        return target

    def _fixpoint(self) -> dict[Key, set[str]]:
        scans: dict[Key, Scan] = {}
        for module in self.modules.values():
            for symbol, nodes in module.defs.items():
                cls = symbol.split(".")[0]
                scan = self.scan(nodes, module.name, module.package, module.imports, cls)
                scan.reasons |= _seed(module.name)
                if "." not in symbol and symbol not in _METHOD_CLASSES:
                    scan.edges |= {(module.name, s) for s in module.defs if s.startswith(symbol + ".")}
                scans[module.name, symbol] = scan
        tainted = {key: set(scan.reasons) for key, scan in scans.items()}
        self.open = {key for key, scan in scans.items() if scan.unclear}
        changed = True
        while changed:
            changed = False
            for key, scan in scans.items():
                for edge in scan.edges:
                    new = tainted.get(edge, set()) - tainted[key]
                    if new:
                        tainted[key] |= new
                        changed = True
                    if edge in self.open and key not in self.open:
                        self.open.add(key)
                        changed = True
        return {key: reasons for key, reasons in tainted.items() if reasons}

    def _string_names(self) -> dict[str, set[str]]:
        """Strings by which a task can name a tainted function: metric names, getter and setup types."""
        names: dict[str, set[str]] = {}
        for (module, symbol), reasons in self.tainted.items():
            if symbol.startswith("SetupController."):
                method = symbol.split(".", 1)[1]
                found = [method]
                if method.startswith("_") and method.endswith("_setup"):
                    found.append(method[1 : -len("_setup")])
            elif module.startswith((_EVALUATORS + "metrics", _EVALUATORS + "getters")) and "." not in symbol:
                found = [symbol] + ([symbol[4:]] if symbol.startswith("get_") else [])
            else:
                continue
            nodes = self.modules[module].defs[symbol]
            if not all(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in nodes):
                continue  # a module's `logger` is not something a task names by string
            for name in found:
                names.setdefault(name, set()).update(reasons)
        return names


# --- one task ----------------------------------------------------------------------------------------


def _literal(node: ast.expr | None) -> tuple[bool, Any]:
    if isinstance(node, ast.Constant):
        return True, node.value
    return False, None


def _task_classes(tree: ast.Module) -> Iterator[ast.ClassDef]:
    """Classes built on a `...Task` base, directly or through another class in the file."""
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            bases = [getattr(b, "attr", getattr(b, "id", "")) for b in node.bases]
            if any(b.endswith("Task") or b in names for b in bases):
                names.add(node.name)
                yield node


def _machine_settings(tree: ast.Module) -> Iterator[tuple[str, ast.expr]]:
    """Every place a task sets one of the machine or simulator fields."""
    for cls in _task_classes(tree):
        for item in cls.body:
            if isinstance(item, (ast.Assign, ast.AnnAssign)) and item.value is not None:
                for target in item.targets if isinstance(item, ast.Assign) else [item.target]:
                    if isinstance(target, ast.Name):
                        yield target.id, item.value
    task_names = {cls.name for cls in _task_classes(tree)} | {"BaseTask", "MultiPhaseTask", "TASK_CLASS", "__init__"}
    for node in _walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if isinstance(target, ast.Attribute) and getattr(target.value, "id", "") == "self":
                    yield target.attr, node.value
                elif isinstance(target, ast.Subscript) and getattr(target.value, "id", "") == "self":
                    if isinstance(target.slice, ast.Constant):
                        yield str(target.slice.value), node.value
        elif isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) in task_names:
            for keyword in node.keywords:
                if keyword.arg:
                    yield keyword.arg, keyword.value
        elif isinstance(node, ast.Dict):
            keys = [k.value if isinstance(k, ast.Constant) else None for k in node.keys]
            if "instruction" in keys:  # task data written as a dict
                for key, value in zip(keys, node.values):
                    if isinstance(key, str):
                        yield key, value


def _setting_reasons(name: str, node: ast.expr) -> str | None:
    if name not in _MACHINE_ATTRS:
        return None
    known, value = _literal(node)
    if name == "user_simulator":
        return None if known and value is None else "ai_model"
    if not known:
        return "unclear"
    if name == "platform":
        return None if value == "linux" else "windows"
    if name == "image":
        return None if value is None else "machine"
    if name == "instance_type":
        return None if value in _INSTANCE_TYPES else "machine"
    if value is None:
        return None
    if not isinstance(value, int):
        return "unclear"
    return "machine" if value > 64 else None


def _env_unclear(tree: ast.Module) -> bool:
    """An environment variable read that is not on the small allowlist."""
    allowed: set[int] = set()
    for node in _walk(tree):
        key: ast.expr | None = None
        base: ast.expr | None = None
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            func = node.func
            if func.attr == "get" and getattr(func.value, "attr", getattr(func.value, "id", "")) == "environ":
                base, key = func.value, node.args[0] if node.args else None
            elif func.attr == "getenv":
                base, key = func, node.args[0] if node.args else None
        elif isinstance(node, ast.Call) and getattr(node.func, "id", "") == "getenv":
            base, key = node.func, node.args[0] if node.args else None
        elif isinstance(node, ast.Subscript) and getattr(node.value, "attr", getattr(node.value, "id", "")) == "environ":
            if isinstance(node.ctx, ast.Load):
                base, key = node.value, node.slice
            else:
                allowed.add(id(node.value))  # setting a variable is not a read
        if base is not None and isinstance(key, ast.Constant) and key.value in _ENV_ALLOWED:
            allowed.add(id(base))
    return any(
        getattr(node, "attr", getattr(node, "id", "")) in ("environ", "getenv") and id(node) not in allowed
        for node in _walk(tree)
        if isinstance(node, (ast.Name, ast.Attribute))
    )


# --- names, setup steps and ports a task chooses -------------------------------------------------------


def _last_name(node: ast.AST) -> str:
    return str(getattr(node, "attr", getattr(node, "id", "")))


def _text_of(node: ast.AST | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


class Values:
    """What a name in a task file holds, only where the file says it once and never changes it."""

    def __init__(self, tree: ast.Module) -> None:
        self.names: dict[str, list[ast.expr | None]] = {}
        self.attrs: dict[str, list[ast.expr]] = {}
        self.changed: set[str] = set()
        self.owners = {"self", "cls"} | {cls.name for cls in _task_classes(tree)}
        for name, value in _machine_settings(tree):
            self.attrs.setdefault(name, []).append(value)
        assigned: dict[int, ast.expr] = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    assigned[id(target)] = node.value
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
                self.names.setdefault(node.id, []).append(assigned.get(id(node)))
            elif isinstance(node, ast.arg):
                self.names.setdefault(node.arg, []).append(None)
            elif isinstance(node, ast.alias):
                self.names.setdefault(node.asname or node.name, []).append(None)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.names.setdefault(node.name, []).append(None)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in _MUTATORS:
                self._change(node.func.value)
            elif isinstance(node, ast.Subscript) and not isinstance(node.ctx, ast.Load):
                self._change(node.value)
            elif isinstance(node, ast.AugAssign):
                self._change(node.target)

    def key(self, node: ast.AST) -> str | None:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute) and _last_name(node.value) in self.owners:
            return f"self.{node.attr}"
        return None

    def _change(self, node: ast.AST) -> None:
        while isinstance(node, ast.Subscript):
            node = node.value
        if key := self.key(node):
            self.changed.add(key)

    def follow(self, node: ast.expr) -> ast.expr:
        seen: set[str] = set()
        while (key := self.key(node)) and key not in seen and key not in self.changed:
            seen.add(key)
            found = self.attrs.get(key[5:], []) if key.startswith("self.") else self.names.get(key, [])
            if len(found) != 1 or found[0] is None:
                break
            node = found[0]
        return node

    def strings(self, node: ast.expr) -> bool:
        node = self.follow(node)
        if isinstance(node, (ast.List, ast.Tuple)):
            return all(self.strings(item) for item in node.elts)
        return _text_of(node) is not None

    def fields(self, node: ast.expr) -> dict[str, ast.expr] | None:
        """A dict written out in the file, with every key a plain string (so no `**` and no computed key)."""
        node = self.follow(node)
        if not isinstance(node, ast.Dict):
            return None
        found: dict[str, ast.expr] = {}
        for key, value in zip(node.keys, node.values):
            name = _text_of(key)
            if name is None:
                return None
            found[name] = value
        return found

    def spec(self, node: ast.expr) -> bool:
        """None, or a getter spec (or a list of them) whose "type" is written out."""
        node = self.follow(node)
        if isinstance(node, ast.Constant):
            return node.value is None
        if isinstance(node, (ast.List, ast.Tuple)):
            return all(self.spec(item) for item in node.elts)
        found = self.fields(node)
        return found is not None and "type" in found and self.strings(found["type"])

    def steps(self, node: ast.expr) -> bool:
        """None, or a list of setup steps, each with its "type" written out."""
        node = self.follow(node)
        if isinstance(node, ast.Constant):
            return node.value is None
        if not isinstance(node, (ast.List, ast.Tuple)):
            return False
        steps = [self.fields(item) for item in node.elts]
        return all(step is not None and "type" in step and _text_of(self.follow(step["type"])) is not None
                   for step in steps)

    def evaluator(self, node: ast.expr) -> set[str]:
        node = self.follow(node)
        if isinstance(node, ast.Constant) and node.value is None:
            return set()
        found = self.fields(node)
        if found is None:
            return {"unknown metric"}
        out: set[str] = set()
        if "func" in found and not self.strings(found["func"]):
            out.add("unknown metric")
        if not all(self.spec(found[name]) for name in ("result", "expected") if name in found):
            out.add("unknown metric")
        if "postconfig" in found and not self.steps(found["postconfig"]):
            out.add("unknown setup step")
        return out


def _bind(function: ast.FunctionDef | ast.AsyncFunctionDef, call: ast.Call) -> dict[str, ast.expr] | None:
    """Which parameter gets which argument; None when `*` or `**` hides it."""
    positional = [a.arg for a in function.args.posonlyargs + function.args.args]
    if len(call.args) > len(positional) or any(isinstance(a, ast.Starred) for a in call.args):
        return None
    bound = dict(zip(positional, call.args))
    for keyword in call.keywords:
        if keyword.arg is None:
            return None
        bound[keyword.arg] = keyword.value
    return bound


def _helper_unclear(tree: ast.Module, index: Index, values: Values) -> set[str]:
    """Calls into the checkout whose choice of metric, getter or setup step cannot be read."""
    nodes = list(_walk(tree))
    bindings: dict[str, tuple[str, ...]] = {}
    for node in nodes:
        for alias, target, _full in _import_bindings(node, "evaluation_examples.task_class"):
            bindings[alias] = target

    def target_of(node: ast.expr) -> Key | None:
        found = index._chain(Scan(), node, "<task>", bindings, "")
        return (found[0], found[1]) if found is not None and len(found) == 2 else None

    out: set[str] = set()
    called: set[int] = set()
    inner = {id(node.value) for node in nodes if isinstance(node, ast.Attribute)}
    controllers = {"setup_controller"} | {
        node.args.args[1].arg
        for node in nodes
        if isinstance(node, ast.FunctionDef) and node.name == "setup" and len(node.args.args) > 1
    }
    for node in nodes:
        if isinstance(node, ast.Dict):
            keys = {_text_of(k) for k in node.keys}
            if "func" in keys and keys & {"result", "expected", "conj", "postconfig"}:
                out |= values.evaluator(node)
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        for keyword in node.keywords:
            if keyword.arg == "postconfig" and not values.steps(keyword.value):
                out.add("unknown setup step")
        if _last_name(func) == "getattr" and len(node.args) >= 2:
            name = _text_of(node.args[1])
            if _last_name(node.args[0]) in controllers and name in (None, "setup"):
                out.add("unknown setup step")
            if name is not None and target_of(ast.Attribute(node.args[0], name, ast.Load())) in index.open:
                out.add("unknown metric")
        if isinstance(func, ast.Attribute) and func.attr == "setup":
            called.add(id(func))
            first = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "config"), None)
            # `super().setup(...)` and `self.setup(setup_controller)` run a task's own setup, checked where it is.
            delegates = (isinstance(func.value, ast.Call) and _last_name(func.value.func) == "super") or (
                first is not None and _last_name(first) in controllers | {"self"}
            )
            if first is not None and not delegates and not values.steps(first):
                out.add("unknown setup step")
        key = target_of(func)
        if key is None:
            continue
        defs = index.modules[key[0]].defs.get(key[1], []) if key[0] in index.modules else []
        function = defs[0] if len(defs) == 1 else None
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        bound = _bind(function, node)
        params = {a.arg for a in function.args.posonlyargs + function.args.args + function.args.kwonlyargs}
        if "postconfig" in params and (
            bound is None or ("postconfig" in bound and not values.steps(bound["postconfig"]))
        ):
            out.add("unknown setup step")
        # Only a plain `name(...)` or `module.name(...)` counts as a direct call of the helper.
        if key not in index.open or (isinstance(func, ast.Attribute) and func.attr != key[1]):
            continue
        called.add(id(func))
        choosers = params & {*_METRIC_PARAMS, *_SPEC_PARAMS}
        if bound is None or not choosers or not all(
            values.strings(bound[name]) if name in _METRIC_PARAMS else values.spec(bound[name])
            for name in choosers & set(bound)
        ):
            out.add("unknown metric")

    for name, value in _machine_settings(tree):
        if name == "config" and not values.steps(value):
            out.add("unknown setup step")
        elif name == "evaluator":
            out |= values.evaluator(value)
    if "self.config" in values.changed:
        out.add("unknown setup step")
    if "self.evaluator" in values.changed:
        out.add("unknown metric")
    for node in nodes:
        if not isinstance(node, (ast.Name, ast.Attribute)) or id(node) in called or id(node) in inner:
            continue
        if isinstance(node.ctx, ast.Load):
            if isinstance(node, ast.Attribute) and node.attr == "setup" and _last_name(node.value) in controllers:
                out.add("unknown setup step")
            if target_of(node) in index.open:
                out.add("unknown metric")  # the helper is handed on, so its arguments cannot be seen
    return out


def _port(node: ast.expr, values: Values) -> str:
    """"" for a forwarded port, "ports" for another, "unknown port" when the file does not say."""
    node = values.follow(node)
    if isinstance(node, ast.Attribute) and node.attr in _PORT_ATTRS and values.key(node) is None:
        return ""
    value = node.value if isinstance(node, ast.Constant) else None
    if isinstance(value, str) and value.isdecimal():
        value = int(value)
    if type(value) is not int:
        return "unknown port"
    return "" if value in CONTAINER_PORTS else "ports"


def _pieces(node: ast.expr, seen: set[int]) -> list[ast.expr]:
    """The parts of an f-string or a `+` chain, in order; `str(x)` counts as x."""
    seen.add(id(node))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _pieces(node.left, seen) + _pieces(node.right, seen)
    if isinstance(node, ast.JoinedStr):
        return [piece for value in node.values for piece in _pieces(value, seen)]
    if isinstance(node, ast.FormattedValue):
        return _pieces(node.value, seen)
    if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "str" and len(node.args) == 1:
        return _pieces(node.args[0], seen)
    return [node]


def _port_problems(tree: ast.Module, values: Values) -> set[str]:
    """Which ports of the machine the task reaches: any of "ports" and "unknown port"."""
    nodes = list(_walk(tree))
    aliases = {"vm_ip"}

    def is_address(node: ast.AST) -> bool:
        if isinstance(node, ast.Name):
            return isinstance(node.ctx, ast.Load) and node.id in aliases
        if isinstance(node, ast.Attribute):
            return isinstance(node.ctx, ast.Load) and node.attr == "vm_ip"
        if isinstance(node, ast.Subscript):
            return isinstance(node.ctx, ast.Load) and _text_of(node.slice) == "vm_ip"
        return (isinstance(node, ast.Call) and getattr(node.func, "id", "") == "getattr"
                and len(node.args) >= 2 and _text_of(node.args[1]) == "vm_ip")

    while found := {name for name, bound in values.names.items()
                    if name not in aliases and len(bound) == 1 and bound[0] is not None and is_address(bound[0])}:
        aliases |= found

    out: set[str] = set()
    done: set[int] = set()  # address uses already judged
    inside: set[int] = set()  # parts of a string already looked at as a whole
    for node in nodes:  # outer nodes come first
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _ADDRESS_NO_PORT_RE.search(node.value) or any(
                int(port) not in CONTAINER_PORTS for port in _ADDRESS_PORT_RE.findall(node.value)
            ):
                out.add("ports")
        if not isinstance(node, (ast.BinOp, ast.JoinedStr)) or id(node) in inside:
            continue
        pieces = _pieces(node, inside)
        texts = [_text_of(piece) for piece in pieces]
        for i, piece in enumerate(pieces):
            after = texts[i + 1] if i + 1 < len(pieces) else None
            then = pieces[i + 2] if i + 2 < len(pieces) else None
            text = texts[i]
            if text is not None and text.endswith(("0.0.0.0:", "{vm_ip}:")) and i + 1 < len(pieces):
                out.add(_port(pieces[i + 1], values))
            if not is_address(piece):
                continue
            done.add(id(piece))
            digits = re.match(r":(\d+)", after or "")
            if digits and after is not None:
                cut_short = digits.end() == len(after) and then is not None and texts[i + 2] is None
                out.add("unknown port" if cut_short else _port(ast.Constant(int(digits.group(1))), values))
            elif after == ":" and then is not None:
                out.add(_port(then, values))
            else:
                url = "://" in "".join(t or " " for t in texts[:i])
                ends = i + 1 == len(pieces) or (after or "").startswith(("/", "?", "#"))
                out.add("ports" if url and ends else "unknown port")  # no port in a URL means 80 or 443

    for node in nodes:
        if isinstance(node, (ast.Tuple, ast.List)) and len(node.elts) == 2 and is_address(node.elts[0]):
            done.add(id(node.elts[0]))
            out.add(_port(node.elts[1], values))
        elif isinstance(node, ast.Call):
            named = [k.value for k in node.keywords if k.arg and (k.arg == "port" or k.arg.endswith("_port"))]
            for i, arg in enumerate(node.args + [k.value for k in node.keywords]):
                following = node.args[i + 1 : i + 2]
                if is_address(arg) and (ports := named + following):
                    done.add(id(arg))
                    out |= {_port(port, values) for port in ports}
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None and is_address(node.value):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if all(isinstance(t, ast.Name) and t.id in aliases for t in targets):
                done.add(id(node.value))
    if any(is_address(node) and id(node) not in done for node in nodes):
        out.add("unknown port")
    return out - {""}


def classify(source: bytes, index: Index) -> tuple[set[str], set[str]]:
    """(the reasons a task cannot run yet, empty when it can; why it is `unclear`, words from UNCLEAR)."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return {"unclear"}, {"syntax"}
    scan = index.scan([tree], "<task>", "evaluation_examples.task_class", {})
    reasons = set(scan.reasons)
    unclear = set(scan.unclear)
    if _env_unclear(tree):
        unclear.add("environment read")
    values = Values(tree)
    unclear |= _helper_unclear(tree, index, values)
    ports = _port_problems(tree, values)
    if "ports" in ports:
        reasons.add("ports")
    unclear |= ports - {"ports"}
    for edge in scan.edges:
        reasons |= index.tainted.get(edge, set())

    vm_ip = guest_port = False
    for node in _walk(tree):
        name = getattr(node, "attr", getattr(node, "id", None))
        if isinstance(node, (ast.Attribute, ast.Name)):
            if name == "MultiPhaseTask":
                reasons.add("phases")
            if name in ("__import__", "__builtins__", "builtins"):
                unclear.add("dynamic code")
        if isinstance(node, ast.Attribute):
            reasons |= index.string_names.get(node.attr, set()) if node.attr.endswith("_setup") else set()
            reasons |= index.tainted.get(("desktop_env.controllers.setup", f"SetupController.{node.attr}"), set())
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("exec", "eval"):
                unclear.add("dynamic code")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for _alias, _target, full in _import_bindings(node, "evaluation_examples.task_class"):
                if full.split(".")[0] in ("importlib", "builtins"):
                    unclear.add("dynamic code")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name == "get_phases":
                reasons.add("phases")
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str):
                reasons |= index.string_names.get(node.value, set())
                reasons |= index.string_names.get("get_" + node.value, set())
                guest_port |= bool(_PORT_RE.search(node.value))
                vm_ip |= "vm_ip" in node.value
            elif type(node.value) is int:
                guest_port |= node.value in (3000, 8000)
        vm_ip |= name == "vm_ip"
    for name_, value in _machine_settings(tree):
        reason = _setting_reasons(name_, value)
        if reason == "unclear":
            unclear.add("unusual setting")
        elif reason:
            reasons.add(reason)
    if vm_ip and guest_port:
        reasons.add("ports")
    if not tree.body:
        unclear.add("empty")
    if unclear:
        reasons.add("unclear")
    return reasons, unclear


def pick(numbers: list[str]) -> list[str]:
    """The written pick rule (module docstring)."""
    return sorted(numbers, key=lambda n: hashlib.sha256(f"{RELEASE}:{n}".encode()).hexdigest())[:FIRST_TASKS]


# --- Hugging Face ------------------------------------------------------------------------------------


class Redirects(urllib.request.HTTPRedirectHandler):
    """Follow https redirects only, and never carry the token to another host."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        target = urlsplit(newurl)
        if target.scheme != "https":
            raise Stopped("a redirect away from https was refused")
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and target.netloc.lower() != urlsplit(req.full_url).netloc.lower():
            new.remove_header("Authorization")
        return new


class Hub:
    def __init__(self, token: str, opener: Any, sleep: Callable[[float], None]) -> None:
        self._token, self._opener, self._sleep = token, opener, sleep

    def get(self, url: str, limit: int) -> tuple[int, bytes, str]:
        """(status, body, Link header). Status 0 means no answer. 429, 5xx and network errors are retried."""
        status = 0
        for attempt in range(TRIES):
            if attempt:
                self._sleep(2.0**attempt)
            request = urllib.request.Request(url, headers={"Authorization": f"Bearer {self._token}"})
            try:
                with self._opener.open(request, timeout=TIMEOUT_S) as response:
                    return response.status, response.read(limit + 1), response.headers.get("Link") or ""
            except urllib.error.HTTPError as exc:
                status = exc.code
                exc.close()
                if status != 429 and status < 500:
                    break
            except (OSError, http.client.HTTPException):
                status = 0
        return status, b"", ""


def _resolve_url(repo: str, commit: str, path: str) -> str:
    return f"{HUB}/datasets/{repo}/resolve/{commit}/{quote(path)}"


def _check_access(hub: Hub, say: Callable[[str], None]) -> bool:
    readable = True
    for repo, commit in ((TASKS_REPO, TASKS_COMMIT), (ASSETS_REPO, ASSETS_COMMIT)):
        status, _body, _link = hub.get(_resolve_url(repo, commit, ".gitattributes"), MAX_PAGE_BYTES)
        page = f"{HUB}/datasets/{repo}"
        if status == 200:
            say(f"{page} can be read.")
            continue
        readable = False
        why = {
            401: "the token was refused (401)",
            403: "the terms are not accepted yet, or access is not approved yet (403)",
        }.get(status, f"status {status}")
        say(f"{page} is not readable: {why}.")
    return readable


def _assets_size(hub: Hub, numbers: list[str]) -> int | None:
    """Total bytes of these tasks' asset folders, or None when it cannot be told."""
    total = 0
    for number in numbers:
        url = f"{HUB}/api/datasets/{ASSETS_REPO}/tree/{ASSETS_COMMIT}/task_{number}?recursive=true"
        for _page in range(MAX_TREE_PAGES):
            status, body, link = hub.get(url, MAX_PAGE_BYTES)
            if status != 200 or len(body) > MAX_PAGE_BYTES:
                return None
            try:
                total += sum(int(entry["size"]) for entry in json.loads(body) if entry["type"] == "file")
            except (ValueError, KeyError, TypeError):
                return None
            found = re.search(r'<([^<>]*)>\s*;\s*rel="next"', link)
            if not found:
                break
            url = found.group(1)
            parts = urlsplit(url)
            if parts.scheme != "https" or parts.netloc != urlsplit(HUB).netloc:
                return None
        else:
            return None
    return total


# --- the run -----------------------------------------------------------------------------------------


def _run(repo: Path, hub: Hub, say: Callable[[str], None], at: list[str]) -> int:
    at[:] = ["access"]
    if not _check_access(hub, say):
        return 1
    at[:] = ["hashes"]
    raw = (repo / "benchmark_releases" / f"{RELEASE}.task_hashes.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != HASHES_SHA256:
        raise Stopped("the hash list in the checkout is not the released one")
    hashes = json.loads(raw)["files"]
    at[:] = ["offline list"]
    listed = json.loads((repo / "evaluation_examples" / "test_v2_offline_no_internet.json").read_bytes())
    numbers = [str(n) for n in listed["tasks"]]
    if not numbers or not all(re.fullmatch(r"[0-9]{3}", n) for n in numbers):
        raise Stopped("the offline list is not a list of task numbers")

    at[:] = ["checkout"]
    index = Index(repo)
    results: dict[str, set[str]] = {}
    whys: list[set[str]] = []
    for number in numbers:
        at[:] = ["download", number]
        name = f"task_{number}.py"
        expected = hashes[name]
        status, body, _link = hub.get(_resolve_url(TASKS_REPO, TASKS_COMMIT, name), int(expected["size"]))
        if status != 200:
            raise Stopped(f"task {number} could not be downloaded (status {status})")
        if hashlib.sha256(body).hexdigest() != expected["sha256"]:
            raise Stopped(f"task {number} does not match the released hash")
        at[:] = ["classify", number]
        results[number], why = classify(body, index)
        whys.append(why)

    at[:] = ["report"]
    eligible = sorted(n for n, reasons in results.items() if not reasons)
    say(f"{RELEASE}: {len(numbers)} offline tasks read and matched the released hashes.")
    say("Tasks left out for now, by reason (a task can have more than one):")
    for reason in REASONS:
        say(f"  {reason}: {sum(reason in found for found in results.values())}")
        if reason == "unclear":
            for word in UNCLEAR:
                say(f"    {word}: {sum(word in why for why in whys)}")
    say(f"Can run first: {len(eligible)} tasks: {' '.join(eligible) or 'none'}")
    picked = pick(eligible)
    if len(picked) < FIRST_TASKS:
        say(f"Only {len(picked)} tasks can run, fewer than {FIRST_TASKS}.")
    say(f"Picked by the written rule: {' '.join(picked) or 'none'}")
    if picked:
        at[:] = ["sizes"]
        size = _assets_size(hub, picked)
        say("Assets of the picked tasks: " + ("size not known" if size is None else f"{size / 1e9:.2f} GB"))
    return 0


def main(argv: list[str] | None = None, opener: Any = None, sleep: Callable[[float], None] = time.sleep) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--osworld-repo", required=True, type=Path, help="OSWorld-V2 checkout at " + CODE_COMMIT)
    args = parser.parse_args(argv)
    lines: list[str] = []

    def say(line: str) -> None:
        print(line, flush=True)
        lines.append(line)

    token = os.environ.get("HF_TOKEN", "").strip()
    at = ["start"]
    try:
        if not token:
            say("HF_TOKEN is missing from the paid-runs environment, so the gated task files cannot be read.")
            return 1
        hub = Hub(token, opener or urllib.request.build_opener(Redirects()), sleep)
        # A parser warning quotes the source line it is about, which here is task content.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return _run(args.osworld_repo, hub, say, at)
    except Stopped as exc:
        say(f"stopped: {exc}")
        return 1
    except Exception as exc:  # no message and no traceback: either could hold task content
        where = f"stage {at[0]}" + (f", task {at[1]}" if len(at) > 1 else "")
        say(f"stopped: {type(exc).__name__} ({where})")
        return 1
    finally:
        summary = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary and lines:
            with open(summary, "a", encoding="utf-8") as out:
                out.write("\n".join(f"{line}  " for line in lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
