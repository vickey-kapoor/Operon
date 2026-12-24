"""Which of the OSWorld 2.1 "offline" tasks can we run at first? A free check, no model call (KAN-497).

The task files are gated on Hugging Face and secret (publishing them would leak the benchmark), while this
repo and its Actions logs are public. So everything printed here is a task number, a count or one of the
fixed reason words below: never task text, code, dataset file names, exception messages or tracebacks.
The files are read into memory, checked against the released hashes and read with `ast` only; nothing from
a task or from the OSWorld checkout is imported or run.

A task is left out for now when it needs something we do not have yet (REASONS), or when a static read
cannot be sure (`unclear`, also counted by why: UNCLEAR). Which OSWorld functions reach a model, a website, GitLab,
Moodle or Google is worked out from the checkout's own code, not listed by hand, and so is which of its
helpers pick what to run from a name they are given (`Index.open`). A call to one of those, a setup step, or a port of the machine must be
readable from the task file itself, or the task is `unclear`.

A few general rules narrow what a static read cannot see, without closing the gap: the task class must rest
on OSWorld's own BaseTask, a place that can set a machine field must be one that was judged, calls on the
network libraries listed here (and `read_*` calls given an http address) must go to the task's own machine,
the machine's address is only read where its port can be seen, dynamic code is not followed, and a task that
starts a program or a browser on the host itself is not looked into (commands it sends to the VM through the
environment are fine). A task that cannot be read at all is left out too.

The limits: the files are hash-pinned benchmark files, not hostile code, and the rules are written for that.
A library that is not on our lists, or a value handed from place to place, is not seen. So "can run" is a
shortlist that a real run has to confirm.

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
from collections import Counter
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

REASONS = ("website", "gitlab", "moodle", "google", "ai_model", "windows", "phases", "machine", "ports", "unclear")
# Why a task is `unclear`, one word group per kind of thing a static read cannot follow.
UNCLEAR = (
    "syntax", "empty", "dynamic code", "dynamic getattr", "environment read", "unknown import", "unknown name",
    "passes a module", "unusual setting", "unknown metric", "unknown setup step", "unknown port",
    "unusual task class", "network call", "starts a program", "could not be read",
)
# Limits for task files only (checkout modules are not limited). Far above any real task file; a deeper or
# bigger one would take minutes to read.
_MAX_SOURCE_BYTES = 1_000_000
_MAX_DEPTH = 200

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
        name: "google"
        for name in (
            "pydrive", "pydrive2", "googleapiclient", "google_auth_oauthlib", "google.oauth2", "google.auth",
            "google.cloud", "gspread", "oauth2client",
        )
    },
    **{
        name: "ai_model"
        for name in (
            "openai", "anthropic", "google.genai", "google.generativeai", "litellm", "dashscope", "zhipuai",
            "groq", "together", "cohere", "mistralai", "mm_agents", "boto3", "botocore", "bedrock", "vertexai",
            "perplexity", "azure.ai", "azure.cognitiveservices",
            "google.cloud.aiplatform", "ollama", "huggingface_hub", "transformers", "replicate", "fireworks",
            "cerebras", "llama_index", "xai_sdk",
        )
    },
}
_SEED_STRINGS = (
    ("hku.icu", "website"),
    ("WEBSITE_HOST_SUFFIX", "website"),
    ("api.openai.com", "ai_model"),
    ("api.anthropic.com", "ai_model"),
    ("generativelanguage.googleapis", "ai_model"),
    *(
        (host, "ai_model")
        for host in (
            "openrouter.ai", "openai.azure.com", "bedrock-runtime", "api.groq.com", "api.mistral.ai",
            "api.deepseek.com", "api.together.xyz", "dashscope",
        )
    ),
)
# OSWorld functions that need a Google account, whatever they import.
_GOOGLE_SYMBOLS = ("SetupController._googledrive_setup", "SetupController._login_setup", "get_googledrive_file")
_OURS = ("desktop_env", "evaluation_examples")
_METHOD_CLASSES = ("SetupController", "DesktopEnv")  # one method reaching a website must not taint the class
_ENV_ALLOWED = {"OSWORLD_FILE_BASE_URL", "HOME", "TMPDIR"}
# Modules and functions that start a program or a browser on the host (a command sent to the VM is not one).
_PROGRAM_MODULES = (
    "subprocess", "pty", "multiprocessing", "playwright", "selenium", "webbrowser", "asyncio.subprocess",
    "concurrent.futures.process", "concurrent.futures.ProcessPoolExecutor", "docker",
)
_PROGRAM_CALL_RE = re.compile(
    r"(?:[\w.]+\.)?(?:os|posix)\.(?:system|popen\w*|startfile|fork\w*|exec[lv]\w*|(?:posix_)?spawn\w*)"
    r"|asyncio\.create_subprocess_\w+"
)
_LOOP_PROGRAM_METHODS = ("subprocess_exec", "subprocess_shell")
# Modules a task may keep under another name by plain assignment (`s = sys`).
_ALIASED_MODULES = ("sys", "os", "posix", "asyncio")
# Setup step types that are also everyday words (a selector, a field name): they count only as a step's "type".
_STEP_ONLY_WORDS = ("login",)
_INSTANCE_TYPES = (None, "t3.medium", "t3.large")
_MACHINE_ATTRS = ("platform", "image", "instance_type", "volume_size", "user_simulator")

# The parameters of a checkout helper whose value picks which function runs.
_METRIC_PARAMS = ("metric_name", "metric_names")
_SPEC_PARAMS = ("result_spec", "result_specs", "expected_spec", "expected_specs", "spec")
_PORT_ATTRS = ("server_port", "chromium_port", "vnc_port", "vlc_port")  # the desktop's own, all forwarded
_MUTATORS = ("append", "extend", "insert", "update", "pop", "remove", "clear", "setdefault", "reverse", "sort")
# An address that stands for the machine (the checkout swaps 0.0.0.0 for it), written in one string.
_ADDRESS_PORT_RE = re.compile(r"(?:(?<![\d.])0\.0\.0\.0|\{vm_ip\}):(\d+)")
_PORT_AT_END_RE = re.compile(r"(?:(?<![\d.])0\.0\.0\.0|\{vm_ip\}):\d+\Z")
_ADDRESS_NO_PORT_RE = re.compile(r"://(?:0\.0\.0\.0|\{vm_ip\})(?![:\d.])")
# The machine in a template with no number after it, or an address whose port is filled in later.
_PLACEHOLDER_RE = re.compile(r"\{vm_ip\}(?!:\d)|(?<![\d.])0\.0\.0\.0(?=:(?!\d))")
# Calls that build one string from parts, or call something later: the next argument is not the port.
_WEAVERS = ("format", "format_map", "join", "partial")

# What a task class must rest on.
_TASK_BASE = "desktop_env.task_base.BaseTask"
_PHASE_BASE = "desktop_env.task_base.MultiPhaseTask"
_KNOWN_BASES = (_TASK_BASE, _PHASE_BASE)
_TASK_PACKAGE = "evaluation_examples.task_class"

# Libraries a task file can reach the network with, and the calls whose address can be read.
_NETWORK_LIBS = (
    "requests", "httpx", "aiohttp", "urllib.request", "urllib3", "socket", "http.client", "websockets", "websocket",
    "ftplib", "smtplib", "paramiko", "pycurl", "imaplib", "poplib", "telnetlib", "xmlrpc", "wget",
    "asyncio.open_connection", "gdown", "yt_dlp",
)
# Readers (pandas and the like) that fetch an address given as their argument.
_READERS = frozenset(
    "read_" + kind for kind in (
        "csv", "table", "fwf", "json", "html", "xml", "excel", "parquet", "feather", "orc", "pickle", "hdf",
        "sas", "spss", "stata", "file",
    )
)
_NETWORK_CALLS = (
    "get", "post", "put", "delete", "head", "patch", "options", "request", "stream", "urlopen", "urlretrieve",
    "Request", "connect", "create_connection", "HTTPConnection", "HTTPSConnection",
)
# The desktop's own server address as the environment keeps it (its port is forwarded).
_SERVER_ATTRS = ("http_server", "http_server_setup_root")
# Parts of the environment that hand out the machine's address in a shape that cannot be read.
_HIDDEN_ADDRESS_ATTRS = ("get_ip_address", "provider", "manager")
# \0 stands for the machine, \1 for anything unknown, \2 for the desktop server's own address.
_OWN_URL_RE = re.compile(
    r"(?:(?:https?|wss?)://)?(?:\x00|0\.0\.0\.0|\{vm_ip\})(?::(?:\d+|\x01))?(?:[/?#].*)?"
    r"|\x02(?:[/?#].*)?",
    re.DOTALL,
)

Key = tuple[str, str]  # (module, "name" or "Class.method")


class Stopped(Exception):
    """A failure whose message is made only of our own words and numbers, so it may be printed."""


# --- the checkout: what reaches a model or a hosted service -------------------------------------------


def _seed(module: str) -> set[str]:
    parts = module.split(".")
    found = {_SEED_MODULES[p] for i in range(len(parts)) if (p := ".".join(parts[: i + 1])) in _SEED_MODULES}
    if parts[0] == "langchain" or parts[0].startswith("langchain_"):
        found.add("ai_model")
    return found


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
                if symbol in _GOOGLE_SYMBOLS:
                    scan.reasons.add("google")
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


def _module_level(tree: ast.Module) -> Iterator[ast.stmt]:
    """The statements that run when the file is loaded, including inside if/try/with and loops."""
    stack: list[ast.AST] = list(tree.body)
    while stack:
        node = stack.pop(0)
        if isinstance(node, ast.stmt):
            yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            stack[:0] = list(_children(node))


class TaskFile:
    """A task file's import bindings and task classes, followed through aliases and the checkout's re-exports."""

    def __init__(self, tree: ast.Module, index: Index) -> None:
        self.tree = tree
        self.index = index
        self.bindings: dict[str, set[str]] = {}  # alias -> every dotted name it may stand for
        for node in _walk(tree):
            for alias, target, _full in _import_bindings(node, _TASK_PACKAGE):
                if len(target) == 2 and target[0] in index.modules:
                    target = index.resolve(target[0], target[1]) or target
                self.bindings.setdefault(alias, set()).add(".".join(target))
        self.stored = {
            node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load)
        }
        top = list(_module_level(tree))
        self.classes = [node for node in top if isinstance(node, ast.ClassDef)]
        self.functions = [node for node in top if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
        self.task_classes: list[ast.ClassDef] = []
        names: set[str] = set()
        for cls in self.classes:
            if any(self.is_base(base) or getattr(base, "id", "") in names for base in cls.bases):
                names.add(cls.name)
                self.task_classes.append(cls)
        self.task_names = names

    def dotted(self, node: ast.AST) -> set[str]:
        """What `a.b.c` may be when `a` was imported; empty for anything else."""
        names: list[str] = []
        while isinstance(node, ast.Attribute):
            names.insert(0, node.attr)
            node = node.value
        if not isinstance(node, ast.Name):
            return set()
        out: set[str] = set()
        for found in self.bindings.get(node.id, ()):
            for name in names:
                target = self.index.resolve(found, name) if found in self.index.modules else None
                found = ".".join(target) if target else f"{found}.{name}"
            out.add(found)
        return out

    def is_base(self, node: ast.AST) -> bool:
        """Surely OSWorld's BaseTask or MultiPhaseTask."""
        root = node
        while isinstance(root, ast.Attribute):
            root = root.value
        if isinstance(root, ast.Name) and (root.id in self.stored or any(c.name == root.id for c in self.classes)):
            return False  # the file gives that name a value of its own
        found = self.dotted(node)
        return bool(found) and found <= set(_KNOWN_BASES)

    def makes_task(self, node: ast.AST) -> bool:
        return self.is_base(node) or (isinstance(node, ast.Name) and node.id in self.task_names)


def _class_unusual(task: TaskFile) -> bool:
    """The file's task is not plainly built on OSWorld's BaseTask."""
    plain: set[str] = set()  # classes of this file whose every base can be seen
    for cls in task.classes:
        if not cls.keywords and all(
            task.makes_task(base) or getattr(base, "id", "") in plain | {"object"} for base in cls.bases
        ):
            plain.add(cls.name)
    for cls in task.task_classes:
        if cls.decorator_list or cls.name not in plain:
            return True
    for node in _walk(task.tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "type" and len(node.args) == 3:
            return True
        if isinstance(node, ast.Attribute) and node.attr in ("__bases__", "__class__"):
            if not isinstance(node.ctx, ast.Load):
                return True

    def builds(value: ast.expr | None) -> bool:
        """A thing the task loader can call, or call the result of, to get a BaseTask."""
        if value is None:
            return False
        if isinstance(value, ast.Lambda):
            return builds(value.body)
        if isinstance(value, ast.Call):
            if _last_name(value.func) == "partial" and value.args:
                return builds(value.args[0])
            return builds(value.func)
        return task.makes_task(value) or getattr(value, "id", "") == "TASK_CLASS"

    # The names the loader looks for (OSWorld's task_loader.py).
    loader = ("TASK_CLASS", "Task", "get_task")
    for node in _walk(task.tree):
        for alias, _target, _full in _import_bindings(node, _TASK_PACKAGE):
            if alias in loader and not (task.dotted(ast.Name(alias, ast.Load())) <= set(_KNOWN_BASES)):
                return True
    assigned: dict[str, list[ast.expr]] = {}
    for node in _walk(task.tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if isinstance(target, ast.Name):
                    assigned.setdefault(target.id, []).append(node.value)
    plain_targets = {
        id(target)
        for node in _walk(task.tree) if isinstance(node, (ast.Assign, ast.AnnAssign))
        for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
    }
    for node in _walk(task.tree):  # `TASK_CLASS, x = ...` and the like
        if isinstance(node, ast.Name) and node.id in loader and not isinstance(node.ctx, ast.Load):
            if id(node) not in plain_targets:
                return True
    for name in loader:
        for value in assigned.get(name, []):
            if not builds(value):
                return True
    if any(cls.name in loader and cls.name not in task.task_names for cls in task.classes):
        return True
    for function in task.functions:
        if function.name != "get_task":
            continue
        for node in _walk(function):
            if not isinstance(node, ast.Return):
                continue
            returned = node.value
            if isinstance(returned, ast.Name) and len(assigned.get(returned.id, [])) == 1:
                returned = assigned[returned.id][0]
            if not (isinstance(returned, ast.Call) and builds(returned)):
                return True

    if task.task_classes or any(
        isinstance(node, ast.Call) and task.is_base(node.func) for node in _walk(task.tree)
    ):
        return False
    # Task data written as a dict, with no class that could be something else.
    data = any(
        isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Dict)
        and "instruction" in {_text_of(key) for key in node.value.keys}
        for node in _module_level(task.tree)
    )
    return not data or any(cls.bases for cls in task.classes)


def _machine_settings(task: TaskFile) -> Iterator[tuple[str, ast.expr, ast.AST]]:
    """Every place a task sets one of the machine or simulator fields that can be judged: (name, value, where)."""
    for cls in task.task_classes:
        for item in cls.body:
            if isinstance(item, (ast.Assign, ast.AnnAssign)) and item.value is not None:
                for target in item.targets if isinstance(item, ast.Assign) else [item.target]:
                    if isinstance(target, ast.Name):
                        yield target.id, item.value, target
    task_names = task.task_names | {"BaseTask", "MultiPhaseTask", "TASK_CLASS", "__init__"}
    for node in _walk(task.tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if isinstance(target, ast.Attribute) and getattr(target.value, "id", "") == "self":
                    yield target.attr, node.value, target
                elif isinstance(target, ast.Subscript) and getattr(target.value, "id", "") == "self":
                    if isinstance(target.slice, ast.Constant):
                        yield str(target.slice.value), node.value, target
        elif isinstance(node, ast.Call) and (_last_name(node.func) in task_names or task.is_base(node.func)):
            for keyword in node.keywords:
                if keyword.arg:
                    yield keyword.arg, keyword.value, keyword
        elif isinstance(node, ast.Dict):
            keys = [_text_of(k) for k in node.keys]
            if "instruction" in keys:  # task data written as a dict
                for key, value, written in zip(keys, node.values, node.keys):
                    if key is not None and written is not None:
                        yield key, value, written


def _scoped(tree: ast.Module) -> Iterator[tuple[ast.AST, ast.ClassDef | None]]:
    """Every node that runs, with the class whose body it is in (None at module level or in a function)."""
    stack: list[tuple[ast.AST, ast.ClassDef | None]] = [(tree, None)]
    while stack:
        node, owner = stack.pop()
        yield node, owner
        inner = owner
        if isinstance(node, ast.ClassDef):
            inner = node
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ListComp, ast.SetComp,
                               ast.DictComp, ast.GeneratorExp)):
            inner = None
        stack.extend((child, inner) for child in _children(node))


def _task_related(task: TaskFile) -> set[int]:
    """The classes whose body can give a task a field: task classes, their bases and the classes inside them."""
    classes = [node for node in _walk(task.tree) if isinstance(node, ast.ClassDef)]
    bases = {
        id(cls): {_last_name(n) for base in cls.bases for n in ast.walk(base) if isinstance(n, (ast.Name, ast.Attribute))}
        for cls in classes
    }
    related = {id(cls) for cls in task.task_classes}
    names = set(task.task_names)
    size = -1
    while size != len(related):
        size = len(related)
        for cls in classes:
            if bases[id(cls)] & names or any(task.is_base(base) for base in cls.bases):
                related.add(id(cls))
                names.add(cls.name)
            if id(cls) in related:
                related |= {id(other) for other in classes if other.name in bases[id(cls)]}
                related |= {id(inner) for inner in ast.walk(cls) if isinstance(inner, ast.ClassDef)}
    return related


def _sets_fields(task: TaskFile, func: ast.expr, local_kwargs: set[str]) -> bool:
    """A call whose arguments can end up as the task's fields."""
    return (
        _last_name(func) in ("dict", "update", "type", "__init__", "__class__", "setdefault", "replace", "partial", "cls")
        or task.makes_task(func) or _last_name(func) in local_kwargs
        or (isinstance(func, ast.Name) and func.id in task.stored)
        or not isinstance(func, (ast.Name, ast.Attribute))
    )


def _fed_dicts(task: TaskFile, local_kwargs: set[str]) -> set[int]:
    """The dicts that can reach a task's fields: what is passed by `**`, `|` or to a setter (or along with the
    task itself), followed back through names, attributes and the file's own functions. Other dicts are data."""
    nodes = list(_walk(task.tree))
    stored: dict[str, list[ast.expr]] = {}  # name or attribute -> what is put in it
    returns: dict[str, list[ast.expr]] = {}
    params: dict[str, list[str]] = {}  # parameter -> the functions that have it
    passed: dict[str, list[ast.expr]] = {}  # function -> what calls hand it

    def put(target: ast.AST, value: ast.expr) -> None:
        for node in ast.walk(target):
            if isinstance(node, (ast.Name, ast.Attribute)) and not isinstance(node.ctx, ast.Load):
                stored.setdefault(_last_name(node), []).append(value)
        while isinstance(target, ast.Subscript):
            target = target.value
            stored.setdefault(_last_name(target), []).append(value)

    owners = {"self", "task"}
    for node in nodes:
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)) and node.value is not None:
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                put(target, node.value)
                if isinstance(node.value, ast.Call) and task.makes_task(node.value.func):
                    owners.add(_last_name(target))
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            put(node.target, node.iter)
        elif isinstance(node, ast.withitem) and node.optional_vars is not None:
            put(node.optional_vars, node.context_expr)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            positional = node.args.posonlyargs + node.args.args
            for arg in positional + node.args.kwonlyargs + [node.args.vararg, node.args.kwarg]:
                if arg is not None:
                    params.setdefault(arg.arg, []).append(node.name)
            for arg, default in zip(positional[::-1], node.args.defaults[::-1]):
                stored.setdefault(arg.arg, []).append(default)
            for arg, kw_default in zip(node.args.kwonlyargs, node.args.kw_defaults):
                if kw_default is not None:
                    stored.setdefault(arg.arg, []).append(kw_default)
            for inner in _walk(node):
                if isinstance(inner, (ast.Return, ast.Yield, ast.YieldFrom)) and inner.value is not None:
                    returns.setdefault(node.name, []).append(inner.value)

    queue: list[ast.expr] = []
    for node in nodes:
        if isinstance(node, ast.Call):
            given = [*node.args, *(k.value for k in node.keywords)]
            passed.setdefault(_last_name(node.func), []).extend(given)
            if isinstance(node.func, ast.Attribute) and node.func.attr in _MUTATORS:
                put(ast.Subscript(node.func.value, ast.Constant(0), ast.Store()), ast.Tuple(given, ast.Load()))
            if _sets_fields(task, node.func, local_kwargs) or any(_last_name(a) in owners for a in node.args):
                queue += given
        elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.BitOr):
            queue.append(node.value)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            queue += [node.left, node.right]
        elif isinstance(node, ast.Dict):
            queue += [value for key, value in zip(node.keys, node.values) if key is None]
    # `__init__` is called under its class's name.
    for node in nodes:
        if isinstance(node, ast.ClassDef):
            passed.setdefault("__init__", []).extend(passed.get(node.name, []))

    fed: set[int] = set()
    followed: set[str] = set()
    calls: set[str] = set()
    while queue:
        for node in ast.walk(queue.pop()):
            if isinstance(node, ast.Dict):
                fed.add(id(node))
            elif isinstance(node, ast.Call) and (name := _last_name(node.func)) not in calls:
                calls.add(name)
                queue += returns.get(name, [])
            if isinstance(node, (ast.Name, ast.Attribute)) and (name := _last_name(node)) not in followed:
                followed.add(name)
                queue += stored.get(name, [])
                for function in params.get(name, []) if name not in ("self", "cls") else []:
                    queue += passed.get(function, [])
    return fed


def _setting_sites(task: TaskFile) -> Iterator[tuple[str, ast.expr | None, ast.AST]]:
    """Every place that writes a name of a machine field somewhere it could become a setting."""
    local_kwargs = {
        node.name for node in _walk(task.tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.args.kwarg is not None
    }
    values: dict[int, ast.expr] = {}
    for node in _walk(task.tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                values[id(target)] = node.value
    related = _task_related(task)
    fed = _fed_dicts(task, local_kwargs)
    bare: set[int] = set()  # `image: str` without a value sets nothing
    for node, owner in _scoped(task.tree):
        in_task = owner is not None and id(owner) in related
        if isinstance(node, ast.AnnAssign) and node.value is None:
            bare.add(id(node.target))
        elif isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            if in_task and id(node) not in bare:  # a local of a function is not a setting
                yield node.id, values.get(id(node)), node
        elif isinstance(node, ast.Attribute) and not isinstance(node.ctx, ast.Load):
            yield node.attr, values.get(id(node)), node
        elif isinstance(node, ast.Subscript) and not isinstance(node.ctx, ast.Load):
            if (key := _text_of(node.slice)) is not None:
                yield key, values.get(id(node)), node
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if in_task:
                yield node.name, None, node
        elif isinstance(node, ast.alias):
            if in_task:
                yield node.asname or node.name, None, node
        elif isinstance(node, ast.Dict) and id(node) in fed:
            for written, value in zip(node.keys, node.values):
                if written is not None and (key := _text_of(written)) is not None:
                    yield key, value, written
        elif isinstance(node, ast.Call):
            name = _last_name(node.func)
            if _sets_fields(task, node.func, local_kwargs):
                for keyword in node.keywords:
                    if keyword.arg:
                        yield keyword.arg, keyword.value, keyword
            if name in ("setattr", "__setattr__", "__setitem__", "setdefault"):
                for i, arg in enumerate(node.args):
                    if (key := _text_of(arg)) is not None:
                        yield key, node.args[i + 1] if i + 1 < len(node.args) else None, arg
            if name in ("dict", "update"):
                for pair in (n for arg in node.args for n in ast.walk(arg)):
                    if isinstance(pair, (ast.Tuple, ast.List)) and len(pair.elts) == 2:
                        if (key := _text_of(pair.elts[0])) is not None:
                            yield key, pair.elts[1], pair


def _unjudged_setting(task: TaskFile) -> bool:
    """A machine field is set somewhere that was not judged, to something that may matter."""
    judged = {id(where) for _name, _value, where in _machine_settings(task)}
    return any(
        name in _MACHINE_ATTRS and id(where) not in judged
        and (value is None or not isinstance(value, ast.Constant) or _setting_reasons(name, value) is not None)
        for name, value, where in _setting_sites(task)
    )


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


def _env_unclear(task: TaskFile) -> bool:
    """An environment variable read that is not on the small allowlist, under any import alias."""
    def is_environ(node: ast.AST) -> bool:
        names = {_last_name(node)} | {found.rpartition(".")[2] for found in task.dotted(node)}
        return bool(names & {"environ", "environb"})

    def is_getenv(node: ast.AST) -> bool:
        names = {_last_name(node)} | {found.rpartition(".")[2] for found in task.dotted(node)}
        return bool(names & {"getenv", "getenvb"})

    allowed: set[int] = set()
    for node in _walk(task.tree):
        key: ast.expr | None = None
        base: ast.expr | None = None
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == "get" and is_environ(func.value):
                base, key = func.value, node.args[0] if node.args else None
            elif is_getenv(func):
                base, key = func, node.args[0] if node.args else None
            elif _last_name(func) == "getattr" and len(node.args) >= 2:
                if _text_of(node.args[1]) in ("environ", "environb", "getenv", "getenvb"):
                    return True
        elif isinstance(node, ast.Subscript) and is_environ(node.value):
            if isinstance(node.ctx, ast.Load):
                base, key = node.value, node.slice
            else:
                allowed.add(id(node.value))  # setting a variable is not a read
        if base is not None and isinstance(key, ast.Constant) and key.value in _ENV_ALLOWED:
            allowed.add(id(base))
    return any(
        (is_environ(node) or is_getenv(node)) and id(node) not in allowed
        for node in _walk(task.tree)
        if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load)
    )


# --- names, setup steps and ports a task chooses -------------------------------------------------------


def _last_name(node: ast.AST) -> str:
    return str(getattr(node, "attr", getattr(node, "id", "")))


def _text_of(node: ast.AST | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


class Values:
    """What a name in a task file holds, only where the file says it once and never changes it."""

    def __init__(self, task: TaskFile) -> None:
        tree = task.tree
        self.names: dict[str, list[ast.expr | None]] = {}
        self.attrs: dict[str, list[ast.expr]] = {}
        self.changed: set[str] = set()
        self.loops: dict[str, ast.expr] = {}  # loop variable -> what it runs over
        self.owners = {"self", "cls"} | task.task_names
        for name, value, _where in _machine_settings(task):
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
            elif isinstance(node, (ast.For, ast.comprehension)) and isinstance(node.target, ast.Name):
                self.loops[node.target.id] = node.iter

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
        return all(self._step(item) or self._each_step(item) for item in node.elts)

    def _step(self, node: ast.expr) -> bool:
        step = self.fields(node)
        return step is not None and "type" in step and _text_of(self.follow(step["type"])) is not None

    def _each_step(self, node: ast.expr) -> bool:
        """The variable of `for s in STEPS`, where every item of the written-out STEPS is a readable step."""
        if not isinstance(node, ast.Name) or node.id in self.changed or len(self.names.get(node.id, [])) != 1:
            return False
        if node.id not in self.loops:
            return False
        items = self.follow(self.loops[node.id])
        return isinstance(items, (ast.List, ast.Tuple)) and all(self._step(item) for item in items.elts)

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


def _helper_unclear(task: TaskFile, index: Index, values: Values) -> set[str]:
    """Calls into the checkout whose choice of metric, getter or setup step cannot be read."""
    nodes = list(_walk(task.tree))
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

    for name, value, _where in _machine_settings(task):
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


def _joins_text(node: ast.expr) -> bool:
    """A `+` chain with a written-out string in it; any other `+` may be number addition."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _joins_text(node.left) or _joins_text(node.right)
    return isinstance(node, ast.JoinedStr) or _text_of(node) is not None


def _pieces(node: ast.expr, seen: set[int]) -> list[ast.expr]:
    """The parts of an f-string or a `+` chain, in order; `str(x)` counts as x.

    A worked-out value put into a string, or one with a format spec or conversion, stays one part.
    """
    seen.add(id(node))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _pieces(node.left, seen) + _pieces(node.right, seen)
    if isinstance(node, ast.JoinedStr):
        return [piece for value in node.values for piece in _pieces(value, seen)]
    if isinstance(node, ast.FormattedValue):
        if node.format_spec is not None or node.conversion != -1:
            return [node]
        inner = node.value
    elif isinstance(node, ast.Call) and getattr(node.func, "id", "") == "str" and len(node.args) == 1:
        inner = node.args[0]
    else:
        return [node]
    if isinstance(inner, ast.BinOp) and not _joins_text(inner):
        return [inner]
    return _pieces(inner, seen)


def _address_test(values: Values) -> Callable[[ast.AST], bool]:
    """Whether a node is the machine's address (`vm_ip`, "0.0.0.0", or a name that only ever holds one)."""
    aliases = {"vm_ip"}

    def is_address(node: ast.AST) -> bool:
        if isinstance(node, ast.Constant):
            return node.value == "0.0.0.0"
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
    return is_address


def _port_problems(tree: ast.Module, values: Values) -> set[str]:
    """Which ports of the machine the task reaches: any of "ports" and "unknown port"."""
    nodes = list(_walk(tree))
    is_address = _address_test(values)

    out: set[str] = set()
    done: set[int] = set()  # address uses already judged
    inside: set[int] = set()  # parts of a string already looked at as a whole
    ported: set[int] = set()  # strings ending "{vm_ip}:" or "0.0.0.0:" whose port is the next part
    # The file's own functions may add a port of their own to an address they are given.
    functions = {n.name for n in nodes if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    local = functions | {n.name for n in nodes if isinstance(n, ast.ClassDef)}
    local |= {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    woven: set[int] = set()  # calls and argument groups where neighbours do not say which port is used
    for node in nodes:
        if isinstance(node, ast.Call):
            if _last_name(node.func) in _WEAVERS:
                woven.add(id(node))
                woven |= {id(n) for arg in node.args for n in ast.walk(arg)}
            elif _last_name(node.func) in local:
                woven.add(id(node))
            given = [*node.args, *(k.value for k in node.keywords)]
            if any(_last_name(arg) in functions for arg in given):  # one of them is handed on with its arguments
                woven.add(id(node))
                woven |= {id(n) for arg in given for n in ast.walk(arg)}
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
            woven |= {id(n) for n in ast.walk(node.right)}
    for node in nodes:  # outer nodes come first
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _ADDRESS_NO_PORT_RE.search(node.value) or any(
                int(port) not in CONTAINER_PORTS for port in _ADDRESS_PORT_RE.findall(node.value)
            ):
                out.add("ports")
            for found in _PLACEHOLDER_RE.finditer(node.value):
                if not (id(node) in ported and node.value[found.end():] == ":"):
                    out.add("unknown port")
        if not isinstance(node, (ast.BinOp, ast.JoinedStr)) or id(node) in inside:
            continue
        pieces = _pieces(node, inside)
        texts = [_text_of(piece) for piece in pieces]

        def closed(j: int) -> bool:  # nothing from part j on can add to a port before it
            return j >= len(pieces) or (texts[j] or "").startswith(("/", "?", "#"))

        for i, piece in enumerate(pieces):
            after = texts[i + 1] if i + 1 < len(pieces) else None
            then = pieces[i + 2] if i + 2 < len(pieces) else None
            text = texts[i]
            if text is not None and text.endswith(("0.0.0.0:", "{vm_ip}:")) and i + 1 < len(pieces):
                out.add(_port(pieces[i + 1], values) if closed(i + 2) else "unknown port")
                ported.add(id(piece))
            if text is not None and _PORT_AT_END_RE.search(text) and not closed(i + 1):
                out.add("unknown port")
            if not is_address(piece):
                continue
            done.add(id(piece))
            digits = re.match(r":(\d+)", after or "")
            if digits and after is not None:
                cut_short = digits.end() == len(after) and not closed(i + 2)
                out.add("unknown port" if cut_short else _port(ast.Constant(int(digits.group(1))), values))
            elif after == ":" and then is not None:
                out.add(_port(then, values) if closed(i + 3) else "unknown port")
            else:
                url = "://" in "".join(t or " " for t in texts[:i])
                ends = i + 1 == len(pieces) or (after or "").startswith(("/", "?", "#"))
                out.add("ports" if url and ends else "unknown port")  # no port in a URL means 80 or 443

    for node in nodes:
        if id(node) in woven:
            continue  # an address in here stays unjudged, so it is an unknown port
        if isinstance(node, (ast.Tuple, ast.List)) and len(node.elts) == 2 and is_address(node.elts[0]):
            done.add(id(node.elts[0]))
            out.add(_port(node.elts[1], values))
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "replace" and any(
                is_address(part) or (_ADDRESS_PORT_RE.search(_text_of(part) or "") is not None)
                for part in ast.walk(values.follow(node.func.value))
                if isinstance(part, ast.expr)
            ):
                out.add("unknown port")  # the address or its port may be rewritten
            named = [k.value for k in node.keywords if k.arg and (k.arg == "port" or k.arg.endswith("_port"))]
            for i, arg in enumerate(node.args + [k.value for k in node.keywords]):
                following = node.args[i + 1 : i + 2]
                if is_address(arg) and (ports := named + following):
                    done.add(id(arg))
                    out |= {_port(port, values) for port in ports}
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None and is_address(node.value):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if all(isinstance(t, ast.Name) and is_address(ast.Name(t.id, ast.Load())) for t in targets):
                done.add(id(node.value))
    if any(is_address(node) and id(node) not in done for node in nodes):
        out.add("unknown port")
    return out - {""}


def _url_text(node: ast.expr, values: Values, is_address: Callable[[ast.AST], bool], depth: int = 0) -> str:
    """The text of a URL as far as the file says it (see _OWN_URL_RE for the placeholders)."""
    if depth > 8:
        return "\x01"
    if is_address(node):
        return "\x00"
    node = values.follow(node)
    if is_address(node):
        return "\x00"

    def more(part: ast.expr) -> str:
        return _url_text(part, values, is_address, depth + 1)

    if (text := _text_of(node)) is not None:
        return re.sub("[\x00-\x02]", "?", text)
    if isinstance(node, ast.Attribute) and node.attr in _SERVER_ATTRS:
        return "\x02"
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return more(node.left) + more(node.right)
    if isinstance(node, ast.JoinedStr):
        return "".join(more(value) for value in node.values)
    if isinstance(node, ast.FormattedValue):
        return more(node.value)
    if isinstance(node, ast.Call):
        if getattr(node.func, "id", "") == "str" and len(node.args) == 1:
            return more(node.args[0])
    return "\x01"


def _network_lib(name: str) -> bool:
    return any(name == lib or name.startswith(lib + ".") for lib in _NETWORK_LIBS)


def _network_problems(task: TaskFile, values: Values) -> set[str]:
    """Network calls the task makes itself, and server addresses it takes apart: "network call", "unknown port"."""
    nodes = list(_walk(task.tree))
    is_address = _address_test(values)
    calls = {id(node.func): node for node in nodes if isinstance(node, ast.Call)}
    inner = {id(node.value) for node in nodes if isinstance(node, ast.Attribute)}
    out: set[str] = set()
    url_start: set[int] = set()  # server addresses used as the start of a URL, as they are

    def own(node: ast.expr) -> bool:
        node = values.follow(node)
        if isinstance(node, (ast.Tuple, ast.List)) and node.elts:  # (host, port)
            node = node.elts[0]
        elif isinstance(node, ast.Call) and task.dotted(node.func) == {"urllib.request.Request"}:
            address = next((k.value for k in node.keywords if k.arg == "url"), node.args[0] if node.args else None)
            return address is not None and own(address)
        return _OWN_URL_RE.fullmatch(_url_text(node, values, is_address)) is not None

    def readable(call: ast.Call, name: str) -> bool:
        function = name.rpartition(".")[2]
        if function not in _NETWORK_CALLS or any(isinstance(a, ast.Starred) for a in call.args):
            return False
        if any(k.arg is None or k.arg in ("proxy", "proxies") for k in call.keywords):
            return False
        at = 1 if function in ("request", "stream") else 0
        addresses = [k.value for k in call.keywords if k.arg in ("url", "uri", "host", "address")]
        addresses += call.args[at : at + 1]
        if not addresses or not all(own(address) for address in addresses):
            return False
        url_start.update(id(address) for address in addresses)
        return True

    for node in nodes:
        if isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names):
            if _network_lib(node.module or ""):
                out.add("network call")
        if not isinstance(node, (ast.Name, ast.Attribute)) or id(node) in inner:
            continue
        if not isinstance(node.ctx, ast.Load):
            continue
        for name in task.dotted(node):
            if name in ("urllib", "http"):  # the package itself handed on: what is used of it cannot be seen
                out.add("network call")
            if not _network_lib(name):
                continue
            last = name.rpartition(".")[2]
            call = calls.get(id(node))
            # An exception to catch or a constant such as socket.AF_INET reaches nothing (`ftplib.FTP()` does).
            if ((last.isupper() and call is None) or last.endswith(("Error", "Exception", "Timeout", "Warning"))
                    or ".codes." in name):
                continue
            if call is None or not readable(call, name):
                out.add("network call")

    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        if {_last_name(node.func), *(n.rpartition(".")[2] for n in task.dotted(node.func))} & _READERS:
            for arg in [*node.args, *(k.value for k in node.keywords)]:
                address = _url_text(arg, values, is_address)
                if re.match(r"https?://", address, re.IGNORECASE) and not _OWN_URL_RE.fullmatch(address):
                    out.add("network call")

    seen: set[int] = set()
    for node in nodes:  # outer nodes come first
        if isinstance(node, (ast.BinOp, ast.JoinedStr)) and id(node) not in seen:
            pieces = _pieces(node, seen)
            if len(pieces) > 1 and (_text_of(pieces[1]) or "").startswith(("/", "?")):
                url_start.add(id(pieces[0]))
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            if node.attr in _HIDDEN_ADDRESS_ATTRS:
                out.add("unknown port")
        if isinstance(node, ast.Call) and _last_name(node.func) == "getattr" and len(node.args) >= 2:
            if _text_of(node.args[1]) in (*_HIDDEN_ADDRESS_ATTRS, *_SERVER_ATTRS):
                out.add("unknown port")
    for node in nodes:
        if isinstance(node, ast.Attribute) and node.attr in _SERVER_ATTRS and isinstance(node.ctx, ast.Load):
            if id(node) not in url_start:
                out.add("unknown port")

    # A `vm_ip` that the file fills with something else is not the machine.
    params = {
        node.name: [a.arg for a in node.args.posonlyargs + node.args.args]
        for node in nodes if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    for node in nodes:
        given: list[ast.expr] = []
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(getattr(t, "id", getattr(t, "attr", "")) == "vm_ip" for t in targets):
                given.append(node.value)
        elif isinstance(node, ast.Call):
            given += [k.value for k in node.keywords if k.arg == "vm_ip"]
            names = params.get(_last_name(node.func), [])
            if names[:1] in (["self"], ["cls"]) and isinstance(node.func, ast.Attribute):
                names = names[1:]
            given += [arg for name, arg in zip(names, node.args) if name == "vm_ip"]
        if not all(is_address(value) for value in given):
            out.add("unknown port")
    return out


def _expander(task: TaskFile) -> Callable[[ast.AST], set[str]]:
    """`task.dotted`, also following a module the file gives another name by assignment."""
    aliases: dict[str, set[str]] = {}

    def expand(node: ast.AST) -> set[str]:
        out = task.dotted(node)
        names: list[str] = []
        while isinstance(node, ast.Attribute):
            names.insert(0, node.attr)
            node = node.value
        if isinstance(node, ast.Name):
            out |= {".".join([found, *names]) for found in aliases.get(node.id, ())}
        return out

    pairs: list[tuple[ast.expr, ast.expr]] = []
    for node in _walk(task.tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if isinstance(target, (ast.Tuple, ast.List)) and isinstance(node.value, (ast.Tuple, ast.List)):
                    pairs += zip(target.elts, node.value.elts)
                else:
                    pairs.append((target, node.value))
    changed = True
    while changed:
        changed = False
        for target, value in pairs:
            if isinstance(target, ast.Name):
                new = (expand(value) & set(_ALIASED_MODULES)) - aliases.get(target.id, set())
                if new:
                    aliases.setdefault(target.id, set()).update(new)
                    changed = True
    return expand


def _is_program(name: str) -> bool:
    return bool(_PROGRAM_CALL_RE.fullmatch(name)) or any(
        name == module or name.startswith(module + ".") for module in _PROGRAM_MODULES
    )


def _starts_program(task: TaskFile, expand: Callable[[ast.AST], set[str]]) -> bool:
    """The file itself starts a program or a browser on the host."""
    for node in _walk(task.tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias, target, full in _import_bindings(node, _TASK_PACKAGE):
                if _is_program(full) or _is_program(".".join(target)):
                    return True
                if alias == "*" and full in _ALIASED_MODULES and full != "sys":
                    return True
        elif isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load):
            if _last_name(node) in _LOOP_PROGRAM_METHODS or any(map(_is_program, expand(node))):
                return True
        elif isinstance(node, ast.Call) and _last_name(node.func) == "getattr" and len(node.args) >= 2:
            if (name := _text_of(node.args[1])) is not None:
                if any(_is_program(f"{found}.{name}") for found in expand(node.args[0])):
                    return True
    return False


def _dynamic(task: TaskFile, expand: Callable[[ast.AST], set[str]]) -> set[str]:
    """Code that picks what to run or set while it runs: any of "dynamic code" and "dynamic getattr"."""
    nodes = list(_walk(task.tree))
    called = {id(node.func) for node in nodes if isinstance(node, ast.Call)}
    out: set[str] = set()
    for node in nodes:
        if isinstance(node, (ast.Name, ast.Attribute)):
            name = _last_name(node)
            full = expand(node) | {name}
            if name in ("__import__", "__builtins__", "builtins", "__dict__", "__globals__", "__subclasses__"):
                out.add("dynamic code")
            if full & {"sys.modules", "operator.attrgetter", "operator.methodcaller", "attrgetter", "methodcaller"}:
                out.add("dynamic code")
            if isinstance(node, ast.Name) and name in ("exec", "eval", "compile", "vars", "globals", "locals"):
                if isinstance(node.ctx, ast.Load) and name not in task.stored:
                    out.add("dynamic code")
            if name in ("__getattribute__", "__getattr__"):
                out.add("dynamic getattr")
            if isinstance(node, ast.Name) and name in ("getattr", "setattr", "delattr"):
                if isinstance(node.ctx, ast.Load) and id(node) not in called:
                    out.add("dynamic getattr")  # handed on, so the name it gets cannot be seen
        if isinstance(node, ast.Call) and _last_name(node.func) in ("getattr", "setattr", "delattr", "__setattr__"):
            names = node.args[1:2]
            if _last_name(node.func) == "__setattr__":
                names = node.args[-2:-1]
            if not names or _text_of(names[0]) is None:
                out.add("dynamic getattr")
            elif _text_of(names[0]) == "__dict__" or (
                _text_of(names[0]) == "modules" and "sys" in expand(node.args[0])
            ):
                out.add("dynamic code")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for _alias, _target, full_name in _import_bindings(node, _TASK_PACKAGE):
                if full_name.split(".")[0] in ("importlib", "builtins", "runpy", "pkgutil"):
                    out.add("dynamic code")
    return out


def _unread_fields(task: TaskFile, values: Values) -> bool:
    """Fields handed to the task from something the file does not write out, so any machine field may be in it."""
    varargs = {
        node.args.kwarg.arg for node in _walk(task.tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.args.kwarg is not None
    }  # a `**kwargs` passed through: what callers put in it is read where they call
    owners = values.owners | {"task"} | {
        name for name, bound in values.names.items()
        if any(isinstance(value, ast.Call) and task.makes_task(value.func) for value in bound)
    }
    for node in _walk(task.tree):
        # A field whose name is worked out while the task runs may be any machine field.
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
            if _last_name(node.value) in owners and not isinstance(node.slice, ast.Constant):
                return True
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in ("setdefault", "__setitem__"):
            if _last_name(func.value) in owners and node.args and not isinstance(node.args[0], ast.Constant):
                return True
        given: list[ast.expr] = []
        if _last_name(func) in task.task_names | {"__init__", "TASK_CLASS"} or task.is_base(func):
            given += [k.value for k in node.keywords if k.arg is None]
        if isinstance(func, ast.Attribute) and func.attr == "update" and getattr(func.value, "id", "") == "self":
            given += node.args + [k.value for k in node.keywords if k.arg is None]
        if any(getattr(value, "id", "") not in varargs and values.fields(value) is None for value in given):
            return True
    return False


def _step_types(task: TaskFile, values: Values) -> set[str]:
    """The words of _STEP_ONLY_WORDS the file writes as the "type" of a setup step."""
    written: list[ast.expr] = []
    for node in _walk(task.tree):
        if isinstance(node, ast.Dict):
            written += [value for key, value in zip(node.keys, node.values) if _text_of(key) == "type"]
        elif isinstance(node, ast.Call) and getattr(node.func, "id", "") == "dict":
            written += [keyword.value for keyword in node.keywords if keyword.arg == "type"]
        elif isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Subscript) and _text_of(t.slice) == "type" for t in node.targets):
                written.append(node.value)
    return {word for value in written if (word := _text_of(values.follow(value))) in _STEP_ONLY_WORDS}


def _too_deep(tree: ast.AST) -> bool:
    """Nested further than _MAX_DEPTH (a long `a.b.c` chain is), where reading it takes quadratic time."""
    stack = [(tree, 0)]
    while stack:
        node, depth = stack.pop()
        if depth > _MAX_DEPTH:
            return True
        stack.extend((child, depth + 1) for child in ast.iter_child_nodes(node))
    return False


def _unread() -> tuple[set[str], set[str]]:
    return {"unclear"}, {"could not be read"}


def classify(source: bytes, index: Index) -> tuple[set[str], set[str]]:
    """(the reasons a task cannot run yet, empty when it can; why it is `unclear`, words from UNCLEAR)."""
    if len(source) > _MAX_SOURCE_BYTES:
        return _unread()
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return {"unclear"}, {"syntax"}
    if _too_deep(tree):
        return _unread()
    scan = index.scan([tree], "<task>", _TASK_PACKAGE, {})
    reasons = set(scan.reasons)
    unclear = set(scan.unclear)
    task = TaskFile(tree, index)
    if tree.body and _class_unusual(task):
        unclear.add("unusual task class")
    if _env_unclear(task):
        unclear.add("environment read")
    expand = _expander(task)
    unclear |= _dynamic(task, expand)
    if _starts_program(task, expand):
        unclear.add("starts a program")
    values = Values(task)
    unclear |= _helper_unclear(task, index, values)
    ports = _port_problems(tree, values) | _network_problems(task, values)
    if "ports" in ports:
        reasons.add("ports")
    unclear |= ports - {"ports"}
    for edge in scan.edges:
        reasons |= index.tainted.get(edge, set())

    for node in _walk(tree):
        name = getattr(node, "attr", getattr(node, "id", None))
        if isinstance(node, (ast.Attribute, ast.Name)):
            if name == "MultiPhaseTask" or _PHASE_BASE in task.dotted(node):
                reasons.add("phases")
            if name == "get_phases" and not isinstance(node.ctx, ast.Load):
                reasons.add("phases")
        if isinstance(node, ast.Attribute):
            reasons |= index.string_names.get(node.attr, set()) if node.attr.endswith("_setup") else set()
            reasons |= index.tainted.get(("desktop_env.controllers.setup", f"SetupController.{node.attr}"), set())
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name == "get_phases":
                reasons.add("phases")
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str):
                if node.value not in _STEP_ONLY_WORDS:
                    reasons |= index.string_names.get(node.value, set())
                    reasons |= index.string_names.get("get_" + node.value, set())
    for word in _step_types(task, values):
        reasons |= index.string_names.get(word, set())
    if _unjudged_setting(task) or _unread_fields(task, values):
        unclear.add("unusual setting")
    for name_, value, _where in _machine_settings(task):
        reason = _setting_reasons(name_, value)
        if reason == "unclear":
            unclear.add("unusual setting")
        elif reason:
            reasons.add(reason)
    if not tree.body:
        unclear.add("empty")
    if unclear:
        reasons.add("unclear")
    return reasons, unclear


def _error_name(exc: Exception) -> str:
    """The class name of one of Python's own errors. Any other name could be made from task content."""
    name, module = type(exc).__name__, type(exc).__module__
    own = module.partition(".")[0] in sys.stdlib_module_names
    return name if own and getattr(sys.modules.get(module), name, None) is type(exc) else "other"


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
            403: "the terms are not accepted yet, access is not approved yet, or the fine-grained token lacks "
                 "the permission to read public gated repositories (403)",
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
    errors: Counter[str] = Counter()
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
        try:
            results[number], why = classify(body, index)
        except Exception as exc:  # one odd file must not stop the run; its message could quote the task
            errors[_error_name(exc)] += 1
            results[number], why = _unread()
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
                if word == "could not be read":
                    for name, count in sorted(errors.items()):
                        say(f"      {name}: {count}")
    if all("could not be read" in why for why in whys):
        raise Stopped("not one task file could be read, so the check itself may be broken")
    say(f"Can run first: {len(eligible)} tasks: {' '.join(eligible) or 'none'}")
    picked = pick(eligible)
    if len(picked) < FIRST_TASKS:
        noun = "task" if len(picked) == 1 else "tasks"
        say(f"Only {len(picked)} {noun} can run, fewer than {FIRST_TASKS}.")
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
        # A parser warning is about task content (it repeats characters of it), so none is shown.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return _run(args.osworld_repo, hub, say, at)
    except Stopped as exc:
        say(f"stopped: {exc}")
        return 1
    except Exception as exc:  # no message and no traceback: either could hold task content
        where = f"stage {at[0]}" + (f", task {at[1]}" if len(at) > 1 else "")
        say(f"stopped: {_error_name(exc)} ({where})")
        return 1
    finally:
        summary = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary and lines:
            with open(summary, "a", encoding="utf-8") as out:
                out.write("\n".join(f"{line}  " for line in lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
