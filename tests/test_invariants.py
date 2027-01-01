"""Static guards for load-bearing CLAUDE.md invariants and lessons from past caught mistakes (no live server, no screen)."""

from __future__ import annotations

import ast
import importlib.metadata
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
PERCEPTION_POLICY_DIRS = [
    SRC / "operon" / "agent" / "perception",
    SRC / "operon" / "agent" / "policy",
    SRC / "operon" / "agent" / "backends",
]

# Attribute / name / import identifiers that mean DOM or accessibility-tree access.
FORBIDDEN_IDENTIFIERS = {
    "locator",
    "frame_locator",
    "query_selector",
    "query_selector_all",
    "wait_for_selector",
    "get_by_role",
    "get_by_text",
    "get_by_label",
    "get_by_placeholder",
    "get_by_test_id",
    "elementFromPoint",
    "elementsFromPoint",
    "accessibility",
    "aria_snapshot",
    "xpath",
    "XPath",
}
# String literals that embed DOM-access code (e.g. a page.evaluate JS payload).
# Docstrings and comments are not scanned for identifiers, only real string constants here.
FORBIDDEN_STRING_RE = re.compile(
    r"elementFromPoint|document\.(querySelector|getElementBy|evaluate)|"
    r"\bxpath\b|aria-snapshot|accessibility\.snapshot|\.locator\(",
    re.IGNORECASE,
)
# (relative posix path, token) -> reason. Currently empty: the scan is clean.
# A real violation must be listed with a reason starting with "KNOWN VIOLATION".
ALLOWLIST: dict[tuple[str, str], str] = {}


def _scan(path: Path) -> list[tuple[str, int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    docstring_nodes: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(
            node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef
        ) and (
            node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
        ):
            docstring_nodes.add(id(node.body[0].value))
    hits: list[tuple[str, int, str]] = []
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Attribute):
            names.append(node.attr)
        elif isinstance(node, ast.Name):
            names.append(node.id)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                names.extend(node.module.split("."))
            names.extend(a.name for a in node.names)
        elif isinstance(node, ast.Import):
            for a in node.names:
                names.extend(a.name.split("."))
        elif isinstance(node, ast.keyword) and node.arg:
            names.append(node.arg)
        for name in names:
            if name in FORBIDDEN_IDENTIFIERS:
                hits.append((name, getattr(node, "lineno", 0), "identifier"))
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docstring_nodes
        ):
            m = FORBIDDEN_STRING_RE.search(node.value)
            if m:
                hits.append((m.group(0), node.lineno, "string"))
    return hits


def test_perception_policy_backends_are_vision_only() -> None:
    violations: list[str] = []
    scanned = 0
    for root in PERCEPTION_POLICY_DIRS:
        assert root.is_dir(), root
        for path in sorted(root.rglob("*.py")):
            scanned += 1
            rel = path.relative_to(SRC).as_posix()
            for token, line, kind in _scan(path):
                if (rel, token) in ALLOWLIST:
                    continue
                violations.append(f"{rel}:{line} {kind} {token!r}")
    assert scanned > 20, "scan found suspiciously few files"
    assert not violations, "DOM/selector/a11y use in vision-only path:\n" + "\n".join(violations)


def test_scanner_detects_violations(tmp_path: Path) -> None:
    bad = tmp_path / "bad.py"
    bad.write_text(
        '"""locator( in a docstring is fine"""\n'
        "def f(page):\n"
        "    page.locator('#x').click()\n"
        "    page.evaluate('document.elementFromPoint(1, 2)')\n",
        encoding="utf-8",
    )
    tokens = {t for t, _, _ in _scan(bad)}
    assert "locator" in tokens
    assert "elementFromPoint" in tokens


def test_browser_manager_does_not_import_ws_stream_at_load() -> None:
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(SRC)!r})\n"
        "import operon.browser.manager\n"
        "assert 'operon.api.ws_stream' not in sys.modules, 'ws_stream imported at load'\n"
    )
    env = {**os.environ, "GEMINI_API_KEY": "fake-test-key", "OPERON_TEST_SAFE_MODE": "true"}
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


# ---------------------------------------------------------------------------
# Lessons from past caught mistakes (KAN-214). Each guard is a pure helper over
# source text/AST, one test over the real tree, and one synthetic-violation test.
# ---------------------------------------------------------------------------


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


# EF BB BF is U+FEFF. ast.parse rejects it, so a utf-8-sig reader hides the file.
_UTF8_BOM = b"\xef\xbb\xbf"
_BOM_SKIP = {".venv", ".git", "node_modules", "__pycache__"}


def _bom_files(root: Path) -> list[str]:
    found: list[str] = []
    for path in sorted(root.rglob("*.py")):
        if any(part in _BOM_SKIP for part in path.parts):
            continue
        if path.read_bytes().startswith(_UTF8_BOM):
            found.append(path.relative_to(root).as_posix())
    return found


def test_python_source_has_no_utf8_bom() -> None:
    found = _bom_files(REPO)
    assert not found, (
        "UTF-8 BOM at the start of a Python file. Strip the EF BB BF bytes and save as UTF-8 "
        "without a BOM: ast.parse fails on the file read as UTF-8 (invalid non-printable "
        "character U+FEFF), which is why a reader used to hide it with utf-8-sig.\n" + "\n".join(found)
    )


def test_bom_guard_detects_violations(tmp_path: Path) -> None:
    bad = tmp_path / "bad.py"
    bad.write_bytes(b"\xef\xbb\xbfprint(1)\n")
    (tmp_path / "ok.py").write_text("print(1)\n", encoding="utf-8")
    assert _bom_files(tmp_path) == ["bad.py"]


def _functions(tree: ast.AST) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    return [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)]


def _own_nodes(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.AST]:
    """Nodes of fn's body, not descending into nested function definitions."""
    out: list[ast.AST] = []
    stack: list[ast.AST] = list(fn.body)
    while stack:
        node = stack.pop()
        out.append(node)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        stack.extend(ast.iter_child_nodes(node))
    return out


def _call_name(call: ast.Call) -> str:
    """Last name of the callee: `a.b.c(...)` -> "c", `f(...)` -> "f"."""
    f = call.func
    if isinstance(f, ast.Attribute):
        return f.attr
    if isinstance(f, ast.Name):
        return f.id
    return ""


def _dotted(node: ast.AST) -> str:
    """Dotted name of a Name/Attribute chain ("subprocess.Popen"), else ""."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return ""


# A. NAVIGATE is guarded (KAN-191, #359): a model-supplied URL must pass is_web_url before goto, and the
# private-address check too (KAN-690).
# The one exception to the second: the sign-in window the person opens for themselves, on their own address.
GOTO_WITHOUT_ADDRESS_CHECK = {("operon/browser_profile_command.py", "_open")}


def _goto_sites_and_violations(source: str, rel: str) -> tuple[list[str], list[str]]:
    sites: list[str] = []
    violations: list[str] = []
    for fn in _functions(ast.parse(source)):
        calls = [n for n in _own_nodes(fn) if isinstance(n, ast.Call)]
        gotos = [c for c in calls if isinstance(c.func, ast.Attribute) and c.func.attr == "goto"]
        if not gotos:
            continue
        required = ["is_web_url"]
        if (rel, fn.name) not in GOTO_WITHOUT_ADDRESS_CHECK:
            required.append("browser_url_refusal")
        missing = [name for name in required if not any(_call_name(c) == name for c in calls)]
        for c in gotos:
            sites.append(f"{rel}:{c.lineno} {fn.name}")
            violations += [f"{rel}:{c.lineno} {fn.name}() calls .goto() without {name}" for name in missing]
    return sites, violations


def test_goto_is_guarded() -> None:
    sites: list[str] = []
    violations: list[str] = []
    for path in sorted((SRC / "operon").rglob("*.py")):
        s, v = _goto_sites_and_violations(_read(path), path.relative_to(SRC).as_posix())
        sites += s
        violations += v
    assert len(sites) >= 2, f"expected browser_native execute + session_reset, found {sites}"
    assert not violations, "unguarded page.goto:\n" + "\n".join(violations)


def test_goto_guard_detects_violations() -> None:
    bad = "async def f(page, u):\n    await page.goto(u)\n"
    web_only = "async def _open(page, u):\n    if not is_web_url(u):\n        return\n    await page.goto(u)\n"
    ok = (
        "async def f(page, u):\n    if not is_web_url(u) or await browser_url_refusal(u):\n        return\n"
        "    await page.goto(u)\n"
    )
    assert len(_goto_sites_and_violations(bad, "bad.py")[1]) == 2
    assert len(_goto_sites_and_violations(web_only, "other.py")[1]) == 1
    assert _goto_sites_and_violations(web_only, "operon/browser_profile_command.py")[1] == []
    # Only that function is excused, and only from the address check.
    assert len(_goto_sites_and_violations(bad.replace(" f(", " _open("), "operon/browser_profile_command.py")[1]) == 1
    assert len(_goto_sites_and_violations(bad, "operon/browser_profile_command.py")[1]) == 2
    assert _goto_sites_and_violations(ok, "ok.py")[1] == []


# A2. The start URL is judged (KAN-197): start_run runs the trust gate's verdict through the
# run's permission mode before it navigates, so `ask` mode and a CONFIRM pause the run.
def _start_url_violations(source: str, rel: str) -> list[str]:
    out: list[str] = []
    found = False
    for fn in _functions(ast.parse(source)):
        if fn.name != "start_run":
            continue
        found = True
        calls = [n for n in _own_nodes(fn) if isinstance(n, ast.Call)]
        judged = [c.lineno for c in calls if _call_name(c) == "apply_permission_mode"]
        if not judged:
            out.append(f"{rel}:{fn.lineno} start_run() never calls apply_permission_mode")
            continue
        navs = [c.lineno for c in calls if _call_name(c) == "execute" and c.lineno < min(judged)]
        if navs:
            out.append(f"{rel}:{navs[0]} start_run() executes before apply_permission_mode")
    if not found:
        out.append(f"{rel}: start_run not found")
    return out


def test_start_url_is_judged_with_permission_mode() -> None:
    rel = "operon/agent/loop.py"
    violations = _start_url_violations(_read(SRC / rel), rel)
    assert not violations, "start URL not judged:\n" + "\n".join(violations)


def test_start_url_guard_detects_violations() -> None:
    bad = "class A:\n    async def start_run(self, r):\n        await self.executor.execute(r)\n"
    late = (
        "class A:\n    async def start_run(self, r):\n        await self.executor.execute(r)\n"
        "        v = apply_permission_mode(r, r, None)\n"
    )
    ok = (
        "class A:\n    async def start_run(self, r):\n        v = apply_permission_mode(r, r, None)\n"
        "        await self.executor.execute(r)\n"
    )
    assert len(_start_url_violations(bad, "bad.py")) == 1
    assert len(_start_url_violations(late, "late.py")) == 1
    assert _start_url_violations(ok, "ok.py") == []


# B. Spawned processes use launch_env (KAN-181, #356): the server's secrets in its own
# environment must not leak into the apps and tools Operon launches.
SPAWN_FILES = [
    SRC / "operon" / "executor" / "desktop.py",
    SRC / "operon" / "executor" / "linux_desktop.py",
    SRC / "operon" / "executor" / "atspi_backend.py",
    SRC / "operon" / "agent" / "tools" / "runner.py",
]
SPAWN_NAMES = {
    "subprocess.Popen",
    "asyncio.create_subprocess_exec",
    "asyncio.create_subprocess_shell",
}


def _spawn_violations(source: str, rel: str) -> list[str]:
    out: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        if _dotted(node.func) in SPAWN_NAMES:
            first = node.args[0] if node.args else None
        elif (
            _call_name(node) == "to_thread"
            and node.args
            and _dotted(node.args[0]) == "subprocess.Popen"
        ):
            first = node.args[1] if len(node.args) > 1 else None
        else:
            continue
        # Allowlist: `taskkill` only kills a pid and runs no user code, so it needs no scrubbed env.
        if isinstance(first, ast.Constant) and first.value == "taskkill":
            continue
        env = next((k.value for k in node.keywords if k.arg == "env"), None)
        if not (isinstance(env, ast.Call) and _call_name(env).endswith("launch_env")):
            out.append(f"{rel}:{node.lineno} spawn without env=launch_env()")
    return out


def test_spawned_processes_use_launch_env() -> None:
    violations: list[str] = []
    for path in SPAWN_FILES:
        violations += _spawn_violations(_read(path), path.relative_to(SRC).as_posix())
    assert not violations, "\n".join(violations)


def test_spawn_guard_detects_violations() -> None:
    assert len(_spawn_violations("subprocess.Popen(cmd)\n", "a.py")) == 1
    assert len(_spawn_violations("subprocess.Popen(cmd, env=os.environ)\n", "a.py")) == 1
    assert len(_spawn_violations("await asyncio.to_thread(subprocess.Popen, cmd)\n", "a.py")) == 1
    assert len(_spawn_violations("await asyncio.create_subprocess_exec('x')\n", "a.py")) == 1
    good = (
        "subprocess.Popen(cmd, env=launch_env())\n"
        "await asyncio.to_thread(subprocess.Popen, cmd, env=_desktop._launch_env())\n"
        "await asyncio.create_subprocess_exec('taskkill', '/F')\n"
    )
    assert _spawn_violations(good, "a.py") == []


# C. Scroll goes through wheel_clicks (KAN-171, #346): pixels are not wheel clicks.
SCROLL_DIRS = [SRC / "operon" / "executor", SRC / "operon" / "environments"]
# (relative posix path, function) -> reason.
SCROLL_ALLOWLIST: dict[tuple[str, str], str] = {
    # The live view receives browser wheel deltas (100 px per notch) and converts them itself.
    ("operon/executor/live_view.py", "user_input"): "converts browser wheel deltas itself",
}


def _scroll_violations(source: str, rel: str) -> tuple[int, list[str]]:
    """Return (functions that scroll, violations)."""
    sites = 0
    out: list[str] = []
    for fn in _functions(ast.parse(source)):
        nodes = _own_nodes(fn)
        scrolls = [
            n.lineno
            for n in nodes
            if isinstance(n, ast.Attribute) and n.attr in {"scroll", "hscroll"}
        ]
        scrolls += [
            n.lineno
            for n in nodes
            if isinstance(n, ast.Constant)
            and isinstance(n.value, str)
            and ("pyautogui.scroll" in n.value or "hscroll" in n.value)
        ]
        if not scrolls:
            continue
        sites += 1
        uses = any(
            (isinstance(n, ast.Name) and n.id == "wheel_clicks")
            or (isinstance(n, ast.Attribute) and n.attr == "wheel_clicks")
            for n in nodes
        )
        if not uses and (rel, fn.name) not in SCROLL_ALLOWLIST:
            out.append(f"{rel}:{min(scrolls)} {fn.name}() scrolls without wheel_clicks")
    return sites, out


def test_scroll_goes_through_wheel_clicks() -> None:
    sites = 0
    violations: list[str] = []
    for root in SCROLL_DIRS:
        for path in sorted(root.rglob("*.py")):
            n, v = _scroll_violations(_read(path), path.relative_to(SRC).as_posix())
            sites += n
            violations += v
    assert sites >= 3, "scan found suspiciously few scroll sites"
    assert not violations, "\n".join(violations)


def test_scroll_guard_detects_violations() -> None:
    bad = "def f(a):\n    pyautogui.scroll(a.scroll_amount)\n"
    assert len(_scroll_violations(bad, "bad.py")[1]) == 1
    bad_str = "def f(a):\n    return f'pyautogui.scroll({a.scroll_amount})'\n"
    assert len(_scroll_violations(bad_str, "bad.py")[1]) == 1
    ok = "def f(a):\n    pyautogui.scroll(wheel_clicks(a.scroll_amount))\n"
    assert _scroll_violations(ok, "ok.py")[1] == []


# D. Tool HTTP client is locked down (KAN-181, #356): no env/proxy trust, no redirects, no bare httpx.get.
TOOLS_DIR = SRC / "operon" / "agent" / "tools"
BARE_HTTPX = {"get", "post", "put", "patch", "delete", "head", "options", "request", "stream"}


def _http_client_violations(source: str, rel: str) -> tuple[int, list[str]]:
    """Return (clients seen, violations)."""
    clients = 0
    out: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        name = _dotted(node.func)
        if name in {"httpx.AsyncClient", "httpx.Client"}:
            clients += 1
            kw = {k.arg: k.value for k in node.keywords}
            for flag in ("trust_env", "follow_redirects"):
                v = kw.get(flag)
                if not (isinstance(v, ast.Constant) and v.value is False):
                    out.append(f"{rel}:{node.lineno} {name}() needs {flag}=False")
        elif name.startswith("httpx.") and name.split(".", 1)[1] in BARE_HTTPX:
            out.append(f"{rel}:{node.lineno} module-level {name}() bypasses the locked-down client")
    return clients, out


def test_tool_http_client_is_locked_down() -> None:
    clients = 0
    violations: list[str] = []
    for path in sorted(TOOLS_DIR.glob("*.py")):
        n, v = _http_client_violations(_read(path), path.relative_to(SRC).as_posix())
        clients += n
        violations += v
    assert clients >= 1, "no httpx client found in agent/tools"
    assert not violations, "\n".join(violations)


def test_http_client_guard_detects_violations() -> None:
    assert len(_http_client_violations("httpx.AsyncClient(timeout=5)\n", "a.py")[1]) == 2
    assert len(_http_client_violations("httpx.Client(trust_env=True, follow_redirects=False)\n", "a.py")[1]) == 1
    assert len(_http_client_violations("httpx.get(url)\n", "a.py")[1]) == 1
    good = "httpx.AsyncClient(timeout=5, trust_env=False, follow_redirects=False)\n"
    assert _http_client_violations(good, "a.py")[1] == []


# CodeQL's init and analyze steps must run the same action version, or analyze fails ("Loaded a configuration file
# for version X, but running version Y"). Dependabot split them into two PRs (#410, #411) and each failed CodeQL, so
# action bumps are grouped into one Dependabot PR and every codeql-action pin must share one ref (#413).
CODEQL_REF_RE = re.compile(r"^github/codeql-action(?:/[\w./-]+)?@(.+)$", re.IGNORECASE)
# The "# vX.Y.Z" comment right after a codeql-action pin on its own `uses:` line (YAML drops comments, so it is read
# from the raw line of a parsed `uses:` value, never from the whole text).
CODEQL_TRAILING_COMMENT_RE = re.compile(r"^\s+#\s*(v[\w.-]+)")
# A Dependabot group key that narrows what it covers; any of these could let a CodeQL bump split again.
NARROWING_GROUP_KEYS = {"exclude-patterns", "update-types", "dependency-type"}
# The dependency names Dependabot could match for the two CodeQL steps (and the repo name it files them under).
CODEQL_DEPENDENCIES = ("github/codeql-action/init", "github/codeql-action/analyze")
CODEQL_REPO = "github/codeql-action"


def _uses_nodes(root: object) -> list:
    """Every step-level ``uses:`` scalar of a composed workflow or action file: ``jobs.<id>.steps[*].uses``,
    ``runs.steps[*].uses`` and a reusable-workflow job's ``jobs.<id>.uses``. A ``uses`` key under ``with:``,
    ``env:`` or anywhere else is data for the step, not an action pin."""
    from yaml.nodes import MappingNode, ScalarNode, SequenceNode

    def get(node: object, key: str) -> object:
        if isinstance(node, MappingNode):
            for k, v in node.value:
                if isinstance(k, ScalarNode) and k.value == key:
                    return v
        return None

    def uses_of(mapping: object) -> list:
        value = get(mapping, "uses")
        return [value] if isinstance(value, ScalarNode) else []

    def steps_of(owner: object) -> list:
        steps = get(owner, "steps")
        if not isinstance(steps, SequenceNode):
            return []
        return [n for item in steps.value for n in uses_of(item)]

    found = steps_of(get(root, "runs"))
    jobs = get(root, "jobs")
    if isinstance(jobs, MappingNode):
        for _name, job in jobs.value:
            found += uses_of(job) + steps_of(job)
    return found


def _codeql_pins(texts: list[str]) -> list[tuple[str, str | None]]:
    """(ref, version comment or None) for every ``github/codeql-action`` step, read from parsed YAML so a ``run:``
    block, a comment or a ``with:`` key that merely mentions the action is never a pin."""
    import yaml

    pins = []
    for text in texts:
        root = yaml.compose(text)
        lines = text.splitlines()
        for node in _uses_nodes(root) if root is not None else []:
            m = CODEQL_REF_RE.match(node.value.strip())
            if not m:
                continue
            line = lines[node.end_mark.line] if node.end_mark.line < len(lines) else ""
            c = CODEQL_TRAILING_COMMENT_RE.match(line[node.end_mark.column :])
            pins.append((m.group(1), c.group(1).lower() if c else None))
    return pins


def _codeql_refs(texts: list[str]) -> set[str]:
    return {ref for ref, _ in _codeql_pins(texts)}


def _codeql_comment_versions(texts: list[str]) -> set[str]:
    return {v for _, v in _codeql_pins(texts) if v}


def _workflow_and_action_files() -> list[Path]:
    github = REPO / ".github"
    return sorted(github.glob("workflows/*.y*ml")) + sorted(github.glob("actions/**/*.y*ml"))


def test_codeql_action_steps_share_one_version() -> None:
    texts = [p.read_text(encoding="utf-8") for p in _workflow_and_action_files()]
    refs = _codeql_refs(texts)
    assert len(refs) <= 1, f"github/codeql-action steps pin different refs: {sorted(refs)}"
    versions = _codeql_comment_versions(texts)
    assert len(versions) <= 1, f"github/codeql-action pins carry different version comments: {sorted(versions)}"


def _steps(*lines: str) -> str:
    """A workflow with one job whose steps are the given YAML lines (each already starting with ``- ``)."""
    return "jobs:\n  a:\n    steps:\n" + "".join(f"    {ln}\n" for ln in lines)


def test_codeql_guard_detects_violations() -> None:
    split = _steps("- uses: github/codeql-action/init@aaa # v1", "- uses: github/codeql-action/analyze@bbb # v2")
    assert _codeql_refs([split]) == {"aaa", "bbb"}
    assert _codeql_comment_versions([split]) == {"v1", "v2"}
    same = _steps("- uses: github/codeql-action/init@aaa", "- uses: github/codeql-action/analyze@aaa")
    assert _codeql_refs([same]) == {"aaa"}
    odd = _steps("- 'uses': 'GitHub/CodeQL-Action/upload-sarif@ccc'", '- "uses": "github/codeql-action@ddd"')
    assert _codeql_refs([odd]) == {"ccc", "ddd"}
    commented = _steps("# - uses: github/codeql-action/init@old # v0", "- uses: github/codeql-action/init@new # v9")
    assert _codeql_refs([commented]) == {"new"}
    assert _codeql_comment_versions([commented]) == {"v9"}
    in_run = _steps("- run: |", "    echo uses: github/codeql-action/init@zzz", "    # uses: github/codeql-action/init@yyy")
    assert _codeql_refs([in_run]) == set()
    # a `run:` line that mentions a pin with a version comment is no pin (raw text used to count it)
    run_comment = _steps("- run: echo github/codeql-action/init@zzz # v7")
    assert _codeql_comment_versions([run_comment]) == set()
    run_pin_and_real = _steps("- run: echo github/codeql-action/init@zzz # v7", "- uses: github/codeql-action/init@aaa # v1")
    assert _codeql_comment_versions([run_pin_and_real]) == {"v1"}
    # a `uses` key under `with:` is data for the step, not a step's action
    with_uses = (
        "jobs:\n  a:\n    steps:\n    - uses: actions/checkout@abc # v4\n"
        "      with:\n        uses: github/codeql-action/init@fff # v8\n"
    )
    assert _codeql_refs([with_uses]) == set()
    assert _codeql_comment_versions([with_uses]) == set()
    real = "jobs:\n  a:\n    steps:\n    - uses: github/codeql-action/init@aaa # v1\n      with: {x: 1}\n"
    assert _codeql_refs([real]) == {"aaa"}
    assert _codeql_comment_versions([real]) == {"v1"}
    composite = "runs:\n  using: composite\n  steps:\n  - uses: github/codeql-action/analyze@bbb # v2\n"
    assert _codeql_refs([composite]) == {"bbb"}
    reusable = "jobs:\n  a:\n    uses: github/codeql-action/init@ccc # v3\n"
    assert _codeql_comment_versions([reusable]) == {"v3"}


def _all_actions_grouped(entry: dict, applies_to: str) -> bool:
    """Whether one group of this entry catches every action, for version or for security updates."""
    for group in (entry.get("groups") or {}).values():
        if not isinstance(group, dict) or group.get("applies-to", "version-updates") != applies_to:
            continue
        if "*" in (group.get("patterns") or []) and not NARROWING_GROUP_KEYS & group.keys():
            return True
    return False


def _directory_glob_matches(pattern: str, path: str) -> bool:
    """Dependabot directory globs: ``*`` stays inside one folder, ``**`` crosses folders."""
    regex = re.escape(pattern.rstrip("/")).replace(r"\*\*", "\0").replace(r"\*", "[^/]*").replace("\0", ".*")
    return re.fullmatch(regex, path) is not None


def _covers_local_actions(entry: dict, name: str) -> bool:
    """Whether a directory of this entry matches the local action's folder ``/.github/actions/<name>``, exactly
    or by glob; a look-alike such as ``/.github/actions-other`` does not count."""
    dirs = [entry.get("directory")] + list(entry.get("directories") or [])
    return any(isinstance(d, str) and _directory_glob_matches(d, f"/.github/actions/{name}") for d in dirs)


def _local_action_names() -> tuple[str, ...]:
    """The real folder names under ``.github/actions/`` (none today)."""
    root = REPO / ".github" / "actions"
    return tuple(sorted(p.name for p in root.iterdir() if p.is_dir())) if root.is_dir() else ()


def _ignore_splits_codeql(entry: dict) -> bool:
    """Whether an ``ignore:`` entry hits one CodeQL step's dependency but not the other, so init and analyze
    could be bumped apart. A pattern naming the repo, or both steps, hits both."""
    from fnmatch import fnmatchcase

    for ignore in entry.get("ignore") or []:
        pattern = str((ignore or {}).get("dependency-name", "*")).lower()
        hits = [fnmatchcase(name, pattern) or fnmatchcase(CODEQL_REPO, pattern) for name in CODEQL_DEPENDENCIES]
        if hits[0] != hits[1]:
            return True
    return False


def _dependabot_problems(config: dict, local_actions: tuple[str, ...] = ()) -> list[str]:
    entries = [u for u in config.get("updates") or [] if u.get("package-ecosystem") == "github-actions"]
    if not entries:
        return ["dependabot.yml has no github-actions entry"]
    problems = [
        f"the github-actions entry needs one group with patterns ['*'] and nothing narrowing it for {kind}"
        for entry in entries
        for kind in ("version-updates", "security-updates")
        if not _all_actions_grouped(entry, kind)
    ]
    problems += [
        "a github-actions entry sets both `directory` and `directories`, which Dependabot rejects"
        for e in entries
        if e.get("directory") is not None and e.get("directories") is not None
    ]
    problems += [
        "a github-actions `ignore:` entry skips only one of codeql-action/init and /analyze"
        for e in entries
        if _ignore_splits_codeql(e)
    ]
    problems += [
        f"no github-actions entry covers .github/actions/{name} (add it to `directories`)"
        for name in local_actions
        if not any(_covers_local_actions(e, name) for e in entries)
    ]
    return problems


def test_dependabot_groups_every_action_bump_into_one_pr() -> None:
    import yaml

    config = yaml.safe_load((REPO / ".github" / "dependabot.yml").read_text(encoding="utf-8"))
    problems = _dependabot_problems(config, local_actions=_local_action_names())
    assert not problems, "; ".join(problems) + " (so CodeQL's init and analyze bumps land together)"


def test_dependabot_guard_detects_violations() -> None:
    def entry(*groups: object, **extra: object) -> dict:
        actions = {"package-ecosystem": "github-actions", **({} if "directories" in extra else {"directory": "/"}), **extra}
        actions["groups"] = {f"g{i}": g for i, g in enumerate(groups)}
        return {"updates": [actions]}

    sec = {"applies-to": "security-updates", "patterns": ["*"]}
    assert _dependabot_problems(entry({"patterns": ["*"]}, sec)) == []
    assert _dependabot_problems(entry({"patterns": ["*", "actions/*"]}, sec)) == []
    assert len(_dependabot_problems(entry({"patterns": ["*"]}))) == 1  # no security-updates group
    assert len(_dependabot_problems(entry(sec))) == 1
    assert len(_dependabot_problems(entry(None, sec))) == 1  # an empty group fails cleanly
    narrowed = entry(
        {"patterns": ["*"], "exclude-patterns": ["github/codeql-action*"]},
        {"applies-to": "security-updates", "patterns": ["*"], "update-types": ["patch"]},
    )
    assert len(_dependabot_problems(narrowed)) == 2
    assert _dependabot_problems({"updates": []}) == ["dependabot.yml has no github-actions entry"]
    assert len(_dependabot_problems(entry({"patterns": ["*"]}, sec), local_actions=('some-action',))) == 1
    covered = entry({"patterns": ["*"]}, sec, directories=["/", "/.github/actions/*"])
    assert _dependabot_problems(covered, local_actions=('some-action',)) == []
    for good in ("/.github/**", "/.github/actions/*", "/.github/actions/**", "/.github/actions/some-action/"):
        ok = entry({"patterns": ["*"]}, sec, directories=["/", good])
        assert _dependabot_problems(ok, local_actions=('some-action',)) == [], good
    for bad in ("/.github/actions-other", "/.github/actions-other/*", "/.github/workflows", "/.github"):
        no = entry({"patterns": ["*"]}, sec, directories=["/", bad])
        assert len(_dependabot_problems(no, local_actions=('some-action',))) == 1, bad
    # real folder names: an entry that covers one folder exactly leaves the other uncovered
    two = entry({"patterns": ["*"]}, sec, directories=["/", "/.github/actions/some-action"])
    assert _dependabot_problems(two, local_actions=("some-action", "other-action")) == [
        "no github-actions entry covers .github/actions/other-action (add it to `directories`)"
    ]
    assert _dependabot_problems(two, local_actions=()) == []
    # `directory` and `directories` together are refused by Dependabot itself, so the guard refuses them too
    both = entry({"patterns": ["*"]}, sec, directory="/", directories=["/", "/.github/actions/*"])
    assert len(_dependabot_problems(both, local_actions=('some-action',))) == 1
    # an ignore entry that skips only one CodeQL step could split init and analyze again
    for name in ("github/codeql-action/init", "github/codeql-action/analyze", "github/codeql-action/init*"):
        ignored = entry({"patterns": ["*"]}, sec, ignore=[{"dependency-name": name}])
        assert len(_dependabot_problems(ignored)) == 1, name
    for name in ("github/codeql-action", "github/codeql-action*", "github/codeql-action/*", "actions/checkout"):
        fine = entry({"patterns": ["*"]}, sec, ignore=[{"dependency-name": name, "update-types": ["version-update:semver-major"]}])
        assert _dependabot_problems(fine) == [], name


def test_known_keys_match_installed_pyautogui() -> None:
    """Read the package on disk: importing pyautogui requires a display."""
    from operon.core.key_names import KNOWN_KEYS

    try:
        distribution = importlib.metadata.distribution("pyautogui")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("pyautogui is not installed")
    source = distribution.locate_file("pyautogui/__init__.py")
    names = {}
    for node in ast.parse(source.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {"KEY_NAMES", "KEYBOARD_KEYS"}:
                    names[target.id] = names[node.value.id] if isinstance(node.value, ast.Name) else ast.literal_eval(node.value)
    assert KNOWN_KEYS == set(names["KEYBOARD_KEYS"])


# KAN-341 (KAN-209): a site is read with operon.core.urls (the parser Chrome agrees with), never from
# urllib's or httpx's own parse, which read `https://evil.com\@good.com/` as good.com.
_URL_HOST_ATTRS = {"hostname", "netloc", "host"}
_URL_HOST_MESSAGE = "use site_of() / parse_web_url() from operon.core.urls (KAN-209)"
# Paths (under src/) that read a host from urllib on purpose, one reason each.
_URL_HOST_ALLOWED = {
    "operon/api/auth.py": "WebSocket Origin header: a loopback origin must match the Host header's host:port; not a page site",
    "operon/core/logging_utils.py": "shortens a URL for a log line; no decision depends on it",
}


def _is_url_parse_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Name):
        return func.id in {"urlparse", "urlsplit"}
    if isinstance(func, ast.Attribute):
        owner = func.value.id if isinstance(func.value, ast.Name) else ""
        return (func.attr in {"urlparse", "urlsplit"}) or (owner == "httpx" and func.attr == "URL")
    return False


def _url_host_reads(source: str) -> list[int]:
    """Line numbers where a host is read from urlparse/urlsplit/httpx.URL, directly or through a name."""
    tree = ast.parse(source)
    parsed_names: set[str] = set()
    for node in ast.walk(tree):
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign) and _is_url_parse_call(node.value):
            targets = node.targets
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value and _is_url_parse_call(node.value):
            targets = [node.target]
        parsed_names |= {t.id for t in targets if isinstance(t, ast.Name)}
    return [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and node.attr in _URL_HOST_ATTRS
        and (_is_url_parse_call(node.value) or (isinstance(node.value, ast.Name) and node.value.id in parsed_names))
    ]


def test_no_site_is_read_from_urllib_or_httpx_outside_core_urls() -> None:
    violations = []
    for path in sorted((SRC / "operon").rglob("*.py")):
        rel = path.relative_to(SRC).as_posix()
        if rel == "operon/core/urls.py" or rel in _URL_HOST_ALLOWED:
            continue
        violations += [f"{rel}:{line}: {_URL_HOST_MESSAGE}" for line in _url_host_reads(_read(path))]
    assert not violations, "\n".join(violations)


def test_the_url_host_allowlist_names_files_that_still_need_it() -> None:
    stale = [rel for rel in _URL_HOST_ALLOWED if not _url_host_reads(_read(SRC / rel))]
    assert not stale, f"drop these from _URL_HOST_ALLOWED, they read no host any more: {stale}"


def test_url_host_guard_detects_reads() -> None:
    direct = "from urllib.parse import urlparse\nh = urlparse(u).hostname\n"
    via_name = "import urllib.parse\np = urllib.parse.urlsplit(u)\nh = p.netloc\n"
    httpx_host = "import httpx\nh = httpx.URL(u).host\n"
    port_only = "import httpx\np = httpx.URL(u)\nn = p.port\n"
    other_host = "def f(args):\n    return args.host\n"
    assert _url_host_reads(direct) and _url_host_reads(via_name) and _url_host_reads(httpx_host)
    assert not _url_host_reads(port_only) and not _url_host_reads(other_host)


# Module-level ``__getattr__`` that is allowed, as {path under src/operon: reason}. Empty: the two
# runtime-cache aliases (auth._local_keys, stream_tokens._tokens) were removed (KAN-347).
MODULE_GETATTR_ALLOWED: dict[str, str] = {}


def test_no_module_level_getattr_alias_shims() -> None:
    """KAN-347: a module ``__getattr__`` returning old private names hides stale callers.

    Migrate the callers to the runtime or a small public helper instead of adding an alias.
    """
    offenders = []
    for path in sorted((SRC / "operon").rglob("*.py")):
        rel = path.relative_to(SRC / "operon").as_posix()
        if rel in MODULE_GETATTR_ALLOWED:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        offenders.extend(
            f"{rel}:{node.lineno}"
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "__getattr__"
        )
    assert not offenders, (
        f"module-level __getattr__ in {offenders}: migrate callers instead of adding an alias "
        "(or add the file to MODULE_GETATTR_ALLOWED with a reason if it is a real lazy import)"
    )


# KAN-200: every task gets in through the front door (``operon.api.frontdoor.begin_run``), so the
# parallel-slot limit, failed-start handling and start announcements apply to all of them.
# (relative posix path, call) -> why that file may start or build an agent run itself.
RUN_START_ALLOWED: dict[tuple[str, str], str] = {
    ("src/operon/api/frontdoor.py", "start_run"): "begin_run is the front door",
    ("src/operon/api/runtime/loops.py", "start_run"): "start_parallel_browser_run, which begin_run calls",
    ("src/operon/api/runtime/loops.py", "loop_cls"): "builds the shared and parallel browser loops",
    ("src/operon/api/runtime/loops.py", "AgentLoop"): "builds the desktop loop; the front door starts it",
    ("evals/harness.py", "AgentLoop"): "free offline scenarios on a fake executor, no API in the picture",
    ("evals/harness.py", "start_run"): "free offline scenarios on a fake executor, no API in the picture",
    ("evals/replay.py", "AgentLoop"): "offline replay of a recording on a fake executor",
    ("evals/replay.py", "start_run"): "offline replay of a recording on a fake executor",
}
RUN_START_CALLS = {"start_run", "AgentLoop", "ParallelRunLoop", "loop_cls"}


def _run_start_calls() -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for root in (SRC, REPO / "evals", REPO / "scripts"):
        for path in root.rglob("*.py"):
            rel = path.relative_to(REPO).as_posix()
            if rel == "src/operon/agent/loop.py":
                continue  # the class itself
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
                if name in RUN_START_CALLS:
                    found.add((rel, name))
    return found


def test_no_code_starts_an_agent_run_around_the_front_door() -> None:
    stray = _run_start_calls() - set(RUN_START_ALLOWED)
    assert not stray, (
        f"{sorted(stray)} start or build an agent run outside the front door "
        "(operon.api.frontdoor.begin_run, KAN-200). Go through begin_run, or list the call in RUN_START_ALLOWED with a reason."
    )


def test_run_start_allowlist_has_no_stale_entries() -> None:
    assert set(RUN_START_ALLOWED) <= _run_start_calls()


def test_no_module_is_excused_from_the_type_check() -> None:
    """KAN-256 emptied mypy's ignore_errors baseline; every module stays checked."""
    import tomllib

    config = tomllib.loads((Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(encoding="utf-8"))
    mypy = config.get("tool", {}).get("mypy", {})
    assert not mypy.get("ignore_errors"), "do not turn mypy off for the whole package"
    excused = [
        override.get("module")
        for override in mypy.get("overrides", [])
        if override.get("ignore_errors")
    ]
    assert excused == [], f"these modules are excused from the type check: {excused}"


def test_ocr_click_text_covers_every_pointer_action_the_trust_gate_judges() -> None:
    """KAN-235: narrowing the OCR set silently dropped drag, press_key and hotkey from the unnamed-target check."""
    from operon.agent.loop import _CLICK_TEXT_ACTIONS
    from operon.agent.policy.trust_gate import _POINTER_ACTIONS
    from operon.models.policy import ActionType

    judged = {a for a in ActionType if a.value in _POINTER_ACTIONS}
    assert len(judged) == len(_POINTER_ACTIONS), "a trust-gate pointer action is not an ActionType"
    assert judged <= _CLICK_TEXT_ACTIONS, f"OCR click text misses {sorted(a.value for a in judged - _CLICK_TEXT_ACTIONS)}"


# KAN-376: one module hides secrets. A call of `redact(` is allowed only where the code masks the exact values it filled
# in itself (the executors and remote guests); everything else uses `operon.core.secret_text`.
_REDACT_CALLERS = {
    "operon/executor/browser_native.py",
    "operon/executor/desktop.py",
    "operon/environments/osworld.py",
    "operon/environments/remote.py",
}
_MASK_MODULES = {"operon/core/secret_text.py", "operon/core/vault.py"}


def _local_masks() -> list[str]:
    found: list[str] = []
    for path in SRC.rglob("*.py"):
        rel = path.relative_to(SRC).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
            if name == "redact" and rel not in _REDACT_CALLERS:
                found.append(f"{rel}:{node.lineno} calls redact(")
            if name in {"replace", "sub"} and rel not in _MASK_MODULES:
                for target in [*node.args, *(k.value for k in node.keywords)]:
                    if (isinstance(target, ast.Constant) and target.value == "[secret]") or (
                        (isinstance(target, ast.Name) and target.id == "REDACTED")
                        or (isinstance(target, ast.Attribute) and target.attr == "REDACTED")
                    ):
                        found.append(f"{rel}:{node.lineno} replaces with the secret marker")
    return found


def test_secrets_are_masked_in_one_module() -> None:
    assert not _local_masks(), "mask with operon.core.secret_text, not a local replace: " + "; ".join(_local_masks())


def test_the_masking_lint_fires_on_a_local_replace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bad = tmp_path / "operon" / "agent"
    bad.mkdir(parents=True)
    (bad / "leaky.py").write_text(
        'def f(t, v):\n    return t.replace(v, "[secret]")\n\ndef g(t):\n    return redact(t, [])\n\n'
        'def h(t, p):\n    return p.sub("[secret]", t)\n\ndef i(t, v):\n    return t.replace(v, new="[secret]")\n'
    )
    monkeypatch.setitem(globals(), "SRC", tmp_path)
    found = _local_masks()
    assert len(found) == 4 and "leaky.py:2" in found[0]


# KAN-433: run state and run-log rows hold typed text, so only operon/store/masked.py turns them into JSON. The files
# listed here may call ``model_dump_json`` for what they write themselves: usage totals and memory records.
_DUMP_JSON_ALLOWED = {
    "operon/agent/backends/browser_claude_computer_use.py": "total",
    "operon/agent/backends/browser_computer_use.py": "usage",
    "operon/agent/backends/model_adapter/backend.py": "usage",
    "operon/agent/backends/model_adapter/openai_native.py": "usage",
    "operon/agent/loop.py": "usage",
    "operon/store/memory.py": "record",
}


def _unmasked_dumps() -> list[str]:
    found: list[str] = []
    for path in sorted((SRC / "operon").rglob("*.py")):
        rel = path.relative_to(SRC).as_posix()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and node.attr == "model_dump_json":
                owner = ast.unparse(node.value).rsplit(".", 1)[-1]
                if owner != _DUMP_JSON_ALLOWED.get(rel):
                    found.append(f"{rel}:{node.lineno}")
    return found


def test_run_state_and_log_rows_are_saved_through_the_masker() -> None:
    assert not _unmasked_dumps(), "use operon.store.masked (run_row_json, state_json): " + "; ".join(_unmasked_dumps())


def test_the_saved_history_lint_fires_on_a_raw_dump(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bad = tmp_path / "operon" / "agent"
    bad.mkdir(parents=True)
    (bad / "loop.py").write_text("def f(state, usage):\n    usage.model_dump_json()\n    state.model_dump_json()\n")
    monkeypatch.setitem(globals(), "SRC", tmp_path)
    assert _unmasked_dumps() == ["operon/agent/loop.py:3"]


# KAN-377: models.yaml is the one catalog of model ids, prices and labels. A dict entry keyed by a catalog model
# id in code is a second copy (PR #504 edited four of them) and must come from the catalog instead.
def _tracked_files(root: Path, folders: tuple[str, ...]) -> list[Path] | None:
    """The files under ``folders`` that git tracks or would add (untracked but not ignored), or None when ``root`` is not
    a git checkout or git is missing."""
    try:
        done = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *folders], capture_output=True, check=False,
                              stdin=subprocess.DEVNULL, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    names = [root / name for name in done.stdout.decode("utf-8").split("\0") if name]
    return names or None  # an empty listing is not trusted: read the folders instead


def _model_id_tables(root: Path) -> list[str]:
    from operon.models.catalog import catalog

    ids = "|".join(re.escape(m) for m in catalog().model_ids)
    pattern = re.compile(r"""["'](%s)["']\s*:""" % ids)  # a dict entry keyed by an id
    quoted = re.compile(r"""["'](%s)["']""" % ids)  # two or more ids on one line: a list, tuple or set copy
    # Not seen: YAML, shell and workflow files (osworld-bench.yml is checked by tests/evals/test_bench_batch.py), and a
    # list whose ids sit on different lines.
    skip = {"evals/osworld_models.json", "evals/model_prices.json", "dashboard/models.js"}  # generated from models.yaml
    # Suffixes scanned: .py, .json, .js, .mjs, .cjs, .ts, .html. Files git tracks or would add (git ls-files; ignored
    # files such as a local build folder are left out, a new file not yet added is still read); without git, or when
    # git lists nothing, every file under the folders.
    suffixes = {".py", ".json", ".js", ".mjs", ".cjs", ".ts", ".html"}
    folders = ("src", "evals", "scripts", "dashboard")
    files = _tracked_files(root, folders)
    if files is None:
        files = [p for f in folders for p in (root / f).rglob("*") if p.is_file()]
    files = [p for p in files if p.suffix in suffixes]
    found = []
    for path in sorted(files):
        rel = path.relative_to(root).as_posix()
        if rel in skip or rel.startswith("evals/recordings/") or "__pycache__" in rel or "node_modules" in rel:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if pattern.search(line) or len({m.group(1) for m in quoted.finditer(line)}) >= 2:
                found.append(f"{rel}:{number}")
    return found


def test_model_ids_live_only_in_the_catalog() -> None:
    found = _model_id_tables(REPO)
    assert not found, (
        "add the model to models.yaml; label and price come from there "
        "(then run python -m operon.models.catalog --write). Found a table keyed by a catalog model id: " + "; ".join(found)
    )


def test_the_model_table_guard_fires_on_a_second_copy(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "evals").mkdir()
    (tmp_path / "scripts").mkdir()
    (tmp_path / "dashboard").mkdir()
    (tmp_path / "src" / "prices.py").write_text('PRICES = {\n    "gemini-3.5-flash": (1.5, 9.0, 0.15),\n}\n')
    (tmp_path / "dashboard" / "app.js").write_text('const N = { "claude-opus-5-5": "Opus" };\n')
    (tmp_path / "dashboard" / "models.js").write_text('const N = { "claude-opus-5-5": "Opus" };\n')
    (tmp_path / "evals" / "ok.py").write_text('x = {"not-a-model": 1}\n')
    (tmp_path / "dashboard" / "api").mkdir()
    (tmp_path / "dashboard" / "api" / "runs.js").write_text('const M = { "gpt-6.2-sol": "Sol" };\n')
    (tmp_path / "dashboard" / "api" / "more.mjs").write_text('export const M = { "gemini-4-carbon": 1 };\n')
    (tmp_path / "evals" / "list.py").write_text('X = ("gemini-3.5-flash", "gemini-3.8-flash")\nY = ("claude-opus-5-5", "claude-fable-")\n')
    (tmp_path / "dashboard" / "node_modules").mkdir()
    (tmp_path / "dashboard" / "node_modules" / "dep.js").write_text('const M = { "gpt-6.2-sol": 1 };\n')
    assert _model_id_tables(tmp_path) == [
        "dashboard/api/more.mjs:1", "dashboard/api/runs.js:1", "dashboard/app.js:1", "evals/list.py:1", "src/prices.py:2"]


def test_the_catalog_guard_reads_a_new_file_not_yet_added_and_skips_ignored_ones(tmp_path: Path) -> None:
    """Fable on 06925dd: the guard read only `git ls-files`, so a copy in a file not yet `git add`ed passed locally."""
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True, stdin=subprocess.DEVNULL, timeout=60)
    (tmp_path / "src").mkdir()
    (tmp_path / ".gitignore").write_text("src/build/\n")
    (tmp_path / "src" / "new.py").write_text('P = {"gemini-3.5-flash": 1}\n')
    (tmp_path / "src" / "build").mkdir()
    (tmp_path / "src" / "build" / "out.py").write_text('P = {"gemini-3.5-flash": 1}\n')
    assert _model_id_tables(tmp_path) == ["src/new.py:1"]


# KAN-430: an exception's text can hold a stored secret. An API answer or event shows it only through `error_for_api`.
def _raw_error_texts(root: Path) -> list[str]:
    def name_of(node: ast.expr) -> str:
        return node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else ""

    def is_str_of(node: ast.expr, caught: str) -> bool:
        return (isinstance(node, ast.Call) and name_of(node.func) == "str" and len(node.args) == 1
                and name_of(node.args[0]) == caught)

    found: list[str] = []
    for path in sorted((root / "operon" / "api").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for handler in ast.walk(tree):
            if not isinstance(handler, ast.ExceptHandler) or not handler.name or handler.type is None:
                continue
            caught = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
            if all(name_of(t) == "FrontDoorError" for t in caught):
                continue  # its text was masked where it was raised
            for node in ast.walk(handler):
                sent: list[ast.expr] = []
                if isinstance(node, ast.Call) and name_of(node.func) == "HTTPException":
                    sent = [k.value for k in node.keywords if k.arg == "detail"] + node.args[1:2]
                elif isinstance(node, ast.Call) and name_of(node.func) == "FrontDoorError":
                    sent = [*node.args, *(k.value for k in node.keywords)]
                elif isinstance(node, ast.Dict):
                    sent = [v for k, v in zip(node.keys, node.values, strict=True)
                            if isinstance(k, ast.Constant) and k.value == "error"]
                if any(is_str_of(value, handler.name) for value in sent):
                    found.append(f"{path.relative_to(root).as_posix()}:{node.lineno}")
    return found


def test_the_api_never_sends_a_raw_exception_text() -> None:
    found = _raw_error_texts(SRC)
    assert not found, "send operon.core.secret_text.error_for_api(exc), not str(exc): " + "; ".join(found)


def test_the_raw_error_text_guard_fires(tmp_path: Path) -> None:
    bad = tmp_path / "operon" / "api"
    bad.mkdir(parents=True)
    (bad / "leaky.py").write_text(
        "try:\n    pass\n"
        "except ValueError as exc:\n    raise HTTPException(status_code=404, detail=str(exc))\n"
        "except KeyError as exc:\n    raise FrontDoorError(str(exc), 400)\n"
        "except OSError as err:\n    publish_event({'error': str(err)})\n"
        "except FrontDoorError as exc:\n    raise HTTPException(status_code=exc.status, detail=str(exc))\n"
    )
    assert _raw_error_texts(tmp_path) == ["operon/api/leaky.py:4", "operon/api/leaky.py:6", "operon/api/leaky.py:8"]


_JSONL_LOG_TEXT = ("run.jsonl", "memory.jsonl")
_JSONL_LOG_NAMES = {"run_log", "run_log_path", "memory_path"}


def _splitlines_on_jsonl_logs(*folders: Path) -> list[str]:
    """``file:line`` of each ``.splitlines()`` in a function that names run.jsonl or memory.jsonl (KAN-503).

    A function names one when a string in it (the docstring too) holds the file name, or it uses a
    ``run_log``, ``run_log_path`` or ``memory_path`` name. It cannot see a reader that gets the path or the
    text under another name, or through a module constant, or a split at module level; and it also flags a
    ``splitlines()`` of some other text in such a function."""
    found: set[str] = set()
    for folder in folders:
        for path in folder.rglob("*.py"):
            for function in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                nodes = list(ast.walk(function))
                named = any(
                    (isinstance(n, ast.Constant) and isinstance(n.value, str) and any(t in n.value for t in _JSONL_LOG_TEXT))
                    or (isinstance(n, ast.Name) and n.id in _JSONL_LOG_NAMES)
                    or (isinstance(n, ast.Attribute) and n.attr in _JSONL_LOG_NAMES)
                    or (isinstance(n, ast.arg) and n.arg in _JSONL_LOG_NAMES)
                    for n in nodes
                )
                if named:
                    found.update(
                        f"{path.relative_to(folder.parent).as_posix()}:{n.lineno}"
                        for n in nodes
                        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "splitlines"
                    )
    return sorted(found)


def test_no_reader_of_the_run_or_memory_log_uses_splitlines() -> None:
    found = _splitlines_on_jsonl_logs(SRC / "operon", REPO / "evals")
    assert not found, 'split a JSONL log on "\\n" only, str.splitlines() also cuts at U+2028: ' + "; ".join(found)


def test_the_log_split_guard_fires(tmp_path: Path) -> None:
    bad = tmp_path / "operon"
    bad.mkdir()
    (bad / "reader.py").write_text(
        'def by_name(root):\n    return (root / "run.jsonl").read_text().splitlines()\n'
        "def by_path(self):\n    return self.memory_path.read_text().splitlines()\n"
        "def other(text):\n    return text.splitlines()\n",
        encoding="utf-8",
    )
    assert _splitlines_on_jsonl_logs(bad) == ["operon/reader.py:2", "operon/reader.py:4"]


def _bare_shown_answer(root: Path) -> list[str]:
    """Files that take the marks off a model's words without masking again (KAN-634)."""
    return [
        str(path.relative_to(root))
        for path in sorted(root.rglob("*.py"))
        if path.name != "answer_text.py" and re.search(r"\bshown_answer\b\s*[(,\n)]|import .*\bshown_answer\b", path.read_text(encoding="utf-8"))
    ]


def test_marks_come_off_only_with_the_masking_helper() -> None:
    assert _bare_shown_answer(SRC) == []


def test_the_marks_guard_detects_violations(tmp_path: Path) -> None:
    (tmp_path / "view.py").write_text("line = shown_answer(text)\n", encoding="utf-8")
    (tmp_path / "other.py").write_text("from operon.core.answer_text import shown_answer as s\n", encoding="utf-8")
    assert _bare_shown_answer(tmp_path) == ["other.py", "view.py"]


def _hides_input(call: ast.AST | None) -> bool:
    return (
        isinstance(call, ast.Call)
        and _call_name(call) == "ConfigDict"
        and any(
            kw.arg == "hide_input_in_errors" and isinstance(kw.value, ast.Constant) and kw.value.value is True
            for kw in call.keywords
        )
    )


def _error_is_dropped(handler: ast.ExceptHandler) -> bool:
    """``except ValidationError:`` with no name and no bare ``raise``: the error text cannot be read."""
    return (
        handler.name is None
        and isinstance(handler.type, ast.Name)
        and handler.type.id == "ValidationError"
        and not any(isinstance(n, ast.Raise) and n.exc is None for n in ast.walk(handler))
    )


def _is_true(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is True


def _turned_off(node: ast.AST) -> bool:
    """``hide_input_in_errors`` set to anything but ``True``: a keyword, a dict key or a subscript assignment."""
    setting = "hide_input_in_errors"
    if isinstance(node, ast.keyword):
        return node.arg == setting and not _is_true(node.value)
    if isinstance(node, ast.Dict):
        return any(
            isinstance(key, ast.Constant) and key.value == setting and not _is_true(value)
            for key, value in zip(node.keys, node.values)
        )
    return isinstance(node, ast.Assign) and not _is_true(node.value) and any(
        isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Constant) and t.slice.value == setting
        for t in node.targets
    )


def _shown_input_violations(source: str, rel: str) -> list[str]:
    """Pydantic models, dataclasses and type adapters whose error text would hold a shortened copy of the input
    (KAN-504), and every place that switches the setting off again, one report per line."""
    tree = ast.parse(source)
    imported: dict[str, str] = {}  # local name -> what it names in pydantic
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "pydantic":
            imported.update({a.asname or a.name: f"{node.module}.{a.name}" for a in node.names})
        elif isinstance(node, ast.Import):
            imported.update({a.asname: a.name for a in node.names if a.asname})

    def full_name(node: ast.AST) -> str:
        head, dot, rest = _dotted(node).partition(".")
        return imported.get(head, head) + dot + rest

    silent = {
        id(node)
        for attempt in ast.walk(tree)
        if isinstance(attempt, ast.Try) and attempt.handlers and all(map(_error_is_dropped, attempt.handlers))
        for statement in attempt.body
        for node in ast.walk(statement)
    }
    found: dict[int, str] = {}
    for node in ast.walk(tree):
        if _turned_off(node):
            found.setdefault(node.lineno, "hide_input_in_errors is not True")
        if isinstance(node, ast.ClassDef):
            bases = [full_name(b.value if isinstance(b, ast.Subscript) else b) for b in node.bases]
            configured = any(
                isinstance(item, ast.Assign | ast.AnnAssign)
                and any(
                    isinstance(t, ast.Name) and t.id == "model_config"
                    for t in (item.targets if isinstance(item, ast.Assign) else [item.target])
                )
                and _hides_input(item.value)
                for item in node.body
            ) or any(kw.arg == "hide_input_in_errors" and _is_true(kw.value) for kw in node.keywords)
            if not configured and any(base.split(".")[-1] in ("BaseModel", "RootModel") for base in bases):
                found.setdefault(node.lineno, f"class {node.name}")
            for decorator in node.decorator_list:
                call = decorator if isinstance(decorator, ast.Call) else None
                if full_name(call.func if call else decorator) != "pydantic.dataclasses.dataclass":
                    continue
                if not any(kw.arg == "config" and _hides_input(kw.value) for kw in (call.keywords if call else [])):
                    found.setdefault(decorator.lineno, f"dataclass {node.name}")
        elif isinstance(node, ast.Call) and _call_name(node) == "TypeAdapter" and id(node) not in silent:
            if not any(kw.arg == "config" and _hides_input(kw.value) for kw in node.keywords):
                found.setdefault(node.lineno, "TypeAdapter")
    return [f"{rel}:{line} {what}" for line, what in sorted(found.items())]


def test_pydantic_error_texts_leave_the_input_out() -> None:
    found = [
        violation
        for path in sorted(SRC.rglob("*.py"))
        for violation in _shown_input_violations(_read(path), path.relative_to(REPO).as_posix())
    ]
    assert not found, "set hide_input_in_errors=True in ConfigDict (KAN-504): " + ", ".join(found)


def test_the_hidden_input_guard_detects_violations() -> None:
    off = "hide_input_in_errors is not True"
    bad = [
        ("class A(BaseModel):\n    x: int\n", ["1 class A"]),
        ("class B(pydantic.BaseModel):\n    model_config = ConfigDict(extra='forbid')\n", ["1 class B"]),
        ("C = TypeAdapter(list[A])\n", ["1 TypeAdapter"]),
        ("try:\n    TypeAdapter(int).validate_python(v)\nexcept ValidationError as exc:\n    print(exc)\n",
         ["2 TypeAdapter"]),
        ("try:\n    TypeAdapter(int).validate_python(v)\nexcept ValidationError:\n    raise\n", ["2 TypeAdapter"]),
        ("class X(StrictModel):\n    model_config = ConfigDict(hide_input_in_errors=False)\n", [f"2 {off}"]),
        ("class X(StrictModel, hide_input_in_errors=False):\n    pass\n", [f"1 {off}"]),
        ("class X(BaseModel, hide_input_in_errors=False):\n    pass\n", ["1 class X"]),  # one report a line
        ("class X(StrictModel):\n    model_config = {'hide_input_in_errors': False}\n", [f"2 {off}"]),
        ("X.model_config['hide_input_in_errors'] = flag\n", [f"1 {off}"]),
        ("class R(RootModel):\n    pass\n", ["1 class R"]),
        ("class S(RootModel[list[int]]):\n    pass\n", ["1 class S"]),
        ("class T(pydantic.RootModel[int]):\n    pass\n", ["1 class T"]),
        ("from pydantic import RootModel as Root\nclass U(Root[int]):\n    pass\n", ["2 class U"]),
        ("from pydantic.dataclasses import dataclass\n@dataclass\nclass D:\n    x: int\n", ["2 dataclass D"]),
        ("from pydantic.dataclasses import dataclass as checked\n@checked(frozen=True)\nclass E:\n    x: int\n",
         ["2 dataclass E"]),
        ("import pydantic\n@pydantic.dataclasses.dataclass\nclass F:\n    x: int\n", ["2 dataclass F"]),
        ("@pydantic.dataclasses.dataclass(config=ConfigDict(extra='forbid'))\nclass G:\n    x: int\n",
         ["1 dataclass G"]),
        ("from pydantic import dataclasses\n@dataclasses.dataclass()\nclass H:\n    x: int\n", ["2 dataclass H"]),
    ]
    for source, expected in bad:
        assert _shown_input_violations(source, "x.py") == [f"x.py:{e}" for e in expected], source
    good = [
        "class A(BaseModel):\n    model_config = ConfigDict(hide_input_in_errors=True)\n",
        "class A(BaseModel, hide_input_in_errors=True):\n    pass\n",
        "class R(RootModel[int]):\n    model_config = ConfigDict(hide_input_in_errors=True)\n",
        "class B(StrictModel):\n    x: int\n",
        "C = TypeAdapter(list[A], config=ConfigDict(hide_input_in_errors=True))\n",
        "try:\n    TypeAdapter(int).validate_python(v)\nexcept ValidationError:\n    return 'no'\n",
        "from dataclasses import dataclass\n@dataclass\nclass D:\n    x: int\n",
        "from dataclasses import dataclass\n@dataclass(frozen=True)\nclass D:\n    x: int\n",
        "import dataclasses\n@dataclasses.dataclass\nclass D:\n    x: int\n",
        "from pydantic.dataclasses import dataclass\n"
        "@dataclass(config=ConfigDict(hide_input_in_errors=True))\nclass D:\n    x: int\n",
    ]
    for source in good:
        assert _shown_input_violations(source, "x.py") == [], source


_MASKED_CUTS = frozenset({"cut_text", "error_text", "message_text"})  # evals.bench_runner: they mask the whole text first


def _holds_error_text(node: ast.AST, name: str) -> bool:
    """Whether ``node`` is a text made from the exception bound to ``name`` that nothing has masked and cut: an
    f-string, ``str()``, ``repr()``, ``%`` or ``.format()`` of it, or a method, call, subscript or ``+`` chain on those."""
    if isinstance(node, ast.JoinedStr):
        return any(
            (isinstance(part.value, ast.Name) and part.value.id == name) or _holds_error_text(part.value, name)
            for part in node.values
            if isinstance(part, ast.FormattedValue)
        )
    if isinstance(node, ast.Call):
        called = _call_name(node)
        if called in _MASKED_CUTS:
            return False
        if called in ("str", "repr", "format") and any(isinstance(a, ast.Name) and a.id == name for a in node.args):
            return True
        inner: list[ast.AST] = [*node.args, *(k.value for k in node.keywords)]
        if isinstance(node.func, ast.Attribute):
            inner.append(node.func.value)
        return any(_holds_error_text(part, name) for part in inner)
    if isinstance(node, ast.Attribute | ast.Subscript | ast.Starred):
        return _holds_error_text(node.value, name)
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Mod):
            values = node.right.elts if isinstance(node.right, ast.Tuple) else [node.right]
            if any(isinstance(v, ast.Name) and v.id == name for v in values):
                return True
        return _holds_error_text(node.left, name) or _holds_error_text(node.right, name)
    if isinstance(node, ast.BoolOp):
        return any(_holds_error_text(part, name) for part in node.values)
    if isinstance(node, ast.IfExp):
        return _holds_error_text(node.body, name) or _holds_error_text(node.orelse, name)
    return False


def _cut_error_texts(source: str, rel: str) -> list[str]:
    """Every place in an ``except ... as NAME`` block that cuts a text made from NAME (KAN-504)."""
    lines = {
        node.lineno
        for handler in ast.walk(ast.parse(source))
        if isinstance(handler, ast.ExceptHandler) and handler.name
        for statement in handler.body
        for node in ast.walk(statement)
        if isinstance(node, ast.Subscript)
        and isinstance(node.slice, ast.Slice)
        and (node.slice.lower is not None or node.slice.upper is not None)
        and _holds_error_text(node.value, handler.name)
    }
    return [f"{rel}:{line}" for line in sorted(lines)]


def test_benchmark_error_texts_are_masked_before_they_are_cut() -> None:
    found = [
        violation
        for path in sorted((REPO / "evals").rglob("*.py"))
        for violation in _cut_error_texts(_read(path), path.relative_to(REPO).as_posix())
    ]
    assert not found, "use bench_runner.error_text or cut_text: mask the whole text, then cut (KAN-504): " + ", ".join(found)


def test_the_cut_error_text_guard_detects_violations() -> None:
    def handler(line: str) -> str:
        return f"try:\n    f()\nexcept Exception as exc:\n    {line}\n"

    for line in (
        'error = f"{type(exc).__name__}: {exc}"[:300]',
        'error = "replay: " + f"{exc}"[:300]',
        "why = str(exc)[-200:]",
        "why = repr(exc)[10:]",
        'why = said or str(exc).split("\\n")[0][:200]',
        "why = str(exc).splitlines()[0][:150]",
        'why = " ".join(f"{type(exc).__name__}: {exc}".split())[:200]',
        'error = scrub(f"{type(exc).__name__}: {exc}")[:300]',
        "print(f'{str(exc)[:200]}')",
    ):
        assert _cut_error_texts(handler(line), "x.py") == ["x.py:4"], line
    for line in (
        "error = error_text(exc)",
        "why = cut_text(str(exc), 300)",
        'why = cut_text(str(exc), big).split("\\n")[0][:200]',
        'why = " ".join(bench_runner.error_text(exc, big).split())[:200]',
        'why = f"{type(exc).__name__}"[:20]',
        "why = str(exc)[:]",
        "why = str(other)[:200]",
    ):
        assert _cut_error_texts(handler(line), "x.py") == [], line
    assert _cut_error_texts("why = str(exc)[:200]\n", "x.py") == []


def _is_output_call(node: ast.AST) -> bool:
    """A call whose argument reaches the terminal or the job log."""
    if not isinstance(node, ast.Call):
        return False
    called = ast.unparse(node.func)
    return called in ("print", "say", "sys.exit", "parser.error", "sys.stderr.write", "sys.stdout.write")


def _printed_error_texts(source: str, rel: str) -> list[str]:
    """Every place that prints the unmasked message of an exception (KAN-689): in its ``except ... as NAME`` block,
    or later in the same function through a name the block gave that text."""
    tree = ast.parse(source)
    scopes = [tree, *(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef))]
    lines: set[int] = set()
    for scope in scopes:  # outer first, so the innermost function of a handler is visited too
        handlers = [n for n in ast.walk(scope) if isinstance(n, ast.ExceptHandler) and n.name]
        outputs = [n for n in ast.walk(scope) if isinstance(n, ast.Call) and _is_output_call(n)]
        for handler in handlers:
            name = str(handler.name)
            kept: set[str] = set()
            for node in (n for statement in handler.body for n in ast.walk(statement)):
                if isinstance(node, ast.Call) and _is_output_call(node):
                    if any(
                        (isinstance(a, ast.Name) and a.id == name) or _holds_error_text(a, name) for a in node.args
                    ):
                        lines.add(node.lineno)
                elif isinstance(node, ast.Assign | ast.AnnAssign | ast.AugAssign) and node.value is not None:
                    value = node.value
                    if (isinstance(value, ast.Name) and value.id == name) or _holds_error_text(value, name):
                        for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                            while isinstance(target, ast.Subscript):
                                target = target.value
                            if isinstance(target, ast.Name):
                                kept.add(target.id)
            lines |= {
                call.lineno
                for call in outputs
                if any(isinstance(n, ast.Name) and n.id in kept for arg in call.args for n in ast.walk(arg))
            }
    return [f"{rel}:{line}" for line in sorted(lines)]


def test_benchmarks_print_no_unmasked_error_message() -> None:
    found = [
        violation
        for path in sorted((REPO / "evals").rglob("*.py"))
        for violation in _printed_error_texts(_read(path), path.relative_to(REPO).as_posix())
    ]
    assert not found, "print bench_runner.message_text(exc) or error_text: a message may hold a secret (KAN-689): " + ", ".join(found)


def test_the_printed_error_text_guard_detects_violations() -> None:
    def handler(*body: str) -> str:
        lines = "".join(f"        {line}\n" for line in body)
        return f"def g():\n    try:\n        f()\n    except Exception as exc:\n{lines}"

    for line in (
        "print(exc)",
        "print(exc, file=sys.stderr)",
        'print(f"{exc}")',
        'print(f"{type(exc).__name__}: {exc!r}")',
        "print(str(exc))",
        "print(str(exc).replace(key, '***'))",
        'print("failed: " + str(exc))',
        'print("failed: %s" % exc)',
        'print("failed: {}".format(exc))',
        'print(f"{x}" if x else str(exc))',
        'sys.stderr.write(f"{exc}\\n")',
        "sys.stdout.write(str(exc))",
        "sys.exit(str(exc))",
        'parser.error(f"{exc}. Nothing ran.")',
    ):
        assert _printed_error_texts(handler(line), "x.py") == ["x.py:5"], line
    for lines_ in (
        ("why = str(exc)", "print(why)"),
        ('why = f"{exc}"', 'print(f"no video: {why}")'),
        ('out["error"] = f"{exc}"', "print(json.dumps(out))"),
    ):
        assert _printed_error_texts(handler(*lines_), "x.py") == ["x.py:6"], lines_
    later = handler("why = str(exc)") + "    print(why)\n"
    assert _printed_error_texts(later, "x.py") == ["x.py:6"]
    for line in (
        "print(message_text(exc))",
        'print(f"{error_text(exc, sys.maxsize)}")',
        "print(bench_runner.cut_text(str(exc).replace(key, '***'), sys.maxsize))",
        'print(f"{type(exc).__name__}: {exc.strerror}")',
        'print(f"{_why(exc)}")',
        "why = str(exc)",
        'raise RuntimeError(f"{exc}") from exc',
    ):
        assert _printed_error_texts(handler(line), "x.py") == [], line
    assert _printed_error_texts(handler("why = message_text(exc)", "print(why)"), "x.py") == []
