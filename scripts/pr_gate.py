"""PR gate (KAN-216, KAN-227): classify a pull request and decide whether it is ready to merge on its own.

Pure functions plus a thin CLI; the workflow ``pr-gate.yml`` feeds it JSON saved from ``gh api``.
Stdlib only. Fail closed: anything unknown, missing or odd means "risky" / "not ready".

    python scripts/pr_gate.py classify --files files.json [--fork]
    python scripts/pr_gate.py merge-ready --pr pr.json --files files.json --checks checks.json \
        --comments comments.json [--ignore-check NAME ...]
    python scripts/pr_gate.py paused --issues issues.json

``classify`` prints ``low-risk``, ``risky`` or ``needs-vickey`` on stdout (needs-vickey beats risky
beats low-risk; agent and skill files are read with ``--repo`` and ``--ref``, else they need
Vickey); ``merge-ready`` prints ``ready``, ``not-ready`` or ``no-real-check`` (the only thing
missing is the "Real check:" line, KAN-298; a stale or unreadable proof, a "Who did what" line
that still says a placeholder (such as pending, running or TBD), or a branch that conflicts with main or
is behind main is ``not-ready``).
``fetch-proof`` reads the workflow run or job behind that line. ``paused`` prints ``paused`` or
``running`` (KAN-229). The reasons go to stderr and, when set, to ``$GITHUB_STEP_SUMMARY``.
A clean Codex review and its Real check carry to a later head when every later first-parent commit
leaves the PR's own added and removed lines unchanged; the stderr note names the reviewed sha.
A ready PR needs the operon-verifier app's "Operon verifier" check run on the head, and a risky PR
also needs "Operon top review" (KAN-260; see docs/verifier-app.md). A comment does not count.
"""

from __future__ import annotations

import argparse
import base64
import fnmatch
import html
import io
import json
import os
import posixpath
import re
import subprocess
import sys
import unicodedata
import zipfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LOW = "low-risk"
RISKY = "risky"
PAID = "needs-vickey"  # the label for PRs that wait for Vickey's own "merge"
# What needs-vickey covers, in one line. It is the label description in .github/workflows/pr-gate.yml (a test keeps the
# two equal; edit the workflow only with Vickey) and the reason a needs-vickey PR waits (KAN-354).
NEEDS_VICKEY_SUMMARY = "Workflows, merge check, cost files, .claude config, cloud infra: Vickey merges (KAN-227)"
LEGACY_PAID = "paid-run"  # the old name of that label: still refused, so a stale label cannot be merged

# The files API stops at 3000 entries, so the list may be cut short: a PR that big is classified needs-vickey (fail closed).
MAX_FILES = 3000

# Inside src/ everything is low-risk EXCEPT these (a denylist). A pattern ending in "/**" is a directory
# prefix; anything else is an fnmatch pattern over the repo-relative posix path. Matching is
# case-insensitive. tests/ci/test_pr_gate.py checks that every entry matches a real file, so a rename of
# a safety-gate module cannot silently drop it from the list.
RISKY_PATTERNS: tuple[str, ...] = (
    # The harness and the safety gates: trust gate and permission modes (trust_gate.py), file guard.
    # OCR trust gate, coordinate-thrash pause, max steps and secret-type gate live in loop.py; the
    # confidence gate in loop.py and control.py.
    "src/operon/agent/policy/**",
    "src/operon/agent/loop.py",
    "src/operon/agent/step_context.py",
    "src/operon/__init__.py",  # runs on every import
    "src/operon/agent/control.py",
    "src/operon/agent/app_catalog.py",  # what apps the model may launch
    "src/operon/agent/actions/zoom.py",
    "src/operon/agent/hitl.py",  # human-in-the-loop notifier
    "src/operon/core/paths.py",  # where every artifact directory resolves
    "src/operon/api/observer.py",
    "src/operon/api/run_outcome.py",  # the done/outcome label the observer and usage dashboard show; risky like observer.py
    "src/operon/api/run_usage.py",  # run cost totals, split out of observer.py (KAN-319)
    "src/operon/api/dependencies.py",
    "src/operon/store/checkpoints.py",
    "src/operon/agent/perception/**",  # vision-only: what the model sees
    "src/operon/agent/actions/grounding.py",
    "src/operon/agent/actions/translation.py",  # atomic TYPE, confidence default
    "src/operon/models/policy.py",  # ActionType / PolicyDecision used by the gates
    "src/operon/agent/backends/**",  # model adapters: what the model sees and may emit
    "src/operon/agent/tools/**",  # run_shell, http_get
    # Visual servo, scroll units and every process the model can start (the executors).
    "src/operon/executor/**",
    "src/operon/environments/**",  # the desktop machine the run drives
    # is_web_url, launch_env, settings, runtime state, secrets and keys.
    "src/operon/core/urls.py",
    "src/operon/core/launch_env.py",
    "src/operon/core/settings.py",
    "src/operon/core/runtime.py",
    "src/operon/core/vault.py",
    "src/operon/core/keystore.py",
    "src/operon/secrets_command.py",
    "src/operon/keys_command.py",
    # Permission-mode fields, auth, CORS, streaming, routes, entry points and per-environment wiring.
    "src/operon/models/common.py",
    "src/operon/models/state.py",
    "src/operon/api/auth.py",
    "src/operon/api/server.py",
    "src/operon/api/frontdoor.py",
    "src/operon/api/ws_stream.py",
    "src/operon/api/stream_tokens.py",
    "src/operon/api/routes/**",
    "src/operon/api/runtime/**",  # per-environment wiring, loops, events
    "src/operon/store/run_store.py",
    "src/operon/browser/manager.py",
    "src/operon/clients/**",
    "src/operon/cli.py",
)

# Outside src/ the rule is the other way round (fail closed): a path is low-risk only when it is one of
# the kinds below. Everything else is risky: any dotfile or dot-directory, any *.ini/*.cfg/*.toml, helper
# modules and conftest.py under tests/ (pytest can load them as plugins), tests/ci/**, dashboard server
# code, evals/**, scripts/**, docker/**, lock files.
RISKY_NAMES: tuple[str, ...] = (
    "claude.md",
    "agents.md",
    "security.md",
    "conftest.py",
    "claude-code-reference.md",  # the standing rules for local sessions
    "sitecustomize.py",  # python runs these on startup
    "usercustomize.py",
)
# Instruction files that coding agents and reviewers read, at any depth: AGENTS.override.md, CLAUDE.local.md,
# GEMINI.md, copilot-instructions.md (dotfiles such as .cursorrules are risky as dotfiles).
RISKY_NAME_PREFIXES: tuple[str, ...] = ("agents.", "claude.", "gemini.", "copilot-instructions.")
# Compiled or loadable code, anywhere in the repo, and Python's cache directories.
BINARY_SUFFIXES: tuple[str, ...] = (".pyc", ".pyo", ".so", ".pyd", ".dll", ".dylib", ".pth", ".egg-link")
# The only kinds of file under src/ that can be low-risk (what src/ holds today).
SRC_TEXT_SUFFIXES: tuple[str, ...] = (".py", ".md", ".txt", ".yaml")
DOCS_IMAGE_SUFFIXES: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp")
RISKY_SUFFIXES: tuple[str, ...] = (".ini", ".cfg", ".toml")
TEST_FILE_PATTERNS: tuple[str, ...] = ("test_*.py", "*_test.py")  # what pytest collects
DASHBOARD_STATIC: tuple[str, ...] = ("dashboard/app.js", "dashboard/readme.md")


# One row per path rule. The lists below are this table filtered by kind, so a new path is a row here and not a
# second tuple. kind "paid" waits for Vickey. The edit-* kinds are risky on an in-place edit and still wait when the
# file is added, removed or renamed (see _free_exception). "exempt" is recorded data. "docs-folder" is Markdown under
# that folder.
@dataclass(frozen=True)
class ClassRule:
    ticket: str
    pattern: str
    kind: str
    category: str = ""  # for kind "paid": what the file is, named in the reason it waits for Vickey (KAN-354)


CLASS_RULES: tuple[ClassRule, ...] = (
    ClassRule("KAN-227", ".github/workflows/**", "paid", "workflow or action file"),
    ClassRule("KAN-227", ".github/actions/**", "paid", "workflow or action file"),
    ClassRule("KAN-227", "scripts/pr_gate.py", "paid", "merge check"),
    ClassRule("KAN-227", "tests/ci/test_pr_gate.py", "paid", "merge check"),
    ClassRule("KAN-227", "evals/**", "paid", "eval or script file"),
    ClassRule("KAN-227", "scripts/**", "paid", "eval or script file"),
    ClassRule("KAN-227", "src/operon/models/usage.py", "paid", "cost or model file"),
    ClassRule("KAN-227", "src/operon/core/settings.py", "paid", "cost or model file"),
    ClassRule("KAN-227", "src/operon/agent/backends/model_adapter/registry.py", "paid", "cost or model file"),
    ClassRule("KAN-227", "src/operon/agent/backends/model_adapter/models.yaml", "paid", "cost or model file"),
    ClassRule("KAN-227", "src/operon/api/runtime_config.py", "paid", "cost or model file"),
    ClassRule("KAN-227", "src/operon/api/runtime/services.py", "paid", "cost or model file"),
    ClassRule("KAN-227", "src/operon/clients/**", "paid", "cost or model file"),
    ClassRule("KAN-230", "src/operon/agent/backends/model_adapter/transports/**", "paid", "cost or model file"),
    ClassRule("KAN-319", "src/operon/api/run_usage.py", "paid", "cost or model file"),
    ClassRule("KAN-279", "infra/**", "paid", "cloud infrastructure"),
    ClassRule("KAN-260", "docs/verifier-app.md", "paid", "merge check"),
    ClassRule("KAN-319", "evals/__main__.py", "evals-free"),
    ClassRule("KAN-319", "evals/harness.py", "evals-free"),
    ClassRule("KAN-319", "evals/scenarios.py", "evals-free"),
    ClassRule("KAN-319", "evals/scripted_recordings.py", "evals-free"),
    ClassRule("KAN-319", "evals/live_hybrid_bench.py", "evals-free"),
    ClassRule("KAN-319", "evals/live_smoke.py", "evals-free"),
    ClassRule("KAN-319", "evals/live_view_check.py", "evals-free"),
    ClassRule("KAN-319", "evals/failure_cause.py", "report-helper"),
    ClassRule("KAN-319", "evals/replay.py", "report-helper"),
    ClassRule("KAN-319", ".github/workflows/ci.yml", "workflows-free"),
    ClassRule("KAN-319", ".github/workflows/security.yml", "workflows-free"),
    ClassRule("KAN-319", ".github/workflows/red-test.yml", "workflows-free"),
    ClassRule("KAN-319", ".github/workflows/dashboard-data.yml", "workflows-free"),
    ClassRule("KAN-319", "evals/", "docs-folder"),
    ClassRule("KAN-319", "infra/", "docs-folder"),
    ClassRule("KAN-319", "scripts/", "docs-folder"),
    ClassRule("KAN-319", "scripts/red_test_check.py", "scripts-free"),
    ClassRule("KAN-319", "evals/recordings/*.json", "exempt"),
)


def _patterns(kind: str) -> tuple[str, ...]:
    return tuple(rule.pattern for rule in CLASS_RULES if rule.kind == kind)


# KAN-227 (Vickey, 2026-11-26: "Every PR can auto-merge but no paid runs without my explicit approval"): a PR that could
# start a paid run, change how paid runs start or what they may spend, change the cloud infrastructure that paid runs
# use (infra/, KAN-279), or change the merge check itself is never merged by the gate; it waits for Vickey
# ("needs-vickey"). Shrunk on 2026-11-30 (Vickey: "Yes" to shrinking the list): script and skill changes that cannot
# start or fund a paid run now merge as a risky PR. Fable reviews only needs-vickey PRs (Vickey, 2026-12-06). Every workflow and action file still
# waits, except an edit to a WORKFLOWS_FREE file: a text check of workflow YAML kept missing tricks, so none is
# approved by scanning its text. PAID_RUN_PATTERNS is the broad list; the exceptions below it (EVALS_FREE,
# SCRIPTS_FREE, safe skill files) turn a modified file back into a plain risky one. Everything else, and every added,
# removed or renamed file in these paths (except safe skill files), waits (fail closed). A rename counts under both
# names. Same pattern syntax as RISKY_PATTERNS; every entry must match a real file (tests/ci/test_pr_gate.py). The
# rules files (CLAUDE.md, AGENTS.md, ...) and other .github/ files (dependabot.yml, CODEOWNERS, templates) are risky,
# not here. .claude/ and .mcp.json are not listed here: see is_claude_gated.
PAID_RUN_PATTERNS = _patterns("paid")
# Agent definitions (.claude/agents/<name>.md) can only be a plain risky change while their frontmatter carries no
# hooks, MCP servers or permission settings (those run commands in the next Claude Code session). Only these keys.
AGENT_FRONTMATTER_KEYS: tuple[str, ...] = ("name", "description", "model", "tools", "isolation", "color", "effort")
AGENT_FILE_MAX_BYTES = 64 * 1024
_AGENT_WORD_RE = re.compile(r"\w+")
# Control characters (other than newline and tab) and Unicode line or paragraph separators: a YAML reader could treat
# them as line breaks that this check does not see.
_AGENT_ODD_CATEGORIES = frozenset({"Cc", "Zl", "Zp"})

# Offline eval modules, old own-suite runners and helper scripts that cannot start or fund a paid run: an edit is risky,
# not needs-vickey. tests/ci/test_pr_gate.py computes the import closure of what the non-offline workflows,
# .github/actions, scripts/, evals/*.ps1, docker/, infra/ and src/ name (the files scanned are listed in that test),
# following imports (lazy ones too), and requires that the eval modules it does not reach are exactly this list. This
# catches honest drift: a paid entry point that starts importing or running a free module, or a new module no paid
# entry point reaches. It is not a security check. Paid jobs already run src/ and docker/ code, which merges without
# Vickey (infra/ waits for her since KAN-279), so a free module reached by a paid job adds no new power; what waits
# for Vickey is what starts a paid run or sets its cost or model. Dynamic imports (import_module(f"evals.{x}")) and
# tests/ are not scanned.
# KAN-319: offline modules, and the old own-suite runners no paid workflow runs (since KAN-184 paid runs are OSWorld and
# grounding only); running one locally with a real key still needs Vickey's OK. Every other path under evals/
# (live_bench, osworld, grounding, bench_batch, judge_check, live_desktop_bench (scripts/azure-desktop-runner runs it by
# hand), dashboard, leaderboard/, seasons, *.ps1) and everything else under scripts/ waits, except the report helpers
# and Markdown files below.
EVALS_FREE = _patterns("evals-free")
# KAN-319: report readers that paid eval modules (live_bench, osworld) import, so they are not in EVALS_FREE. They set
# no cost, model or start of a run: an edit is risky. Added, removed or renamed still waits. Drift tests check that no
# entry point runs them and that they import no eval module besides each other.
EVALS_REPORT_HELPERS = _patterns("report-helper")
# KAN-319 (Vickey, 2026-12-02 decision card): these workflows run no paid job. Model keys live only in the paid-runs
# environment, whose every job waits for Vickey's Approve in GitHub, so that Approve button is the stop for any paid run.
# So an edit (modified, exact raw path, case-sensitive) to one of these is risky. Added, removed or renamed (either
# name), every other workflow and all of .github/actions/** still wait. This is a list of file names, not a text scan
# of YAML. tests/ci/test_pr_gate.py has drift checks that none of them names a paid-run environment or key.
WORKFLOWS_FREE = _patterns("workflows-free")
# KAN-319: a Markdown file under these folders cannot run; modified, added, removed or renamed (both names are checked),
# it is risky. .github/ and .claude/ keep their own rules.
DOCS_FREE_FOLDERS = _patterns("docs-folder")
# The one script here is the red-test check: red-test.yml runs main's copy with a read-only token and no secrets.
# A risky PR can weaken that required check for later PRs; agents can already skip it with the no-red-test label.
SCRIPTS_FREE = _patterns("scripts-free")

# Skill files (.claude/skills/<skill>/<file>.md) are read by the next Claude Code session: an injected shell command
# ("!`...`"), hooks or a permission key would run there. SKILL.md may carry only these frontmatter keys.
SKILL_FRONTMATTER_KEYS: tuple[str, ...] = ("name", "description")
SKILL_FILE_MAX_BYTES = 64 * 1024
_SKILL_PATH_RE = re.compile(r"\.claude/skills/([A-Za-z0-9][A-Za-z0-9_.-]*)/([A-Za-z0-9][A-Za-z0-9_.-]*\.md)", re.ASCII)

# Data recorded for the free replay tests: not a way to start or fund a paid run.
PAID_RUN_EXEMPT = _patterns("exempt")


# Checks that must be present and green on the head before a merge (the names are the CI job names).
REQUIRED_CHECKS: tuple[str, ...] = (
    "Test (Python 3.14)",
    "Test (Windows, Python 3.14)",
    "Lint",
    "Type check",
    "Browser end to end (Chromium)",
    "Desktop (Linux container)",
    "Desktop (Windows runner)",  # KAN-285
    "Live server tests",  # KAN-286: the API tests that need only a local server
    "Tests fail without the fix",
    "Terraform (infra/gcp)",
    "Workflow lint",  # KAN-319: actionlint and the WORKFLOWS_FREE drift tests
    # KAN-319 (Vickey: every automated check is required): scripted evals and every Security workflow job.
    "Scripted evals",
    "Secrets (gitleaks)",
    "Python dependencies (pip-audit)",
    "Dashboard dependencies (npm audit)",
    "Python code (bandit)",
    "Workflows (zizmor)",
    "CodeQL (python)",
    "CodeQL (javascript-typescript)",
    "CodeQL (actions)",
)

# KAN-229: while an open issue carries this label, the gate merges nothing and posts no would-merge notes.
PAUSE_LABEL = "auto-work-paused"

# KAN-260: the verifier's pass is a check run posted by a separate GitHub App, not a comment the coding account
# could post itself. VERIFIER_APP_SLUG is the slug of the GitHub App Vickey creates (see docs/verifier-app.md);
# changing it needs Vickey. Only the verifier-only session holds that app's key.
VERIFIER_APP_SLUG = "operon-verifier"
# The numeric App ID is pinned too: a slug alone could be squatted by another app, an ID cannot.
VERIFIER_APP_ID = 5966259
VERIFIER_CHECK = "Operon verifier"
TOP_REVIEW_CHECK = "Operon top review"
CODEX_BOT = "chatgpt-codex-connector[bot]"
# KAN-337: a free backup review posted by the backup-review workflow on main.
BACKUP_BOT = "github-actions[bot]"
BACKUP_WORKFLOW = ".github/workflows/backup-review.yml"
BACKUP_MARKER = "operon-backup-review:v1"
BACKUP_EVENTS = frozenset({"workflow_run", "schedule", "workflow_dispatch"})
BACKUP_BRANCH = "main"
# The sweep greps this exact prefix out of the merge-ready report. Keep the trailing space.
CARRY_NOTE_PREFIX = "Codex review carried over from "
# First-parent commits after the reviewed sha. Longer than this, the gate asks for a fresh review.
_CARRY_CAP = 30
_DIFF_ACCEPT = "application/vnd.github.diff"
# (reviewed diff, steps). Each step is one first-parent commit after the review, oldest first.
CarrySteps = tuple[str, tuple[tuple[str, str], ...]]
GOOD_CONCLUSIONS = frozenset({"success", "skipped", "neutral"})


@dataclass(frozen=True)
class ChangedFile:
    filename: str
    status: str = "modified"
    previous_filename: str | None = None


# The Vercel project's Root Directory is dashboard/ (CLAUDE.md: don't move it). Its commit status only says
# something about a PR that changes a file there (KAN-320).
VERCEL_CONTEXT = "Vercel"
DASHBOARD_DIR = "dashboard/"


# Root build files (a root package.json, .npmrc, lockfiles) are deliberately not counted here: none exists, and
# tests/ci/test_pr_gate.py::test_the_dashboard_build_reads_nothing_outside_its_folder fails in the CI of any PR that adds
# one, so such a PR cannot pass the gate without changing that test (needs-vickey) or the CI that runs it (an edit to
# a free workflow: risky). Fable reviews only needs-vickey PRs (Vickey, 2026-12-06). This is a drift check, not a guard.
def touches_dashboard(files: Iterable[ChangedFile]) -> bool:
    """Whether any changed file (or the old name of a renamed one) is ``dashboard`` itself, is under it, or is a
    Vercel config file anywhere (``vercel.json``, ``.vercelignore``, a ``.vercel/`` folder), compared without case."""
    for f in files:
        for name in (f.filename, f.previous_filename):
            if not name:
                continue
            low = name.replace("\\", "/").casefold()
            parts = low.split("/")
            in_dashboard = low == DASHBOARD_DIR.rstrip("/") or low.startswith(DASHBOARD_DIR)
            vercel_config = parts[-1] in ("vercel.json", ".vercelignore") or ".vercel" in parts
            if in_dashboard or vercel_config:
                return True
    return False


def _matches(pattern: str, path: str) -> bool:
    pattern, path = pattern.casefold(), path.casefold()
    if pattern.endswith("/**"):
        # The bare directory (no trailing file) matches too.
        return path.startswith(pattern[:-2]) or path == pattern[:-3]
    return fnmatch.fnmatchcase(path, pattern)


def _is_collected_test(path: str) -> bool:
    return any(fnmatch.fnmatchcase(path.casefold().rsplit("/", 1)[-1], p) for p in TEST_FILE_PATTERNS)


def _low_risk_kind(path: str) -> bool:
    """Whether a non-src path (casefolded, no dot parts) is one of the allowed low-risk kinds."""
    name = path.rsplit("/", 1)[-1]
    if name in RISKY_NAMES or name.endswith(RISKY_SUFFIXES):
        return False
    if name.endswith(".md"):
        return True
    if path.startswith("docs/"):
        return name.endswith(DOCS_IMAGE_SUFFIXES)
    if path.startswith("tests/"):
        if path.startswith("tests/ci/") or path == "tests/test_invariants.py":
            return False
        if _is_collected_test(path) or name == "__init__.py":
            return True
        # Data files in a fixtures directory (never code: a .py file there could be loaded as a plugin).
        return "/fixtures/" in path and not name.endswith(".py")
    if path.startswith("dashboard/"):
        static_page = path.count("/") == 1 and name.endswith(".html")
        return static_page or name.endswith(".css") or path in DASHBOARD_STATIC
    return False


def _src_denied(path: str) -> bool:
    """On the src/ denylist. A denylisted ``x.py`` also denies a package ``x/`` that would shadow it."""
    for pattern in RISKY_PATTERNS:
        if _matches(pattern, path):
            return True
        if pattern.endswith(".py") and "*" not in pattern and _matches(pattern[:-3] + "/**", path):
            return True
    return False


def is_risky_path(path: str, status: str = "modified") -> bool:
    """Whether ``path`` is outside the low-risk kinds (needs a review). ``status`` is the file's change status in the PR."""
    path = path.replace("\\", "/").casefold()
    parts = path.split("/")
    # A path with empty, "." or ".." parts is not one we can reason about.
    if any(p in ("", ".", "..") for p in parts):
        return True
    name = parts[-1]
    if "__pycache__" in parts or name.endswith(BINARY_SUFFIXES) or name.startswith(RISKY_NAME_PREFIXES):
        return True
    if parts[0] == "src":
        # Only edits to existing files under src/operon/ can be low-risk. A new file (added, renamed or
        # copied in) can shadow an import (src/json.py, a package next to a denylisted module), so it
        # always needs the risky review.
        if status != "modified" or parts[1:2] != ["operon"]:
            return True
        if name in RISKY_NAMES or name == "__init__.py" or not name.endswith(SRC_TEXT_SUFFIXES):
            return True  # __init__.py runs on import
        return _src_denied(path)
    if any(p.startswith(".") for p in parts):
        return True
    return not _low_risk_kind(path)


def is_plain_agent_path(path: str) -> bool:
    """Whether ``path`` is exactly ``.claude/agents/<name>.md`` (one level, no odd parts), case-insensitively."""
    parts = path.replace("\\", "/").casefold().split("/")
    return (
        len(parts) == 3
        and parts[0] == ".claude"
        and parts[1] == "agents"
        and parts[2].endswith(".md")
        and len(parts[2]) > 3
    )


def is_claude_gated(raw: str, normalized: str) -> bool:
    """Any ``.claude`` path part or ``.mcp.json`` file, at any depth, except a plain agent definition."""
    parts = normalized.split("/")
    if parts[-1] == ".mcp.json":
        return True
    return ".claude" in parts and not is_plain_agent_path(raw)


def _has_odd_chars(text: str) -> bool:
    return any(unicodedata.category(c) in _AGENT_ODD_CATEGORIES and c not in "\n\t" for c in text)


def _plain_frontmatter_is_safe(text: str, keys: tuple[str, ...], max_bytes: int) -> bool:
    """A strict frontmatter of ``key: value`` lines for ``keys`` only, each at most once, no leading whitespace."""
    if len(text.encode("utf-8", "surrogatepass")) > max_bytes or _has_odd_chars(text):
        return False
    lines = text.split("\n")
    if lines[0] != "---" or "---" not in lines[1:]:
        return False
    end = lines.index("---", 1)
    if any(ln.rstrip() == "---" or ln.startswith(("hooks:", "mcpServers:")) for ln in lines[end + 1 :]):
        return False  # a second frontmatter-like block or a hooks line in the body
    line_re = re.compile(r"(" + "|".join(keys) + r"): (\S.*)")
    seen: set[str] = set()
    for line in lines[1:end]:
        m = line_re.fullmatch(line)
        if m is None or m.group(1) in seen:
            return False
        seen.add(m.group(1))
        if m.group(1) == "tools" and not all(_AGENT_WORD_RE.fullmatch(t.strip()) for t in m.group(2).split(",")):
            return False
    return True


def agent_file_is_safe(text: str) -> bool:
    """Whether an agent definition's text cannot run commands: a strict frontmatter of plain keys only.

    The frontmatter (between the first line ``---`` and the next ``---`` line) may hold only ``key: value`` lines for
    ``AGENT_FRONTMATTER_KEYS``, each at most once, with no leading whitespace; ``tools`` is a comma-separated list of
    plain words. Anything else (indentation, comments, blank lines, ``hooks:``, ``mcpServers:``, odd control or
    line-separator characters, a missing or unterminated frontmatter, a file over 64 KB) is not safe.
    """
    return _plain_frontmatter_is_safe(text, AGENT_FRONTMATTER_KEYS, AGENT_FILE_MAX_BYTES)


def skill_path_parts(path: str) -> tuple[str, str] | None:
    """``(skill folder, file name)`` when ``path`` is exactly ``.claude/skills/<skill>/<file>.md`` (case-exact).

    Anything else gives None.
    """
    m = _SKILL_PATH_RE.fullmatch(path)
    return (m.group(1), m.group(2)) if m else None


def skill_file_is_safe(text: str, path: str) -> bool:
    """Whether a skill file's text cannot run commands in the next session.

    Size cap, no odd control characters or byte-order mark, no ``!`` followed by a backtick anywhere (skill shell
    injection), no ``!`` anywhere on a code-fence line (three or more backticks or tildes, any info string).
    ``SKILL.md`` needs the plain frontmatter (keys ``name`` and ``description`` only, ``name`` equal to the folder);
    any other ``.md`` file must not start a frontmatter.
    """
    parts = skill_path_parts(path)
    if parts is None or "!`" in text or "\ufeff" in text:
        return False
    if any(("```" in ln or "~~~" in ln) and "!" in ln for ln in text.split("\n")):
        return False
    folder, name = parts
    if name.casefold() == "skill.md":
        if name != "SKILL.md" or not _plain_frontmatter_is_safe(text, SKILL_FRONTMATTER_KEYS, SKILL_FILE_MAX_BYTES):
            return False
        m = re.search(r"^name: (\S.*)$", text.split("\n---", 1)[0], re.M)
        return m is not None and m.group(1) == folder
    return (
        len(text.encode("utf-8", "surrogatepass")) <= SKILL_FILE_MAX_BYTES
        and not _has_odd_chars(text)
        and not text.lstrip().startswith("---")
    )


def _gh_json(endpoint: str) -> dict[str, Any] | None:
    """``gh api`` JSON object for ``endpoint`` (needs GH_TOKEN), or None on any failure."""
    try:
        out = subprocess.run(["gh", "api", endpoint], capture_output=True, timeout=60, check=False)  # noqa: S603, S607
        if out.returncode != 0:
            return None
        data = json.loads(out.stdout.decode("utf-8"))
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _gh_text(endpoint: str, accept: str) -> str | None:
    """``gh api`` response body for ``endpoint``, or None on any failure. Nothing is logged."""
    try:
        out = subprocess.run(
            ["gh", "api", "-H", f"Accept: {accept}", endpoint],  # noqa: S603, S607
            capture_output=True,
            timeout=60,
            check=False,
        )
        if out.returncode != 0:
            return None
        return out.stdout.decode("utf-8")
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None


def agent_name_matches(text: str, path: str) -> bool:
    """Whether the frontmatter ``name:`` is a plain word equal to the file stem (case-sensitive), so no file shadows another."""
    stem = path.replace("\\", "/").rsplit("/", 1)[-1][:-3]
    m = re.search(r"^name: (\S.*)$", text.split("\n---", 1)[0], re.M)
    return m is not None and _AGENT_WORD_RE.fullmatch(m.group(1)) is not None and m.group(1) == stem


def _readable_max_bytes(path: str) -> int | None:
    """The size cap for a path the gate may read (an agent file or a skill file), else None."""
    parts = path.split("/")
    if len(parts) == 3 and parts[:2] == [".claude", "agents"] and is_plain_agent_path(path):
        return AGENT_FILE_MAX_BYTES
    if skill_path_parts(path) is not None:
        return SKILL_FILE_MAX_BYTES
    return None


def head_file_reader(
    repo: str, ref: str, fetch: Callable[[str], dict[str, Any] | None] = _gh_json
) -> Callable[[str], str | None]:
    """A reader of a changed file's text at commit ``ref`` of ``repo``. None on any failure (fail closed).

    Only these paths can be read: ``.claude/agents/<name>.md`` and ``.claude/skills/<skill>/<file>.md``. It walks
    the git tree (commit, then each directory, then the file) so it can require every directory to be a real tree
    and the file a regular blob of mode 100644: a symlink, executable, submodule, missing or truncated entry, a
    case mismatch, a file over 64 KB or bad base64 or UTF-8 gives None. ``fetch(endpoint)`` returns a JSON object
    (default: ``gh api``).
    """

    def read(path: str) -> str | None:
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or not re.fullmatch(r"[0-9a-fA-F]{40}", ref):
            return None
        parts = path.split("/")
        cap = _readable_max_bytes(path)
        if cap is None:
            return None
        try:
            commit = fetch(f"repos/{repo}/git/commits/{ref}")
            sha = ((commit or {}).get("tree") or {}).get("sha")
            for i, name in enumerate(parts):
                if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
                    return None
                tree = fetch(f"repos/{repo}/git/trees/{sha}")
                entries = (tree or {}).get("tree")
                if tree is None or tree.get("truncated") or not isinstance(entries, list):
                    return None
                match = [e for e in entries if isinstance(e, dict) and e.get("path") == name]
                if len(match) != 1:
                    return None
                entry = match[0]
                last = i == len(parts) - 1
                if entry.get("type") != ("blob" if last else "tree") or entry.get("mode") != (
                    "100644" if last else "040000"
                ):
                    return None
                sha = entry.get("sha")
            if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
                return None
            blob = fetch(f"repos/{repo}/git/blobs/{sha}")
            if blob is None or blob.get("encoding") != "base64" or not isinstance(blob.get("content"), str):
                return None
            size = blob.get("size")
            if not isinstance(size, int) or size > cap:
                return None
            raw = base64.b64decode(blob["content"], validate=False)
            if len(raw) > cap or len(raw) != size:
                return None
            return raw.decode("utf-8")
        except (ValueError, UnicodeDecodeError, TypeError, AttributeError):
            return None

    return read


PAID_FALLBACK_CATEGORY = "paid-run, merge-check or infrastructure file"  # only if a paid row has no category (a test forbids it)
CLAUDE_CONFIG_CATEGORY = ".claude config"


def _paid_rule(path: str) -> ClassRule | str | None:
    """The needs-vickey rule ``path`` falls under, before the free exceptions in ``_free_exception``, or None.

    One walk for the test and the reason (KAN-354): ``CLAUDE_CONFIG_CATEGORY`` for a ``.claude`` or ``.mcp.json``
    path, else the first ``paid`` row of ``CLASS_RULES`` (that is ``PAID_RUN_PATTERNS``, in order) that matches, unless
    a ``PAID_RUN_EXEMPT`` pattern matches first.
    """
    raw = path.replace("\\", "/").casefold()
    path = posixpath.normpath(raw).casefold()
    if is_claude_gated(raw, path):
        return CLAUDE_CONFIG_CATEGORY
    if any(_matches(p, path) for p in PAID_RUN_EXEMPT):
        return None
    for rule in CLASS_RULES:
        if rule.kind != "paid":
            continue
        pattern = rule.pattern
        if _matches(pattern, path):
            return rule
        # KAN-230: a package named like a listed module (run_usage/ next to run_usage.py) would shadow it.
        if pattern.endswith(".py") and "*" not in pattern and _matches(pattern[:-3] + "/**", path):
            return rule
    return None


def is_paid_run_path(path: str) -> bool:
    """Whether ``path`` is under a needs-vickey pattern, before the free exceptions in ``_free_exception``.

    Such a path could start a paid run, change how paid runs start or what they may spend, change the merge check or a
    Claude Code config file, or change the cloud infrastructure paid runs use (``infra/``).
    """
    return _paid_rule(path) is not None


def paid_category(path: str) -> str:
    """What kind of needs-vickey file ``path`` is, named in the reason it waits for Vickey (KAN-354)."""
    rule = _paid_rule(path)
    if isinstance(rule, str):
        return rule
    return (rule.category if rule else "") or PAID_FALLBACK_CATEGORY


def _free_exception(name: str, status: str, renamed: bool, read_file: Callable[[str], str | None] | None) -> str | None:
    """Why a path under a needs-vickey pattern is still free, or None when it waits.

    Only an EDIT can be free for an evals module or a script (``status`` modified, the file not renamed).
    A skill file can also be added or removed, and renamed when both names are skill files; its text is read at head.
    """
    folded = posixpath.normpath(name.replace("\\", "/")).casefold()
    in_dot_folder = any(part.startswith(".") for part in folded.split("/"))  # nested .claude/, any dot folder
    if folded.endswith(".md") and folded.startswith(DOCS_FREE_FOLDERS) and not in_dot_folder:
        if not is_claude_gated(name.replace("\\", "/").casefold(), folded):
            return "docs only"
    if status == "modified" and not renamed:
        if name in EVALS_FREE or name in SCRIPTS_FREE or name in EVALS_REPORT_HELPERS or name in WORKFLOWS_FREE:
            return "free offline module"
    if skill_path_parts(name) is not None:
        if status == "removed":
            return "skill file removed"
        text = read_file(name) if read_file else None
        return "safe skill file" if text is not None and skill_file_is_safe(text, name) else None
    return None


def _is_test(path: str) -> bool:
    return path.casefold().startswith("tests/")


def classify(
    files: list[ChangedFile], is_fork: bool, read_file: Callable[[str], str | None] | None = None
) -> tuple[str, list[str]]:
    """Return (``low-risk`` | ``risky`` | ``needs-vickey``, reasons). Risky when in any doubt.

    A fork is at least risky (needs-vickey when it also touches paid-run files); ``merge_ready`` refuses every fork.
    A PR with ``MAX_FILES`` or more files is needs-vickey: the files API may have cut its list short.
    ``read_file(path)`` returns a changed file's text at the head commit (or None); a plain agent definition
    (``.claude/agents/<name>.md``, not deleted) is risky only when it is read and ``agent_file_is_safe``, else needs-vickey.
    The same holds for a skill file (``skill_file_is_safe``); an edit to an ``EVALS_FREE``, ``EVALS_REPORT_HELPERS``, ``SCRIPTS_FREE`` or ``WORKFLOWS_FREE`` file, or any Markdown file under evals/, infra/ or scripts/, is
    risky without reading it. Workflow files are never read; they all wait except an edit to a ``WORKFLOWS_FREE`` file.
    """
    if len(files) >= MAX_FILES:
        return PAID, [f"{len(files)} changed files reaches the API limit: the list may be incomplete"]
    reasons: list[str] = []
    paid: list[str] = []
    if is_fork:
        reasons.append("PR is from a fork")
    if not files:
        reasons.append("no changed files listed")
    for f in files:
        names = [(f.filename, f.status)] + ([(f.previous_filename, "removed")] if f.previous_filename else [])
        for name, status in names:
            if is_plain_agent_path(name) and name.replace("\\", "/").casefold().endswith("/verifier.md"):
                paid.append(f"needs Vickey's merge (the verifier posts the pass check, so its definition is a merge input): {name}")
            if is_paid_run_path(name):
                why = _free_exception(name, status, bool(f.previous_filename), read_file)
                if why is None:
                    paid.append(f"needs Vickey's merge ({paid_category(name)}): {name}")
                elif why == "docs only":
                    reasons.append(f"risky path (docs under evals/, infra/ or scripts/): {name}")
            if is_risky_path(name, status):
                reasons.append(f"risky path: {name}" + (f" ({status})" if status != "modified" else ""))
        if is_plain_agent_path(f.filename) and f.status != "removed" and not is_paid_run_path(f.filename):
            text = read_file(f.filename) if read_file else None
            if text is None or not agent_file_is_safe(text) or not agent_name_matches(text, f.filename):
                paid.append(f"needs Vickey's merge (agent definition unreadable or beyond plain frontmatter): {f.filename}")
        if f.status == "removed" and _is_test(f.filename):
            reasons.append(f"test file deleted: {f.filename}")
        if f.status == "renamed" and f.previous_filename and _is_collected_test(f.previous_filename):
            if not _is_collected_test(f.filename):
                reasons.append(f"test file renamed to a non-test: {f.previous_filename}")
    if paid:
        return PAID, list(dict.fromkeys(paid))
    reasons = list(dict.fromkeys(reasons))
    return (RISKY if reasons else LOW), reasons or ["only docs, tests and non-gate source changed"]


def _iter_codex_reviews(comments: Iterable[dict[str, Any]]) -> Iterable[dict[str, Any]]:
    """Every ``code_review`` object in a Codex-bot comment, in comment order."""
    for c in comments:
        if not isinstance(c, dict) or (c.get("user") or {}).get("login") != CODEX_BOT:
            continue
        # The summary hides its state in an HTML comment whose braces are entities (&#123; ... &#125;).
        body = html.unescape(c.get("body") or "")
        idx = body.find("codex-review-state")
        brace = body.find("{", idx) if idx >= 0 else -1
        if brace < 0:
            continue
        try:
            obj, _ = json.JSONDecoder().raw_decode(body[brace:])
        except ValueError:
            continue
        review = obj.get("code_review") if isinstance(obj, dict) else None
        if isinstance(review, dict):
            yield review


def _find_codex_state(comments: Iterable[dict[str, Any]]) -> dict[str, Any] | None:
    """The newest ``codex-review-state`` JSON object in a Codex-bot comment, or None."""
    found: dict[str, Any] | None = None
    for review in _iter_codex_reviews(comments):
        found = review
    return found


def _find_codex_state_for_head(comments: Iterable[dict[str, Any]], head: str) -> dict[str, Any] | None:
    """The newest Codex review whose ``commit_sha`` is this head, or None.

    A later summary for an older commit must not hide a completed review of the current head.
    """
    found: dict[str, Any] | None = None
    for review in _iter_codex_reviews(comments):
        if _sha_is(review.get("commit_sha"), head):
            found = review
    return found


def _latest_completed_codex_for_head(comments: Iterable[dict[str, Any]], head: str) -> dict[str, Any] | None:
    """The newest completed Codex review of this head, or None.

    A later in-progress summary of the same head must not erase completed findings.
    """
    found: dict[str, Any] | None = None
    for review in _iter_codex_reviews(comments):
        if _sha_is(review.get("commit_sha"), head) and review.get("status") == "completed":
            found = review
    return found


def is_fork_pr(pr: dict[str, Any]) -> bool:
    """Whether ``pr`` (a pulls API object) comes from another repository. Unknown repos count as a fork."""
    head_repo = ((pr.get("head") or {}).get("repo") or {}).get("full_name")
    base_repo = ((pr.get("base") or {}).get("repo") or {}).get("full_name")
    return head_repo is None or head_repo != base_repo


REAL_CHECK_REASON = "no 'Real check:' line with a link in the PR description"

# A line that looks like a code fence after any run of spaces, tabs, quote marks and list markers: the scan stops there.
_FENCE_LIKE_RE = re.compile(r"^(?:[ \t>]|[-*+](?=[ \t])|\d{1,9}[.)](?=[ \t]))*(?:```|~~~)")
# A top-level line (no indentation, no quote): one optional list marker, one optional heading mark, then the words.
_REAL_CHECK_LINE_RE = re.compile(
    r"^(?:(?:[-*+]|\d{1,9}[.)]) )?(?:\#{1,6} )?[*_]*real check *[*_]* *:(?P<rest>.*)$", re.IGNORECASE
)
_LINK_RE = re.compile(r"https?://\S")
_LINE_BREAK_RE = re.compile(r"\r\n|\r|\n")  # not str.splitlines(): it also splits on \x0b, \x0c, \x85, U+2028 ...


# The scan also stops at a blockquote (after spaces and list markers), which can swallow a following line.
_QUOTE_START_RE = re.compile(r"^(?:[ \t]|[-*+](?=[ \t])|\d{1,9}[.)](?=[ \t]))*>")
_AUTOLINK_RE = re.compile(r"<[A-Za-z][A-Za-z0-9+.-]{1,31}:[^\s<>]*>")
_TAG_OPENER_RE = re.compile(r"<[/?!A-Za-z]")  # raw HTML tag, closing tag, processing instruction, declaration, CDATA


def _scan_line(line: str, in_comment: bool) -> tuple[str, bool, bool]:
    """One line, left to right: ``(visible text, comment still open at the end, stop)``.

    Inside a comment, text is skipped up to ``-->``. Outside, a backtick run of length n starts a code span that the next
    run of exactly n on the line closes; its text is literal (kept in the visible text, never checked for comments or
    tags), and a run with no partner means stop. ``<!--`` starts a comment. A raw HTML tag, ``</``, ``<?`` or any other
    ``<!`` means stop; an autolink such as ``<https://x>`` is plain text.
    """
    out: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        if in_comment:
            end = line.find("-->", i)
            if end < 0:
                break
            i, in_comment = end + 3, False
            continue
        c = line[i]
        if c == "`":
            run = re.compile(r"`+").match(line, i)
            assert run is not None
            size = run.end() - i
            close = next((m for m in re.finditer(r"`+", line[run.end() :]) if len(m.group()) == size), None)
            if close is None:
                return "".join(out), in_comment, True
            stop_at = run.end() + close.end()
            out.append(line[i:stop_at])
            i = stop_at
        elif line.startswith("<!--", i):
            in_comment = True
            i += 4
        elif c == "<":
            auto = _AUTOLINK_RE.match(line, i)
            if auto:
                out.append(auto.group())
                i = auto.end()
            elif _TAG_OPENER_RE.match(line, i):
                return "".join(out), in_comment, True
            else:
                out.append(c)
                i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out), in_comment, False


def real_check_rest(body: str | None) -> str | None:
    """The visible text after "Real check:" on the line ``has_real_check`` accepts, or None.

    Same scan as the docstring on ``has_real_check``: the first top-level line that matches as written, with the link
    outside comments, and nothing before it that stops the scan.
    """
    if not isinstance(body, str):
        return None
    in_comment = False
    for raw in _LINE_BREAK_RE.split(body):
        if _FENCE_LIKE_RE.match(raw):
            return None
        line, in_comment, stop = _scan_line(raw, in_comment)
        if stop or _FENCE_LIKE_RE.match(line) or _QUOTE_START_RE.match(line):
            return None
        m_raw = _REAL_CHECK_LINE_RE.match(raw)
        m = _REAL_CHECK_LINE_RE.match(line)
        if m_raw and m and _LINK_RE.search(m.group("rest")):
            return m.group("rest")
    return None


def has_real_check(body: str | None) -> bool:
    """Whether a PR description has a "Real check:" line with a link on the same line (KAN-298).

    The line must be a top-level line (column 0, no quote, at most one list marker and one heading mark before the
    words), must match as written (a comment before the words does not count, and the link must be outside
    comments), and must come before any code block, quote or HTML. The scan fails closed where it can: lines are
    split on CR, LF or CRLF only, HTML comments (may span lines, an unclosed one runs to the end) never count, and
    the scan stops, so that line and everything after it cannot count, at the first line that is fence-like (```
    or ~~~ after any spaces, quote marks and list markers, even inside a comment) or, outside comments and code
    spans (``_scan_line``), has a raw HTML tag, ``<?`` or ``<!`` (other than a comment), starts with a quote mark,
    or leaves a backtick run unmatched. Text inside a matched code span is literal. It is a line scan, not a
    Markdown parser, so it can disagree with GitHub's rendering (an escaped backtick can put a line inside an HTML
    comment or a code span on GitHub, and a ``$$`` block shows it as math, so GitHub shows no plain line where the
    scan reads one). The link must still be a successful run or job of the head, which the gate checks separately.
    """
    return real_check_rest(body) is not None


# The placeholder words of the "Who did what" check (KAN-353). This is the one list: the regex and the reason text
# below are built from it, and a test checks that the docs which tell people the list (reviewer.md, SKILL.md,
# local-playbook.md) name every word. Matched anywhere on the line, as whole words; a space inside a phrase
# stands for any run of spaces, hyphens or underscores.
PLACEHOLDER_WORDS = ("pending", "in progress", "running", "TBD", "WIP", "queued")
# Matched only as a stage's whole status ("Review: waiting", "(not started)"), never inside a result.
WHOLE_STATUS_PLACEHOLDERS = ("todo", "waiting", "not started", "not yet", "?", "...")

PENDING_STEP_REASON = (
    "the 'Who did what' line in the PR description still says a placeholder ("
    + ", ".join(PLACEHOLDER_WORDS)
    + ", or as a whole status "
    + ", ".join(WHOLE_STATUS_PLACEHOLDERS[:-1])
    + " or "
    + WHOLE_STATUS_PLACEHOLDERS[-1]
    + ")"
)

# After any leading Markdown or HTML markup (spaces, list markers, quote marks, heading marks, emphasis,
# backticks, table bars, tags such as <b>), in any order: the words "who did what".
_WHO_DID_WHAT_RE = re.compile(
    r"^(?:[^\S\r\n]|[-*+>#|`~_]|\d{1,9}[.)]|<[^<>\r\n]*>)*who[^\S\r\n]+did[^\S\r\n]+what",
    re.IGNORECASE,
)
# Whole words only ("rerunning", "TBDs" and "pending1" are not flagged), but an underscore counts as a word edge
# (`_pending_`, `work_in_progress`). Between two words: any non-newline space (a non-breaking space too), a
# hyphen or an underscore.
_SEP = r"(?:[^\S\r\n]|[-_])+"
# Spaces, emphasis, backticks and HTML tags around a whole status: "**Review:** todo", "Review: <b>waiting</b>".
_MARKUP = r"(?:[^\S\r\n]|[*_`~]|<[^<>\r\n]*>)*"


def _placeholder_pattern(word: str) -> str:
    """The regex text for one placeholder word: a space between parts is ``_SEP``, "?" is a run of them and "..."
    is three dots or the one ellipsis character."""
    if word == "?":
        return r"\?+"
    if word == "...":
        return r"\.\.\.|…"
    return _SEP.join(re.escape(part) for part in word.split(" "))


_PENDING_RE = re.compile(
    # Anywhere on the line, as a whole word: "Review: Fable 5.2 (still running)" and "running now" are flagged, and
    # so is "tests running green" (write the result without the word).
    rf"(?<![^\W_])(?:{'|'.join(_placeholder_pattern(w) for w in PLACEHOLDER_WORDS)})(?![^\W_])"
    # Only as a stage's whole status: after a colon, an opening bracket or a table bar (or at the line start),
    # before a closing bracket, a separator, a full stop, an exclamation mark or the line end. "Fable: not run"
    # and "fixed the todo list" are results, not placeholders.
    rf"|(?:^|[(\[:|]){_MARKUP}(?:{'|'.join(_placeholder_pattern(w) for w in WHOLE_STATUS_PLACEHOLDERS)}){_MARKUP}"
    r"(?=$|[)\],;|·.!])",
    re.IGNORECASE,
)
_HTML_TAG_RE = re.compile(r"<[^<>\r\n]*>")  # a closing </b> after the label is markup, not content
_LETTER_RE = re.compile(r"[^\W_]")
# A Markdown heading (after spaces and quote marks): its level is the number of # marks.
_HEADING_RE = re.compile(r"^[^\S\r\n]*(?:>[^\S\r\n]*)*(#{1,6})(?![^\W_])")


def _ends_with_hard_break(line: str) -> bool:
    """Markdown: two trailing spaces or a backslash end a line. Checked from the end, not with a regex, so a long run
    of spaces in the middle of a line costs one pass (Codex on 3662eea: a regex search took 24 s on 64 KB)."""
    return line.endswith("\\") or len(line) - len(line.rstrip(" \t")) >= 2


def _visible(line: str) -> str:
    """The line without zero-width and other format characters (Unicode Cf), which render as nothing."""
    return "".join(c for c in line if unicodedata.category(c) != "Cf")


def _section_lines(lines: list[str], i: int) -> list[str]:
    """The lines a "who did what" label on line ``i`` heads, or none when the label line holds the stages itself.

    A heading label ("## Who did what (stages)") heads every following line up to the next heading of the same
    or a higher level; blank lines and sub-headings stay inside. Any other label line with nothing after the
    label but markup ("**Who did what:**") heads the lines from the first non-blank one up to the next blank line
    or heading. A label line with words after the label holds the stages itself, plus the lines it runs on to
    with a Markdown hard line break. A section that is not under a heading also ends at the next "who did what"
    line, which is checked on its own; a heading section runs on past it (only to the next heading of its level,
    so at most six nested heading scans). Each line is scanned a bounded number of times, so a long body stays
    linear. Under a bare label a loose list is cut at its first blank line; put the stages under a heading
    instead.
    """
    heading = _HEADING_RE.match(lines[i])
    if heading:
        level = len(heading.group(1))
        out: list[str] = []
        for following in lines[i + 1:]:
            sub = _HEADING_RE.match(following)
            if sub and len(sub.group(1)) <= level:
                break
            out.append(following)
        return out
    found = _WHO_DID_WHAT_RE.match(lines[i])
    if found is None:
        return []
    if _LETTER_RE.search(_HTML_TAG_RE.sub("", lines[i][found.end():])):
        # The stages are on the label line, and on the lines it continues with a Markdown hard line break (two
        # trailing spaces or a backslash).
        out = []
        prev = lines[i]
        for following in lines[i + 1:]:
            if not _ends_with_hard_break(prev) or _WHO_DID_WHAT_RE.match(following):
                break
            out.append(following)
            prev = following
        return out
    out = []
    for following in lines[i + 1:]:
        if _WHO_DID_WHAT_RE.match(following):
            break  # the next label is checked on its own; stopping here keeps the scan linear
        if not following.strip():
            if out:
                break
            continue  # blank lines between the label and its first stage
        if _HEADING_RE.match(following):
            break
        out.append(following)
    return out


def has_pending_step(body: str | None) -> bool:
    """Whether a "Who did what" line still says a placeholder such as "pending" or "TBD" (KAN-300, KAN-309).

    The words are ``PLACEHOLDER_WORDS`` (anywhere) and ``WHOLE_STATUS_PLACEHOLDERS`` (whole status only); the
    paragraph below describes them for a reader and is kept in step by a test (KAN-353).

    Only a line that starts with "who did what" (after any leading Markdown or HTML markup) counts, plus the
    section it heads (``_section_lines``). Any non-newline space, a non-breaking one too, counts as a space, and
    format characters such as a zero-width space are dropped first. A whole word "pending", "running", "TBD",
    "WIP" or "queued", or "in progress" (spaces, hyphens or underscores between), anywhere on such a line is
    flagged, even inside an HTML comment or a code span (fail closed). "todo", "waiting", "not started", "not
    yet", "?" and "..." are flagged only as a stage's whole status, such as "(waiting)" or "Review: not
    started.". "Fable: not run" is a result, not a placeholder. Underscores count as word edges, so Markdown emphasis does not hide a word.
    "Pending" on any other line (Operon has a PENDING verification state) is not flagged.
    """
    if not isinstance(body, str):
        return False
    lines = [_visible(raw) for raw in _LINE_BREAK_RE.split(body)]
    for i, line in enumerate(lines):
        if not _WHO_DID_WHAT_RE.match(line):
            continue
        if any(_PENDING_RE.search(x) for x in [line, *_section_lines(lines, i)]):
            return True
    return False


# A Real check link is a claim until GitHub says the run is this head. Commit URLs never count.
_URL_RE = re.compile(r"https?://[^\s<>)\]]+")
_RUN_URL_RE = re.compile(
    r"^https?://github\.com/(?P<owner>[A-Za-z0-9_.-]+)/(?P<repo>[A-Za-z0-9_.-]+)"
    r"/actions/runs/(?P<run>[0-9]+)(?:/job/(?P<job>[0-9]+))?/?$"
)
_COMMENT_URL_RE = re.compile(
    r"^https?://github\.com/(?P<owner>[A-Za-z0-9_.-]+)/(?P<repo>[A-Za-z0-9_.-]+)"
    r"/(?:pull|issues)/[0-9]+#issuecomment-(?P<id>[0-9]+)/?$"
)
_COMMIT_URL_RE = re.compile(
    r"^https?://github\.com/(?P<owner>[A-Za-z0-9_.-]+)/(?P<repo>[A-Za-z0-9_.-]+)/commit/(?P<sha>[0-9a-fA-F]+)/?$"
)
_FAILED_JOBS = frozenset({"failure", "timed_out", "startup_failure"})
# "behind" is not ready: a ruleset that requires the branch to be up to date refuses the merge.
# "unknown" is GitHub still computing it.
_MERGEABLE_OK = frozenset({"clean", "unstable", "blocked", "draft", "has_hooks"})
NO_PROOF_REASON = "real check does not point at a workflow run or job of the head"
PROOF_UNREAD_REASON = "real check evidence was not read"


def _urls_in(text: str) -> list[str]:
    """http(s) URLs in ``text``, without a trailing bracket or ``.,;:``."""
    return [m.group().rstrip(".,;:") for m in _URL_RE.finditer(text)]


def _classify_url(url: str) -> tuple[str, str, str, str, str | None] | None:
    """``(kind, owner, repo, primary, job_id)`` for a run, job, comment or commit URL, else None.

    A query string is ignored. A fragment is ignored on a run or job URL (a log link ends in ``#step:3:1`` and still
    names that job) and kept for a comment URL, which is identified by ``#issuecomment-<id>``.
    """
    no_query = url.split("?", 1)[0]
    comment = _COMMENT_URL_RE.match(no_query)
    if comment is not None:
        return ("comment", comment.group("owner"), comment.group("repo"), comment.group("id"), None)
    path = no_query.split("#", 1)[0]
    run = _RUN_URL_RE.match(path)
    if run is not None:
        job = run.group("job")
        return ("job" if job else "run", run.group("owner"), run.group("repo"), run.group("run"), job)
    commit = _COMMIT_URL_RE.match(path)
    if commit is not None:
        return ("commit", commit.group("owner"), commit.group("repo"), commit.group("sha"), None)
    return None


def _pr_repo(pr: dict[str, Any]) -> str:
    name = ((pr.get("base") or {}).get("repo") or {}).get("full_name")
    return name if isinstance(name, str) else ""


def _same_repo(owner: str, repo: str, full: str) -> bool:
    return f"{owner}/{repo}".casefold() == full.casefold() and bool(full)


def _id_str(value: object) -> str:
    """A GitHub id as digits. Bool is an int in Python and is never an id."""
    if type(value) is int:
        return str(value)
    if isinstance(value, str) and value.isdigit():
        return value
    return ""


def _sha_is(sha: object, head: str) -> bool:
    return isinstance(sha, str) and bool(head) and sha.lower() == head.lower()


def _sha_ok(sha: object, head: str, also: str | None) -> bool:
    """True when ``sha`` is this head, or the reviewed sha a carried Codex review names."""
    return _sha_is(sha, head) or (also is not None and _sha_is(sha, also))


def _is_sha40(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{40}", value) is not None


def _proof_maps(proof: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    if not isinstance(proof, dict):
        return {}, {}, {}
    runs = proof.get("runs") if isinstance(proof.get("runs"), dict) else {}
    comments = proof.get("comments") if isinstance(proof.get("comments"), dict) else {}
    unread = proof.get("unreadable") if isinstance(proof.get("unreadable"), dict) else {}
    return runs, comments, unread


def _comment_text(
    cid: str, comments: list[dict[str, Any]], extra: dict[str, Any], unread: dict[str, Any]
) -> tuple[str | None, str | None]:
    """``(body, problem)``. ``problem`` is set when the comment was not available."""
    for c in comments:
        if isinstance(c, dict) and _id_str(c.get("id")) == cid and isinstance(c.get("body"), str):
            return c["body"], None
    body = extra.get(cid)
    if isinstance(body, str):
        return body, None
    bag = unread.get("comments") if isinstance(unread.get("comments"), dict) else {}
    if cid in bag:
        return None, f"real check comment {cid} could not be read"
    return None, f"real check comment {cid} was not read"


def _job_named(job: dict[str, Any], job_id: str) -> str:
    name = job.get("name")
    return name if isinstance(name, str) and name else job_id


def _judge_job(
    run_id: str,
    job_id: str,
    head: str,
    runs: dict[str, Any],
    unread_runs: dict[str, Any],
    linked: dict[str, Any] | None = None,
    unread_jobs: dict[str, Any] | None = None,
    also_sha: str | None = None,
) -> tuple[list[str], bool]:
    """Reasons a job URL is not proof of ``head``, and whether it qualifies.

    The parent run's conclusion is ignored: a cancelled run can still hold the job that is the proof, and it can
    also hold a failed job that the run conclusion (cancelled, not failure) would hide. A job fetched by its own id
    (``linked``) counts even when a later attempt of the same run no longer lists that id. Its ``run_id`` must be
    the run in the URL.
    """
    direct = linked.get(job_id) if isinstance(linked, dict) and isinstance(linked.get(job_id), dict) else None
    if direct is not None:
        got = _id_str(direct.get("run_id"))
        if got and got != run_id:
            return [f"real check job {job_id} belongs to run {got}, not {run_id}"], False
        job: dict[str, Any] | None = direct
    elif isinstance(unread_jobs, dict) and job_id in unread_jobs:
        return [f"real check job {job_id} could not be read"], False
    else:
        if run_id in unread_runs:
            return [f"real check run {run_id} could not be read"], False
        run = runs.get(run_id)
        if not isinstance(run, dict):
            return [f"real check run {run_id} was not read"], False
        jobs = run.get("jobs") if isinstance(run.get("jobs"), list) else None
        job = next((j for j in jobs or [] if isinstance(j, dict) and _id_str(j.get("id")) == job_id), None)
        if jobs is None or job is None:
            return [f"real check job {job_id} was not in run {run_id}"], False
    reasons: list[str] = []
    sha = job.get("head_sha")
    if not isinstance(sha, str) or not sha:
        reasons.append(f"real check job {job_id} has no head sha")
    elif not _sha_ok(sha, head, also_sha):
        reasons.append(f"real check job {job_id} is for {sha}, not the head")
    name = _job_named(job, job_id)
    conclusion = job.get("conclusion")
    if conclusion != "success":
        shown = conclusion if isinstance(conclusion, str) else "missing"
        reasons.append(f"real check job {job_id} ({name}) conclusion is {shown}")
    elif job.get("status") not in (None, "completed"):
        reasons.append(f"real check job {job_id} ({name}) is not completed")
    return reasons, not reasons


def _judge_run(
    run_id: str, head: str, runs: dict[str, Any], unread_runs: dict[str, Any], also_sha: str | None = None
) -> tuple[list[str], bool]:
    """Reasons a run URL is not proof of ``head``. A failed job blocks even when the run was cancelled."""
    if run_id in unread_runs:
        return [f"real check run {run_id} could not be read"], False
    run = runs.get(run_id)
    if not isinstance(run, dict):
        return [f"real check run {run_id} was not read"], False
    reasons: list[str] = []
    sha = run.get("head_sha")
    if not isinstance(sha, str) or not sha:
        reasons.append(f"real check run {run_id} has no head sha")
    elif not _sha_ok(sha, head, also_sha):
        reasons.append(f"real check run {run_id} is for {sha}, not the head")
    jobs = run.get("jobs") if isinstance(run.get("jobs"), list) else None
    if jobs is None or run.get("jobs_complete") is not True:
        reasons.append(f"real check run {run_id} jobs were not read")
        jobs = [] if jobs is None else jobs
    failed: tuple[str, str, str] | None = None
    run_sha_wrong = isinstance(sha, str) and bool(sha) and not _sha_ok(sha, head, also_sha)
    for job in jobs:
        if not isinstance(job, dict):
            continue
        jid = _id_str(job.get("id")) or "?"
        jsha = job.get("head_sha")
        # A run of another commit has that same sha on every job. Say it once, on the run.
        if isinstance(jsha, str) and jsha and not _sha_ok(jsha, head, also_sha):
            if not (run_sha_wrong and jsha.lower() == sha.lower()):
                reasons.append(f"real check run {run_id} job {jid} is for {jsha}, not the head")
        conclusion = job.get("conclusion")
        if failed is None and isinstance(conclusion, str) and conclusion in _FAILED_JOBS:
            failed = (_job_named(job, jid), jid, conclusion)
    if failed is not None:
        name, jid, conclusion = failed
        if run.get("conclusion") == "cancelled":
            reasons.append(f"real check run {run_id} was cancelled and job {name} ({jid}) conclusion is {conclusion}")
        else:
            reasons.append(f"real check run {run_id} has a failed job ({name}: {conclusion})")
    else:
        conclusion = run.get("conclusion")
        if conclusion != "success" or run.get("status") not in (None, "completed"):
            shown = conclusion if isinstance(conclusion, str) else "missing"
            reasons.append(f"real check run {run_id} conclusion is {shown}")
    return reasons, not reasons


def _judge_embedded(
    body: str,
    head: str,
    repo: str,
    runs: dict[str, Any],
    unread: dict[str, Any],
    linked: dict[str, Any] | None = None,
    also_sha: str | None = None,
) -> tuple[list[str], bool]:
    """Run and job URLs inside a comment. No embedded run means the comment is not proof and not a problem."""
    unread_runs = unread.get("runs") if isinstance(unread.get("runs"), dict) else {}
    unread_jobs = unread.get("jobs") if isinstance(unread.get("jobs"), dict) else {}
    reasons: list[str] = []
    qualified = False
    found = False
    for url in _urls_in(body):
        parsed = _classify_url(url)
        if parsed is None or parsed[0] not in ("run", "job"):
            if parsed is not None and parsed[0] == "commit":
                found = True
                reasons.append(f"real check links a commit ({parsed[3]}), not a workflow run of the head")
            continue
        found = True
        kind, owner, name, run_id, job_id = parsed
        if not _same_repo(owner, name, repo):
            reasons.append(f"real check link is for {owner}/{name}, not {repo or 'this repo'}")
            continue
        part, ok = (
            _judge_job(run_id, job_id or "", head, runs, unread_runs, linked, unread_jobs, also_sha)
            if kind == "job"
            else _judge_run(run_id, head, runs, unread_runs, also_sha)
        )
        reasons.extend(part)
        qualified = qualified or ok
    if not found:
        return [], False
    return reasons, qualified and not reasons


def proof_problems(
    pr: dict[str, Any],
    comments: list[dict[str, Any]],
    proof: dict[str, Any] | None,
    also_sha: str | None = None,
) -> list[str]:
    """Why the Real check line is not a successful run or job of the head. Empty when it is.

    The line is a claim. A workflow run or job URL counts when the fetched object is this head and succeeded; a
    comment counts only when it embeds such a URL. One stale or failed link on the line blocks it, even if another
    link is the head. A prose comment with no run URL does not block a line that also has a good job link.
    ``proof is None`` fail-closes when a run, job or comment has to be read. A commit URL fails with no fetch.
    """
    head = (pr.get("head") or {}).get("sha") or ""
    head = head if isinstance(head, str) else ""
    repo = _pr_repo(pr)
    rest = real_check_rest(pr.get("body"))
    if rest is None:
        return []
    links = _urls_in(rest)
    if not links:
        return ["real check link could not be read"]
    runs, extra, unread = _proof_maps(proof)
    unread_runs = unread.get("runs") if isinstance(unread.get("runs"), dict) else {}
    unread_jobs = unread.get("jobs") if isinstance(unread.get("jobs"), dict) else {}
    linked = proof.get("linked_jobs") if isinstance(proof, dict) and isinstance(proof.get("linked_jobs"), dict) else {}
    blocking: list[str] = []
    qualified = False
    needs_evidence = False
    for url in links:
        parsed = _classify_url(url)
        if parsed is None:
            continue
        kind, owner, name, primary, job_id = parsed
        if kind == "commit":
            blocking.append(f"real check links a commit ({primary}), not a workflow run of the head")
            continue
        if not _same_repo(owner, name, repo):
            blocking.append(f"real check link is for {owner}/{name}, not {repo or 'this repo'}")
            continue
        if proof is None:
            needs_evidence = True
            continue
        if kind == "comment":
            body, problem = _comment_text(primary, comments, extra, unread)
            if problem:
                blocking.append(problem)
                continue
            part, ok = _judge_embedded(body or "", head, repo, runs, unread, linked, also_sha)
        elif kind == "job":
            part, ok = _judge_job(primary, job_id or "", head, runs, unread_runs, linked, unread_jobs, also_sha)
        else:
            part, ok = _judge_run(primary, head, runs, unread_runs, also_sha)
        blocking.extend(part)
        qualified = qualified or ok
    blocking = list(dict.fromkeys(blocking))
    if proof is None and needs_evidence:
        blocking.append(PROOF_UNREAD_REASON)
        return blocking
    if blocking:
        return blocking
    if not qualified:
        return [NO_PROOF_REASON]
    return []


def mergeable_problem(pr: dict[str, Any]) -> str | None:
    """A conflicting or behind branch, or a mergeable state that was not read."""
    if "mergeable_state" not in pr or pr.get("mergeable_state") is None:
        return "mergeable state was not read (missing)"
    state = pr.get("mergeable_state")
    if state == "dirty":
        return "branch conflicts with main (mergeable_state dirty)"
    if state == "behind":
        return "branch is behind main (mergeable_state behind)"
    if isinstance(state, str) and state in _MERGEABLE_OK:
        return None
    return f"mergeable state was not read ({state!r})"


def _normalize_run(data: dict[str, Any], jobs_payload: dict[str, Any] | None) -> dict[str, Any]:
    jobs: list[Any] = []
    complete = False
    if isinstance(jobs_payload, dict) and isinstance(jobs_payload.get("jobs"), list):
        jobs = [j for j in jobs_payload["jobs"] if isinstance(j, dict)]
        total = jobs_payload.get("total_count")
        complete = type(total) is int and total <= len(jobs_payload["jobs"])
    return {
        "head_sha": data.get("head_sha") if isinstance(data.get("head_sha"), str) else "",
        "conclusion": data.get("conclusion"),
        "status": data.get("status"),
        "jobs": [
            {
                "id": j.get("id"),
                "name": j.get("name") if isinstance(j.get("name"), str) else "",
                "conclusion": j.get("conclusion"),
                "head_sha": j.get("head_sha") if isinstance(j.get("head_sha"), str) else "",
                "status": j.get("status"),
            }
            for j in jobs
        ],
        "jobs_complete": complete,
    }


def fetch_proof(
    pr: dict[str, Any],
    comments: list[Any],
    *,
    fetch: Callable[[str], dict[str, Any] | None] = _gh_json,
) -> dict[str, Any]:
    """The runs and comments named on the Real check line, fetched from this PR's repo.

    Endpoints are built from the repo full name and digit ids only. A commit URL is not fetched. Comment bodies
    already in ``comments`` are reused; a comment on the line that is missing is fetched once, and run URLs inside
    it are fetched. Comment URLs inside that body are not followed. A linked job is also read by its own id
    (``actions/jobs/<id>``), because a rerun of the same head drops the earlier job from the run's latest job list.
    A failed read is recorded under ``unreadable`` and does not raise.
    """
    proof: dict[str, Any] = {
        "runs": {},
        "comments": {},
        "linked_jobs": {},
        "unreadable": {"runs": {}, "comments": {}, "jobs": {}},
    }
    repo = _pr_repo(pr)
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        return proof
    rest = real_check_rest(pr.get("body"))
    if rest is None:
        return proof
    run_ids: list[str] = []
    comment_ids: list[str] = []
    job_links: list[tuple[str, str]] = []

    def consider(url: str, allow_comments: bool) -> None:
        parsed = _classify_url(url)
        if parsed is None or parsed[0] == "commit":
            return
        kind, owner, name, primary, job_id = parsed
        if not _same_repo(owner, name, repo):
            return
        if kind == "comment":
            if allow_comments:
                comment_ids.append(primary)
        else:
            run_ids.append(primary)
            if kind == "job" and job_id:
                job_links.append((primary, job_id))

    for url in _urls_in(rest):
        consider(url, True)
    have: dict[str, str] = {}
    for c in comments:
        if isinstance(c, dict) and isinstance(c.get("body"), str) and _id_str(c.get("id")):
            have[_id_str(c.get("id"))] = c["body"]
    for cid in dict.fromkeys(comment_ids):
        if cid in have:
            proof["comments"][cid] = have[cid]
        else:
            data = fetch(f"repos/{repo}/issues/comments/{cid}")
            body = data.get("body") if isinstance(data, dict) else None
            if isinstance(body, str):
                proof["comments"][cid] = body
            else:
                proof["unreadable"]["comments"][cid] = "not read"
                continue
        for url in _urls_in(proof["comments"][cid]):
            consider(url, False)
    for run_id in dict.fromkeys(run_ids):
        data = fetch(f"repos/{repo}/actions/runs/{run_id}")
        if not isinstance(data, dict) or "head_sha" not in data and "conclusion" not in data:
            proof["unreadable"]["runs"][run_id] = "not read"
            continue
        jobs_payload = fetch(f"repos/{repo}/actions/runs/{run_id}/jobs?per_page=100")
        proof["runs"][run_id] = _normalize_run(data, jobs_payload if isinstance(jobs_payload, dict) else None)
    for run_id, job_id in dict.fromkeys(job_links):
        data = fetch(f"repos/{repo}/actions/jobs/{job_id}")
        if not isinstance(data, dict) or ("head_sha" not in data and "conclusion" not in data):
            proof["unreadable"]["jobs"][job_id] = "not read"
            continue
        got_run = _id_str(data.get("run_id"))
        if not got_run:
            proof["unreadable"]["jobs"][job_id] = "no run id"
            continue
        proof["linked_jobs"][job_id] = {
            "id": data.get("id") if data.get("id") is not None else job_id,
            "name": data.get("name") if isinstance(data.get("name"), str) else "",
            "conclusion": data.get("conclusion"),
            "head_sha": data.get("head_sha") if isinstance(data.get("head_sha"), str) else "",
            "status": data.get("status"),
            "run_id": got_run,
        }
    return proof


# Metadata lines that never occur as a hunk body line. A carriage return on every one of them means
# the diff's own line ending is CR, not a CR that belongs to a changed line.
_DIFF_META_PREFIXES = (
    "diff --git ",
    "index ",
    "similarity index ",
    "dissimilarity index ",
    "old mode ",
    "new mode ",
    "new file mode ",
    "deleted file mode ",
    "rename from ",
    "rename to ",
    "copy from ",
    "copy to ",
    "@@",
)


def _diff_lines(text: str) -> list[str]:
    """Split a diff into lines, keeping a carriage return that belongs to a changed line.

    A diff whose metadata lines all end in CR uses CR as its own line ending, and one CR is
    removed from every line. A CR that remains, or a CR on a changed line of an LF diff, is
    part of that line.
    """
    if "\n" not in text:
        text = text.replace("\r", "\n")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    meta = [line for line in lines if line.startswith(_DIFF_META_PREFIXES)]
    if meta and all(line.endswith("\r") for line in meta):
        lines = [line[:-1] if line.endswith("\r") else line for line in lines]
    return lines


def _hunk_anchor(line: str) -> str | None:
    """The function-context text of a hunk header, without the numeric ``@@ -a,b +c,d @@`` ranges.

    None when ``line`` is not a hunk header. An empty string means the header names no function.
    """
    if not line.startswith("@@"):
        return None
    end = line.find("@@", 2)
    if end < 0:
        return None
    return line[end + 2 :]


def _fingerprint_section(lines: list[str]) -> list[str]:
    """One file: its path, the line the edit sits under, and the ordered added and removed lines.

    A binary section is kept whole, so its ``index`` line still says which blobs differ.
    Index lines, similarity scores, and hunk line numbers are dropped. Context lines are dropped
    except the one immediately before a run of added or removed lines. The function name on the
    hunk header is kept once for each such run, not once per hunk, so Git splitting or joining
    hunks does not change the fingerprint. A merge that only shifts line numbers still matches.
    A merge that moves the edit under a different function does not.
    """
    if any(line.startswith(("Binary files ", "GIT binary patch")) for line in lines):
        return list(lines)
    out: list[str] = []
    in_hunk = False
    anchor = ""
    before: str | None = None
    in_run = False
    for line in lines:
        if not in_hunk and line.startswith(("index ", "similarity index ", "dissimilarity index ")):
            continue
        got = _hunk_anchor(line)
        if got is not None:
            in_hunk = True
            anchor = got
            before = None
            in_run = False
            continue
        if in_hunk and (line.startswith(" ") or line == ""):
            before = line
            in_run = False
            continue
        if in_hunk and line[:1] in "+-":
            if not in_run:
                if anchor:
                    out.append(anchor)
                in_run = True
            if before is not None:
                out.append(before)
                before = None
            out.append(line)
            continue
        before = None
        in_run = False
        out.append(line)
    return out


def _carry_fingerprint(lines: list[str]) -> str:
    """Path plus ordered added and removed lines for every file, in diff order."""
    sections: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if line.startswith("diff --git ") and current:
            sections.append(current)
            current = [line]
        else:
            current.append(line)
    if current:
        sections.append(current)
    out: list[str] = []
    for section in sections:
        out.extend(_fingerprint_section(section))
    if not out:
        return ""
    return "\n".join(out) + "\n"


def _norm_diff(text: str) -> str:
    """The PR's own changes, so a line-number shift does not look like a new edit.

    Each file contributes its path, the function or line each run of edits sits under, and its
    added and removed lines in order. Index lines, similarity scores, and the numeric hunk
    ranges are ignored. Other context lines are ignored, so a merge of main that only shifts
    line numbers, or that splits one hunk into two, still matches. File mode, a missing-newline
    marker and the bytes of each added or removed line still count. A binary file is kept whole,
    including its index line.
    """
    return _carry_fingerprint(_diff_lines(text))


def _strict_diff(text: str) -> str:
    """The diff with line endings normalized, still including hunk headers and context.

    A commit that is not a merge of main has to match this text. Dropping the place of an edit
    is only for a merge that brought main in.
    """
    lines = _diff_lines(text)
    if not lines:
        return ""
    return "\n".join(lines) + "\n"


def _unquote_git_token(token: str) -> str:
    """Decode one git path token. Quoted tokens use C-style escapes, including octal bytes."""
    if len(token) < 2 or token[0] != '"' or token[-1] != '"':
        return token
    raw = bytearray()
    i = 1
    last = len(token) - 1
    while i < last:
        if token[i] != "\\":
            raw.extend(token[i].encode("utf-8"))
            i += 1
            continue
        i += 1
        if i >= last:
            return token
        esc = token[i]
        plain = {"\\": b"\\", '"': b'"', "n": b"\n", "t": b"\t", "r": b"\r", "a": b"\a", "b": b"\b", "f": b"\f", "v": b"\v"}
        if esc in plain:
            raw.extend(plain[esc])
            i += 1
            continue
        if esc not in "01234567":
            return token
        octal = esc
        i += 1
        for _ in range(2):
            if i < last and token[i] in "01234567":
                octal += token[i]
                i += 1
            else:
                break
        raw.append(int(octal, 8))
    try:
        return raw.decode("utf-8")
    except UnicodeError:
        return token


def _git_path_token(text: str) -> tuple[str, str] | None:
    """The next path token and the unparsed remainder. Quoted tokens keep their escapes until decoded."""
    if not text:
        return None
    if text[0] == '"':
        i = 1
        while i < len(text):
            if text[i] == "\\":
                i += 2
                continue
            if text[i] == '"':
                return _unquote_git_token(text[: i + 1]), text[i + 1 :]
            i += 1
        return None
    space = text.find(" ")
    if space == -1:
        return text, ""
    return text[:space], text[space:]


def _strip_ab(left: str, right: str) -> tuple[str, str] | None:
    if left.startswith("a/"):
        left = left[2:]
    else:
        return None
    if right.startswith("b/"):
        right = right[2:]
    else:
        return None
    return left, right


def _parse_quoted_paths(rest: str) -> tuple[str, str] | None:
    first = _git_path_token(rest)
    if first is None:
        return None
    left, rest = first
    if rest.startswith(" "):
        rest = rest[1:]
    second = _git_path_token(rest)
    if second is None:
        return None
    right, leftover = second
    if leftover.strip():
        return None
    return _strip_ab(left, right)


def _parse_unquoted_paths(rest: str) -> tuple[str, str] | None:
    """Split ``a/<path> b/<path>`` when a path may contain spaces.

    One split where the two paths are equal is that file. A single unequal split is a rename.
    Anything else cannot be recovered.
    """
    equals: list[tuple[str, str]] = []
    others: list[tuple[str, str]] = []
    start = 0
    while True:
        found = rest.find(" b/", start)
        if found < 0:
            break
        pair = _strip_ab(rest[:found], rest[found + 1 :])
        if pair is not None:
            if pair[0] == pair[1]:
                equals.append(pair)
            else:
                others.append(pair)
        start = found + 1
    if len(equals) == 1:
        return equals[0]
    if not equals and len(others) == 1:
        return others[0]
    return None


def _diff_git_paths(line: str) -> tuple[str, str] | None:
    """Decoded ``a`` and ``b`` paths from a ``diff --git`` line, or None if they cannot be read."""
    if not line.startswith("diff --git "):
        return None
    rest = line[len("diff --git ") :]
    if '"' in rest:
        return _parse_quoted_paths(rest)
    return _parse_unquoted_paths(rest)


def _marker_path(line: str, marker: str) -> str | None:
    """The path on a ``---`` or ``+++`` line. ``/dev/null`` stays. None if the line cannot be read."""
    if not line.startswith(marker):
        return None
    rest = line[len(marker) :]
    if "\t" in rest:
        rest = rest.split("\t", 1)[0]
    if rest.startswith('"'):
        parsed = _git_path_token(rest)
        if parsed is None:
            return None
        rest, leftover = parsed
        if leftover.strip():
            return None
    if rest == "/dev/null":
        return "/dev/null"
    if rest.startswith("a/") or rest.startswith("b/"):
        return rest[2:]
    return None


def _diff_git_b_path(line: str) -> str | None:
    """The decoded ``b/`` path from a ``diff --git`` line, or None when the line is not one."""
    paths = _diff_git_paths(line)
    if paths is None:
        return None
    return paths[1]


def _hunk_changes(text: str) -> set[tuple[str, str]] | None:
    """Added and removed lines inside hunks, each paired with its file path.

    None means a changed line's path could not be read. Callers refuse the carry.
    """
    found: set[tuple[str, str]] = set()
    path: str | None = None
    in_hunk = False
    for line in _diff_lines(text):
        if line.startswith("diff --git "):
            parsed = _diff_git_paths(line)
            path = parsed[1] if parsed else None
            in_hunk = False
            continue
        # Inside a hunk, "+++" and "---" are changed lines (content such as "++ b/other"), not headers.
        if not in_hunk and line.startswith("+++ "):
            got = _marker_path(line, "+++ ")
            if got is None:
                path = None
            elif got != "/dev/null":
                path = got
            continue
        if not in_hunk and line.startswith("--- ") and path is None:
            got = _marker_path(line, "--- ")
            if got and got != "/dev/null":
                path = got
            continue
        if line.startswith("@@"):
            in_hunk = True
            continue
        if in_hunk and line[:1] in "+-":
            if not path:
                return None
            found.add((path, line))
    return found


def _retouches(reviewed_raw: str, parent_diff: str) -> bool | None:
    """Whether ``parent_diff`` adds or removes a reviewed line in that same file.

    None means a path could not be read (fail closed). The same text in another file is
    main's own edit. A blank line counts only in the file the review changed.
    """
    changed = _hunk_changes(reviewed_raw)
    parent = _hunk_changes(parent_diff)
    if changed is None or parent is None:
        return None
    return bool(changed) and bool(changed & parent)


def _git_out(repo: Path, *args: str) -> str | None:
    """Stdout of one git command, or None on any failure. ``args`` are already validated."""
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "-c", "core.autocrlf=false", *args],
            capture_output=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    try:
        return out.stdout.decode("utf-8")
    except UnicodeError:
        return None


def _git_raw_pr_diff(repo: Path, sha: str, main_ref: str) -> str | None:
    """``git diff $(git merge-base main_ref sha) sha``, or None if git cannot prove it."""
    base = _git_out(repo, "merge-base", main_ref, sha)
    if base is None:
        return None
    base = base.strip()
    if not _is_sha40(base):
        return None
    return _git_out(repo, "diff", "--no-color", "--no-ext-diff", "--no-renames", base, sha)


def _merged_main(repo: Path, sha: str, main_ref: str) -> bool:
    """Whether ``sha`` is a merge whose second parent is on ``main_ref``."""
    second = _git_out(repo, "rev-parse", "--verify", f"{sha}^2")
    if second is None:
        return False
    second = second.strip()
    if not _is_sha40(second):
        return False
    # Exit 0 and empty stdout when the second parent is an ancestor of main, including equality.
    return _git_out(repo, "merge-base", "--is-ancestor", second, main_ref) is not None


def _first_parent_chain(repo: Path, reviewed: str, head: str) -> list[str] | None:
    """First-parent commits strictly after ``reviewed`` through ``head``, oldest first."""
    sha = head
    chain: list[str] = []
    seen: set[str] = set()
    while sha != reviewed:
        if sha in seen or len(chain) >= _CARRY_CAP:
            return None
        seen.add(sha)
        parent = _git_out(repo, "rev-parse", "--verify", f"{sha}^1")
        if parent is None:
            return None
        parent = parent.strip()
        if not _is_sha40(parent):
            return None
        chain.append(sha)
        sha = parent
    chain.reverse()
    return chain or None


def git_carry_steps(repo: Path, reviewed: str, head: str, main_ref: str = "main") -> CarrySteps | None:
    """PR-side diffs for the first-parent commits after ``reviewed``, or None (fail closed).

    The diff is ``git diff --no-color --no-ext-diff --no-renames $(git merge-base main_ref sha) sha``.
    A merge whose second parent is on ``main_ref`` may drop index lines, hunk headers and context,
    unless that merge adds or removes a line the reviewed diff already changed in that same file.
    Quoted diff paths are decoded first. An empty commit changes no file and keeps the carry.
    Any other commit has to match the full diff, so moving the same edit to another place does
    not carry. A shallow
    repository, a missing object, or a chain that does not reach ``reviewed`` within ``_CARRY_CAP``
    commits returns None. This does not fetch.
    """
    if not _is_sha40(reviewed) or not _is_sha40(head) or reviewed == head:
        return None
    if not isinstance(main_ref, str) or re.fullmatch(r"[A-Za-z0-9._/-]+", main_ref) is None or ".." in main_ref:
        return None
    shallow = _git_out(repo, "rev-parse", "--is-shallow-repository")
    if shallow is None or shallow.strip() != "false":
        return None
    chain = _first_parent_chain(repo, reviewed, head)
    if chain is None:
        return None
    reviewed_raw = _git_raw_pr_diff(repo, reviewed, main_ref)
    if reviewed_raw is None or _hunk_changes(reviewed_raw) is None:
        return None
    reviewed_strict = _strict_diff(reviewed_raw)
    steps: list[tuple[str, str]] = []
    for sha in chain:
        raw = _git_raw_pr_diff(repo, sha, main_ref)
        if raw is None:
            return None
        parent_diff = _git_out(repo, "diff", "--no-color", "--no-ext-diff", "--no-renames", f"{sha}^1", sha)
        if parent_diff is None:
            return None
        if _hunk_changes(raw) is None:
            return None
        touched = _retouches(reviewed_raw, parent_diff)
        if _merged_main(repo, sha, main_ref):
            if touched is None or touched:
                return None
        elif parent_diff.strip() == "":
            # An empty commit changes no file. The three-dot diff stays what the merge left.
            pass
        elif _strict_diff(raw) != reviewed_strict:
            return None
        steps.append((sha, _norm_diff(raw)))
    return _norm_diff(reviewed_raw), tuple(steps)


def _api_raw_pr_diff(
    repo: str,
    sha: str,
    fetch_json: Callable[[str], dict[str, Any] | None],
    fetch_text: Callable[[str, str], str | None],
) -> str | None:
    """GitHub's three-dot diff of ``main...sha`` (``git diff`` against the merge-base with main)."""
    meta = fetch_json(f"repos/{repo}/compare/main...{sha}")
    files = meta.get("files") if isinstance(meta, dict) else None
    if not isinstance(files, list) or len(files) >= 300:
        return None
    text = fetch_text(f"repos/{repo}/compare/main...{sha}", _DIFF_ACCEPT)
    if text is None or (files and not text.strip()):
        return None
    return text


def _api_on_main(repo: str, sha: str, fetch_json: Callable[[str], dict[str, Any] | None]) -> bool:
    """Whether ``sha`` is main or an ancestor of main. ``ahead`` means main contains ``sha``."""
    data = fetch_json(f"repos/{repo}/compare/{sha}...main")
    return isinstance(data, dict) and data.get("status") in ("ahead", "identical")


def _diff_paths(text: str) -> set[str]:
    """Decoded paths named by ``diff --git`` lines."""
    found: set[str] = set()
    for line in _diff_lines(text):
        paths = _diff_git_paths(line)
        if paths is not None:
            found.update(paths)
    return found


def _quote_git_path(prefix: str, path: str) -> str:
    """A git path token. Bytes that would break a header, including newlines, are C-quoted."""
    raw = f"{prefix}{path}".encode("utf-8")
    if all(byte in _UNQUOTED_PATH_BYTES for byte in raw):
        return raw.decode("ascii")
    out = ['"']
    for byte in raw:
        if byte == ord("\\") or byte == ord('"'):
            out.append("\\" + chr(byte))
        elif byte == ord("\n"):
            out.append("\\n")
        elif byte == ord("\t"):
            out.append("\\t")
        elif byte == ord("\r"):
            out.append("\\r")
        elif 0x20 <= byte < 0x7F:
            out.append(chr(byte))
        else:
            out.append(f"\\{byte:03o}")
    out.append('"')
    return "".join(out)


_UNQUOTED_PATH_BYTES = frozenset(b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789/._-+@")


def _files_patch(files: list[Any], watched: set[str]) -> str | None:
    """Patches from a commit payload, or None when a watched file changed and its patch is missing.

    The filename is git-quoted before it is placed in a header, so a newline in the name cannot
    inject another ``diff`` or ``+++`` line.
    """
    parts: list[str] = []
    for item in files:
        if not isinstance(item, dict):
            return None
        patch = item.get("patch")
        name = item.get("filename")
        if isinstance(patch, str):
            if not isinstance(name, str) or not name:
                return None
            header = f"diff --git {_quote_git_path('a/', name)} {_quote_git_path('b/', name)}"
            if _diff_git_paths(header) != (name, name):
                return None
            parts.append(f"{header}\n{patch}")
            continue
        status = item.get("status")
        if name in watched and status not in (None, "unchanged"):
            return None
    return "\n".join(parts)


def _api_first_parents(
    repo: str,
    reviewed: str,
    head: str,
    fetch_json: Callable[[str], dict[str, Any] | None],
) -> list[tuple[str, list[str], list[Any] | None]] | None:
    """First-parent commits after ``reviewed``, oldest first: sha, parent shas, and commit files."""
    sha = head
    chain: list[tuple[str, list[str], list[Any] | None]] = []
    seen: set[str] = set()
    while sha.lower() != reviewed.lower():
        if sha.lower() in seen or len(chain) >= _CARRY_CAP:
            return None
        seen.add(sha.lower())
        data = fetch_json(f"repos/{repo}/commits/{sha}")
        if not isinstance(data, dict):
            return None
        got = data.get("sha")
        if not _is_sha40(got) or got.lower() != sha.lower():
            return None
        parents = data.get("parents")
        if not isinstance(parents, list) or not parents or not isinstance(parents[0], dict):
            return None
        parent_shas: list[str] = []
        for item in parents:
            if not isinstance(item, dict) or not _is_sha40(item.get("sha")):
                return None
            parent_shas.append(item["sha"])
        files = data.get("files")
        if files is not None and not isinstance(files, list):
            return None
        shown = head if sha.lower() == head.lower() else sha
        chain.append((shown, parent_shas, files))
        sha = parent_shas[0]
    chain.reverse()
    return chain or None


def api_carry_steps(
    repo: str,
    reviewed: str,
    head: str,
    *,
    fetch_json: Callable[[str], dict[str, Any] | None] = _gh_json,
    fetch_text: Callable[[str, str], str | None] = _gh_text,
) -> CarrySteps | None:
    """Same tuple as ``git_carry_steps``, from the GitHub API. None on any gap (fail closed).

    Walks first parents only, at most ``_CARRY_CAP`` commits. The diff is the compare API's
    three-dot diff against ``main``. A merge whose other parent is on main may use the normalized
    diff, unless that merge re-touches a reviewed line. Any other commit, including a merge of
    some other branch, has to match the full diff. A file list of 300 or more is treated as truncated.
    """
    if re.fullmatch(r"[\w.-]+/[\w.-]+", repo) is None:
        return None
    if not _is_sha40(reviewed) or not _is_sha40(head) or reviewed == head:
        return None
    chain = _api_first_parents(repo, reviewed, head, fetch_json)
    if not chain or chain[-1][0] != head:
        return None
    reviewed_raw = _api_raw_pr_diff(repo, reviewed, fetch_json, fetch_text)
    if reviewed_raw is None or _hunk_changes(reviewed_raw) is None:
        return None
    reviewed_strict = _strict_diff(reviewed_raw)
    watched = _diff_paths(reviewed_raw)
    steps: list[tuple[str, str]] = []
    for sha, parents, files in chain:
        raw = _api_raw_pr_diff(repo, sha, fetch_json, fetch_text)
        if raw is None:
            return None
        if _hunk_changes(raw) is None:
            return None
        if len(parents) >= 2 and _api_on_main(repo, parents[1], fetch_json):
            if files is None or len(files) >= 300:
                return None
            parent_diff = _files_patch(files, watched)
            if parent_diff is None:
                return None
            touched = _retouches(reviewed_raw, parent_diff)
            if touched is None or touched:
                return None
        elif isinstance(files, list) and len(files) == 0:
            # An empty commit changes no file. The three-dot diff stays what the merge left.
            pass
        elif _strict_diff(raw) != reviewed_strict:
            return None
        steps.append((sha, _norm_diff(raw)))
    return _norm_diff(reviewed_raw), tuple(steps)


def _carry_matches(head: str, reviewed: str, carry: CarrySteps | None) -> str | None:
    """``reviewed`` when every step's PR-side diff equals the reviewed diff and the chain ends at ``head``."""
    if carry is None:
        return None
    try:
        reviewed_diff, steps = carry
    except (TypeError, ValueError):
        return None
    if not isinstance(reviewed_diff, str) or not isinstance(steps, tuple) or not steps:
        return None
    seen: set[str] = set()
    for item in steps:
        if not isinstance(item, tuple) or len(item) != 2:
            return None
        sha, diff = item
        if not _is_sha40(sha) or not isinstance(diff, str) or sha == reviewed or sha in seen or diff != reviewed_diff:
            return None
        seen.add(sha)
    if steps[-1][0] != head:
        return None
    return reviewed


def _carried_from(state: dict[str, Any] | None, head: str, carry: CarrySteps | None) -> str | None:
    """The reviewed sha when the newest Codex state is clean for another commit and ``carry`` proves it."""
    if not isinstance(state, dict):
        return None
    if state.get("status") != "completed" or state.get("has_unresolved_findings") is not False:
        return None
    reviewed = state.get("commit_sha")
    if not _is_sha40(reviewed) or reviewed == head:
        return None
    return _carry_matches(head, reviewed, carry)


def _load_carry(pr: dict[str, Any], comments: list[Any]) -> CarrySteps | None:
    """Fetch carry evidence only for a clean Codex review of a different sha. Otherwise no network call."""
    if is_fork_pr(pr) or not isinstance(comments, list):
        return None
    head = (pr.get("head") or {}).get("sha")
    if not isinstance(head, str):
        return None
    state = _find_codex_state(comments)
    if not isinstance(state, dict):
        return None
    reviewed = state.get("commit_sha")
    if not _is_sha40(reviewed) or reviewed == head:
        return None
    if state.get("status") != "completed" or state.get("has_unresolved_findings") is not False:
        return None
    return api_carry_steps(_pr_repo(pr), reviewed, head)


def _positive_int(value: object) -> int | None:
    """A positive int. ``bool`` is an ``int`` in Python and is never an id."""
    if type(value) is int and value > 0:
        return value
    return None


def _backup_markers(comments: Iterable[Any]) -> list[dict[str, Any]]:
    """Every decoded backup-review marker from ``BACKUP_BOT``, in order."""
    found: list[dict[str, Any]] = []
    for comment in comments:
        if not isinstance(comment, dict):
            continue
        user = comment.get("user")
        if not isinstance(user, dict) or user.get("login") != BACKUP_BOT:
            continue
        raw_body = comment.get("body")
        body = html.unescape(raw_body if isinstance(raw_body, str) else "")
        search = 0
        while True:
            idx = body.find(BACKUP_MARKER, search)
            if idx < 0:
                break
            brace = body.find("{", idx + len(BACKUP_MARKER))
            if brace < 0:
                break
            try:
                obj, end = json.JSONDecoder().raw_decode(body[brace:])
            except ValueError:
                search = idx + len(BACKUP_MARKER)
                continue
            if isinstance(obj, dict):
                found.append(obj)
            search = brace + max(end, 1)
    return found


def _same_pr(value: object, number: int | None) -> bool:
    """Whether a verdict's ``pr`` is this pull request. ``bool`` is not a pull request number."""
    return type(value) is int and type(number) is int and value > 0 and value == number


def _judge_backup_marker(
    marker: dict[str, Any], head: str, backup_runs: list[dict[str, Any]] | None, pr_number: int | None
) -> tuple[dict[str, Any] | None, str | None]:
    """One marker: a trusted verdict, or why this marker is not one."""
    sha = marker.get("commit_sha")
    if (
        not isinstance(sha, str)
        or re.fullmatch(r"[0-9a-fA-F]{40}", sha) is None
        or sha.lower() != head.lower()
    ):
        return None, "backup review is for another commit"
    if marker.get("status") != "completed":
        return None, f"backup review status is {marker.get('status')!r}"
    run_id = _positive_int(marker.get("run_id"))
    if run_id is None:
        return None, "backup review workflow run was not read"
    runs = backup_runs if isinstance(backup_runs, list) else []
    match: dict[str, Any] | None = None
    for run in runs:
        if isinstance(run, dict) and run.get("id") == run_id:
            match = run
            break
    if match is None:
        return None, "backup review workflow run was not read"
    if (
        match.get("path") != BACKUP_WORKFLOW
        or match.get("event") not in BACKUP_EVENTS
        or match.get("head_branch") != BACKUP_BRANCH
        or match.get("status") != "completed"
        or match.get("conclusion") != "success"
    ):
        return None, "backup review is not from the main backup workflow"
    verdicts = match.get("verdicts")
    chosen: dict[str, Any] | None = None
    if isinstance(verdicts, list):
        for item in verdicts:
            if not isinstance(item, dict):
                continue
            item_sha = item.get("commit_sha")
            if not isinstance(item_sha, str) or item_sha.lower() != head.lower():
                continue
            if pr_number is not None and not _same_pr(item.get("pr"), pr_number):
                continue
            chosen = item
            break
    if chosen is None:
        return None, "backup review workflow run is for another commit"
    if chosen.get("base") != BACKUP_BRANCH:
        return None, "backup review is not of the diff against main"
    marker_flag = marker.get("has_unresolved_findings")
    verdict_flag = chosen.get("has_unresolved_findings")
    if type(marker_flag) is not bool or type(verdict_flag) is not bool or marker_flag != verdict_flag:
        return None, "backup review does not match its workflow run"
    return (
        {"commit_sha": head.lower(), "has_unresolved_findings": marker_flag, "run_id": run_id},
        None,
    )


def backup_verdict(
    comments: Iterable[dict[str, Any]],
    head: str,
    backup_runs: list[dict[str, Any]] | None,
    pr_number: int | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """The newest trusted backup marker for ``head``, or ``(None, problem)``.

    ``(None, None)`` when no ``BACKUP_BOT`` marker is present. Markers are tried newest first, so a
    later failed run does not hide an earlier successful review of the same head. A marker is trusted
    only when its ``run_id`` is a successful run of the main backup workflow whose artifact agrees,
    including the pull request number when ``pr_number`` is set.
    """
    markers = _backup_markers(comments)
    if not markers:
        return None, None
    newest_problem: str | None = None
    other_commit: str | None = None
    for marker in reversed(markers):
        verdict, problem = _judge_backup_marker(marker, head, backup_runs, pr_number)
        if verdict is not None:
            return verdict, None
        if problem == "backup review is for another commit":
            other_commit = other_commit or problem
        elif newest_problem is None:
            newest_problem = problem
    return None, newest_problem or other_commit


def _backup_marker_present(comments: object) -> bool:
    """Whether any comment is from the backup bot and carries the marker text."""
    if not isinstance(comments, list):
        return False
    for comment in comments:
        if not isinstance(comment, dict):
            continue
        user = comment.get("user")
        login = user.get("login") if isinstance(user, dict) else None
        body = comment.get("body")
        if login == BACKUP_BOT and isinstance(body, str) and BACKUP_MARKER in body:
            return True
    return False


def _gh_zip(endpoint: str) -> bytes | None:
    """``gh api`` response bytes for ``endpoint``, or None on any failure. Nothing is logged."""
    try:
        out = subprocess.run(["gh", "api", endpoint], capture_output=True, timeout=60, check=False)  # noqa: S603, S607
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout


def _verdicts_name(name: str) -> bool:
    parts = name.replace("\\", "/").split("/")
    if ".." in parts:
        return False
    return name == "verdicts.json" or name.endswith("/verdicts.json")


def _verdicts_from_zip(blob: bytes) -> list[dict[str, Any]] | None:
    """The ``verdicts`` list in ``verdicts.json``, or None when the zip is unusable."""
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            names = [name for name in zf.namelist() if _verdicts_name(name)]
            if not names:
                return None
            names.sort(key=lambda name: (name != "verdicts.json", name.count("/"), len(name)))
            info = zf.getinfo(names[0])
            if info.file_size > 2_000_000:
                return None
            raw = zf.read(names[0])
        doc = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeError, ValueError, RuntimeError, zipfile.BadZipFile):
        return None
    if not isinstance(doc, dict) or not isinstance(doc.get("verdicts"), list):
        return None
    verdicts: list[dict[str, Any]] = []
    for item in doc["verdicts"]:
        if not isinstance(item, dict):
            return None
        verdicts.append(item)
    return verdicts


def _one_backup_run(
    repo: str,
    run_id: int,
    fetch: Callable[[str], dict[str, Any] | None],
    fetch_zip: Callable[[str], bytes | None],
) -> dict[str, Any] | None:
    run = fetch(f"repos/{repo}/actions/runs/{run_id}")
    if not isinstance(run, dict) or run.get("id") != run_id:
        return None
    listed = fetch(f"repos/{repo}/actions/runs/{run_id}/artifacts?per_page=100")
    if not isinstance(listed, dict) or not isinstance(listed.get("artifacts"), list):
        return None
    artifact_id: int | None = None
    for artifact in listed["artifacts"]:
        if not isinstance(artifact, dict) or artifact.get("name") != "backup-review":
            continue
        aid = _positive_int(artifact.get("id"))
        if aid is not None:
            artifact_id = aid
            break
    if artifact_id is None:
        return None
    blob = fetch_zip(f"repos/{repo}/actions/artifacts/{artifact_id}/zip")
    if not isinstance(blob, (bytes, bytearray)):
        return None
    verdicts = _verdicts_from_zip(bytes(blob))
    if verdicts is None:
        return None
    return {
        "id": run_id,
        "path": run.get("path"),
        "event": run.get("event"),
        "head_branch": run.get("head_branch"),
        "status": run.get("status"),
        "conclusion": run.get("conclusion"),
        "verdicts": verdicts,
    }


def fetch_backup_runs(
    repo: str,
    comments: list[Any],
    *,
    fetch: Callable[[str], dict[str, Any] | None] = _gh_json,
    fetch_zip: Callable[[str], bytes | None] | None = None,
) -> list[dict[str, Any]]:
    """Workflow runs named by backup markers, each with the verdicts from its artifact.

    A run that cannot be read, or whose artifact is missing or odd, is omitted. Nothing is logged.
    """
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or not isinstance(comments, list):
        return []
    if fetch_zip is None:
        fetch_zip = _gh_zip
    seen: set[int] = set()
    run_ids: list[int] = []
    for marker in _backup_markers(comments):
        run_id = _positive_int(marker.get("run_id"))
        if run_id is None or run_id in seen:
            continue
        seen.add(run_id)
        run_ids.append(run_id)
    loaded: list[dict[str, Any]] = []
    for run_id in run_ids:
        run = _one_backup_run(repo, run_id, fetch, fetch_zip)
        if run is not None:
            loaded.append(run)
    return loaded


def _is_verifier_app_id(app_id: object) -> bool:
    """True only for the int App ID (a string, bool, None or other id never matches)."""
    return type(app_id) is int and app_id == VERIFIER_APP_ID


def _review_check_problems(checks: list[dict[str, Any]], head: str, name: str) -> list[str]:
    """Reasons the head has no passing ``name`` check run from the verifier app (empty when it has one).

    Only runs with this name, from ``VERIFIER_APP_SLUG`` and ``VERIFIER_APP_ID`` (an int; anything else never
    counts), for exactly ``head`` (case-insensitive) count. The
    newest of them (highest id, then latest completed_at) must be completed with conclusion ``success``.
    """
    mine = [
        c
        for c in checks
        if c.get("name") == name
        and (c.get("app") or {}).get("slug") == VERIFIER_APP_SLUG
        and _is_verifier_app_id((c.get("app") or {}).get("id"))
        and isinstance(c.get("head_sha"), str)
        and c["head_sha"].lower() == head.lower()
    ]
    if not mine:
        return [f"no {name!r} check run from the {VERIFIER_APP_SLUG} app on the head commit"]

    def age(c: dict[str, Any]) -> tuple[int, str]:
        cid = c.get("id")
        return (cid if isinstance(cid, int) else -1, str(c.get("completed_at") or ""))

    newest = max(mine, key=age)
    if newest.get("status") != "completed":
        return [f"{name!r} check is not completed"]
    if newest.get("conclusion") != "success":
        return [f"{name!r} check is {newest.get('conclusion')}"]
    return []


def merge_ready(
    pr: dict[str, Any],
    checks: list[dict[str, Any]],
    comments: list[dict[str, Any]],
    ignore_checks: Iterable[str] = (),
    *,
    risk: str,
    status: dict[str, Any] | None = None,
    files: Iterable[ChangedFile] | None = None,
    proof: dict[str, Any] | None = None,
    carry: CarrySteps | None = None,
    notes: list[str] | None = None,
    backup_runs: list[dict[str, Any]] | None = None,
) -> tuple[bool, list[str]]:
    """Whether the gate may merge ``pr``. ``pr`` is a pulls API object; ``checks`` the head's check runs;
    ``status`` the head's combined status (the older status API, which check runs do not cover).

    ``risk`` is a fresh classification of the PR's files. A fork PR and a ``needs-vickey`` PR are never ready.
    Every PR needs a completed, successful "Operon verifier" check run for the head commit from the
    ``operon-verifier`` GitHub App (KAN-260); a risky PR also needs that app's "Operon top review" check run.
    If several such runs exist the newest decides. A run with that name from any other app, or for another commit,
    never counts. A comment does not count. A failed or running run of any name still blocks (the loop over all
    relevant runs below), so another app can block a PR but cannot make one ready.
    Codex's clean review of this head is the independent review for a low-risk or risky PR (Vickey, 2026-12-08).
    A clean review of an older commit carries to this head when ``carry`` shows every first-parent commit
    after it left the pull request's own diff unchanged. A merge of main may ignore index lines, hunk
    headers and context, unless that merge re-touches a reviewed line. Any other commit has to match
    the full diff.
    The Real check of that commit then counts for this head. The note is appended to ``notes``, not to the
    blocking reasons. With no ``carry`` evidence, a review of another commit is still not ready.
    A clean trusted backup review of this head stands in for Codex when Codex has not completed a review of this
    head. It never overrides a completed Codex review of this head. needs-vickey still returns before the other
    checks, but it carries ``PENDING_STEP_REASON`` after its own reason when the line is pending (KAN-309).
    needs-vickey PRs are never merged here. The story-thread verifier and Fable are still the review before
    Vickey decides those; the auto-merge gate trusts the app check runs above, not a comment. Every PR also needs a
    "Real check:" line with a link in its description (``has_real_check``, KAN-298); when it is the only reason, the
    CLI prints ``no-real-check``. The link is then checked against ``proof`` (``proof_problems``): it must be a
    successful workflow run or job of this head, or a comment that embeds one. A commit URL, a run of another commit,
    a failed job (including inside a cancelled run) or proof that was not read is ``not-ready``. A "Who did what" line
    that still says a placeholder such as pending or TBD (``has_pending_step``, KAN-300) is refused even when a
    later comment says PASS. ``mergeable_state`` ``dirty`` refuses too; ``behind`` is not ready; a state that is
    missing or ``unknown`` fails closed.

    ``files`` are the PR's changed files. When they are given and none can change the Vercel dashboard
    (``touches_dashboard``), the Vercel commit status is left out (KAN-320): Vercel builds every push, and on its free
    plan's daily deploy limit it fails that status on PRs that change no dashboard file. Without ``files`` it counts.
    """
    why: list[str] = []
    head = (pr.get("head") or {}).get("sha") or ""
    if not head:
        return False, ["no head sha"]
    if is_fork_pr(pr):
        return False, ["PR is from a fork"]
    labels = {(x.get("name") if isinstance(x, dict) else x) for x in pr.get("labels") or []}
    if PAID in labels or LEGACY_PAID in labels or risk == PAID:
        waits = [f"needs Vickey's merge: {NEEDS_VICKEY_SUMMARY}"]
        if has_pending_step(pr.get("body")):
            waits.append(PENDING_STEP_REASON)
        return False, waits
    state = _find_codex_state(comments)
    carried = _carried_from(state, head, carry)
    if not has_real_check(pr.get("body")):
        why.append(REAL_CHECK_REASON)
    else:
        why.extend(proof_problems(pr, comments, proof, carried))
    if has_pending_step(pr.get("body")):
        why.append(PENDING_STEP_REASON)
    conflict = mergeable_problem(pr)
    if conflict:
        why.append(conflict)
    if len(labels & {LOW, RISKY}) != 1:
        why.append(f"not labelled exactly one of {LOW} or {RISKY}")
    elif (RISKY in labels) != (risk == RISKY):
        why.append("fresh classification does not match the label")
    if risk not in (LOW, RISKY):
        why.append("fresh classification is not low-risk or risky")
    if pr.get("draft"):
        why.append("PR is a draft")
    if pr.get("state", "open") != "open":
        why.append("PR is not open")

    ignored = set(ignore_checks)
    relevant = [c for c in checks if c.get("name") not in ignored]
    if not relevant:
        why.append("no check runs on the head")
    for c in relevant:
        if c.get("status") != "completed":
            why.append(f"check still running: {c.get('name')}")
        elif c.get("conclusion") not in GOOD_CONCLUSIONS:
            why.append(f"check {c.get('conclusion')}: {c.get('name')}")

    # Only runs from GitHub Actions count: another app can post a check run with a required name.
    by_name = {c.get("name"): c for c in relevant if (c.get("app") or {}).get("slug") == "github-actions"}
    for name in REQUIRED_CHECKS:
        run = by_name.get(name)
        if run is None:
            # No check run of that name from GitHub Actions on the head: the workflow did not start, failed to
            # start (such a run has no jobs, so no check run carries startup_failure) or was skipped (KAN-322).
            # Still not ready, but the note says why.
            why.append(
                "blocked by a required check that never ran on the head "
                f"(its workflow did not start, failed to start, or was skipped): {name}"
            )
        elif run.get("status") == "completed" and run.get("conclusion") != "success":
            why.append(f"required check not successful: {name}")

    if (pr.get("base") or {}).get("ref") != "main":
        why.append("PR does not target main")

    if status is None:
        why.append("combined status not read")
    elif status.get("statuses"):
        statuses = status["statuses"]
        skip_vercel = files is not None and not touches_dashboard(files)
        shown_all = type(status.get("total_count")) is int and status["total_count"] <= len(statuses)
        if not (skip_vercel and shown_all):
            # Fail closed: without the file list, or when the list of statuses may be cut short, the
            # combined state counts as before.
            if status.get("state") != "success":
                why.append(f"combined status is {status.get('state')!r}")
        else:
            for s in statuses:
                if s.get("context") == VERCEL_CONTEXT:
                    continue
                if s.get("state") != "success":
                    why.append(f"commit status {s.get('context')!r} is {s.get('state')!r}")

    number = pr.get("number")
    pr_number = number if type(number) is int and number > 0 else None
    verdict, backup_problem = backup_verdict(comments, head, backup_runs, pr_number)
    # A later summary for an older commit must not hide a completed review of this head.
    head_state = _find_codex_state_for_head(comments, head)
    # A later in-progress summary of this head must not erase a completed review of it.
    completed = _latest_completed_codex_for_head(comments, head)
    # An in-progress Codex review has not finished. Only a completed review of this head
    # holds the gate, so a clean backup can stand in when Codex never completes (KAN-337).
    codex_completed = isinstance(completed, dict)
    codex_clean = codex_completed and completed.get("has_unresolved_findings") is False
    codex_holds = codex_completed and not codex_clean
    backup_clean = verdict is not None and verdict.get("has_unresolved_findings") is False
    if codex_clean:
        # A completed clean Codex review of this head stands. The backup review changes nothing.
        pass
    elif carried is not None and head_state is None:
        if notes is not None:
            notes.append(f"{CARRY_NOTE_PREFIX}{carried}")
    elif backup_clean and not codex_holds:
        # A clean trusted backup review of this head stands in for Codex (KAN-337).
        pass
    else:
        reason_state = completed if completed is not None else head_state if head_state is not None else state
        if reason_state is None:
            why.append("no Codex review summary")
        elif carried is None or head_state is not None:
            if not _sha_is(reason_state.get("commit_sha"), head):
                why.append("Codex review is for another commit")
            if reason_state.get("status") != "completed":
                why.append(f"Codex review status is {reason_state.get('status')!r}")
            if reason_state.get("has_unresolved_findings") is not False:
                why.append("Codex review has unresolved findings")
        elif notes is not None:
            notes.append(f"{CARRY_NOTE_PREFIX}{carried}")
        if backup_problem is not None:
            why.append(backup_problem)
        if verdict is not None and verdict.get("has_unresolved_findings") is not False:
            why.append("backup review has unresolved findings")

    # A comment cannot stand in for these. The loop above still fails any non-success run of any name, so an
    # older failed run that is still listed blocks even when the newest run succeeded.
    why.extend(_review_check_problems(checks, head, VERIFIER_CHECK))
    if risk == RISKY:
        why.extend(_review_check_problems(checks, head, TOP_REVIEW_CHECK))

    return (not why), why or ["all gates passed"]


def is_paused(open_issues: Iterable[dict[str, Any]]) -> bool:
    """Whether auto-work is paused: any open issue (not a pull request) carries the ``auto-work-paused`` label.

    ``open_issues`` is a list from the issues API, which also returns pull requests (they have a ``pull_request``
    key and never pause anything). The label match is case-insensitive.
    """
    for issue in open_issues:
        if issue.get("pull_request") is not None or issue.get("state", "open") != "open":
            continue
        for label in issue.get("labels") or []:
            name = label.get("name") if isinstance(label, dict) else label
            if isinstance(name, str) and name.casefold() == PAUSE_LABEL:
                return True
    return False


def paused_from_file(path: str) -> bool:
    """``is_paused`` for JSON saved from the issues API. Fail closed: a missing, unreadable or odd file means paused."""
    try:
        data = _load(path)
    except (OSError, ValueError):
        return True
    if not isinstance(data, list) or not all(isinstance(i, dict) for i in data):
        return True
    return is_paused(data)


def _load(path: str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _files(path: str) -> list[ChangedFile]:
    return [
        ChangedFile(f["filename"], f.get("status", "modified"), f.get("previous_filename"))
        for f in _load(path)
    ]


def _report(verdict: str, reasons: list[str], title: str) -> None:
    text = "\n".join(f"- {r}" for r in reasons)
    print(f"{title}: {verdict}\n{text}", file=sys.stderr)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(f"### {title}: {verdict}\n\n{text}\n\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Classify a PR and decide whether the gate may merge it.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("classify")
    c.add_argument("--files", required=True)
    c.add_argument("--fork", action="store_true")
    c.add_argument(
        "--repo", help="owner/name, to read agent definitions and skill files at --ref (without both, they need Vickey)"
    )
    c.add_argument("--ref", help="the PR head commit sha")
    m = sub.add_parser("merge-ready")
    m.add_argument("--pr", required=True)
    m.add_argument("--files", required=True)
    m.add_argument("--checks", required=True)
    m.add_argument("--comments", required=True)
    m.add_argument("--status", required=True)
    m.add_argument("--proof", required=True)
    m.add_argument("--backup-runs", help="JSON list of backup-review workflow runs")
    m.add_argument("--ignore-check", action="append", default=[])
    f = sub.add_parser("fetch-proof")
    f.add_argument("--pr", required=True)
    f.add_argument("--comments", required=True)
    f.add_argument("--out", required=True)
    p = sub.add_parser("paused")
    p.add_argument("--issues", required=True)
    a = ap.parse_args(argv)

    if a.cmd == "paused":
        paused = paused_from_file(a.issues)
        _report("paused" if paused else "running", [f"open issue labelled {PAUSE_LABEL}, or the lookup failed" if paused else "none"], "Auto-work")
        print("paused" if paused else "running")
        return 0
    if a.cmd == "classify":
        reader = head_file_reader(a.repo, a.ref) if a.repo and a.ref else None
        risk, reasons = classify(_files(a.files), a.fork, reader)
        _report(risk, reasons, "PR risk")
        print(risk)
        return 0
    if a.cmd == "fetch-proof":
        try:
            pr = _load(a.pr)
            comments = _load(a.comments)
        except (OSError, ValueError):
            pr, comments = {}, []
        if not isinstance(pr, dict):
            pr = {}
        if not isinstance(comments, list):
            comments = []
        try:
            Path(a.out).write_text(json.dumps(fetch_proof(pr, comments)), encoding="utf-8")
        except OSError:
            return 1
        return 0
    pr = _load(a.pr)
    base_repo = ((pr.get("base") or {}).get("repo") or {}).get("full_name") or ""
    reader = head_file_reader(base_repo, (pr.get("head") or {}).get("sha") or "")
    files = _files(a.files)
    risk, _ = classify(files, is_fork_pr(pr), reader)
    checks = _load(a.checks)
    comments = _load(a.comments)
    try:
        proof = _load(a.proof)
    except (OSError, ValueError):
        proof = None
    if not isinstance(proof, dict):
        proof = None
    notes: list[str] = []
    if a.backup_runs:
        try:
            loaded_runs = _load(a.backup_runs)
        except (OSError, ValueError):
            loaded_runs = []
        backup_runs = loaded_runs if isinstance(loaded_runs, list) else []
    elif _backup_marker_present(comments):
        backup_runs = fetch_backup_runs(base_repo, comments if isinstance(comments, list) else [])
    else:
        backup_runs = []
    ok, why = merge_ready(
        pr,
        checks.get("check_runs", []) if isinstance(checks, dict) else checks,
        comments,
        a.ignore_check,
        risk=risk,
        status=_load(a.status),
        files=files,
        proof=proof,
        carry=_load_carry(pr, comments) if isinstance(comments, list) else None,
        notes=notes,
        backup_runs=backup_runs,
    )
    verdict = "ready" if ok else "no-real-check" if why == [REAL_CHECK_REASON] else "not-ready"
    _report(verdict, [*why, *notes], f"Merge gate for #{pr.get('number')}")
    print(verdict)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
