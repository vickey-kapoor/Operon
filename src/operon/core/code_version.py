"""Which code is running (KAN-566): the commit saved with every run, so a result can be traced back to it."""

from __future__ import annotations

import json
import logging
import re
import subprocess
import sys
from functools import cache
from importlib.metadata import distribution
from pathlib import Path

from operon.core.launch_env import launch_env

logger = logging.getLogger(__name__)

_PACKAGE_DIR = Path(__file__).resolve().parent.parent  # the running ``operon`` package
_SHA = re.compile(r"[0-9a-f]{40,64}")
_GIT_TIMEOUT_S = 5
_NO_CONSOLE = 0
if sys.platform == "win32":
    _NO_CONSOLE = subprocess.CREATE_NO_WINDOW


@cache
def code_version() -> tuple[str | None, bool | None]:
    """``(commit, modified)`` of the running code, None for what cannot be told. Never raises.

    Read once per process, at startup: a checkout updated under a running server must not give
    the old code the new commit. ``modified`` is whether ``src/`` has uncommitted or untracked
    changes."""
    try:
        root = _PACKAGE_DIR.parent.parent
        # Only the checkout that holds this very package: an installed copy in a venv inside some
        # other repository must not record that repository's commit.
        if _PACKAGE_DIR.parent.name == "src" and (root / ".git").exists():
            return _from_git(root)
        return _from_direct_url(), None
    except Exception as exc:  # recording the commit must never stop a run
        logger.warning("code commit not recorded: %s", type(exc).__name__)
        return None, None


def _git(root: Path, *args: str) -> str | None:
    # Both folders are named, and launch_env() passes no GIT_* variable, so nothing inherited
    # points git at another repository. --no-optional-locks: never write the index.
    out = subprocess.run(
        ["git", "--no-optional-locks", f"--git-dir={root / '.git'}", f"--work-tree={root}", *args],
        cwd=root, env=launch_env(), capture_output=True, encoding="utf-8", errors="replace",
        timeout=_GIT_TIMEOUT_S, creationflags=_NO_CONSOLE, check=False,
    )
    return out.stdout.strip() if out.returncode == 0 else None


def _from_git(root: Path) -> tuple[str | None, bool | None]:
    commit = _git(root, "rev-parse", "HEAD")
    if commit is None or not _SHA.fullmatch(commit):
        return None, None
    try:
        status = _git(root, "status", "--porcelain", "--untracked-files=normal", "--", "src")
    except (OSError, subprocess.SubprocessError):
        status = None
    return commit, None if status is None else bool(status)


def _from_direct_url() -> str | None:
    """The commit pip saved for an install from a git URL (PEP 610), else None."""
    dist = distribution("operon-agent")
    # The installed distribution must be the one running, not another copy's.
    if Path(str(dist.locate_file("operon"))).resolve() != _PACKAGE_DIR:
        return None
    text = dist.read_text("direct_url.json")
    if text is None:
        return None
    data = json.loads(text)
    info = data.get("vcs_info") if isinstance(data, dict) else None
    commit = info.get("commit_id") if isinstance(info, dict) else None
    return commit if isinstance(commit, str) and _SHA.fullmatch(commit) else None
