"""KAN-595: slow or parked tests that pull request CI leaves out unless their own files changed.

Every other run (push to main, schedule, workflow_dispatch, local, red-test.yml) runs everything: only ci.yml sets
CI_BASE_SHA, and only on a pull request. No base, or any git error, means nothing is left out.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# A change to the selection itself, or to what every test runs on, runs all groups.
ALWAYS_TRIGGERS = frozenset(
    {"tests/ci_selection.py", "tests/conftest.py", ".github/workflows/ci.yml", "pyproject.toml", "uv.lock"}
)


@dataclass(frozen=True)
class Group:
    # A test file ("tests/x.py") or one function in it ("tests/x.py::test_name", all its parameters).
    tests: tuple[str, ...]
    # The group runs when a changed path is one of `paths`, is under `folder`, or holds `word` in any case.
    paths: frozenset[str] = frozenset()
    word: str = ""
    folder: str = ""

    def triggered_by(self, changed: set[str]) -> bool:
        if changed & (self.paths | ALWAYS_TRIGGERS):
            return True
        return any(
            bool(self.folder and path.startswith(self.folder)) or bool(self.word and self.word in path.lower())
            for path in changed
        )


GROUPS = (
    # Parked benchmarks.
    Group(
        ("tests/ci/test_waa_workflow.py", "tests/environments/test_waa.py", "tests/evals/test_waa.py"),
        # WAA's executor and Windows guest, its runner, and the workflow its tests compare with.
        paths=frozenset(
            {"src/operon/environments/osworld.py", "evals/bench_runner.py", ".github/workflows/osworld-bench.yml"}
        ),
        word="waa",
    ),
    Group(("tests/evals/test_webgames.py", "tests/browser_e2e/test_webgames_e2e.py"), word="webgames"),
    # Five repeats of scenarios that other tests already run once.
    Group(
        ("tests/browser_e2e/test_browser_pipeline.py::test_reliability_five_runs_all_pass",),
        paths=frozenset({"tests/browser_e2e/test_browser_pipeline.py"}),
    ),
    # Typing 1500 characters on the desktop container.
    Group(
        (
            "tests/desktop_e2e/test_osworld_unicode_type.py"
            "::test_long_non_ascii_text_arrives_intact_within_the_command_limit",
        ),
        paths=frozenset(
            {
                "src/operon/environments/osworld.py",
                "tests/desktop_e2e/test_osworld_unicode_type.py",
                # What it imports from its own folder: the fixtures, `sh` and the docker exec transport.
                "tests/desktop_e2e/conftest.py",
                "tests/desktop_e2e/helpers.py",
                "tests/desktop_e2e/test_dialog_ok_capture.py",
            }
        ),
        folder="docker/linux-desktop/",
    ),
)


def changed_paths(base: str, root: Path = REPO_ROOT) -> set[str] | None:
    """Paths that differ between `base` and HEAD, or None when that cannot be told."""
    if not base:
        return None
    try:
        out = subprocess.run(
            ["git", "diff", "--no-renames", "--name-only", "-z", base, "HEAD", "--"],
            cwd=root, capture_output=True, check=True, timeout=60,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return {path for path in out.decode("utf-8", errors="replace").split("\0") if path}


def left_out(changed: set[str] | None) -> frozenset[str]:
    if changed is None:
        return frozenset()
    return frozenset(test for group in GROUPS if not group.triggered_by(changed) for test in group.tests)


def is_left_out(nodeid: str, tests: frozenset[str]) -> bool:
    path, _, rest = nodeid.partition("::")
    return path in tests or f"{path}::{rest.partition('[')[0]}" in tests


def left_out_on_this_run() -> frozenset[str]:
    return left_out(changed_paths(os.environ.get("CI_BASE_SHA", "")))
