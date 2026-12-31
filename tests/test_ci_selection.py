"""KAN-595: what pull request CI leaves out, and that every other run leaves out nothing."""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tests import ci_selection, conftest
from tests.ci_selection import (
    ALWAYS_TRIGGERS,
    GROUPS,
    REPO_ROOT,
    changed_paths,
    is_left_out,
    left_out,
)

ALL_TESTS = frozenset(test for group in GROUPS for test in group.tests)
CHECKOUT_JOBS = (
    "test", "test-windows", "desktop", "desktop-windows", "browser-e2e", "run-room-tasks", "run-room-report",
)


@pytest.mark.parametrize("test", sorted(ALL_TESTS))
def test_every_listed_test_still_exists(test: str) -> None:
    path, _, name = test.partition("::")
    source = (REPO_ROOT / path).read_text(encoding="utf-8")
    if name:
        functions = (ast.FunctionDef, ast.AsyncFunctionDef)
        assert name in {node.name for node in ast.parse(source).body if isinstance(node, functions)}


def test_every_trigger_path_still_exists() -> None:
    for path in ALWAYS_TRIGGERS.union(*(group.paths for group in GROUPS)):
        assert (REPO_ROOT / path).is_file(), path
    for folder in (group.folder for group in GROUPS if group.folder):
        assert folder.endswith("/") and (REPO_ROOT / folder).is_dir(), folder


def test_an_unrelated_change_leaves_out_every_group() -> None:
    assert left_out({"README.md"}) == ALL_TESTS
    assert left_out(set()) == ALL_TESTS


@pytest.mark.parametrize("path", sorted(ALWAYS_TRIGGERS))
def test_a_change_to_the_selection_runs_everything(path: str) -> None:
    assert left_out({path}) == frozenset()


@pytest.mark.parametrize(
    ("path", "groups"),
    [
        ("src/operon/environments/waa.py", [0]),
        ("scripts/waa-vm/setup.ps1", [0]),
        ("docs/WAA.md", [0]),
        ("evals/bench_runner.py", [0]),
        (".github/workflows/osworld-bench.yml", [0]),
        ("evals/webgames.py", [1]),
        (".github/workflows/WebGames.yml", [1]),
        ("tests/browser_e2e/test_browser_pipeline.py", [2]),
        ("tests/desktop_e2e/test_osworld_unicode_type.py", [3]),
        ("tests/desktop_e2e/conftest.py", [3]),
        ("tests/desktop_e2e/helpers.py", [3]),
        ("tests/desktop_e2e/test_dialog_ok_capture.py", [3]),
        ("docker/linux-desktop/Dockerfile", [3]),
        ("docker/linux-desktop/new/file", [3]),
        # Both WAA and the long typing test use this executor.
        ("src/operon/environments/osworld.py", [0, 3]),
    ],
)
def test_a_groups_own_files_run_it_and_only_it(path: str, groups: list[int]) -> None:
    assert left_out({path}) == ALL_TESTS.difference(*(GROUPS[group].tests for group in groups))


def test_a_function_entry_covers_its_parameters_and_nothing_else() -> None:
    path = "tests/browser_e2e/test_browser_pipeline.py"
    tests = frozenset({f"{path}::test_reliability_five_runs_all_pass"})
    assert is_left_out(f"{path}::test_reliability_five_runs_all_pass[scenario_form]", tests)
    assert not is_left_out(f"{path}::test_reliability_five_runs_all_pass_too", tests)
    assert not is_left_out(f"{path}::test_a_popup", tests)
    assert is_left_out("tests/evals/test_waa.py::TestX::test_y[1]", frozenset({"tests/evals/test_waa.py"}))


def test_no_base_or_a_git_error_leaves_out_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert changed_paths("") is None
    assert changed_paths("0" * 40) is None
    assert changed_paths("HEAD", root=tmp_path / "missing") is None
    assert left_out(None) == frozenset()
    monkeypatch.delenv("CI_BASE_SHA", raising=False)
    assert ci_selection.left_out_on_this_run() == frozenset()


def test_changed_paths_names_both_sides_of_a_rename(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", *args],
            cwd=tmp_path, check=True, capture_output=True,
        )

    git("init", "-q")
    (tmp_path / "waa.py").write_text("x = 1\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-qm", "one")
    git("mv", "waa.py", "other é.py")
    git("commit", "-qm", "two")
    assert changed_paths("HEAD~1", root=tmp_path) == {"waa.py", "other é.py"}


@pytest.mark.parametrize("left", [frozenset(), frozenset({"tests/evals/test_waa.py"})])
def test_the_conftest_hook_deselects_only_listed_tests(left: frozenset[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ci_selection, "left_out_on_this_run", lambda: left)

    def item(nodeid: str) -> SimpleNamespace:
        return SimpleNamespace(nodeid=nodeid, get_closest_marker=lambda _name: None)

    items = [item("tests/evals/test_waa.py::test_a"), item("tests/evals/test_dashboard.py::test_b")]
    reported: list[list[SimpleNamespace]] = []
    config = SimpleNamespace(hook=SimpleNamespace(pytest_deselected=lambda items: reported.append(items)))
    before = list(items)
    conftest.pytest_collection_modifyitems(config, items)
    assert items == (before[1:] if left else before)
    assert reported == ([before[:1]] if left else [])


def test_ci_gives_pull_requests_the_base_commit_and_its_history() -> None:
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    assert workflow["env"]["CI_BASE_SHA"] == "${{ github.event.pull_request.base.sha }}"
    for name in CHECKOUT_JOBS:
        steps = workflow["jobs"][name]["steps"]
        checkout = next(step for step in steps if step.get("uses", "").startswith("actions/checkout@"))
        assert checkout["with"]["fetch-depth"] == 2, name
