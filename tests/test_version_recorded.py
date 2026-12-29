"""KAN-259: one version in pyproject.toml, read from package metadata and recorded in run and benchmark results.
KAN-566: the code commit is recorded with every run too."""

from __future__ import annotations

import json
import re
import subprocess
import tomllib
from importlib.metadata import version as metadata_version
from pathlib import Path

import pytest

import operon
from evals.bench_runner import checkout_version
from evals.dashboard import grounding_as_run, prepare, to_rows
from operon.store.run_store import FileBackedRunStore
from tests.evals.test_dashboard import _grounding_report, _osworld_report

ROOT = Path(__file__).resolve().parent.parent


def _pyproject_version() -> str:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]


def test_version_comes_from_package_metadata_not_a_second_copy() -> None:
    assert operon.__version__ == metadata_version("operon-agent")
    for rel in ("operon/__init__.py", "operon/api/server.py"):
        source = (ROOT / "src" / rel).read_text(encoding="utf-8")
        assert not re.search(r"""["']\d+\.\d+\.\d+["']""", source), f"{rel} holds a literal version string"


def test_the_api_reports_the_package_version() -> None:
    from operon.api.server import create_app

    assert create_app().version == operon.__version__


def test_a_run_saves_the_version_in_its_settings(tmp_path: Path) -> None:
    store = FileBackedRunStore(root_dir=tmp_path / "runs")
    run = store.create_run("task")
    data = json.loads((tmp_path / "runs" / run.run_id / "settings.json").read_text(encoding="utf-8"))
    assert data["operon_version"] == operon.__version__


def test_the_benchmark_runner_reads_the_checkout_version() -> None:
    assert checkout_version() == _pyproject_version()


def test_osworld_and_grounding_imports_keep_the_version_and_old_reports_still_load() -> None:
    run, _ = to_rows(prepare({**_osworld_report(), "version": "0.2.0"}, {}))
    assert run["config"]["version"] == "0.2.0"
    run, _ = to_rows(prepare(_osworld_report(), {}))
    assert "version" not in run["config"]
    assert grounding_as_run({**_grounding_report(), "version": "0.2.0"})["config"]["version"] == "0.2.0"
    assert "version" not in grounding_as_run(_grounding_report())["config"]


@pytest.fixture
def fresh_code_version():
    """The commit is read once per process: forget it around a test that changes what it reads."""
    from operon.core import code_version

    code_version.code_version.cache_clear()
    yield code_version
    code_version.code_version.cache_clear()


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false", *args],
        cwd=repo, capture_output=True, text=True, check=True, timeout=30,
    ).stdout.strip()


def _checkout(root: Path) -> Path:
    """A committed source checkout under ``root``; returns its package folder."""
    package = root / "src" / "operon"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (root / ".gitignore").write_text(".venv/\n", encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "one")
    return package


def _saved_settings(tmp_path: Path) -> dict:
    store = FileBackedRunStore(root_dir=tmp_path / "runs")
    run = store.create_run("task")
    return json.loads((tmp_path / "runs" / run.run_id / "settings.json").read_text(encoding="utf-8"))


class _Dist:
    """The installed ``operon-agent`` distribution, as far as the commit needs it."""

    def __init__(self, package: Path, direct_url: str | None) -> None:
        self._package, self._direct_url = package, direct_url

    def locate_file(self, path: str) -> Path:
        return self._package.parent / path

    def read_text(self, name: str) -> str | None:
        return self._direct_url if name == "direct_url.json" else None


def test_a_run_saves_the_checkout_commit_in_its_settings(tmp_path: Path) -> None:
    data = _saved_settings(tmp_path)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    assert data["code_commit"] == head.strip()
    assert isinstance(data["code_modified"], bool)


def test_the_harness_profile_rewrite_keeps_the_commit(tmp_path: Path) -> None:
    store = FileBackedRunStore(root_dir=tmp_path / "runs")
    run = store.create_run("task")
    path = tmp_path / "runs" / run.run_id / "settings.json"
    before = json.loads(path.read_text(encoding="utf-8"))
    store.record_harness_profile(run.run_id, "thin")
    after = json.loads(path.read_text(encoding="utf-8"))
    assert (after["code_commit"], after["code_modified"]) == (before["code_commit"], before["code_modified"])


def test_the_code_keys_are_not_replayed_as_settings() -> None:
    from evals.replay import recordable_settings

    assert recordable_settings({"code_commit": "a" * 40, "code_modified": False}) == {}


@pytest.mark.parametrize("kind", ["file", "untracked"])
def test_modified_covers_only_the_source(tmp_path: Path, monkeypatch, fresh_code_version, kind: str) -> None:
    package = _checkout(tmp_path / "repo")
    monkeypatch.setattr(fresh_code_version, "_PACKAGE_DIR", package)
    head = _git(tmp_path / "repo", "rev-parse", "HEAD")
    (tmp_path / "repo" / "notes.txt").write_text("outside src", encoding="utf-8")
    assert fresh_code_version.code_version() == (head, False)
    (package / ("__init__.py" if kind == "file" else "new.py")).write_text("x = 1\n", encoding="utf-8")
    fresh_code_version.code_version.cache_clear()
    data = _saved_settings(tmp_path)
    assert (data["code_commit"], data["code_modified"]) == (head, True)


def test_a_worktree_and_an_inherited_git_dir_record_the_running_checkout(
    tmp_path: Path, monkeypatch, fresh_code_version
) -> None:
    _checkout(tmp_path / "repo")
    _git(tmp_path / "repo", "worktree", "add", "-q", str(tmp_path / "wt"), "-b", "side")
    _git(tmp_path / "wt", "commit", "-q", "--allow-empty", "-m", "two")
    other = tmp_path / "other"
    _checkout(other)
    _git(other, "commit", "-q", "--allow-empty", "-m", "other")
    head = _git(tmp_path / "wt", "rev-parse", "HEAD")
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))
    monkeypatch.setattr(fresh_code_version, "_PACKAGE_DIR", tmp_path / "wt" / "src" / "operon")
    assert fresh_code_version.code_version() == (head, False)


def test_a_package_in_a_venv_inside_another_repo_records_nothing(
    tmp_path: Path, monkeypatch, fresh_code_version
) -> None:
    _checkout(tmp_path / "repo")
    package = tmp_path / "repo" / ".venv" / "lib" / "site-packages" / "operon"
    package.mkdir(parents=True)
    monkeypatch.setattr(fresh_code_version, "_PACKAGE_DIR", package)
    monkeypatch.setattr(fresh_code_version, "distribution", lambda name: _Dist(package, None))
    data = _saved_settings(tmp_path)
    assert (data["code_commit"], data["code_modified"]) == (None, None)


@pytest.mark.parametrize(
    "error", [FileNotFoundError("no git"), subprocess.TimeoutExpired("git", 1)], ids=["no-git", "timeout"]
)
def test_a_run_is_still_created_when_git_fails(tmp_path: Path, monkeypatch, fresh_code_version, error) -> None:
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(fresh_code_version.subprocess, "run", fail)
    data = _saved_settings(tmp_path)
    assert (data["code_commit"], data["code_modified"]) == (None, None)


@pytest.mark.parametrize(
    ("direct_url", "commit"),
    [
        (json.dumps({"url": "https://x.invalid/o.git", "vcs_info": {"vcs": "git", "commit_id": "a" * 40}}), "a" * 40),
        (json.dumps({"url": "https://x.invalid/o.git", "vcs_info": {"vcs": "git", "commit_id": "main"}}), None),
        (json.dumps({"url": "file:///x.whl", "archive_info": {}}), None),
        ("not json", None),
        ("[]", None),
        (None, None),
    ],
    ids=["git-url", "not-hex", "archive", "broken", "not-an-object", "from-an-index"],
)
def test_an_installed_package_takes_the_commit_from_direct_url(
    tmp_path: Path, monkeypatch, fresh_code_version, direct_url: str | None, commit: str | None
) -> None:
    package = tmp_path / "site-packages" / "operon"
    package.mkdir(parents=True)
    monkeypatch.setattr(fresh_code_version, "_PACKAGE_DIR", package)
    monkeypatch.setattr(fresh_code_version, "distribution", lambda name: _Dist(package, direct_url))
    data = _saved_settings(tmp_path)
    assert (data["code_commit"], data["code_modified"]) == (commit, None)


def test_another_installs_commit_is_not_taken(tmp_path: Path, monkeypatch, fresh_code_version) -> None:
    url = json.dumps({"vcs_info": {"commit_id": "a" * 40}})
    monkeypatch.setattr(fresh_code_version, "_PACKAGE_DIR", tmp_path / "copy" / "operon")
    monkeypatch.setattr(fresh_code_version, "distribution", lambda name: _Dist(tmp_path / "installed" / "operon", url))
    assert fresh_code_version.code_version() == (None, None)


def test_the_commit_is_the_one_from_when_the_store_was_built(
    tmp_path: Path, monkeypatch, fresh_code_version
) -> None:
    package = _checkout(tmp_path / "repo")
    monkeypatch.setattr(fresh_code_version, "_PACKAGE_DIR", package)
    head = _git(tmp_path / "repo", "rev-parse", "HEAD")
    store = FileBackedRunStore(root_dir=tmp_path / "runs")
    _git(tmp_path / "repo", "commit", "-q", "--allow-empty", "-m", "updated under the server")
    run = store.create_run("task")
    data = json.loads((tmp_path / "runs" / run.run_id / "settings.json").read_text(encoding="utf-8"))
    assert data["code_commit"] == head


async def test_server_startup_reads_the_commit(monkeypatch, fresh_code_version) -> None:
    """The server builds its run stores on the first request, so startup reads the commit itself."""
    from operon.api import server

    monkeypatch.setenv("OPERON_RUNS_RETAIN_DAYS", "-1")
    async with server._lifespan(server.create_app()):
        assert fresh_code_version.code_version.cache_info().currsize == 1
