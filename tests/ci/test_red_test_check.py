"""Red test check (KAN-280): the PR's changed tests must fail on the base code. Offline, tiny temp git repos."""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, get_args

import pytest
import yaml

from tests.ci.conftest import load_script

ROOT = Path(__file__).resolve().parents[2]
rtc = load_script("red_test_check")

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")

BUGGY = "def add(a, b):\n    return a - b\n"
FIXED = "def add(a, b):\n    return a + b\n"
TEST_ADD = "from toy.mod import add\n\n\ndef test_add():\n    assert add(2, 2) == 4\n"


def _git(repo: Path, *args: str) -> str:
    cmd = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", *args]
    return subprocess.run(cmd, cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def _write(repo: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")


@pytest.fixture(scope="module")
def base_repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    r = tmp_path_factory.mktemp("base")
    _git(r, "init", "-b", "main")
    _write(
        r,
        {
            "pyproject.toml": '[tool.pytest.ini_options]\ntestpaths=["tests"]\n',
            "src/toy/__init__.py": "",
            "src/toy/mod.py": BUGGY,
            "tests/test_toy.py": "def test_ok():\n    assert True\n",
        },
    )
    _git(r, "add", "-A")
    _git(r, "commit", "-m", "base")
    # Copy both refs with the template instead of starting two Git processes for each PR.
    _git(r, "checkout", "-b", "pr")
    return r


@pytest.fixture
def repo(tmp_path: Path, base_repo: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # The toy projects use only built-in pytest features. Avoid loading Operon's plugins in every child.
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    # Give every test its own working tree, index and refs.
    return shutil.copytree(base_repo, tmp_path / "repo")


def _pr(repo: Path, files: dict[str, str]) -> str:
    _write(repo, files)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "pr")
    return "main"


def _run(repo: Path, base: str, *extra: str) -> int:
    return int(rtc.main(["--base", base, "--repo", str(repo), *extra]))


def _worktrees(repo: Path) -> int:
    return len(_git(repo, "worktree", "list").splitlines())


@needs_git
def test_changed_files_keeps_literal_paths_and_identifies_deletions(repo: Path) -> None:
    path = "tests/test_[new] case.py"
    (repo / "tests/test_toy.py").unlink()
    base = _pr(repo, {path: TEST_ADD})
    files, deleted = rtc.changed_files(repo, base, "HEAD")
    assert set(files) == {path, "tests/test_toy.py"}
    assert deleted == {"tests/test_toy.py"}


@needs_git
def test_fix_pr_is_red_on_base(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("real base failures must not run on head")

    monkeypatch.setattr(rtc, "run_on_head", boom)
    base = _pr(repo, {"src/toy/mod.py": FIXED, "tests/test_add.py": TEST_ADD})
    assert _run(repo, base) == 0
    assert _worktrees(repo) == 1


@needs_git
def test_lazy_import_failure_on_base_is_red_without_head_run(repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("lazy import failure must not run on head")

    monkeypatch.setattr(rtc, "run_on_head", boom)
    base = _pr(repo, {
        "src/toy/mod.py": BUGGY + "\n\ndef mul(a, b):\n    return a * b\n",
        "tests/test_mul.py": "def test_mul():\n    from toy.mod import mul\n    assert mul(2, 3) == 6\n",
    })
    assert _run(repo, base) == 0
    err = capsys.readouterr().err
    assert "red on base (fail without the fix): tests/test_mul.py" in err
    assert "ImportError: cannot import name 'mul'" in err
    assert "1 failed" in err
    assert _worktrees(repo) == 1


@needs_git
def test_weak_test_pr_fails(repo: Path) -> None:
    base = _pr(repo, {"src/toy/mod.py": FIXED, "tests/test_add.py": "def test_trivial():\n    assert 1 + 1 == 2\n"})
    assert _run(repo, base) == 1
    assert _worktrees(repo) == 1


@needs_git
def test_deleting_code_file_with_weak_test_fails(repo: Path) -> None:
    _write(repo, {"src/toy/unsafe.py": "def danger():\n    return 1\n"})
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "add unsafe")
    base = _git(repo, "rev-parse", "HEAD")
    (repo / "src/toy/unsafe.py").unlink()
    _write(repo, {"tests/test_toy.py": "def test_ok():\n    assert True\n\n\ndef test_gone():\n    assert True\n"})
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "pr")
    assert _run(repo, base) == 1
    assert _worktrees(repo) == 1


@needs_git
def test_deleted_test_file_is_not_copied_or_run(repo: Path) -> None:
    base = _git(repo, "rev-parse", "HEAD")
    (repo / "tests/test_toy.py").unlink()
    _write(repo, {"scripts/tool.py": "x = 1\n"})
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "pr")
    assert _run(repo, base) == 0  # skipped: the only changed test was deleted
    assert _worktrees(repo) == 1


@needs_git
def test_new_function_collection_error_counts_only_when_head_test_passes(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = _pr(
        repo,
        {
            "src/toy/mod.py": BUGGY + "\n\ndef mul(a, b):\n    return a * b\n",
            "tests/test_mul.py": "from toy.mod import mul\n\n\ndef test_mul():\n    assert mul(2, 3) == 6\n",
        },
    )
    assert _run(repo, base) == 0
    assert "red on base (fail without the fix): tests/test_mul.py" in capsys.readouterr().err


@needs_git
def test_import_only_uses_requested_head_not_checkout(repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    base = _pr(repo, {
        "src/toy/mod.py": BUGGY + "\n\ndef mul(a, b):\n    return a * b\n",
        "tests/test_mul.py": "from toy.mod import mul\n\n\ndef test_mul():\n    assert mul(2, 3) == 6\n",
    })
    head = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "--detach", base)
    monkeypatch.setenv("PYTHONPATH", str(repo / "src"))
    assert _run(repo, base, "--head", head) == 0
    assert "red on base (fail without the fix): tests/test_mul.py" in capsys.readouterr().err
    assert _git(repo, "rev-parse", "HEAD") == _git(repo, "rev-parse", base)
    assert _worktrees(repo) == 1


@needs_git
def test_import_only_modules_share_one_head_worktree(repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    base = _pr(repo, {
        "src/toy/mod.py": BUGGY + "\n\ndef mul(a, b):\n    return a * b\n",
        "tests/test_mul.py": "from toy.mod import mul\n\ndef test_mul():\n    assert mul(2, 3) == 6\n",
        "tests/test_other.py": "from toy.mod import mul\n\ndef test_other():\n    assert mul(3, 4) == 12\n",
    })
    real_git = rtc._git
    revisions: list[str] = []

    def track_git(path: Path, *args: str) -> bytes:
        if args[:2] == ("worktree", "add"):
            revisions.append(args[-1])
        return real_git(path, *args)

    monkeypatch.setattr(rtc, "_git", track_git)
    assert _run(repo, base) == 0
    assert revisions == [base, "HEAD"]
    err = capsys.readouterr().err
    assert "red on base (fail without the fix): tests/test_mul.py, tests/test_other.py" in err
    assert _worktrees(repo) == 1


@needs_git
@pytest.mark.parametrize("revision", ["base", "head"])
def test_worktree_add_failure_reports_git_error(repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path, revision: str) -> None:
    base = _pr(repo, {
        "src/toy/mod.py": BUGGY + "\n\ndef mul(a, b):\n    return a * b\n",
        "tests/test_mul.py": "from toy.mod import mul\n\ndef test_mul():\n    assert mul(2, 3) == 6\n",
    })
    real_git = rtc._git
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    bad_ref = "no-such-revision"

    def fail_worktree(path: Path, *args: str) -> bytes:
        # Allow the diff to succeed, then make the selected worktree add fail.
        if args[:2] == ("worktree", "add") and args[-1] == (base if revision == "base" else "HEAD"):
            return real_git(path, *args[:-1], bad_ref)
        return real_git(path, *args)

    monkeypatch.setattr(rtc, "_git", fail_worktree)
    assert _run(repo, base) == 1
    for report in (capsys.readouterr().err, summary.read_text(encoding="utf-8")):
        assert "Red test: FAIL" in report
        assert "git worktree add" in report
        assert f"fatal: invalid reference: {bad_ref}" in report
        assert "Traceback" not in report
    assert _worktrees(repo) == 1


@needs_git
@pytest.mark.parametrize("head_passes", [True, False])
@pytest.mark.parametrize("cleanup", ["prune-succeeds", "prune-fails", "oserror", "fallback-fails"])
def test_worktree_remove_failure_keeps_verdict(repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path, head_passes: bool, cleanup: str) -> None:
    base = _pr(repo, {
        "src/toy/mod.py": BUGGY + "\n\ndef mul(a, b):\n    return a * b\n",
        "tests/test_mul.py": "from toy.mod import mul\n\ndef test_mul():\n    assert mul(2, 3) == " + ("6" if head_passes else "7") + "\n",
    })
    real_run = subprocess.run
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    removed: list[str] = []
    pruned: list[str] = []

    def fail_cleanup(cmd: list[str], **kwargs: Any) -> Any:
        if cmd[:4] == ["git", "worktree", "remove", "--force"]:
            removed.append(cmd[4])
            if cleanup == "oserror":
                raise OSError("remove failed")
            return subprocess.CompletedProcess(cmd, 1)
        if cmd == ["git", "worktree", "prune"]:
            pruned.append(removed[-1])
            if cleanup == "oserror":
                raise OSError("prune failed")
            if cleanup == "prune-fails":
                return subprocess.CompletedProcess(cmd, 1)
        return real_run(cmd, **kwargs)

    if cleanup == "fallback-fails":
        real_rmtree = shutil.rmtree

        def fail_fallback(path: Any, *args: Any, **kwargs: Any) -> None:
            if str(path) not in removed:
                real_rmtree(path, *args, **kwargs)

        monkeypatch.setattr(shutil, "rmtree", fail_fallback)
    monkeypatch.setattr(subprocess, "run", fail_cleanup)
    assert _run(repo, base) == (0 if head_passes else 1)
    err = capsys.readouterr().err
    assert len(removed) == 2
    outcome = "it is still present" if cleanup == "fallback-fails" else "fallback delete removed it"
    assert pruned == removed
    assert not any(line.startswith("warning:") for line in err.splitlines())
    assert [line for line in err.splitlines() if line.startswith("- warning:")] == [
        f"- warning: git could not remove worktree {path}; {outcome}" for path in removed
    ]
    assert f"Red test: {'pass' if head_passes else 'FAIL'}" in err
    report = summary.read_text(encoding="utf-8")
    assert [line for line in report.splitlines() if line.startswith("- warning:")] == [
        f"- warning: git could not remove worktree {path}; {outcome}" for path in removed
    ]
    heading = f"### Red test: {'pass' if head_passes else 'FAIL'}"
    assert report.startswith(heading + "\n")
    if cleanup == "prune-succeeds":
        assert _worktrees(repo) == 1


@needs_git
def test_cleanup_warning_survives_unexpected_exception(repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    base = _pr(repo, {"src/toy/mod.py": FIXED, "tests/test_add.py": TEST_ADD})
    real_run = subprocess.run
    removed: list[str] = []

    def fail_run_and_cleanup(cmd: list[str], **kwargs: Any) -> Any:
        if cmd[:4] == ["git", "worktree", "remove", "--force"]:
            removed.append(cmd[4])
            return subprocess.CompletedProcess(cmd, 1)
        return real_run(cmd, **kwargs)

    real_popen = subprocess.Popen

    def fail_pytest_launch(cmd: list[str], *args: Any, **kwargs: Any) -> Any:
        if cmd[:3] == [sys.executable, "-m", "pytest"]:
            raise OSError("pytest launch failed")
        return real_popen(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", fail_run_and_cleanup)
    monkeypatch.setattr(subprocess, "Popen", fail_pytest_launch)
    with pytest.raises(OSError, match="pytest launch failed"):
        _run(repo, base)
    assert len(removed) == 1
    assert capsys.readouterr().err.splitlines() == [
        f"warning: git could not remove worktree {removed[0]}; fallback delete removed it"
    ]
    assert _worktrees(repo) == 1


@needs_git
def test_bad_head_ref_reports_git_error(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(repo, "HEAD", "--head", "no-such-revision") == 1
    err = capsys.readouterr().err
    assert "Red test: FAIL" in err
    assert "fatal:" in err and "no-such-revision" in err
    assert _worktrees(repo) == 1


@needs_git
def test_import_only_on_base_but_head_times_out(repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    base = _pr(repo, {
        "src/toy/mod.py": BUGGY + "\n\ndef mul(a, b):\n    return a * b\n",
        "tests/test_mul.py": "import time\nfrom toy.mod import mul\n\n\ndef test_mul():\n    time.sleep(60)\n",
    })
    real_run_on_head = rtc.run_on_head

    def run_on_head_with_timeout(*args: Any) -> Any:
        # Base measured locally at ~0.4 s; keep its default timeout for slow CI.
        monkeypatch.setattr(rtc, "TIMEOUT_S", 3)
        return real_run_on_head(*args)

    monkeypatch.setattr(rtc, "run_on_head", run_on_head_with_timeout)
    assert _run(repo, base) == 1
    err = capsys.readouterr().err
    assert "it timed out on the PR's code" in err
    assert "head pytest output of tests/test_mul.py (tail):" in err
    assert _worktrees(repo) == 1


@needs_git
def test_import_only_on_base_but_head_writes_no_junit(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = _pr(repo, {
        "src/toy/mod.py": BUGGY + "\n\ndef mul(a, b):\n    return a * b\n",
        "tests/test_mul.py": "import os\nfrom toy.mod import mul\n\n\ndef test_mul():\n    os._exit(0)\n",
    })
    assert _run(repo, base) == 1
    err = capsys.readouterr().err
    assert "it gave no result on the PR's code" in err
    assert "head pytest output of tests/test_mul.py (tail):" in err
    assert _worktrees(repo) == 1


@needs_git
def test_real_red_module_passes_check_even_if_import_only_module_fails_on_head(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = _pr(repo, {
        "src/toy/mod.py": FIXED + "\n\ndef mul(a, b):\n    return a * b\n",
        "tests/test_add.py": TEST_ADD,
        "tests/test_mul.py": "from toy.mod import mul\n\n\ndef test_mul():\n    assert mul(2, 3) == 7\n",
    })
    assert _run(repo, base) == 0
    err = capsys.readouterr().err
    assert "red on base (fail without the fix): tests/test_add.py\n" in err
    assert "tests/test_mul.py fails on base only because it cannot import, and on the PR's code it failed" in err
    assert _worktrees(repo) == 1


@needs_git
def test_import_only_on_base_but_test_fails_on_head_is_not_red(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = _pr(repo, {
        "src/toy/mod.py": BUGGY + "\n\ndef mul(a, b):\n    return a * b\n",
        "tests/test_mul.py": "from toy.mod import mul\n\n\ndef test_mul():\n    assert mul(2, 3) == 7\n",
    })
    assert _run(repo, base) == 1
    err = capsys.readouterr().err
    assert "fails on base only because it cannot import, and on the PR's code it failed" in err
    assert "head pytest output of tests/test_mul.py (tail):" in err
    assert "assert 6 == 7" in err
    assert "base pytest output of tests/test_mul.py (tail):" in err
    assert "ImportError: cannot import name 'mul'" in err
    assert _worktrees(repo) == 1


@needs_git
def test_import_only_on_base_but_head_has_mixed_results_is_not_red(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = _pr(repo, {
        "src/toy/mod.py": BUGGY + "\n\ndef mul(a, b):\n    return a * b\n",
        "tests/test_mul.py": "from toy.mod import mul\n\n\ndef test_pass():\n    assert mul(2, 3) == 6\n\n\ndef test_fail():\n    assert mul(2, 3) == 7\n",
    })
    head = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "--detach", base)
    assert _run(repo, base, "--head", head) == 1
    err = capsys.readouterr().err
    assert "Red test: FAIL" in err
    assert "red on base (fail without the fix)" not in err
    assert "on the PR's code it failed" in err
    assert "1 failed, 1 passed" in err
    assert _worktrees(repo) == 1


@needs_git
def test_missing_head_result_is_not_red(repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    base = _pr(repo, {
        "src/toy/mod.py": BUGGY + "\n\ndef mul(a, b):\n    return a * b\n",
        "tests/test_mul.py": "from toy.mod import mul\n\ndef test_mul():\n    assert mul(2, 3) == 6\n",
    })
    monkeypatch.setattr(rtc, "run_on_head", lambda *_args: {})
    assert _run(repo, base) == 1
    assert "it gave no result on the PR's code" in capsys.readouterr().err


@needs_git
def test_import_only_on_base_but_head_collects_no_test_is_not_red(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = _pr(repo, {
        "src/toy/mod.py": BUGGY + "\n\ndef mul(a, b):\n    return a * b\n",
        "tests/test_mul.py": "from toy.mod import mul  # noqa: F401\n",
    })
    assert _run(repo, base) == 1
    err = capsys.readouterr().err
    assert "Red test: FAIL" in err
    assert "on the PR's code it ran no test (pytest exit 5)" in err
    assert _worktrees(repo) == 1


def test_docstring_exit_zero_describes_import_only_rule() -> None:
    doc = " ".join((rtc.__doc__ or "").split())
    exit_zero = doc.split("Exit 0:", 1)[1].split("or the check is skipped", 1)[0]
    assert "only if that module passes on the PR's code" in exit_zero
    assert "lazy import inside a test body counts as red" in doc


@needs_git
def test_import_only_on_base_but_all_head_tests_skipped_is_not_red(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = _pr(repo, {
        "src/toy/mod.py": BUGGY + "\n\ndef mul(a, b):\n    return a * b\n",
        "tests/test_mul.py": "import pytest\nfrom toy.mod import mul\n\n\n@pytest.mark.skip(reason='x')\ndef test_mul():\n    assert mul(2, 3) == 6\n",
    })
    assert _run(repo, base) == 1
    assert "and on the PR's code it ran no passing test" in capsys.readouterr().err


@needs_git
@pytest.mark.parametrize(
    "files",
    [
        {"docs/notes.md": "x\n", "README.md": "y\n"},
        {"tests/test_new.py": "def test_x():\n    assert True\n"},
        {"scripts/tool.py": "x = 1\n"},
        {".github/workflows/w.yml": "name: w\n"},
        {"uv.lock": "x\n", ".gitignore": "y\n", "data/cfg.json": "{}\n", "tests/test_new.py": "def test_x():\n    assert True\n"},
    ],
    ids=["docs-only", "tests-only", "scripts-only", "github-only", "non-code-and-test"],
)
def test_skips_when_not_both_tests_and_code(repo: Path, files: dict[str, str], capsys: pytest.CaptureFixture[str]) -> None:
    base = _pr(repo, files)
    assert _run(repo, base) == 0
    assert "skipped" in capsys.readouterr().err
    assert _worktrees(repo) == 1


@needs_git
def test_src_change_without_test_fails(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = _pr(repo, {"src/toy/mod.py": FIXED})
    assert _run(repo, base) == 1
    assert "changes Python code under src/ but no test" in capsys.readouterr().err
    assert _run(repo, base, "--opt-out") == 0
    assert _worktrees(repo) == 1


@needs_git
def test_src_delete_without_test_fails(repo: Path) -> None:
    base = _git(repo, "rev-parse", "HEAD")
    (repo / "src" / "toy" / "mod.py").unlink()
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "pr")
    assert _run(repo, base) == 1


@needs_git
def test_opt_out_skips_without_running_pytest(repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    base = _pr(repo, {"src/toy/mod.py": FIXED, "tests/test_add.py": "def test_trivial():\n    assert True\n"})

    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("pytest must not run")

    monkeypatch.setattr(rtc, "run_on_base", boom)
    assert _run(repo, base, "--opt-out") == 0
    assert "label no-red-test" in capsys.readouterr().err


@needs_git
def test_head_code_on_pythonpath_does_not_leak_into_base_run(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Mimics an editable install: the head checkout's src/ is importable. The base run must still use base code.
    base = _pr(repo, {"src/toy/mod.py": FIXED, "tests/test_add.py": TEST_ADD})
    monkeypatch.setenv("PYTHONPATH", str(repo / "src"))
    assert _run(repo, base) == 0


@needs_git
def test_reports_red_and_passing_modules(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = _pr(
        repo,
        {
            "src/toy/mod.py": FIXED,
            "tests/test_add.py": TEST_ADD,
            "tests/sub/test_weak.py": "def test_trivial():\n    assert True\n",
        },
    )
    assert _run(repo, base) == 0
    err = capsys.readouterr().err
    assert "at least one changed test fails without the fix" in err
    assert "red on base (fail without the fix): tests/test_add.py" in err
    assert "passed on base (prove nothing alone): tests/sub/test_weak.py" in err


@needs_git
def test_all_skipped_module_is_not_run(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    skipped = "import pytest\n\n\n@pytest.mark.skip(reason='x')\ndef test_skipped():\n    assert False\n"
    base = _pr(repo, {"src/toy/mod.py": FIXED, "tests/test_skip.py": skipped})
    assert _run(repo, base) == 0
    err = capsys.readouterr().err
    assert "not run" in err
    assert "passed on base" not in err


@needs_git
@pytest.mark.parametrize("head_passes", [True, False])
def test_conftest_import_error_requires_passing_head_test(repo: Path, capsys: pytest.CaptureFixture[str], head_passes: bool) -> None:
    base = _pr(
        repo,
        {
            "src/toy/mod.py": BUGGY + "\n\ndef mul(a, b):\n    return a * b\n",
            "tests/conftest.py": "from toy.mod import mul  # noqa: F401\n",
            "tests/test_mul.py": "def test_ok():\n    assert " + ("True" if head_passes else "False") + "\n",
        },
    )
    assert _run(repo, base) == (0 if head_passes else 1)
    output = capsys.readouterr().err
    if head_passes:
        assert "red on base (fail without the fix): tests/test_mul.py" in output
    else:
        assert "fails on base only because it cannot import, and on the PR's code it failed" in output


@needs_git
def test_other_usage_error_still_fails(repo: Path) -> None:
    files = {"src/toy/mod.py": FIXED, "tests/conftest.py": "raise SystemExit(3)\n", "tests/test_x.py": "def test_x():\n    assert True\n"}
    assert _run(repo, _pr(repo, files)) == 1


def test_split_files_rules() -> None:
    files = [
        "tests/test_a.py",
        "tests/sub/test_b.py",
        "tests/conftest.py",
        "src/x.py",
        "uv.lock",
        "docs/a.json",
        "scripts/s.py",
        ".github/w.yml",
        "pkg/tests/test_c.py",
    ]
    tests, modules, code = rtc.split_files(files)
    assert tests == ["tests/test_a.py", "tests/sub/test_b.py", "tests/conftest.py"]
    assert modules == ["tests/test_a.py", "tests/sub/test_b.py"]
    assert code == ["src/x.py", "scripts/s.py", ".github/w.yml"]


def test_workflow_uses_merge_parent_as_base() -> None:
    raw = (ROOT / ".github" / "workflows" / "red-test.yml").read_text(encoding="utf-8")
    assert "git rev-parse HEAD^1" in raw
    assert "base.sha" not in raw


def test_workflow_runs_base_copy_of_script() -> None:
    raw = (ROOT / ".github" / "workflows" / "red-test.yml").read_text(encoding="utf-8")
    assert 'git show "$BASE_SHA:scripts/red_test_check.py"' in raw
    assert 'git cat-file -e "$BASE_SHA:scripts/red_test_check.py"' in raw
    assert "first rollout" in raw
    assert '--base "$BASE_SHA"' in raw


def test_workflow_runs_script_isolated() -> None:
    raw = (ROOT / ".github" / "workflows" / "red-test.yml").read_text(encoding="utf-8")
    assert 'uv run python -P "$CHECK"' in raw


def test_workflow_reads_labels_before_installing() -> None:
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "red-test.yml").read_text(encoding="utf-8"))
    steps = wf["jobs"]["red-test"]["steps"]
    label = next(i for i, st in enumerate(steps) if st.get("id") == "labels")
    sync = next(i for i, st in enumerate(steps) if "uv sync" in st.get("run", ""))
    assert label < sync


# A stand-in gh: fails its first $GH_FAILS calls (printing part of an answer, as a cut-off call may), then prints $GH_LABELS.
FAKE_GH = """#!/usr/bin/env bash
echo "$*" >> "$CALLS"
if [ "$(wc -l < "$CALLS")" -le "$GH_FAILS" ]; then echo no-red-test; echo 'HTTP 503' >&2; exit 1; fi
printf '%s' "$GH_LABELS"
"""


@pytest.mark.skipif(sys.platform == "win32", reason="shells out to bash (KAN-195)")
@pytest.mark.parametrize(("labels", "fails", "opt_out", "waits"), [
    ("no-red-test\n", 0, "true", []),
    ("bug\nno-red-test\n", 2, "true", ["2", "5"]),
    ("bug\nno-red-test-later\n", 3, "false", ["2", "5", "10"]),
    ("", 0, "false", []),
    ("", 99, None, ["2", "5", "10"]),
], ids=["at-once", "fails-then-works", "last-try", "no-label", "always-fails"])
def test_the_label_step_retries_and_never_guesses(
        tmp_path: Path, labels: str, fails: int, opt_out: str | None, waits: list[str]) -> None:
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("needs bash")
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "red-test.yml").read_text(encoding="utf-8"))
    script = tmp_path / "step.sh"
    script.write_text(next(s["run"] for s in wf["jobs"]["red-test"]["steps"] if s.get("id") == "labels"), encoding="utf-8")
    fakebin = tmp_path / "bin"
    fakebin.mkdir()
    for name, text in (("gh", FAKE_GH), ("sleep", '#!/usr/bin/env bash\necho "$1" >> "$WAITS"\n')):
        (fakebin / name).write_text(text, encoding="utf-8")
        (fakebin / name).chmod(0o755)
    calls, waited, output = tmp_path / "calls", tmp_path / "waits", tmp_path / "output"
    env = {"PATH": os.pathsep.join([str(fakebin), os.environ["PATH"]]), "PR": "7", "REPO": "o/r", "GH_TOKEN": "x",
           "GITHUB_OUTPUT": str(output), "CALLS": str(calls), "WAITS": str(waited),
           "GH_FAILS": str(fails), "GH_LABELS": labels}
    done = subprocess.run([bash, "-e", str(script)], env=env, capture_output=True, text=True, check=False)
    assert calls.read_text().splitlines() == ["pr view 7 --repo o/r --json labels --jq .labels[].name"] * (len(waits) + 1)
    assert (waited.read_text().split() if waited.exists() else []) == waits
    if opt_out is None:
        assert done.returncode == 1 and "::error::Could not read the pull request's labels" in done.stdout
        assert not output.exists()
    else:
        assert done.returncode == 0, done.stderr
        assert output.read_text() == f"opt_out={opt_out}\n"


@pytest.mark.skipif(sys.platform == "win32", reason="shells out to bash (KAN-195)")
@pytest.mark.parametrize(("event", "typed", "ref", "number"), [
    ("workflow_dispatch", "12", "refs/pull/12/merge", "12"),
    ("workflow_dispatch", "12\nref=refs/heads/other", None, None),
    ("workflow_dispatch", "x\n12", None, None),
    ("workflow_dispatch", "12\n", None, None),
    ("workflow_dispatch", "", None, None),
    ("workflow_dispatch", "0", None, None),
    ("workflow_dispatch", "12345678", None, None),
    ("workflow_dispatch", "12 13", None, None),
    ("pull_request", "", "abc123", "34"),
], ids=["good", "second-line", "first-line", "trailing-newline", "empty", "zero", "too-long", "two-numbers", "pull-request"])
def test_pr_input_is_whole(
        tmp_path: Path, event: str, typed: str, ref: str | None, number: str | None) -> None:
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("needs bash")
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "red-test.yml").read_text(encoding="utf-8"))
    script = tmp_path / "step.sh"
    script.write_text(next(s["run"] for s in wf["jobs"]["red-test"]["steps"] if s.get("id") == "pr"), encoding="utf-8")
    output = tmp_path / "output"
    env = {"PATH": os.environ["PATH"], "EVENT": event, "PR_INPUT": typed, "PR_EVENT": "34" if event == "pull_request" else "",
           "GITHUB_SHA": "abc123", "GITHUB_OUTPUT": str(output)}
    done = subprocess.run([bash, "-e", str(script)], env=env, capture_output=True, text=True, check=False)
    if ref is None:
        assert done.returncode == 1 and "::error::pr is not a pull request number" in done.stdout
        assert not output.exists()
    else:
        assert done.returncode == 0, done.stderr
        assert output.read_text() == f"ref={ref}\nnumber={number}\n"


def test_workflow_safety_rails() -> None:
    raw = (ROOT / ".github" / "workflows" / "red-test.yml").read_text(encoding="utf-8")
    wf = yaml.safe_load(raw)
    assert "secrets." not in raw
    assert wf["permissions"] == {"contents": "read"}
    on = wf.get("on", wf.get(True))
    assert "labeled" not in on["pull_request"]["types"]
    for job in wf["jobs"].values():
        for step in job["steps"]:
            uses = step.get("uses")
            if uses:
                sha = uses.split("@")[1].split()[0]
                assert len(sha) == 40, uses
                int(sha, 16)
            if uses and uses.startswith("actions/checkout"):
                assert step["with"]["persist-credentials"] is False
            if "run" in step:
                assert "${{" not in step["run"], step["run"]


@needs_git
def test_timeout_on_base_counts_as_red(repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    hang = (
        "import time\n"
        "from toy.mod import add\n\n\n"
        "def test_hang():\n"
        "    if add(2, 2) != 4:\n"
        "        time.sleep(60)\n"
    )
    base = _pr(repo, {"src/toy/mod.py": FIXED, "tests/test_hang.py": hang})
    monkeypatch.setattr(rtc, "TIMEOUT_S", 3)
    assert _run(repo, base) == 0
    assert "timed out on base (counted as red)" in capsys.readouterr().err
    assert _worktrees(repo) == 1


def test_timeout_default_is_five_minutes() -> None:
    assert rtc.TIMEOUT_S == 5 * 60


@needs_git
@pytest.mark.parametrize("name", ["src/toy/prompt.txt", "src/toy/models.yaml"])
def test_data_only_src_change_without_test_is_skipped(repo: Path, capsys: pytest.CaptureFixture[str], name: str) -> None:
    base = _pr(repo, {name: "new: value\n"})
    assert _run(repo, base) == 0
    assert "src change has no Python code" in capsys.readouterr().err
    assert _worktrees(repo) == 1


@needs_git
def test_py_moved_out_of_src_without_test_fails(repo: Path) -> None:
    _write(repo, {"src/toy/x.py": "def x():\n    return 1\n"})
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "add x")
    base = _git(repo, "rev-parse", "HEAD")
    (repo / "docs").mkdir()
    _git(repo, "mv", "src/toy/x.py", "docs/x.py")
    _git(repo, "commit", "-m", "move")
    assert _run(repo, base) == 1


JUNIT_TWO_CASES = (
    '<?xml version="1.0"?><testsuites><testsuite name="pytest" tests="3" failures="1" errors="0" skipped="1">'
    '<testcase classname="tests.test_add" name="test_add" time="0.1">'
    '<failure message="assert 0 == 4&#10;  where 0 = add(2, 2)">traceback</failure></testcase>'
    '<testcase classname="tests.test_add" name="test_ok" time="0.1"/>'
    '<testcase classname="tests.test_add" name="test_later" time="0.1"><skipped message="later"/></testcase>'
    "</testsuite></testsuites>"
)


def test_cases_read_each_result_and_first_line_of_reason(tmp_path: Path) -> None:
    xml = tmp_path / "junit.xml"
    xml.write_text(JUNIT_TWO_CASES, encoding="utf-8")
    assert rtc._cases(xml) == [
        ("tests.test_add::test_add", "failed", "assert 0 == 4"),
        ("tests.test_add::test_ok", "passed", ""),
        ("tests.test_add::test_later", "skipped", "later"),
    ]


def test_case_reason_is_trimmed(tmp_path: Path) -> None:
    xml = tmp_path / "junit.xml"
    xml.write_text(
        f'<testsuite tests="1" errors="1"><testcase classname="t" name="x"><error message="{"y" * 500}"/></testcase></testsuite>',
        encoding="utf-8",
    )
    ((_, status, reason),) = rtc._cases(xml) or []
    assert status == "error"
    assert len(reason) == rtc.REASON_CHARS


def test_case_list_puts_failures_first() -> None:
    cases = [rtc.Case("t::ok", "passed", ""), rtc.Case("t::later", "skipped", ""), rtc.Case("t::bad", "failed", "boom"), rtc.Case("t::err", "error", "oops")]
    rows = (rtc._format_cases("t.py", cases) or "").splitlines()[1:]
    assert [row.split(":", 1)[0].strip() for row in rows] == ["failed", "error", "skipped", "passed"]


def test_case_list_counts_passed_tests_past_the_limit() -> None:
    cases = [rtc.Case(f"t::ok{i}", "passed", "") for i in range(rtc.PASSED_ROWS + 5)] + [rtc.Case("t::bad", "failed", "boom")]
    rows = (rtc._format_cases("t.py", cases) or "").splitlines()[1:]
    assert rows[0] == "  failed: t::bad - boom"
    assert len(rows) == 1 + rtc.PASSED_ROWS + 1 and rows[-1] == "  ... and 5 more passed"


def test_case_list_counts_failed_tests_past_the_limit() -> None:
    cases = [rtc.Case(f"t::bad{i}", "failed", "boom") for i in range(rtc.FAILED_ROWS + 7)] + [rtc.Case("t::ok", "passed", "")]
    rows = (rtc._format_cases("t.py", cases) or "").splitlines()[1:]
    assert len(rows) == rtc.FAILED_ROWS + 2
    assert rows[-2] == "  ... and 7 more failed, error or skipped" and rows[-1] == "  passed: t::ok"


def test_report_owns_summary_writing() -> None:
    assert not hasattr(rtc, "_append_summary")


def test_job_summary_keeps_each_case_row_on_its_own_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    rtc._report("pass", ["good", "tests of t.py on base:\n  failed: t::a - x\n  passed: t::b"])
    text = summary.read_text(encoding="utf-8")
    assert "- good\n" in text
    assert "- tests of t.py on base:\n\n  ~~~~\n    failed: t::a - x\n    passed: t::b\n  ~~~~" in text


def test_job_summary_fence_outlasts_tildes_in_the_output() -> None:
    item = rtc._markdown_item("tail:\n~~~~~\nmore")
    fence = item.split("\n")[2]
    assert fence == "  " + "~" * 6 and item.endswith("\n" + fence)
    assert "\n  ~~~~~\n" in item  # the output's own tildes stay inside, indented with the block
    assert "\n\n" not in rtc._markdown_item("tail:\nlast line\n\n").split("\n", 2)[2]  # no blank lines before the closing fence


def test_case_list_trims_a_long_test_name() -> None:
    rows = (rtc._format_cases("t.py", [rtc.Case("t::" + "x" * 1000, "failed", "boom")]) or "").splitlines()[1:]
    assert rows == ["  failed: " + ("t::" + "x" * 1000)[: rtc.NAME_CHARS] + " - boom"]


def test_missing_or_unreadable_junit_gives_no_case_list(tmp_path: Path) -> None:
    assert rtc._cases(tmp_path / "nope.xml") is None
    bad = tmp_path / "bad.xml"
    bad.write_text("<not xml", encoding="utf-8")
    assert rtc._cases(bad) is None
    assert rtc._format_cases("tests/test_x.py", None) is None


@needs_git
def test_report_lists_each_test_result_and_reason(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = _pr(repo, {"src/toy/mod.py": FIXED, "tests/test_add.py": TEST_ADD + "\n\ndef test_fine():\n    assert True\n"})
    assert _run(repo, base) == 0
    err = capsys.readouterr().err
    assert "tests of tests/test_add.py on base:" in err
    assert "failed: tests.test_add::test_add - " in err
    assert "assert" in err.split("failed: tests.test_add::test_add - ", 1)[1].splitlines()[0]
    assert "passed: tests.test_add::test_fine" in err
    assert "(tail):" in err  # the existing pytest tail stays


@needs_git
def test_weak_test_failure_report_lists_passed_tests(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = _pr(repo, {"src/toy/mod.py": FIXED, "tests/test_weak.py": "def test_trivial():\n    assert True\n"})
    assert _run(repo, base) == 1
    assert "passed: tests.test_weak::test_trivial" in capsys.readouterr().err


@needs_git
def test_report_without_junit_file_is_as_before(repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(rtc, "_cases", lambda _p: None)
    base = _pr(repo, {"src/toy/mod.py": FIXED, "tests/test_add.py": TEST_ADD})
    assert _run(repo, base) == 0
    err = capsys.readouterr().err
    assert "on base:" not in err
    assert "red on base (fail without the fix): tests/test_add.py" in err
    assert "(tail):" in err


def _is_our_interpreter(name: str) -> bool:
    """The child runs sys.executable, so its process name is that file's name (Linux keeps 15 characters of it);
    a name starting with python also counts."""
    own = Path(sys.executable).name.lower()
    name = name.lower()
    return name.startswith("python") or name == own or (len(name) == 15 and own.startswith(name))


def _pid_alive(pid: int) -> bool:
    """True while pid is a live process of our interpreter. On Windows and Linux a reused pid of another program is
    not ours and a zombie is gone; elsewhere a pid that is gone or owned by another user is not ours."""
    if sys.platform == "win32":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], capture_output=True, text=True).stdout
        return any(len(row) > 1 and row[1] == str(pid) and _is_our_interpreter(row[0]) for row in csv.reader(out.splitlines()))
    stat = Path(f"/proc/{pid}/stat")
    if stat.exists():
        try:
            text = stat.read_text()
            name, rest = text[text.index("(") + 1 : text.rindex(")")], text[text.rindex(")") + 1 :]
            return rest.split()[0] != "Z" and _is_our_interpreter(name)
        except (OSError, ValueError, IndexError):
            return False
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


@needs_git
def test_a_timeout_kills_the_processes_the_test_started(repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pid_file = tmp_path / "child.pid"
    hang = (
        "import subprocess, sys, time\n"
        "from toy.mod import add\n\n\n"
        "def test_hang():\n"
        "    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'],\n"
        "        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)\n"
        f"    with open({str(pid_file)!r}, 'w') as handle:\n"
        "        handle.write(str(child.pid))\n"
        "    if add(2, 2) != 4:\n"
        "        time.sleep(120)\n"
    )
    base = _pr(repo, {"src/toy/mod.py": FIXED, "tests/test_hang.py": hang})
    # Allow slow runners the same 15 s to start the child. Once its PID is published,
    # exercise a real communicate timeout immediately, including the normal kill and drain.
    communicate = subprocess.Popen.communicate

    def wait_for_child(proc: subprocess.Popen, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("timeout") == 15 and proc.args[:3] == [sys.executable, "-m", "pytest"]:
            deadline = time.monotonic() + 15
            while proc.poll() is None and time.monotonic() < deadline:
                if pid_file.exists() and pid_file.stat().st_size:
                    break
                time.sleep(0.05)
            kwargs["timeout"] = 0.1
        return communicate(proc, *args, **kwargs)

    monkeypatch.setattr(subprocess.Popen, "communicate", wait_for_child)
    monkeypatch.setattr(rtc, "TIMEOUT_S", 15)
    pid = 0
    try:
        assert _run(repo, base) == 0
        if not pid_file.exists():
            pytest.fail("the hanging test never wrote its child's pid file, so the kill cannot be checked")
        pid = int(pid_file.read_text())
        deadline = time.monotonic() + 5
        while _pid_alive(pid) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not _pid_alive(pid), "the child the test started outlived the timeout"
    finally:
        if pid and _pid_alive(pid):
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)
            else:
                os.kill(pid, 9)


@needs_git
def test_the_total_budget_cuts_runs_short_and_fails_closed(repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    slow = "import time\nfrom toy.mod import add\n\n\ndef test_slow():\n    time.sleep(60)\n"
    base = _pr(repo, {"src/toy/mod.py": FIXED, "tests/test_a_slow.py": slow, "tests/test_b_slow.py": slow})
    # Measured locally: 5.2 s (the 4 s budget plus git and pytest start-up). Without the budget the call takes about
    # 120 s (two 60 s timeouts), so 45 s leaves room for slow Windows CI and still proves the budget cut.
    monkeypatch.setattr(rtc, "TOTAL_BUDGET_S", 4)
    monkeypatch.setattr(rtc, "TIMEOUT_S", 60)
    started = time.monotonic()
    assert _run(repo, base) == 1
    assert time.monotonic() - started < 45
    err = capsys.readouterr().err
    assert "the check's 4-second budget ran out before it could show a changed test fails without the fix" in err
    lines = err.splitlines()
    assert [line for line in lines if "cut short" in line and line.endswith("tests/test_a_slow.py")]
    assert [line for line in lines if "not run" in line and line.endswith("tests/test_b_slow.py")]
    assert err.count("tests/test_a_slow.py") == 1 and err.count("tests/test_b_slow.py") == 1
    assert "red on base" not in err
    assert "timed out on base" not in err
    assert _worktrees(repo) == 1


@needs_git
def test_an_interrupt_while_waiting_kills_the_process_group(repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The interrupt waits until the child is inside this slow test: an earlier one lets the child end by itself
    # (its worktree is removed before it loads the test), and the wait below would pass without any kill.
    started = tmp_path / "started"
    slow = (
        "import time\nfrom pathlib import Path\nfrom toy.mod import add\n\n\n"
        f"def test_slow():\n    Path({str(started)!r}).touch()\n    time.sleep(60)\n"
    )
    base = _pr(repo, {"src/toy/mod.py": FIXED, "tests/test_add.py": slow})
    killed: list[Any] = []
    real_kill_tree = rtc._kill_tree

    class InterruptedPopen(subprocess.Popen[str]):
        def communicate(self, *args: Any, **kwargs: Any) -> Any:
            if list(self.args)[:3] == [sys.executable, "-m", "pytest"]:
                deadline = time.monotonic() + 15
                while not started.exists() and time.monotonic() < deadline:
                    time.sleep(0.05)
                raise KeyboardInterrupt
            return super().communicate(*args, **kwargs)

    def record_kill(proc: Any) -> None:
        killed.append(proc)
        real_kill_tree(proc)

    monkeypatch.setattr(subprocess, "Popen", InterruptedPopen)
    monkeypatch.setattr(rtc, "_kill_tree", record_kill)
    try:
        with pytest.raises(KeyboardInterrupt):
            _run(repo, base)
        assert len(killed) == 1 and isinstance(killed[0], InterruptedPopen)
        assert started.exists()
        killed[0].wait(timeout=10)  # SIGKILL is sent before the process is reaped (KAN-480)
        assert _worktrees(repo) == 1
    finally:
        if killed and killed[0].poll() is None:
            real_kill_tree(killed[0])
            killed[0].wait(timeout=10)


@needs_git
def test_a_head_run_the_budget_cut_fails_with_the_budget_headline(repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    base = _pr(repo, {
        "src/toy/mod.py": BUGGY + "\n\ndef mul(a, b):\n    return a * b\n",
        "tests/test_mul.py": "from toy.mod import mul\n\n\ndef test_mul():\n    assert mul(2, 3) == 6\n",
    })
    # The module cannot import on base only if the PR adds what it imports; here it runs fine on base, so force the path:
    monkeypatch.setattr(rtc, "classify", lambda code, output, counts: "importonly")
    monkeypatch.setattr(rtc, "run_on_head", lambda repo, head, modules, warnings, budget: {m: rtc.Run(None, "", None, None, "cut") for m in modules})
    assert _run(repo, base) == 1
    err = capsys.readouterr().err
    assert "budget ran out before it could show a changed test fails without the fix" in err
    assert "the check's time budget ran out while it ran on the PR's code" in err
    assert _worktrees(repo) == 1


def test_out_of_time_is_the_budget_states_only() -> None:
    """KAN-350: one property answers "did the budget end this run", instead of repeating the state strings."""
    states = {"done": False, "timeout": False, "cut": True, "skipped": True}
    assert set(states) == set(get_args(rtc.RunState))
    for state, expected in states.items():
        assert rtc.Run(None, "", None, None, state).out_of_time is expected


@needs_git
@pytest.mark.parametrize("kind", rtc.KINDS)
def test_every_kind_is_handled_by_the_report(repo: Path, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    """KAN-350: a verdict kind the report has no branch for would raise; every Kind value reaches an exit code."""
    assert set(rtc.KINDS) == set(get_args(rtc.Kind))
    base = _pr(repo, {"src/toy/mod.py": FIXED, "tests/test_add.py": TEST_ADD})
    monkeypatch.setattr(rtc, "classify", lambda code, output, counts: kind)
    monkeypatch.setattr(rtc, "run_on_head", lambda repo, head, modules, warnings, budget: {m: rtc.Run(0, "", (1, 0), None, "done") for m in modules})
    assert _run(repo, base) in (0, 1)


@needs_git
def test_a_red_hang_is_named_from_its_state_not_from_a_missing_exit_code(repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    base = _pr(repo, {"src/toy/mod.py": FIXED, "tests/test_add.py": TEST_ADD})
    hang = rtc.Run(None, "", None, None, "timeout")
    monkeypatch.setattr(rtc, "run_on_base", lambda repo, base, head, tests, modules, warnings, budget: [(m, hang) for m in modules])
    assert _run(repo, base) == 0
    assert "tests/test_add.py (timed out on base (counted as red))" in capsys.readouterr().err
