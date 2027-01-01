"""The offline suites run in parallel (pytest-xdist), and the desktop image is cached between runs.

Linux runs the full offline suite. Windows defers CI and evaluation tooling on PRs. Nothing runs on macOS.
"""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
CI: dict[str, Any] = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
JOBS: dict[str, Any] = CI["jobs"]
SERIAL_JOBS = ("desktop-windows", "live-server")


def _run_lines(job: str) -> list[str]:
    return [step["run"] for step in JOBS[job]["steps"] if "run" in step]


def _pytest_line(job: str, needle: str = "pytest tests/ ") -> str:
    lines = [line for line in _run_lines(job) if needle in line]
    assert len(lines) == 1, f"{job}: expected one pytest line with {needle!r}"
    return lines[0]


HELD_KEYS = "tests/executor/test_held_keys_on_windows_runner.py"


def _windows_lines() -> list[str]:
    return [line for line in _run_lines("test-windows") if "pytest" in line]


def test_the_linux_suite_runs_all_of_tests_in_parallel_by_file_with_no_ignore() -> None:
    assert JOBS["test"]["name"] == "Test (Python 3.14)"
    line = _pytest_line("test")
    assert " -n auto " in line
    assert " --dist loadfile " in line
    assert " -m " not in line and "--deselect" not in line and "--ignore" not in line and " -k " not in line


def test_windows_defers_only_ci_and_eval_tooling_on_prs_and_isolates_real_input() -> None:
    assert JOBS["test-windows"]["name"] == "Test (Windows, Python 3.14)"
    line = _pytest_line("test-windows")
    assert " -n auto " in line
    assert " --dist loadfile " in line
    assert " -m " not in line and "--deselect" not in line and " -k " not in line
    assert line.count("--ignore") == 3
    assert line.startswith(
        "$selection = @()\n"
        "if ($env:GITHUB_EVENT_NAME -eq 'pull_request') {\n"
        "  $selection = @('--ignore=tests/ci', '--ignore=tests/evals')\n"
        "}\nuv run pytest tests/ "
    )
    assert line.rstrip().endswith(" @selection")
    assert f"--ignore={HELD_KEYS}" in line


def test_the_windows_held_keys_module_runs_serially_after_the_parallel_step() -> None:
    steps = [step for step in JOBS["test-windows"]["steps"] if "pytest" in step.get("run", "")]
    assert len(steps) == 2
    parallel, serial = steps
    assert "pytest tests/ " in parallel["run"]
    line = serial["run"]
    assert f"pytest {HELD_KEYS} " in line
    assert " -n " not in line and "xdist" not in line and "--ignore" not in line
    assert len(_windows_lines()) == 2


def test_no_workflow_job_runs_on_macos() -> None:
    """The owner dropped the macOS jobs: no job of any workflow asks for a Mac, directly or through its matrix."""
    workflows = sorted((ROOT / ".github" / "workflows").glob("*.y*ml"))
    assert workflows
    for path in workflows:
        for name, job in yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"].items():
            where = f"{job.get('runs-on')} {job.get('strategy')}".lower()
            assert "macos" not in where, f"{path.name}: {name}"


def test_the_linux_suite_keeps_its_coverage_gate() -> None:
    line = _pytest_line("test")
    assert "--cov " in line and "--cov-fail-under=80" in line and "--cov-report=xml" in line


def test_browser_scenarios_run_in_pairs_with_the_full_marker_selection() -> None:
    line = _pytest_line("browser-e2e", "pytest tests/browser_e2e")
    assert 'pytest tests/browser_e2e tests/browser -m browser_e2e -o addopts="" -n 2 ' in line
    assert " --dist loadfile " in line  # one file's tests share the fixed live view port, 9222
    assert all(flag not in line for flag in ("--ignore", "--deselect", " -k "))
    assert " -n " not in _pytest_line("browser-e2e", "pytest tests/executor/test_browser_structure.py")


def test_the_serial_jobs_do_not_use_xdist() -> None:
    for job in SERIAL_JOBS:
        for line in _run_lines(job):
            assert " -n " not in line and "xdist" not in line, job


def test_xdist_is_a_locked_dev_dependency() -> None:
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"pytest-xdist>=' in pyproject
    lock = (ROOT / "uv.lock").read_text(encoding="utf-8")
    assert 'name = "pytest-xdist"' in lock


def _desktop_steps() -> list[dict[str, Any]]:
    return JOBS["desktop"]["steps"]


def test_linux_desktop_runs_the_full_suite_on_two_isolated_workers() -> None:
    line = _pytest_line("desktop", "pytest tests/desktop_e2e")
    assert line == 'uv run pytest tests/desktop_e2e -m desktop_container -o addopts="" -n 2 --dist loadfile -v --tb=short'


def test_the_desktop_job_prebuilds_the_image_from_the_actions_cache_before_pytest() -> None:
    steps = _desktop_steps()
    pytest_at = next(i for i, step in enumerate(steps) if "pytest tests/desktop_e2e" in step.get("run", ""))
    buildx_at = next(i for i, step in enumerate(steps) if str(step.get("uses", "")).startswith("docker/setup-buildx-action@"))
    build_at = next(i for i, step in enumerate(steps) if str(step.get("uses", "")).startswith("docker/build-push-action@"))
    assert buildx_at < build_at < pytest_at
    build = steps[build_at]
    assert build["with"]["load"] is True
    assert build["with"]["file"] == "docker/linux-desktop/Dockerfile"
    assert build["with"]["cache-from"] == "type=gha"
    assert build["with"]["cache-to"] == "type=gha,mode=max"
    assert build["with"]["tags"] == "${{ steps.image.outputs.tag }}"
    assert "continue-on-error" not in build
    assert "|| true" not in " ".join(step.get("run", "") for step in steps)


def test_the_desktop_job_tag_comes_from_the_providers_own_function() -> None:
    from operon.environments import linux_container as lc

    tag_step = next(step for step in _desktop_steps() if step.get("id") == "image")
    assert "operon.environments.linux_container import image_tag" in tag_step["run"]
    assert lc.IMAGE_REPO == "operon-linux-desktop"
    assert lc.image_tag(ROOT).startswith("operon-linux-desktop:")
    assert str(lc.DOCKERFILE.as_posix()) == "docker/linux-desktop/Dockerfile"


def test_the_desktop_job_checkout_keeps_credentials_out_of_git() -> None:
    checkout = next(step for step in _desktop_steps() if str(step.get("uses", "")).startswith("actions/checkout@"))
    assert checkout["with"]["persist-credentials"] is False


def test_new_docker_actions_are_pinned_by_full_sha() -> None:
    for step in _desktop_steps():
        uses = str(step.get("uses", ""))
        if uses.startswith("docker/"):
            ref = uses.split("@", 1)[1].split()[0]
            assert len(ref) == 40 and all(c in "0123456789abcdef" for c in ref), uses


def _config_dir_under(worker: str | None) -> str:
    env = {key: value for key, value in os.environ.items() if key != "PYTEST_XDIST_WORKER"}
    env.pop("OPERON_CONFIG_DIR", None)
    if worker is not None:
        env["PYTEST_XDIST_WORKER"] = worker
    code = (
        "import importlib.util, os, sys\n"
        "spec = importlib.util.spec_from_file_location('xdist_probe_conftest', sys.argv[1])\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "print(os.path.normpath(os.environ['OPERON_CONFIG_DIR']))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, str(ROOT / "tests" / "conftest.py")],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    return done.stdout.strip().splitlines()[-1]


def test_each_xdist_worker_gets_its_own_config_dir() -> None:
    assert _config_dir_under("gw0").endswith("test-user-config-gw0")
    assert _config_dir_under("gw1").endswith("test-user-config-gw1")


def test_without_xdist_the_config_dir_is_unchanged() -> None:
    assert _config_dir_under(None).endswith(os.path.join(".var", "test-user-config"))


def test_terraform_skips_on_unchanged_pr_inputs_and_npm_audit_always_runs() -> None:
    checkout, probe, *checks = JOBS["terraform"]["steps"]
    assert checkout["with"]["fetch-depth"] >= 2
    assert probe["if"] == "github.event_name == 'pull_request'"
    assert probe["env"]["BASE"] == "${{ github.event.pull_request.base.sha }}"
    assert probe["run"].splitlines() == [
        'if git diff --quiet --no-renames "$BASE" HEAD -- infra .gitattributes .github/workflows/ci.yml; then',
        '  echo "unchanged=true" >> "$GITHUB_OUTPUT"',
        "fi",
    ]
    assert checks and all(step["if"] == "steps.inputs.outputs.unchanged != 'true'" for step in checks)

    # The audit's result depends on the advisory database, so unchanged files never skip it.
    security = yaml.safe_load((ROOT / ".github/workflows/security.yml").read_text(encoding="utf-8"))
    audit = security["jobs"]["npm-audit"]
    assert "if" not in audit and all("if" not in step for step in audit["steps"])
    assert "npm audit --package-lock-only --audit-level=high" in [step.get("run") for step in audit["steps"]]


def test_the_gitleaks_download_retries_a_busy_github_and_still_checks_the_hash() -> None:
    security = yaml.safe_load((ROOT / ".github/workflows/security.yml").read_text(encoding="utf-8"))
    run = next(step["run"] for step in security["jobs"]["gitleaks"]["steps"] if step.get("name") == "Install gitleaks")
    curl = next(line for line in run.splitlines() if line.startswith("curl "))
    assert " --retry 5 --retry-all-errors --connect-timeout 30 " in curl
    assert " --max-time 60 --retry-max-time 180 " in curl  # a stalled try ends, and the retries stop well inside the job's limit
    assert run.index("curl ") < run.index('echo "${GITLEAKS_SHA256}') < run.index("sha256sum -c -") < run.index("tar -x")


def _gitleaks_job() -> dict[str, Any]:
    security = yaml.safe_load((ROOT / ".github/workflows/security.yml").read_text(encoding="utf-8"))
    return security["jobs"]["gitleaks"]


def test_the_saved_gitleaks_copy_is_restored_before_the_checkout_in_a_job_with_no_key() -> None:
    job = _gitleaks_job()
    cache, checkout = job["steps"][:2]
    assert cache["uses"].startswith("actions/cache@") and checkout["uses"].startswith("actions/checkout@")
    assert cache["timeout-minutes"] <= 2 and "continue-on-error" not in cache  # a required check (KAN-319)
    assert cache["env"]["SEGMENT_DOWNLOAD_TIMEOUT_MINS"] == "1"
    assert cache["with"] == {"path": "${{ runner.temp }}/gitleaks-saved",
                             "key": "gitleaks-${{ env.GITLEAKS_VERSION }}-${{ env.GITLEAKS_SHA256 }}"}
    assert "secrets." not in str(job)


def _tarball(text: bytes) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        info = tarfile.TarInfo("gitleaks")
        info.size = len(text)
        archive.addfile(info, io.BytesIO(text))
    return buffer.getvalue()


@pytest.mark.skipif(os.name == "nt" or shutil.which("bash") is None, reason="needs a Linux bash")
@pytest.mark.parametrize(
    ("saved", "downloads", "installs"),
    [("good", False, True), ("changed", False, False), ("changed", True, True), (None, True, True), (None, False, False)],
)
def test_gitleaks_installs_from_a_checked_saved_copy_or_the_download(
    tmp_path: Path, saved: str | None, downloads: bool, installs: bool
) -> None:
    run = next(step["run"] for step in _gitleaks_job()["steps"] if step.get("name") == "Install gitleaks")
    good, temp = _tarball(b"the pinned tool"), tmp_path / "temp"
    temp.mkdir()
    (tmp_path / "release.tar.gz").write_bytes(good)
    copy = temp / "gitleaks-saved" / "gitleaks.tar.gz"
    if saved:
        copy.parent.mkdir()
        copy.write_bytes(good if saved == "good" else _tarball(b"something else"))
    curl = tmp_path / "curl"
    body = 'while [ "$1" != -o ]; do shift; done; cp "$RELEASE" "$2"' if downloads else "exit 22"
    curl.write_text(f"#!/usr/bin/env bash\necho called >> \"$CALLS\"\n{body}\n")
    curl.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}", "RUNNER_TEMP": str(temp),
           "GITLEAKS_VERSION": "0.0.0", "GITLEAKS_SHA256": hashlib.sha256(good).hexdigest(),
           "RELEASE": str(tmp_path / "release.tar.gz"), "CALLS": str(tmp_path / "calls")}

    done = subprocess.run(["bash", "-e", "-c", run], env=env, capture_output=True, text=True, timeout=30)

    assert (done.returncode == 0) is installs, done.stdout + done.stderr
    assert (tmp_path / "calls").exists() is (saved != "good")
    assert (temp / "gitleaks").exists() is installs
    if installs:
        assert (temp / "gitleaks").read_bytes() == b"the pinned tool" and copy.read_bytes() == good


def test_a_push_and_a_dispatch_on_main_share_a_concurrency_group() -> None:
    """Both fall through to github.ref on main; a schedule and a dispatch elsewhere keep their own group."""
    assert CI["concurrency"] == {
        "group": (
            "ci-${{ github.event_name == 'schedule' && 'nightly' || "
            "github.event_name == 'workflow_dispatch' && github.ref != 'refs/heads/main' && "
            "format('nightly-dispatch-{0}', github.ref) || github.event.pull_request.number || github.ref }}"
        ),
        "cancel-in-progress": True,
    }


# KAN-669: the jobs whose steps a docs-only pull request skips. The jobs themselves always run and end in success.
DOCS_SKIP_JOBS = ("test-windows", "desktop", "desktop-windows", "browser-e2e", "run-room-tasks", "run-room-report")
NOT_DOCS_ONLY = "steps.docs.outputs.only != 'true'"
DOCS_PROBE = {
    "name": "Check for a docs-only change",
    "id": "docs",
    "if": "github.event_name == 'pull_request'",
    "shell": "bash",
    "env": {"BASE": "${{ github.event.pull_request.base.sha }}"},
    "run": 'bash tests/docs_only.sh "$BASE"',
}


@pytest.mark.parametrize("name", DOCS_SKIP_JOBS)
def test_a_docs_only_pr_skips_the_steps_and_never_the_job(name: str) -> None:
    job = JOBS[name]
    assert job.get("if") == ("${{ !cancelled() }}" if name == "run-room-report" else None)
    checkout, probe, *steps = job["steps"]
    assert checkout["uses"].startswith("actions/checkout@")
    assert checkout["with"]["fetch-depth"] == 2 and "if" not in checkout
    assert probe == DOCS_PROBE
    assert steps
    for step in steps:
        condition = str(step.get("if", "")).removeprefix("${{").removesuffix("}}")
        assert "||" not in condition, step
        assert NOT_DOCS_ONLY in [part.strip() for part in condition.split("&&")], step


def test_no_other_job_looks_for_a_docs_only_change() -> None:
    """The Linux suite and the cheap checks always run in full."""
    others = {name: job for name, job in JOBS.items() if name not in DOCS_SKIP_JOBS}
    assert "test" in others
    for name, job in others.items():
        text = yaml.safe_dump(job)
        assert "steps.docs" not in text and "docs_only.sh" not in text, name


def test_the_script_keeps_lf_endings_in_a_windows_checkout() -> None:
    attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "tests/docs_only.sh text eol=lf" in attributes.splitlines()


DOCS_ONLY_CHANGES: dict[str, tuple[str, ...]] = {
    "a doc": ("docs/a.md",),
    "a deep doc": ("docs/deep/b.md",),
    "a lesson": ("docs/lessons/x.md",),
    "a picture": ("docs/assets/a.png",),
    "the root CLAUDE.md": ("CLAUDE.md",),
    "the changelog": ("CHANGELOG.md",),
}
OTHER_CHANGES: dict[str, tuple[str, ...]] = {
    "the readme": ("README.md",),
    "code": ("src/x.py",),
    "a folder's CLAUDE.md": ("src/operon/core/CLAUDE.md",),
    "a skill": (".claude/skills/pipeline/SKILL.md",),
    "a dot folder in docs": ("docs/x/.claude/a.md",),
    "a workflow": (".github/workflows/ci.yml",),
    "the workflow rules": (".github/CLAUDE.md",),
    "the script itself": ("tests/docs_only.sh",),
    "data in docs": ("docs/data.csv",),
    "a prompt": ("src/operon/prompts/tools/x.md",),
    "a doc and code": ("docs/a.md", "src/x.py"),
}


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    return done.stdout.strip()


def _write(repo: Path, path: str, text: str) -> None:
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text(text, encoding="utf-8")


@pytest.mark.skipif(os.name == "nt" or shutil.which("bash") is None, reason="needs a Linux bash and git")
@pytest.mark.parametrize(
    ("case", "only"),
    [(case, True) for case in [*DOCS_ONLY_CHANGES, "a deleted doc"]]
    + [(case, False) for case in [*OTHER_CHANGES, "code renamed to a doc", "no base", "unknown base", "empty diff"]],
)
def test_the_docs_only_script(case: str, only: bool, tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _write(repo, "docs/old.md", "an old doc\n")
    _write(repo, "src/old.py", "x = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    base = _git(repo, "rev-parse", "HEAD")

    if case == "a deleted doc":
        _git(repo, "rm", "-q", "docs/old.md")
    elif case == "code renamed to a doc":
        _git(repo, "mv", "src/old.py", "docs/x.md")
    else:
        for path in {**DOCS_ONLY_CHANGES, **OTHER_CHANGES}.get(case, ()):
            _write(repo, path, "new\n")
    if case in ("no base", "unknown base"):
        _write(repo, "docs/a.md", "new\n")  # a docs-only change: only the base makes it run everything
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "change", "--allow-empty")

    base = {"no base": "", "unknown base": "1" * 40}.get(case, base)
    output = tmp_path / "output"
    output.touch()
    done = subprocess.run(
        ["bash", str(ROOT / "tests" / "docs_only.sh"), base],
        cwd=repo,
        env={**os.environ, "GITHUB_OUTPUT": str(output)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert output.read_text(encoding="utf-8") == ("only=true\n" if only else "")
    assert len(done.stdout.splitlines()) == 1
