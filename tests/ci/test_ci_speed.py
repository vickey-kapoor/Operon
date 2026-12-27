"""The offline suites run in parallel (pytest-xdist), and the desktop image is cached between runs.

Linux runs the full offline suite. Windows and macOS defer CI and evaluation tooling on PRs.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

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


def test_macos_defers_only_ci_and_eval_tooling_on_prs() -> None:
    job = JOBS["test-macos"]
    assert job["name"] == "Test (macOS, Python 3.14)"
    assert job["runs-on"] == "macos-latest"
    assert "if" not in job and "continue-on-error" not in job
    assert all("continue-on-error" not in step for step in job["steps"])
    line = _pytest_line("test-macos")
    assert line.rstrip() == (
        "set --\n"
        'if [ "$GITHUB_EVENT_NAME" = pull_request ]; then\n'
        "  set -- --ignore=tests/ci --ignore=tests/evals\n"
        "fi\n"
        "uv run pytest tests/ -n auto --dist loadfile -q --tb=short --durations=10 "
        '--junitxml=test-results.xml "$@"'
    )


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


def test_only_terraform_can_skip_on_unchanged_pr_inputs_and_npm_audit_always_runs() -> None:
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
