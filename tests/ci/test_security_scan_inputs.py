"""The secret scan checks typed commit ids as whole values (KAN-701). Offline: fake git and gitleaks record their calls."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
BASE, HEAD = "a" * 40, "b" * 40

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="shells out to bash (KAN-195)")


def _scan(tmp_path: Path, event: str, base: str = "", head: str = "", *,
          have_commits: bool = True) -> tuple[subprocess.CompletedProcess[str], list[str], list[str]]:
    """Run the real Scan step and return the run, the git calls and the gitleaks calls."""
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("needs bash")
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "security.yml").read_text(encoding="utf-8"))
    script = tmp_path / "step.sh"
    script.write_text(next(s["run"] for s in wf["jobs"]["gitleaks"]["steps"] if s.get("name") == "Scan"), encoding="utf-8")
    fakebin = tmp_path / "bin"
    fakebin.mkdir()
    fakes = {
        fakebin / "git": 'echo "$*" >> "$GIT_CALLS"\nif [ "$1" = cat-file ]; then exit "$CAT_FILE_EXIT"; fi\n',
        tmp_path / "gitleaks": 'echo "$*" >> "$LEAKS_CALLS"\n',
    }
    for path, body in fakes.items():
        path.write_text("#!/usr/bin/env bash\n" + body, encoding="utf-8")
        path.chmod(0o755)
    git_calls, leaks_calls = tmp_path / "git_calls", tmp_path / "leaks_calls"
    env = {"PATH": os.pathsep.join([str(fakebin), os.environ["PATH"]]), "RUNNER_TEMP": str(tmp_path), "EVENT": event,
           "BASE": "pr-base", "HEAD_SHA": "pr-head", "INPUT_BASE": base, "INPUT_HEAD": head,
           "GIT_CALLS": str(git_calls), "LEAKS_CALLS": str(leaks_calls), "CAT_FILE_EXIT": "0" if have_commits else "1"}
    done = subprocess.run([bash, "-e", str(script)], env=env, capture_output=True, text=True, check=False)
    git, leaks = (p.read_text().splitlines() if p.exists() else [] for p in (git_calls, leaks_calls))
    return done, git, leaks


def _gitleaks_call(opts: str) -> str:
    return f"git --no-banner --redact --log-opts={opts} ."


@pytest.mark.parametrize(("base", "head"), [
    (f"{BASE}\n--all", HEAD),
    (BASE, f"x\n{HEAD}"),
    (f"{BASE}\n", HEAD),
    (BASE, "main"),
    (BASE[:7], HEAD),
    ("main", ""),
    ("", f"{HEAD}\n"),
], ids=["two-line-base", "two-line-head", "trailing-newline", "not-a-commit", "short-sha", "bad-base-alone", "bad-head-alone"])
def test_a_typed_value_that_is_not_one_commit_id_is_refused(tmp_path: Path, base: str, head: str) -> None:
    done, git, leaks = _scan(tmp_path, "workflow_dispatch", base, head)
    assert done.returncode == 1
    assert done.stdout == "::error::base and head must each be one full commit id\n"
    assert git == [] and leaks == []


@pytest.mark.parametrize("have_commits", [True, False], ids=["present", "fetched"])
def test_two_commit_ids_scan_the_pull_range(tmp_path: Path, have_commits: bool) -> None:
    done, git, leaks = _scan(tmp_path, "workflow_dispatch", BASE, HEAD, have_commits=have_commits)
    assert done.returncode == 0, done.stderr
    assert leaks == [_gitleaks_call(f"--no-merges {BASE}..{HEAD}")]
    fetches = [call for call in git if call.startswith("fetch")]
    assert fetches == ([] if have_commits else [f"fetch --no-tags origin {BASE} {HEAD}"])


@pytest.mark.parametrize(("base", "head"), [("", ""), (BASE, ""), ("", HEAD)], ids=["both-empty", "no-head", "no-base"])
def test_an_empty_input_scans_every_ref(tmp_path: Path, base: str, head: str) -> None:
    done, git, leaks = _scan(tmp_path, "workflow_dispatch", base, head)
    assert done.returncode == 0, done.stderr
    assert git == [] and leaks == [_gitleaks_call("--all")]


@pytest.mark.parametrize(("event", "opts"), [
    ("pull_request", "--no-merges pr-base..pr-head"), ("push", "HEAD"), ("schedule", "--all"),
])
def test_other_events_ignore_the_typed_values(tmp_path: Path, event: str, opts: str) -> None:
    done, git, leaks = _scan(tmp_path, event, "not a commit", HEAD)
    assert done.returncode == 0, done.stderr
    assert git == [] and leaks == [_gitleaks_call(opts)]
