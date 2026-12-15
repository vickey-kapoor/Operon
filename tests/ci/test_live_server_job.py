"""Drift check (KAN-286, KAN-285): the CI jobs that need a server or a desktop fail, never skip, when it is missing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

CI: dict[str, Any] = yaml.safe_load(
    (Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
)


def _step_env(job: str, run_contains: str) -> dict[str, Any]:
    steps = [s for s in CI["jobs"][job]["steps"] if run_contains in str(s.get("run", ""))]
    assert len(steps) == 1, f"{job}: expected one step running {run_contains!r}"
    return steps[0].get("env", {})


def test_the_live_server_job_opts_in_and_requires_the_api():
    env = _step_env("live-server", "pytest tests/integration")
    assert env.get("OPERON_RUN_LIVE_SERVER_TESTS") == "true"
    assert env.get("OPERON_E2E_REQUIRE_SERVER") == "true"


def test_the_windows_runner_job_requires_the_desktop():
    env = _step_env("desktop-windows", "pytest tests/desktop_e2e_windows_runner")
    assert env.get("OPERON_E2E_REQUIRE_DESKTOP") == "true"
