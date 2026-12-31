"""Shared fixtures for the desktop container tests: one Linux desktop per pytest worker."""

from __future__ import annotations

import os
import shutil

import pytest

from operon.environments import get_provider
from tests.e2e_artifacts import ENV_VAR, save_run_artifacts


@pytest.fixture(scope="session")
def desktop():
    """Reuse a private container within this worker. Docker assigns its loopback port."""
    # In CI a missing desktop is a failure, never a quiet skip.
    unavailable = pytest.fail if os.environ.get("OPERON_E2E_REQUIRE_DESKTOP") else pytest.skip
    if shutil.which("docker") is None:
        unavailable("Docker is not installed")
    mp = pytest.MonkeyPatch()
    mp.setenv("OPERON_DESKTOP_PLATFORM", "linux")
    provider = get_provider("linux-container")
    check = provider.check()
    if not check.ok:
        mp.undo()
        unavailable("linux-container not ready: " + " ".join(check.problems))
    provider.start()
    try:
        yield provider
    finally:
        provider.stop()
        mp.undo()


@pytest.fixture(autouse=True)
def _no_risk_categories(monkeypatch: pytest.MonkeyPatch) -> None:
    """KAN-551: the categories are on by default; these scripted runs click for other reasons."""
    monkeypatch.setenv("OPERON_TRUST_CATEGORIES", "off")


@pytest.fixture(autouse=True)
def _save_e2e_evidence(request):
    """Opt-in (KAN-213): copy this test's screenshots and run files when OPERON_E2E_ARTIFACTS_DIR is set.

    Set only in CI. The screenshots are the test container's desktop, never a real screen.
    """
    # Resolve tmp_path before the test runs so it is still alive at teardown.
    tmp = None
    if os.environ.get(ENV_VAR) and "tmp_path" in request.fixturenames:
        tmp = request.getfixturevalue("tmp_path")
    yield
    if tmp is not None:
        save_run_artifacts(tmp, request.node.nodeid)
