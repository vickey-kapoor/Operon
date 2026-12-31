"""Fixtures for the Windows runner tests (KAN-285): the live desktop of GitHub's windows-latest runner."""

from __future__ import annotations

import os
import sys

import pytest

from tests.e2e_artifacts import ENV_VAR, save_run_artifacts


@pytest.fixture(scope="session")
def desktop():
    """The runner's own interactive desktop, driven through the live provider."""
    # In CI a missing desktop is a failure, never a quiet skip.
    required = os.environ.get("OPERON_E2E_REQUIRE_DESKTOP", "").strip().lower() in {"1", "true", "yes", "on"}
    unavailable = pytest.fail if required else pytest.skip
    if sys.platform != "win32":
        pytest.skip("the Windows runner tests drive a real Windows desktop")
    from operon.environments import get_provider

    provider = get_provider("live")
    check = provider.check()
    if not check.ok:
        unavailable("live desktop not ready: " + " ".join(check.problems))
    return provider


@pytest.fixture(autouse=True)
def _no_risk_categories(monkeypatch: pytest.MonkeyPatch) -> None:
    """KAN-551: the categories are on by default; these scripted runs click for other reasons."""
    monkeypatch.setenv("OPERON_TRUST_CATEGORIES", "off")


@pytest.fixture(autouse=True)
def _save_e2e_evidence(request):
    """Opt-in (KAN-213): copy this test's screenshots and run files when OPERON_E2E_ARTIFACTS_DIR is set."""
    tmp = None
    if os.environ.get(ENV_VAR) and "tmp_path" in request.fixturenames:
        tmp = request.getfixturevalue("tmp_path")
    yield
    if tmp is not None:
        save_run_artifacts(tmp, request.node.nodeid)
