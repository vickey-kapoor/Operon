"""Fixtures for the browser end-to-end tests (``-m browser_e2e``)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from evals.fixture_site import FixtureSite
from tests.e2e_artifacts import ENV_VAR, save_run_artifacts

from .site import TestSite


@pytest.fixture(autouse=True)
def _no_risk_categories(monkeypatch: pytest.MonkeyPatch) -> None:
    """KAN-551: the categories are on by default; these scripted runs click Send and Delete for other reasons.
    Not OPERON_BENCHMARK=on, which would also refuse the abilities some Run room tests switch per task."""
    monkeypatch.setenv("OPERON_TRUST_CATEGORIES", "off")


def pytest_collection_modifyitems(items):
    for item in items:
        if "browser_e2e" in str(item.fspath).replace("\\", "/"):
            item.add_marker(pytest.mark.browser_e2e)


@pytest.fixture(scope="session")
def chromium():
    """Skip cleanly when Playwright's Chromium is not installed (never downloaded here).

    With OPERON_E2E_REQUIRE_BROWSER set (CI) a missing Chromium fails instead of skipping.
    """
    unavailable = pytest.fail if os.environ.get("OPERON_E2E_REQUIRE_BROWSER") else pytest.skip
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            installed = Path(p.chromium.executable_path).exists()
    except Exception as exc:
        unavailable(f"Playwright is unavailable: {exc}")
    if not installed:
        unavailable("Playwright Chromium is not installed (playwright install chromium)")


@pytest.fixture(scope="session")
def _site_server(chromium):
    app = TestSite()
    site = FixtureSite({}, apps=[app]).start()
    try:
        yield site, app
    finally:
        site.stop()


@pytest.fixture
def site(_site_server):
    server, _app = _site_server
    server.reset()
    return server


@pytest.fixture
def app(_site_server, site):
    return _site_server[1]


@pytest.fixture(autouse=True)
def _the_browser_may_open_local_sites(monkeypatch):
    """KAN-356: these tests serve their pages on 127.0.0.1, which the browser refuses by default."""
    monkeypatch.setenv("OPERON_BROWSER_ALLOW_PRIVATE", "true")


@pytest.fixture(autouse=True)
def _save_e2e_evidence(request):
    """Opt-in (KAN-213): copy this test's screenshots and run files when OPERON_E2E_ARTIFACTS_DIR is set.

    Set only in CI. The screenshots are the fixture site, never a real screen.
    """
    # Resolve tmp_path before the test runs so it is still alive at teardown.
    tmp = None
    if os.environ.get(ENV_VAR) and "tmp_path" in request.fixturenames:
        tmp = request.getfixturevalue("tmp_path")
    yield
    if tmp is not None:
        save_run_artifacts(tmp, request.node.nodeid)
