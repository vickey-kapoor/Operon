"""Free end-to-end check for KAN-406: with OPERON_BROWSER_PROFILE on, a sign-in in one run is still
there in the next, on real headless Chromium. With the flag off the next run is signed out.

Each run is its own executor, so its Chromium is closed and started again: what carries over is only
what the profile folder kept on disk. Run: ``pytest tests/browser_e2e/test_browser_profile.py -m browser_e2e -o addopts=""``.
"""

from __future__ import annotations

import asyncio

import pytest

from operon.models.common import RunStatus

from .harness import call, run_script, say
from .site import grid_point, grid_xy

DONE = say("The task is complete.")
BLANK = grid_xy(500, 650)  # nothing is there to click


def _run(tmp_path, site, script, path):
    return asyncio.run(run_script(tmp_path, "Check who is signed in", script, start_url=site.url(path)))


@pytest.fixture()
def profile_env(monkeypatch, tmp_path):
    monkeypatch.setenv("OPERON_RUNTIME_ROOT", str(tmp_path / "runtime"))


def test_a_sign_in_survives_into_the_next_run_with_the_profile_on(tmp_path, site, app, monkeypatch, profile_env):
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "on")
    first = _run(tmp_path / "one", site, [call("click_at", **grid_point("signin_btn")), DONE], "/t/signin")
    assert first.status is RunStatus.SUCCEEDED
    assert app.state()["whoami"] == ["signed in"]  # the sign-in itself, seen on the page it led to

    second = _run(tmp_path / "two", site, [call("click_at", **BLANK), DONE], "/t/whoami")
    assert second.status is RunStatus.SUCCEEDED
    assert app.state()["whoami"] == ["signed in", "signed in"]  # no sign-in in this run
    assert (tmp_path / "runtime" / "browser-profile").is_dir()


def test_the_next_run_is_signed_out_with_the_profile_off(tmp_path, site, app, monkeypatch, profile_env):
    monkeypatch.delenv("OPERON_BROWSER_PROFILE", raising=False)
    first = _run(tmp_path / "one", site, [call("click_at", **grid_point("signin_btn")), DONE], "/t/signin")
    assert first.status is RunStatus.SUCCEEDED
    second = _run(tmp_path / "two", site, [call("click_at", **BLANK), DONE], "/t/whoami")
    assert second.status is RunStatus.SUCCEEDED
    assert app.state()["whoami"] == ["signed in", "signed out"]
    assert not (tmp_path / "runtime" / "browser-profile").exists()
