"""Free end-to-end check for KAN-406 and KAN-573: with the browser profile on, a sign-in in one run is
still there in the next, on real headless Chromium, in batch mode and in observable mode (how the chat
page and app window run). With the profile off the next run is signed out.

Each run is its own executor, so its Chromium is closed and started again: what carries over is only
what the profile folder kept on disk. Run: ``pytest tests/browser_e2e/test_browser_profile.py -m browser_e2e -o addopts=""``.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from operon.models.common import RunStatus

from .harness import call, run_script, say
from .site import grid_point, grid_xy

DONE = say("The task is complete.")
BLANK = grid_xy(500, 650)  # nothing is there to click


def _run(tmp_path, site, script, path, mode="batch"):
    return asyncio.run(
        run_script(tmp_path, "Check who is signed in", script, start_url=site.url(path), mode=mode)
    )


@pytest.fixture()
def profile_env(monkeypatch, tmp_path):
    monkeypatch.setenv("OPERON_RUNTIME_ROOT", str(tmp_path / "runtime"))


@pytest.mark.parametrize("mode", ["batch", "observable"])
def test_a_sign_in_survives_into_the_next_run_with_the_profile_on(tmp_path, site, app, monkeypatch, profile_env, mode):
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "on")
    first = _run(tmp_path / "one", site, [call("click_at", **grid_point("signin_btn")), DONE], "/t/signin", mode)
    assert first.status is RunStatus.SUCCEEDED
    assert app.state()["whoami"] == ["signed in"]  # the sign-in itself, seen on the page it led to

    second = _run(tmp_path / "two", site, [call("click_at", **BLANK), DONE], "/t/whoami", mode)
    assert second.status is RunStatus.SUCCEEDED
    assert app.state()["whoami"] == ["signed in", "signed in"]  # no sign-in in this run
    assert (tmp_path / "runtime" / "browser-profile").is_dir()


def test_the_next_run_is_signed_out_with_the_profile_off(tmp_path, site, app, monkeypatch, profile_env):
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "off")
    first = _run(tmp_path / "one", site, [call("click_at", **grid_point("signin_btn")), DONE], "/t/signin")
    assert first.status is RunStatus.SUCCEEDED
    second = _run(tmp_path / "two", site, [call("click_at", **BLANK), DONE], "/t/whoami")
    assert second.status is RunStatus.SUCCEEDED
    assert app.state()["whoami"] == ["signed in", "signed out"]
    assert not (tmp_path / "runtime" / "browser-profile").exists()


async def _live_run(executor, run_id, url) -> tuple[bool, bool]:
    """Start an observable run on ``url``; return (the live view shows its page, a frame arrived)."""
    from operon.browser.manager import get_active_manager

    executor.configure_run(run_id, mode="observable")
    session = await executor._ensure_session(run_id)
    await session.page.goto(url)
    manager = get_active_manager()
    assert manager is not None and manager.is_connected
    for _ in range(100):
        if manager.latest_frame is not None:
            break
        await asyncio.sleep(0.1)
    # The manager has its own connection, so match its page by address: only this run's browser is there.
    shown = manager._page.url == url
    return shown, manager.latest_frame is not None


def test_the_live_view_follows_each_new_chromium_on_the_same_port(tmp_path, site, monkeypatch, profile_env):
    """Shared browser (the profile held elsewhere), then the profile's own, then another: all on 9222."""
    from operon.browser.profile import ProfileLock
    from operon.executor.browser_native import NativeBrowserExecutor

    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "on")

    async def scenario():
        executor = NativeBrowserExecutor(artifact_dir=tmp_path / "art", headless=True, record_video=False)
        seen = []
        try:
            holder = ProfileLock()
            assert holder.try_acquire()
            try:
                seen.append(await _live_run(executor, "shared", site.url("/t/signin")))
                assert executor._obs_browser is not None
            finally:
                holder.release()
            await executor.aclose_run("shared")
            for run_id, path in (("first", "/t/whoami"), ("second", "/t/signin")):
                seen.append(await _live_run(executor, run_id, site.url(path)))
                assert executor._obs_browser is None
                await executor.aclose_run(run_id)
        finally:
            await executor.aclose()
        return seen

    assert asyncio.run(scenario()) == [(True, True)] * 3


# KAN-603: one turn of the live Run room tasks with each model's profile, against the local stand-in. Here and not in a
# file of its own, because its `operon serve` runs observable and so takes the fixed port 9222.
@pytest.mark.parametrize("model", ["gemini", "claude", "gpt"])
def test_a_live_run_room_turn_runs_with_each_model_profile(tmp_path: Path, monkeypatch, model: str) -> None:
    from evals import run_room_live

    for name in run_room_live.KEY_OF.values():
        monkeypatch.setenv(name, run_room_live.STAND_IN)
    row = run_room_live.run_turn(tmp_path, "medium-1", model, 0.5, stub=True)
    assert (row["page"], row["model_verdict"]) == ("pass", "solved"), row
    assert row["cost_usd"] > 0 and not row["uncounted"]
    [state] = (run_room_live.turn_folder(tmp_path, "medium-1", model) / "runs").glob("*/state.json")
    saved = json.loads(state.read_text(encoding="utf-8"))
    assert saved["max_steps"] == 15
    assert saved["max_cost_usd"] == run_room_live.TASK_CAP_USD
