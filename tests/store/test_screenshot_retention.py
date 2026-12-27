"""KAN-552: screenshots and recordings expire before the text logs, and a crash's private screens are deleted."""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from uuid import uuid4

import pytest

from operon.api import server
from operon.core.settings import get_settings
from operon.store import cleanup, owner

_OLD = time.time() - 10 * 86400


def _file(path: Path, *, old: bool = True, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if old:
        os.utime(path, (_OLD, _OLD))
    return path


def _run(root: Path, status: str, *, old: bool = True) -> Path:
    run_dir = root / str(uuid4())
    _file(run_dir / "state.json", old=old, text=json.dumps({"status": status}))
    return run_dir


def _sweep(tmp_path: Path, days: int = 7) -> int:
    return cleanup.cleanup_screenshots(tmp_path / "runs", tmp_path / "browser", tmp_path / "desktop", days)


def test_old_screenshots_and_recordings_go_and_text_stays(tmp_path: Path) -> None:
    run_dir = _run(tmp_path / "runs", "succeeded")
    session = tmp_path / "browser" / run_dir.name / "session_video" / "session.webm"
    gone = [
        _file(run_dir / "step_1" / "before.png"),
        _file(run_dir / "run_recording.mp4"),
        _file(session),
        _file(tmp_path / "desktop" / "desktop_0123abcd.png"),
        _file(tmp_path / "desktop" / "region_0123abcd.png"),
        _file(tmp_path / "browser" / "browser_0123abcd.png"),
    ]
    stays = [
        _file(run_dir / "run.jsonl"),
        _file(run_dir / "step_1" / "policy_raw.txt"),
        _file(run_dir / "step_2" / "before.png", old=False),
        _file(run_dir / "files" / "photo.png"),
        _file(tmp_path / "runs" / "memory" / "picture.png"),
        _file(tmp_path / "desktop" / "holiday.png"),
    ]

    assert _sweep(tmp_path) == len(gone)
    assert not any(path.exists() for path in gone)
    assert all(path.exists() for path in stays)


def test_minus_one_keeps_every_ordinary_screenshot(tmp_path: Path) -> None:
    run_dir = _run(tmp_path / "runs", "succeeded")
    shot = _file(run_dir / "step_1" / "before.png")

    assert _sweep(tmp_path, -1) == 0
    assert shot.exists()


def test_a_crashed_runs_private_screens_go_and_a_live_runs_stay(tmp_path: Path, monkeypatch) -> None:
    dead = _run(tmp_path / "runs", "running", old=False)
    live = _run(tmp_path / "runs", "waiting_for_user", old=False)
    paused = _run(tmp_path / "runs", "waiting_for_user", old=False)
    shots = {}
    for run_dir in (dead, live, paused):
        _file(run_dir / "step_1" / "private_screen", old=False)
        shots[run_dir] = _file(run_dir / "step_1" / "after.png", old=False)
    owner.claim(live)
    _file(dead / "owner.json", text=json.dumps({"pid": -1}))

    _sweep(tmp_path)

    assert not shots[dead].exists()
    assert shots[live].exists() and shots[paused].exists()


def test_a_link_out_of_a_run_is_not_followed(tmp_path: Path) -> None:
    run_dir = _run(tmp_path / "runs", "succeeded")
    outside = _file(tmp_path / "elsewhere" / "keep.png")
    try:
        (run_dir / "step_1").symlink_to(outside.parent, target_is_directory=True)
    except OSError:
        pytest.skip("this account cannot create symlinks")
    _file(run_dir / "step_2" / "private_screen")

    _sweep(tmp_path)

    assert outside.exists()


def test_the_daily_sweep_keeps_unfinished_run_folders(tmp_path: Path) -> None:
    paused = _run(tmp_path, "waiting_for_user")
    done = _run(tmp_path, "succeeded")
    os.utime(paused / "state.json", (_OLD - 30 * 86400,) * 2)
    os.utime(done / "state.json", (_OLD - 30 * 86400,) * 2)

    cleanup.cleanup_old_runs(root_dir=tmp_path, keep_days=14, delete=True, ended_only=True)

    assert paused.exists() and not done.exists()


@pytest.mark.asyncio
async def test_the_server_sweeps_again_while_it_runs(monkeypatch) -> None:
    calls: list[bool] = []
    twice = asyncio.Event()
    loop = asyncio.get_running_loop()

    def sweep(_settings, *, ended_only: bool = False) -> None:
        calls.append(ended_only)
        if len(calls) == 2:
            loop.call_soon_threadsafe(twice.set)

    monkeypatch.setattr(cleanup, "retention_sweep", sweep)
    monkeypatch.setattr(server, "_SWEEP_EVERY_S", 0.01)
    task = asyncio.create_task(server._sweep_daily(get_settings()))
    await asyncio.wait_for(twice.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert calls[:2] == [True, True]


def test_the_age_setting(monkeypatch) -> None:
    assert get_settings().screenshots_retain_days == 7
    monkeypatch.setenv("OPERON_SCREENSHOTS_RETAIN_DAYS", "-1")
    assert get_settings().screenshots_retain_days == -1
