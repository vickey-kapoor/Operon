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
from operon.api.run_export import effective_secret_steps
from operon.api.runtime import loops
from operon.core import secret_text
from operon.core.settings import get_settings
from operon.models.common import RunStatus
from operon.store import cleanup, owner
from operon.store.private_screens import (
    delete_private_screens,
    screenshot_is_secret,
    step_of,
)
from operon.store.run_store import FileBackedRunStore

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


@pytest.mark.parametrize("days", [7, -1], ids=["age", "private"])
def test_only_what_operon_writes_in_a_run_folder_is_deleted(tmp_path: Path, days: int) -> None:
    run_dir = _run(tmp_path / "runs", "succeeded")
    _file(run_dir / "step_1" / "private_screen")
    gone = [_file(run_dir / "run_recording.mp4"), _file(run_dir / "step_1" / "batch" / "before.png")]
    stays = [_file(run_dir / "shell_out" / "song.mp3"), _file(run_dir / "shell_out" / "step_1" / "chart.png")]

    _sweep(tmp_path, days)

    assert not any(path.exists() for path in gone)
    assert all(path.exists() for path in stays)


def test_minus_one_keeps_every_ordinary_screenshot(tmp_path: Path) -> None:
    run_dir = _run(tmp_path / "runs", "succeeded")
    shot = _file(run_dir / "step_1" / "before.png")

    assert _sweep(tmp_path, -1) == 0
    assert shot.exists()


def _private_run(root: Path, status: str, **state) -> tuple[Path, Path]:
    run_dir = root / str(uuid4())
    _file(run_dir / "state.json", text=json.dumps({"status": status, **state}))
    _file(run_dir / "step_1" / "private_screen", old=False)
    return run_dir, _file(run_dir / "step_1" / "after.png", old=False)


@pytest.mark.parametrize("checkpoints", ["off", "on"])
def test_only_a_run_that_nothing_resumes_loses_its_private_screens(tmp_path: Path, monkeypatch, checkpoints) -> None:
    monkeypatch.setenv("OPERON_CHECKPOINTS", checkpoints)
    runs = tmp_path / "runs"
    ended = _private_run(runs, "failed")[1]
    crashed_dir, crashed = _private_run(runs, "running")
    paused = _private_run(runs, "waiting_for_user")[1]
    interrupted_dir, interrupted = _private_run(runs, "waiting_for_user", stop_reason="interrupted")
    live_dir, live = _private_run(runs, "running")
    owner.claim(live_dir)
    for run_dir in (crashed_dir, interrupted_dir):
        _file(run_dir / "owner.json", text=json.dumps({"pid": -1}))

    _sweep(tmp_path)

    assert not ended.exists()
    # With checkpoints on, a crashed run is flagged interrupted and can be resumed.
    assert crashed.exists() is (checkpoints == "on")
    assert paused.exists() and interrupted.exists() and live.exists()


@pytest.mark.parametrize("checkpoints", ["off", "on"])
def test_a_crash_with_no_owner_file_is_judged_only_at_startup(tmp_path: Path, monkeypatch, checkpoints) -> None:
    monkeypatch.setenv("OPERON_CHECKPOINTS", checkpoints)
    shot = _private_run(tmp_path / "runs", "running")[1]

    cleanup.cleanup_screenshots(tmp_path / "runs", tmp_path / "browser", tmp_path / "desktop", 7, startup=False)
    assert shot.exists()

    _sweep(tmp_path)
    # With checkpoints on (the default since KAN-558), a crashed run can be resumed, so its screens stay.
    assert shot.exists() is (checkpoints == "on")


@pytest.mark.parametrize(
    ("decision", "deleted"),
    [
        ({"withheld": secret_text.WITHHELD}, False),
        ({"action": {"action_type": "type", "text": "{{secret:pw}}"}}, True),
    ],
    ids=["withheld", "placeholder"],
)
def test_only_a_readable_decision_is_enough_to_delete(tmp_path: Path, decision: dict, deleted: bool) -> None:
    run_dir = _run(tmp_path / "runs", "failed", old=False)
    _file(run_dir / "step_1" / "model_parsed.json", old=False, text=json.dumps(decision))
    shot = _file(run_dir / "step_1" / "before.png", old=False)

    assert effective_secret_steps(run_dir) == {1}  # hidden either way
    _sweep(tmp_path)

    assert shot.exists() is not deleted


@pytest.mark.parametrize(
    "mark",
    [("private_screen", ""), ("model_parsed.json", json.dumps({"action": {"action_type": "type", "text": "{{secret:pw}}"}}))],
    ids=["private", "secret"],
)
def test_the_smart_capture_pictures_of_a_private_step_and_the_next_are_hidden_and_deleted(
    tmp_path: Path, mark: tuple[str, str]
) -> None:
    """KAN-571: the frames and close-up are not after-screens, so they follow ``before.png``."""
    run_dir = _run(tmp_path / "runs", "succeeded", old=False)
    _file(run_dir / "step_2" / mark[0], old=False, text=mark[1])
    rows = [{"step_index": step, "executed_action": {}} for step in (1, 2, 3, 4)]  # every step was logged
    _file(run_dir / "run.jsonl", old=False, text="".join(json.dumps(row) + "\n" for row in rows))
    names = ("smart_frame_1.jpg", "smart_frame_4.jpg", "smart_closeup.png")
    shots = {step: [_file(run_dir / f"step_{step}" / name, old=False) for name in names] for step in (1, 2, 3, 4)}

    secret = effective_secret_steps(run_dir)
    hidden = {step for step, paths in shots.items() for path in paths
              if screenshot_is_secret(*step_of(path.relative_to(run_dir)), secret)}
    assert hidden == {2, 3}
    delete_private_screens(run_dir, tmp_path / "browser", tmp_path / "desktop")

    assert [step for step, paths in shots.items() if not any(p.exists() for p in paths)] == [2, 3]
    assert all(path.exists() for step in (1, 4) for path in shots[step])


@pytest.mark.parametrize("name", ["remote_0123abcd.png", "osworld_0123abcd.png", "osworld_after_0123abcd.png"])
def test_every_frame_name_expires_also_under_a_linked_root(tmp_path: Path, name: str) -> None:
    frame = _file(tmp_path / "real" / name)
    try:
        (tmp_path / "desktop").symlink_to(tmp_path / "real", target_is_directory=True)
    except OSError:
        pytest.skip("this account cannot create symlinks")

    assert _sweep(tmp_path) == 1
    assert not frame.exists()


def test_noted_batch_frames_of_a_private_step_are_deleted(tmp_path: Path) -> None:
    run_dir = _run(tmp_path / "runs", "succeeded", old=False)
    desktop = tmp_path / "desktop"
    stray = _file(desktop / "desktop_0123abcd.png", old=False)
    ordinary = _file(desktop / "desktop_0123abce.png", old=False)
    outside = _file(tmp_path / "elsewhere" / "desktop_0123abcf.png", old=False)
    other = _file(desktop / "holiday.png", old=False)
    with secret_text.step_folder_scope(str(run_dir / "step_1")):
        secret_text.mark_private_step()
        for path in (stray, outside, other):
            secret_text.note_step_frame(str(path))
    with secret_text.step_folder_scope(str(run_dir / "step_2")):
        secret_text.note_step_frame(str(ordinary))

    delete_private_screens(run_dir, tmp_path / "browser", desktop)

    assert not stray.exists()
    assert ordinary.exists() and outside.exists() and other.exists()


@pytest.mark.asyncio
async def test_stopping_a_saved_run_deletes_its_private_screens(tmp_path: Path) -> None:
    store = FileBackedRunStore(tmp_path)
    record = store.create_run("Fill in the form")
    record.status = RunStatus.RUNNING
    run_dir = tmp_path / record.run_id
    _file(run_dir / "step_1" / "private_screen", old=False)
    shot = _file(run_dir / "step_1" / "after.png", old=False)

    await loops.stop_saved_run(store, record)

    assert not shot.exists()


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
