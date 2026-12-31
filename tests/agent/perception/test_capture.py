"""Tests for ScreenCaptureService artifact placement."""

import errno
import shutil
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from operon.agent.perception import capture as capture_module
from operon.agent.perception.capture import ScreenCaptureService
from operon.models.capture import CaptureFrame
from operon.models.common import RunStatus
from operon.models.state import AgentState


def _executor(tmp_path: Path) -> SimpleNamespace:
    raw = tmp_path / "raw.png"
    raw.write_bytes(b"png")
    return SimpleNamespace(
        capture=AsyncMock(return_value=CaptureFrame(artifact_path=str(raw), width=10, height=10))
    )


@pytest.mark.asyncio
async def test_capture_defaults_to_run_store_root(tmp_path: Path, monkeypatch) -> None:
    # before.png must land in the same step dir as the run store's after.png,
    # otherwise the verifier and progress tracker silently compare nothing.
    runs_root = tmp_path / "runs-root"
    monkeypatch.setenv("OPERON_RUNS_ROOT", str(runs_root))
    service = ScreenCaptureService(executor=_executor(tmp_path))
    state = AgentState(run_id="run-1", intent="x", status=RunStatus.RUNNING, step_count=1)

    frame = await service.capture(state)

    expected = runs_root / "run-1" / "step_2" / "before.png"
    assert Path(frame.artifact_path) == expected
    assert expected.exists()


@pytest.mark.asyncio
async def test_capture_honors_explicit_root(tmp_path: Path) -> None:
    service = ScreenCaptureService(executor=_executor(tmp_path), root_dir=tmp_path / "custom")
    state = AgentState(run_id="run-1", intent="x", status=RunStatus.RUNNING, step_count=1)

    frame = await service.capture(state)

    assert Path(frame.artifact_path) == tmp_path / "custom" / "run-1" / "step_2" / "before.png"


@pytest.mark.asyncio
async def test_a_screenshot_move_that_fails_once_is_tried_again(tmp_path: Path, monkeypatch) -> None:
    """KAN-488: a file locked for a moment does not end the run."""
    real_move = shutil.move
    calls: list[Path] = []

    def move(source, target):
        calls.append(Path(target))
        if len(calls) == 1:
            raise PermissionError(errno.EACCES, "file is in use")
        return real_move(source, target)

    monkeypatch.setattr(capture_module.shutil, "move", move)
    service = ScreenCaptureService(executor=_executor(tmp_path), root_dir=tmp_path / "runs")
    state = AgentState(run_id="run-1", intent="x", status=RunStatus.RUNNING, step_count=1)

    frame = await service.capture(state)

    assert len(calls) == 2
    assert Path(frame.artifact_path).read_bytes() == b"png"
    service.executor.capture.assert_awaited_once()  # the same picture is moved, not a new one taken


@pytest.mark.asyncio
async def test_a_screenshot_move_that_keeps_failing_names_the_cause(tmp_path: Path, monkeypatch) -> None:
    """KAN-488: the step cannot go on without its screenshot, so the run fails and says why."""
    calls: list[Path] = []

    def move(source, target):
        calls.append(Path(target))
        Path(target).write_bytes(b"half")  # a disk that fills up part-way
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(capture_module.shutil, "move", move)
    monkeypatch.setattr(capture_module, "_MOVE_WAITS_S", (0, 0))
    service = ScreenCaptureService(executor=_executor(tmp_path), root_dir=tmp_path / "runs")
    state = AgentState(run_id="run-1", intent="x", status=RunStatus.RUNNING, step_count=1)

    with pytest.raises(OSError, match="screenshot of step 2 could not be moved.*No space left on device"):
        await service.capture(state)

    assert len(calls) == 3
    assert not calls[0].exists()  # no half-written picture for a view to show


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows refuses to move a file another program has open")
@pytest.mark.asyncio
async def test_a_screenshot_another_program_has_open_is_moved_once_it_is_free(tmp_path: Path) -> None:
    """KAN-488: the real lock, held for a moment by an open handle."""
    service = ScreenCaptureService(executor=_executor(tmp_path), root_dir=tmp_path / "runs")
    state = AgentState(run_id="run-1", intent="x", status=RunStatus.RUNNING, step_count=1)
    reader = (tmp_path / "raw.png").open("rb")
    release = threading.Timer(0.1, reader.close)
    release.start()
    try:
        frame = await service.capture(state)
    finally:
        release.join()

    assert Path(frame.artifact_path).read_bytes() == b"png"
    assert not (tmp_path / "raw.png").exists()
