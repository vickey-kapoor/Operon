"""KAN-285: free end-to-end desktop tests on GitHub's ``windows-latest`` runner.

The real agent loop (thin harness) and the real ``DesktopExecutor`` drive the runner's own
interactive desktop: the keyboard types for real. Only the model is a script, so a run costs
nothing. Each task is graded from machine state (the file the typed command wrote), never from what
the agent says. The scripted model and the loop wiring are the Windows Sandbox test's
(``tests/desktop_e2e_windows``); only the machine differs (no sandbox, so no guest agent).

Opt in: ``pytest tests/desktop_e2e_windows_runner -m windows_runner -o addopts=""``. Skips off
Windows. Safety gates stay on; ``OPERON_TEST_SAFE_MODE`` (set by tests/conftest.py, as in the
sandbox test) only skips the display-baseline check and the servo calibration, because the
runner's screen is smaller than the 1280x720 baseline.
"""

from __future__ import annotations

import asyncio
import ctypes
import json
from ctypes import wintypes
from pathlib import Path

import pytest

from operon.models.common import RunStatus
from tests.desktop_e2e_windows.test_windows_sandbox import call, run_script, say

pytestmark = pytest.mark.windows_runner


def click_into_front_window() -> dict:
    """A ``click_at`` turn aimed at the first text line of the window in front, worked out when served.

    The scripted model is fixed ahead of time, but where the console opens is not, so this reads the
    foreground window's rectangle from Windows and converts the point to Gemini's 0-999 grid
    (the inverse of the loop's scaling over the primary screen). The point sits on the console's
    banner text, so the visual servo (which stays on) sees content there.
    """
    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    rect = wintypes.RECT()
    assert user32.GetWindowRect(user32.GetForegroundWindow(), ctypes.byref(rect)), "no foreground window"
    width, height = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
    px = min(max(rect.left + 90, 0), width - 1)
    py = min(max(rect.top + 70, 0), height - 1)  # title bar, then the first line of text
    return call(
        "click_at",
        x=round(px / (width - 1) * 999),
        y=round(py / (height - 1) * 999),
    )


def test_the_runner_desktop_is_really_captured(desktop):
    """The executor captures the runner's actual screen, not a blank frame."""

    async def grab():
        executor = desktop.build_executor()
        try:
            return await executor.capture()
        finally:
            await executor.aclose()

    frame = asyncio.run(grab())
    assert frame.width > 600 and frame.height > 400
    assert Path(frame.artifact_path).stat().st_size > 2_000


def test_a_typed_command_writes_the_file(desktop, tmp_path):
    """launch_app, a click and typing on a real desktop: the console the agent opens must write the file.

    The console is used as in the Windows Sandbox test: ``cmd`` is on every Windows image, takes the
    keyboard focus when it opens and runs what is typed, so the file proves launch, focus and typing.
    The file is read here, from disk: the run's own "done" is not trusted.
    """
    target = tmp_path / "operon-e2e-note.txt"
    script = [
        call("launch_app", app="cmd"),
        call("wait_5_seconds"),
        click_into_front_window,
        call("type", text=f'echo hello from the scripted model> "{target}"', press_enter=True),
        call("wait_5_seconds"),
        say("The task is complete."),
    ]
    status, _steps, client = asyncio.run(
        run_script(desktop, tmp_path, "Write a note with a command and save it", script)
    )
    assert status is RunStatus.SUCCEEDED
    assert client.turns == len(script)
    # The click ran through the real executor and its visual servo: the log says it succeeded.
    steps = [
        json.loads(line)
        for log in (tmp_path / "runs").glob("*/run.jsonl")
        for line in log.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("record_type") not in ("run_start", "run_end")
    ]
    clicks = [s["executed_action"] for s in steps if s["executed_action"]["action"]["action_type"] == "click"]
    assert clicks, "the run log has no click step"
    assert all(c["success"] for c in clicks), [c["detail"] for c in clicks]
    assert not any("visual servo" in c["detail"].lower() for c in clicks)
    # The servo really sampled the target: a run that never measured the spot has no variance.
    variances = [s["visual_variance"] for s in steps if s["executed_action"]["action"]["action_type"] == "click"]
    assert variances and all(isinstance(v, (int, float)) and v > 0 for v in variances), variances
    assert target.exists(), "the typed command did not run in the console the agent opened"
    assert target.read_text(encoding="utf-8", errors="replace").strip() == "hello from the scripted model"


def test_an_app_that_is_not_in_the_catalog_never_starts(desktop, tmp_path):
    """The executor refuses anything outside the catalog, so the run cannot claim a launch."""
    evil = tmp_path / "operon-e2e-evil.txt"
    script = [call("launch_app", app=f'cmd /c echo x > "{evil}"'), call("wait_5_seconds")]
    asyncio.run(run_script(desktop, tmp_path, "Open an app", script))
    assert not evil.exists()
    launches = [
        json.loads(line)["executed_action"]
        for log in (tmp_path / "runs").glob("*/run.jsonl")
        for line in log.read_text(encoding="utf-8").splitlines()
        if line.strip()
        and json.loads(line).get("record_type") not in ("run_start", "run_end")
        and json.loads(line)["executed_action"]["action"]["action_type"] == "launch_app"
    ]
    assert launches, "the run log has no launch step"
    assert not any(x["success"] for x in launches), "the refused launch was logged as a success"
