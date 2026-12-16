"""Stop on Windows kills a running shell and its child, and the shell sees only the allowlist.

Collected with the rest of ``tests/`` (no live-server or desktop marker). Both tests
run on the Windows CI job and are skipped everywhere else.
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
import time
from pathlib import Path

import pytest

from operon.agent.tools.runner import ToolRunner
from operon.executor.tools import ToolExecutor

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="checks Stop on Windows")

# PROCESS_QUERY_LIMITED_INFORMATION. os.kill(pid, 0) is TerminateProcess on Windows,
# so a liveness check has to query the exit code instead.
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_STILL_ACTIVE = 259


class _NoClose:
    """A wrapped executor that has no aclose_run of its own."""


def _process_gone(pid: int) -> bool:
    """True when ``pid`` is not still running.

    Gone when the process cannot be opened, or its exit code is not STILL_ACTIVE (259).
    """
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return True
    try:
        code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return True
        return code.value != _STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


def _powershell_single_quoted(path: Path) -> str:
    """A PowerShell literal path. A single quote in the path is doubled."""
    return "'" + str(path).replace("'", "''") + "'"


def _child_command(pid_file: Path) -> str:
    """Start a real child (not a detached Start-Process) and record its pid, then sleep."""
    quoted = _powershell_single_quoted(pid_file)
    return (
        "$info = New-Object System.Diagnostics.ProcessStartInfo; "
        + r'$info.FileName = "$env:SystemRoot\System32\ping.exe"; '
        + "$info.Arguments = '-n 90 127.0.0.1'; "
        + "$info.UseShellExecute = $false; "
        + "$info.CreateNoWindow = $true; "
        + "$child = [System.Diagnostics.Process]::Start($info); "
        + f"Set-Content -LiteralPath {quoted} -Value $child.Id; "
        + "Start-Sleep 90"
    )


def _read_pid(path: Path) -> int | None:
    """The integer in ``path``, or None while it is missing, incomplete or still locked by its writer.

    Windows PowerShell's Set-Content writes UTF-16 with a byte-order mark.
    """
    if not path.is_file():
        return None
    try:
        data = path.read_bytes()
    except PermissionError:
        # Windows refuses the read while PowerShell still holds the file open for writing (CI run 49704387546).
        return None
    if not data:
        return None
    encodings = ["utf-8-sig"]
    if data.startswith((b"\xff\xfe", b"\xfe\xff")) or b"\x00" in data:
        encodings.insert(0, "utf-16")
    for encoding in encodings:
        try:
            text = data.decode(encoding).strip()
        except UnicodeError:
            continue
        if text.isdigit():
            return int(text)
    return None


async def _wait_for_pid(path: Path, task: asyncio.Task[object]) -> int:
    # Bound for process start. A cold Windows CI runner is slow to launch
    # PowerShell. The kill itself is still checked separately, by the 15 second
    # assert after the pid exists.
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        pid = _read_pid(path)
        if pid is not None:
            return pid
        if task.done():
            result = task.result()
            output = getattr(result, "output", result)
            raise AssertionError(f"the command ended before writing a pid: {output}")
        await asyncio.sleep(0.05)
    raise AssertionError("the command did not write a pid")


def _taskkill(pid: int) -> None:
    subprocess.run(
        ["taskkill", "/F", "/T", "/PID", str(pid)],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


async def test_aclose_run_kills_the_shell_and_its_child(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop kills the running command and the child it started, not only the await."""
    home = tmp_path / "home"
    home.mkdir()
    # The runner's working directory is Path.home().
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("HOME", str(home))
    pid_file = tmp_path / "child.pid"
    executor = ToolExecutor(_NoClose(), ("run_shell",))
    task = asyncio.create_task(
        executor.runner.run(
            "run_shell",
            {"command": _child_command(pid_file), "timeout_seconds": 120},
            run_id="r1",
        )
    )
    child: int | None = None
    try:
        child = await _wait_for_pid(pid_file, task)
        started = time.monotonic()

        async def _stop() -> object:
            await executor.aclose_run("r1")
            return await task

        result = await asyncio.wait_for(_stop(), 20)
        assert time.monotonic() - started < 15
        assert not result.ok and "was stopped" in result.output
        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline and not _process_gone(child):
            await asyncio.sleep(0.05)
        assert _process_gone(child)
    finally:
        if not task.done():
            task.cancel()
            try:
                await task
            except BaseException:
                pass
        leaked = child if child is not None else _read_pid(pid_file)
        if leaked is not None and not _process_gone(leaked):
            _taskkill(leaked)


async def test_run_shell_hides_an_oddly_named_key_and_keeps_path_and_systemroot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real PowerShell command prints PATH and SystemRoot, and not GH_PAT."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("HOME", str(home))
    odd = "odd-pat"
    monkeypatch.setenv("GH_PAT", odd)
    result = await ToolRunner(("run_shell",)).run(
        "run_shell",
        {
            "command": (
                'Write-Output ("PAT=" + $env:GH_PAT); '
                'Write-Output ("PATH=" + $env:PATH); '
                'Write-Output ("SystemRoot=" + $env:SystemRoot)'
            )
        },
    )
    assert result.ok, result.output
    # A UTF-8 BOM can sit on the first stdout line (\ufeffPAT=). Match the text.
    assert "PAT=" in result.output
    assert odd not in result.output
    lines = [line.removeprefix("\ufeff") for line in result.output.splitlines()]
    path = next(line for line in lines if line.startswith("PATH="))
    root = next(line for line in lines if line.startswith("SystemRoot="))
    assert path.removeprefix("PATH=")
    assert root.removeprefix("SystemRoot=")
