"""KAN-548: a native upload on the real desktop of GitHub's ``windows-latest`` runner.

A real visible Chromium opens its own file window, and a decoy from another program sits on the same
desktop with a file-window title and a focused text field. The path must reach the page and never the
decoy. Graded from the page and from the file the decoy writes, not from what the executor says.
"""

from __future__ import annotations

import asyncio
import ctypes
import json
import subprocess
import sys
import textwrap
import time
from ctypes import wintypes
from pathlib import Path

import pytest

from operon.models.common import FailureCategory
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction
from tests.desktop_e2e.helpers import WHEN_SHOWN_SOURCE

pytestmark = pytest.mark.windows_runner

RUN_ID = "kan548-native-upload"
DECOY_SOURCE = WHEN_SHOWN_SOURCE + textwrap.dedent(
    '''
    import os
    import sys
    import tkinter as tk

    out = sys.argv[1]
    root = tk.Tk()
    root.title("Open file")
    root.geometry("360x80+700+40")
    text = tk.StringVar()


    def write(*_args):
        with open(os.path.join(out, "decoy.txt"), "w", encoding="utf-8") as handle:
            handle.write(text.get())


    text.trace_add("write", write)
    entry = tk.Entry(root, textvariable=text, width=50)
    entry.pack(padx=10, pady=20)
    write()


    def ready():
        root.lift()
        entry.focus_force()
        open(os.path.join(out, "ready"), "w").close()


    def entry_centre():
        root.lift()  # on each look until it is on top
        return [(root, entry.winfo_rootx() + entry.winfo_width() // 2, entry.winfo_rooty() + entry.winfo_height() // 2)]


    when_shown(root, ready, spots=entry_centre)
    root.mainloop()
    '''
)
PAGE = """
<style>body { margin: 0 } input { display: block; width: 500px; height: 120px; font-size: 32px }</style>
<input type="file" id="file">
<div id="chosen" style="margin-top: 200px"></div>
<script>
  document.getElementById("file").addEventListener("change", (event) => {
    document.getElementById("chosen").textContent = event.target.files[0].name;
  });
</script>
"""


@pytest.fixture
def decoy(desktop, tmp_path):
    out = tmp_path / "decoy"
    out.mkdir()
    process = subprocess.Popen([sys.executable, "-c", DECOY_SOURCE, str(out)])  # our own source
    try:
        deadline = time.monotonic() + 60
        while not (out / "ready").exists():
            assert time.monotonic() < deadline and process.poll() is None, "the decoy window did not open"
            time.sleep(0.25)
        yield out / "decoy.txt"
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()


def _visible_windows() -> str:
    """Class, title and process of every visible window, for a failure message."""
    user32 = ctypes.windll.user32
    seen: list[str] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def collect(hwnd, _lparam):
        if user32.IsWindowVisible(hwnd):
            seen.append(_describe(hwnd))
        return True

    user32.EnumWindows(collect, 0)
    return "\n".join(seen)


def _describe(hwnd: int) -> str:
    user32 = ctypes.windll.user32
    handle = wintypes.HWND(hwnd)
    class_name = ctypes.create_unicode_buffer(256)
    title = ctypes.create_unicode_buffer(256)
    pid = wintypes.DWORD(0)
    user32.GetClassNameW(handle, class_name, 256)
    user32.GetWindowTextW(handle, title, 256)
    user32.GetWindowThreadProcessId(handle, ctypes.byref(pid))
    return f"class={class_name.value!r} title={title.value!r} pid={pid.value}"


def _upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: Path, *, on_control: bool
) -> tuple[ExecutedAction, str, str]:
    """Run upload_file_native on the page; returns the result, the page's file name and what was seen."""
    from operon.executor import os_picker_macro
    from operon.executor.browser_native import NativeBrowserExecutor

    monkeypatch.setenv("OPERON_TEST_SAFE_MODE", "false")  # test-safe mode hides every browser
    pickers: list[str] = []
    find = os_picker_macro._find_picker_window

    def recording_find(browser_pid: int) -> int | None:
        hwnd = find(browser_pid)
        if hwnd is not None and not pickers:
            pickers.append(f"the picker: {_describe(hwnd)} (browser pid {browser_pid})")
            print(pickers[0])
        return hwnd

    monkeypatch.setattr(os_picker_macro, "_find_picker_window", recording_find)

    async def go() -> tuple[ExecutedAction, str, str]:
        executor = NativeBrowserExecutor(artifact_dir=tmp_path / "shots", headless=False, record_video=False)
        try:
            executor.configure_run(RUN_ID, headless=False, mode="batch")
            executor.set_current_run_id(RUN_ID)
            page = await executor._current_page()
            await page.set_content(PAGE)
            box = await page.locator("#file").bounding_box()
            assert box is not None
            x = round(box["x"] + box["width"] / 2)
            y = round(box["y"] + box["height"] / 2)
            if not on_control:
                y = round(box["y"] + box["height"] + 120)  # an empty part of the page
            result = await executor.execute(
                AgentAction(action_type=ActionType.UPLOAD_FILE_NATIVE, x=x, y=y, text=str(path))
            )
            seen = "\n".join([*pickers, _visible_windows()])
            chosen = ""
            deadline = time.monotonic() + 10
            while result.success and not chosen and time.monotonic() < deadline:
                chosen = await page.locator("#chosen").inner_text()
                await asyncio.sleep(0.1)
            return result, chosen, seen
        finally:
            await executor.aclose()

    return asyncio.run(go())


def test_the_path_goes_into_the_browsers_own_file_window(decoy, tmp_path, monkeypatch):
    target = tmp_path / "operon-kan548-upload.txt"
    target.write_text("upload me", encoding="utf-8")

    result, chosen, seen = _upload(tmp_path, monkeypatch, target, on_control=True)

    report = f"{json.dumps(result.detail)}\nwindows seen:\n{seen}"
    assert result.success, report
    assert chosen == target.name, f"the page reports {chosen!r}. {report}"
    assert decoy.read_text(encoding="utf-8") == "", report


def test_with_no_file_window_of_its_own_nothing_is_typed(decoy, tmp_path, monkeypatch):
    target = tmp_path / "operon-kan548-upload.txt"
    target.write_text("upload me", encoding="utf-8")

    result, _, seen = _upload(tmp_path, monkeypatch, target, on_control=False)

    report = f"{json.dumps(result.detail)}\nwindows seen:\n{seen}"
    assert not result.success, report
    assert result.failure_category is FailureCategory.PICKER_NOT_DETECTED, report
    assert decoy.read_text(encoding="utf-8") == "", report
