"""The Run room tasks report (KAN-603): one page from the two systems' results, never "passed" without data."""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tests import run_room_report as report

SCRIPT = Path(report.__file__)


def _save(root: Path, system: str, task: str, width: int, status: str, reason: str = "") -> Path:
    folder = root / f"run-room-results-{system}" / system / f"{task}-{width}"
    folder.mkdir(parents=True)
    row = {"system": system, "task": task, "width": width, "status": status, "reason": reason}
    (folder / report.RESULT).write_text(json.dumps(row), encoding="utf-8")
    return folder


def _merged(tmp_path: Path) -> str:
    out = tmp_path / "out" / "report.html"
    done = subprocess.run([sys.executable, "-I", str(SCRIPT), str(tmp_path / "in"), str(out)],
                          capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    return out.read_text(encoding="utf-8")


def _cells(html: str, task: str) -> list[str]:
    """The two systems' cells of one task's wide row."""
    row = html.split(f"<th>{report.TASKS[task][1]}</th>", 1)[1].split("</tr>", 1)[0]
    return row.split("<td ")[1:]


def test_no_data_says_no_result_everywhere_and_never_passed(tmp_path: Path) -> None:
    (tmp_path / "in").mkdir()
    html = _merged(tmp_path)
    rows = len(report.TASKS) + len(report.ALSO_ON_A_PHONE)
    assert html.count(">no result</p>") == rows * len(report.SYSTEMS)
    assert "passed" not in html


def test_each_result_lands_under_its_system_and_the_rest_says_no_result(tmp_path: Path) -> None:
    folder = _save(tmp_path / "in", "Windows", "easy-1", report.WIDE, "passed")
    (folder / "start.jpg").write_bytes(b"picture")
    (folder / report.VIDEO).write_bytes(b"video")
    _save(tmp_path / "in", "Linux", "easy-3", report.WIDE, "failed", "AssertionError: <b>no</b>")
    html = _merged(tmp_path)
    linux, windows = _cells(html, "easy-1")
    assert "no result" in linux and "passed" not in linux
    assert ">passed</p>" in windows and "data:image/jpeg;base64,cGljdHVyZQ==" in windows
    assert "data:video/webm;base64,dmlkZW8=" in windows
    failed, _ = _cells(html, "easy-3")
    assert ">failed</p>" in failed and "&lt;b&gt;no&lt;/b&gt;" in failed and "<b>no" not in html
    assert all("no result" in cell for cell in _cells(html, "easy-2"))


def test_an_unknown_status_or_a_broken_file_is_no_result(tmp_path: Path) -> None:
    _save(tmp_path / "in", "Linux", "easy-1", report.WIDE, '<script>x</script>')
    broken = tmp_path / "in" / "run-room-results-Windows" / "Windows" / "easy-1-1280"
    broken.mkdir(parents=True)
    (broken / report.RESULT).write_text("{", encoding="utf-8")
    html = _merged(tmp_path)
    assert all(">no result</p>" in cell for cell in _cells(html, "easy-1"))
    assert "<script>" not in html


def test_nothing_is_saved_without_the_setting(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv(report.ENV_VAR, raising=False)
    recorder = report.Recorder("easy-1", report.WIDE)
    assert recorder.context_options() == {}
    recorder.picture(object(), "start")  # would fail if it touched the page
    recorder.finish("passed")
    assert list(tmp_path.iterdir()) == []


def test_a_saved_result_hides_the_private_words(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv(report.ENV_VAR, str(tmp_path))
    typed = "made-up-words"
    recorder = report.Recorder("hard-1", report.WIDE, private=(typed,))
    recorder.finish("failed", f"AssertionError: saw {typed} here\nmore lines {typed}")
    [saved] = tmp_path.rglob(report.RESULT)
    row = json.loads(saved.read_text(encoding="utf-8"))
    assert row["reason"] == "AssertionError: saw [hidden] here"
    assert row["system"] == report.system_name() and row["status"] == "failed"


@pytest.mark.parametrize("breaks", ["nothing", "close", "video"])
def test_a_task_passes_only_once_its_browser_is_closed_and_its_video_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, breaks: str
) -> None:
    """No browser: every part of ``run_room`` around the recorder is a stand-in."""
    import playwright.sync_api

    from tests.browser_e2e import test_run_room_tasks as tasks

    fake = MagicMock()
    context = fake.return_value.__enter__.return_value.chromium.launch.return_value.new_context.return_value
    if breaks == "close":
        context.close.side_effect = RuntimeError("close broke")
    video = tmp_path / "video.webm"
    if breaks != "video":
        video.write_bytes(b"v")  # a missing file makes keeping the video fail
    context.new_page.return_value.video.path.return_value = str(video)
    monkeypatch.setattr(playwright.sync_api, "sync_playwright", fake)
    monkeypatch.setattr(tasks, "FixtureSite", MagicMock())
    monkeypatch.setattr(tasks, "serve_run_room", MagicMock(**{"return_value.__enter__.return_value": ("u", None)}))
    room = MagicMock()
    room.return_value.page = context.new_page.return_value
    monkeypatch.setattr(tasks, "Room", room)
    monkeypatch.setenv(report.ENV_VAR, str(tmp_path / "out"))

    with contextlib.suppress(OSError, RuntimeError), tasks.run_room(tmp_path, monkeypatch, "easy-1", lambda _: []):
        pass

    (saved,) = (tmp_path / "out").rglob(report.RESULT)
    assert json.loads(saved.read_text(encoding="utf-8"))["status"] == ("passed" if breaks == "nothing" else "failed")
