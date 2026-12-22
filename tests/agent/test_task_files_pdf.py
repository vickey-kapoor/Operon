"""read_file returns a PDF's text, from a child process that can be killed (KAN-397)."""

from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path

import pytest

from operon.agent.tools import pdf_text, runner
from operon.agent.tools.runner import ToolRunner
from tests.fixtures.pdfs import pdf_bytes


@pytest.fixture
def on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPERON_TASK_FILES", "on")


async def _read(path: Path, run_id: str | None = None):
    return await ToolRunner(("read_file",)).run("read_file", {"path": str(path)}, run_id)


async def test_a_pdf_comes_back_as_its_text(on, tmp_path: Path) -> None:
    for name in ("report.pdf", "no-extension"):
        (tmp_path / name).write_bytes(pdf_bytes("Total is 42", "Second page"))
        result = await _read(tmp_path / name)
        assert result.ok, result.output
        assert "[page 1]\nTotal is 42" in result.output and "[page 2]\nSecond page" in result.output


async def test_a_long_pdf_is_cut(on, tmp_path: Path) -> None:
    (tmp_path / "long.pdf").write_bytes(pdf_bytes(*["word " * 1000] * 8))
    result = await _read(tmp_path / "long.pdf")
    assert result.ok and "[cut: " in result.output and len(result.output) < runner.TEXT_LIMIT + 100


def test_the_script_reads_enough_for_the_cut() -> None:
    assert pdf_text.MAX_CHARS == runner.TEXT_LIMIT + runner._MASK_MARGIN + 1


async def test_with_the_setting_off_read_file_is_unchanged(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPERON_TASK_FILES", raising=False)
    (tmp_path / "report.pdf").write_bytes(pdf_bytes("Total is 42"))
    result = await _read(tmp_path / "report.pdf")
    assert result.output.startswith("%PDF-1.4")


async def test_a_scan_a_locked_and_a_broken_pdf(on, tmp_path: Path) -> None:
    from pypdf import PdfReader, PdfWriter

    (tmp_path / "scan.pdf").write_bytes(pdf_bytes(""))
    (tmp_path / "broken.pdf").write_bytes(b"%PDF-1.4\nnot really")
    (tmp_path / "plain.pdf").write_bytes(pdf_bytes("hidden words"))
    writer = PdfWriter(clone_from=PdfReader(tmp_path / "plain.pdf"))
    writer.encrypt("secret", algorithm="RC4-128")
    with (tmp_path / "locked.pdf").open("wb") as handle:
        writer.write(handle)
    for name, words in (("scan.pdf", "likely a scan"), ("locked.pdf", "password-protected"),
                        ("broken.pdf", "could not be read")):
        result = await _read(tmp_path / name)
        assert not result.ok and words in result.output, (name, result.output)


@pytest.fixture
def stuck_reader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A reader script that writes its process id and hangs; returns the pid file."""
    pid_file = tmp_path / "pid"
    script = tmp_path / "hang.py"
    script.write_text(
        f"import os, time\nopen({str(pid_file)!r}, 'w').write(str(os.getpid()))\ntime.sleep(60)\n", encoding="utf-8"
    )
    monkeypatch.setattr(runner, "PDF_SCRIPT", script)
    (tmp_path / "a.pdf").write_bytes(pdf_bytes("x"))
    return pid_file


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return True
    return False


@pytest.mark.skipif(sys.platform == "win32", reason="os.kill(pid, 0) stops a process on Windows")
async def test_a_slow_pdf_is_killed(on, stuck_reader: Path, monkeypatch) -> None:
    monkeypatch.setattr(runner, "PDF_TIMEOUT", 3)  # a child interpreter starts in well under 1 s
    result = await _read(stuck_reader.parent / "a.pdf")
    assert not result.ok and "stopped" in result.output
    assert _gone(int(stuck_reader.read_text()))


@pytest.mark.skipif(sys.platform == "win32", reason="os.kill(pid, 0) stops a process on Windows")
async def test_a_run_stop_kills_the_pdf_reader(on, stuck_reader: Path) -> None:
    tool_runner = ToolRunner(("read_file",))
    task = asyncio.create_task(
        tool_runner.run("read_file", {"path": str(stuck_reader.parent / "a.pdf")}, "run-1")
    )
    deadline = time.monotonic() + 20
    while not (stuck_reader.exists() and stuck_reader.read_text()) and time.monotonic() < deadline:
        await asyncio.sleep(0.05)
    assert await tool_runner.kill_running("run-1") == 1
    result = await task
    assert not result.ok and "run was stopped" in result.output
    assert _gone(int(stuck_reader.read_text()))


async def test_the_pdf_reader_keeps_user_packages(on, tmp_path: Path, monkeypatch) -> None:
    """A ``pip install --user`` Operon keeps pypdf in user site-packages, which ``python -I`` skips."""
    script = tmp_path / "flags.py"
    script.write_text(
        "import sys\n"
        "print(sys.flags.no_user_site, sys.flags.ignore_environment, sys.flags.safe_path,\n"
        f"      {str(tmp_path)!r} in sys.path)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(runner, "PDF_SCRIPT", script)
    (tmp_path / "a.pdf").write_bytes(pdf_bytes("x"))
    result = await _read(tmp_path / "a.pdf")
    assert result.output.strip() == "0 1 True False"
