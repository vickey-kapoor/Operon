"""KAN-641: one picture Chromium could not take must not end the whole task."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from operon.executor import browser_native

RUN = "picture"
# As Playwright worded it on GitHub's Mac (job 162985249628).
NO_PICTURE = "Page.screenshot: Protocol error (Page.captureScreenshot): Unable to capture screenshot"


@pytest.fixture()
def executor(tmp_path, monkeypatch):
    monkeypatch.setenv("OPERON_TEST_SAFE_MODE", "true")
    monkeypatch.setattr(browser_native, "_NO_PICTURE_WAIT_S", 0.01, raising=False)
    ex = browser_native.NativeBrowserExecutor(artifact_dir=tmp_path, headless=True, post_action_delay=0)
    ex.set_current_run_id(RUN)
    return ex


def _page(executor, *outcomes: str | None) -> list[str]:
    """Open a page whose pictures end as ``outcomes`` says (an error's text, or None for a picture); returns the tries."""
    tries: list[str] = []
    page = MagicMock()
    page.is_closed = lambda: False

    async def screenshot(*, path: str) -> None:
        outcome = outcomes[len(tries)]
        tries.append(path)
        if outcome is not None:
            raise RuntimeError(outcome)
        Path(path).write_bytes(b"picture")

    page.screenshot = screenshot
    executor._sessions[RUN] = browser_native._BrowserSession(
        playwright=None, browser=None, context=SimpleNamespace(pages=[page]), page=page
    )
    return tries


async def test_a_picture_that_fails_once_is_taken_again(executor, caplog):
    tries = _page(executor, NO_PICTURE, None)

    with caplog.at_level(logging.WARNING, logger=browser_native.logger.name):
        frame = await executor.capture()

    assert len(tries) == 2
    assert Path(frame.artifact_path).read_bytes() == b"picture"
    assert "trying once more" in caplog.text


async def test_a_second_failure_still_ends_the_step(executor):
    tries = _page(executor, NO_PICTURE, NO_PICTURE, None)

    with pytest.raises(RuntimeError, match="Unable to capture screenshot"):
        await executor.capture()

    assert len(tries) == 2


@pytest.mark.parametrize("error", [
    "Page.screenshot: Target page, context or browser has been closed",
    "Page.screenshot: Target crashed",
    "Page.screenshot: Timeout 30000ms exceeded.",
])
async def test_any_other_error_gets_no_second_try(executor, error):
    tries = _page(executor, error, None)

    with pytest.raises(RuntimeError, match=error.split(": ")[1].split(" ")[0]):
        await executor.capture()

    assert len(tries) == 1


async def test_a_time_limit_ends_the_wait_before_the_second_try(executor, monkeypatch):
    monkeypatch.setattr(browser_native, "_NO_PICTURE_WAIT_S", 30.0)
    tries = _page(executor, NO_PICTURE, None)

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(executor.capture(), 0.05)

    assert len(tries) == 1
