"""The window in front, as an approval question keeps it (KAN-538)."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from tests.fixtures.paths import unique_artifact_dir


def _executor():
    with patch("operon.executor.desktop._set_dpi_awareness"):
        from operon.executor.desktop import DesktopExecutor

        return DesktopExecutor(artifact_dir=unique_artifact_dir("window-in-front"))


async def _read(platform: str, *, hwnd: int | None, owner: int | None, rects: dict[int, tuple]):
    executor = _executor()
    with (
        patch("operon.executor.desktop.sys.platform", platform),
        patch("operon.executor.desktop._foreground_window", return_value=hwnd),
        patch("operon.executor.desktop._root_owner", return_value=owner),
        patch("operon.executor.desktop._window_rect", side_effect=rects.get),
        patch("operon.executor.desktop._window_owner", return_value=(7, "a title that ticks")),
    ):
        return await executor.window_in_front()


async def test_the_window_and_its_root_owner_make_one_rect() -> None:
    rects = {5: (300, 200, 200, 100), 9: (100, 100, 300, 400)}

    assert await _read("win32", hwnd=5, owner=9, rects=rects) == ("5:7", (100, 100, 400, 400))
    assert await _read("win32", hwnd=5, owner=5, rects=rects) == ("5:7", (300, 200, 200, 100))


@pytest.mark.parametrize(
    "platform, hwnd, rects",
    [("linux", 5, {5: (0, 0, 10, 10)}), ("win32", None, {}), ("win32", 5, {})],
    ids=["not-windows", "no-window", "no-rect"],
)
async def test_nothing_is_said_when_the_window_cannot_be_read(platform, hwnd, rects) -> None:
    assert await _read(platform, hwnd=hwnd, owner=None, rects=rects) is None
