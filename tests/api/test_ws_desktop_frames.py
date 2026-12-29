"""The live view of a desktop (KAN-108): /ws/stream sends the desktop
executor's frames for the run on it, and the run status says a client can drive it."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from operon.api import frontdoor, step_feed, ws_stream
from operon.core.runtime import current_runtime


def _feed(run_id: str) -> step_feed.FeedContext:
    return step_feed.FeedContext(run_id, Path("no-such-run-folder"), "desktop", [], set(), set())


class _Desktop:
    def __init__(self) -> None:
        self.asked: list[str] = []

    async def live_frame_png(self, run_id: str) -> bytes | None:
        self.asked.append(run_id)
        return b"\xff\xd8jpeg" if run_id == "desk-1" else None


async def _frames_for(monkeypatch: pytest.MonkeyPatch, run_id: str) -> list[bytes]:
    desktop = _Desktop()
    monkeypatch.setattr(current_runtime().stream, "desktop_executor", desktop)
    monkeypatch.setattr(current_runtime().stream, "active_run_id", run_id)
    monkeypatch.setattr(current_runtime().stream, "browser_manager", SimpleNamespace(showing_live_page=True))  # a screencast runs too
    q: asyncio.Queue = asyncio.Queue(maxsize=10)
    task = asyncio.create_task(ws_stream._frame_pusher(q))
    await asyncio.sleep(0.35)
    task.cancel()
    frames = []
    while not q.empty():
        frames.append(q.get_nowait())
    return frames


async def test_the_desktop_run_streams_its_screen(monkeypatch) -> None:
    frames = await _frames_for(monkeypatch, "desk-1")
    assert frames and all(frame == b"\xff\xd8jpeg" for frame in frames)


async def test_other_runs_get_no_desktop_frames(monkeypatch) -> None:
    assert await _frames_for(monkeypatch, "browser-run") == []


def test_desktop_executor_is_set_by_its_setter(monkeypatch) -> None:
    monkeypatch.setattr(current_runtime().stream, "desktop_executor", None)
    marker = object()
    ws_stream.set_desktop_executor(marker)
    assert current_runtime().stream.desktop_executor is marker


async def test_status_marks_a_streamable_desktop_as_live(monkeypatch) -> None:
    from types import SimpleNamespace

    from operon.models.common import RunStatus

    record = SimpleNamespace(
        run_id="desk-1", intent="x", status=RunStatus.RUNNING, step_count=0, max_steps=5,
        permission_mode=None, in_takeover=False,
    )

    async def require(run_id, **_):
        return SimpleNamespace(executor=_Desktop()), record

    monkeypatch.setattr(frontdoor, "_require_run", require)
    monkeypatch.setattr(frontdoor, "_steps_and_feed", lambda loop, run_id: ([], _feed(run_id)))
    monkeypatch.setattr(frontdoor, "_waiting", lambda loop, record: None)
    monkeypatch.setattr(frontdoor, "_environment_of", lambda run_id: "desktop")
    monkeypatch.setattr(current_runtime().stream, "active_run_id", "desk-1")
    assert (await frontdoor.run_status("desk-1"))["live_view"] is True

    async def require_windows(run_id, **_):
        return SimpleNamespace(executor=object()), record

    monkeypatch.setattr(frontdoor, "_require_run", require_windows)
    assert (await frontdoor.run_status("desk-1"))["live_view"] is False


async def test_only_the_run_that_owns_the_stream_reports_a_live_view(monkeypatch) -> None:
    from types import SimpleNamespace

    from operon.models.common import RunStatus

    def record(run_id):
        return SimpleNamespace(
            run_id=run_id, intent="x", status=RunStatus.RUNNING, step_count=0, max_steps=5,
            permission_mode=None, in_takeover=False,
        )

    async def require(run_id, **_):
        return SimpleNamespace(executor=_Desktop()), record(run_id)

    monkeypatch.setattr(frontdoor, "_require_run", require)
    monkeypatch.setattr(frontdoor, "_steps_and_feed", lambda loop, run_id: ([], _feed(run_id)))
    monkeypatch.setattr(frontdoor, "_waiting", lambda loop, record: None)
    monkeypatch.setattr(frontdoor, "_environment_of", lambda run_id: "desktop")
    monkeypatch.setattr(current_runtime().stream, "active_run_id", "old-run")
    assert (await frontdoor.run_status("old-run"))["live_view"] is True
    # A newer run starts and takes the stream: the older one no longer shows its frames.
    monkeypatch.setattr(current_runtime().stream, "active_run_id", "new-run")
    assert (await frontdoor.run_status("old-run"))["live_view"] is False
    assert (await frontdoor.run_status("new-run"))["live_view"] is True


async def test_the_run_room_never_gets_a_secret_steps_screenshot(monkeypatch, tmp_path) -> None:
    from types import SimpleNamespace

    from operon.models.common import RunStatus

    record = SimpleNamespace(
        run_id="r1", intent="x", status=RunStatus.RUNNING, step_count=1, max_steps=5,
        permission_mode=None, in_takeover=False,
    )
    step_dir = tmp_path / "r1" / "step_1"
    step_dir.mkdir(parents=True)
    shot = "step_1/after.png"
    loop = SimpleNamespace(executor=object(), run_store=SimpleNamespace(root_dir=tmp_path))

    async def require(run_id, **_):
        return loop, record

    monkeypatch.setattr(frontdoor, "_require_run", require)
    monkeypatch.setattr(
        frontdoor, "_steps_and_feed",
        lambda loop, run_id: ([{"step": 1, "screenshot": shot}], step_feed.feed_context(run_id, tmp_path, "browser")),
    )
    monkeypatch.setattr(frontdoor, "_waiting", lambda loop, record: None)
    monkeypatch.setattr(frontdoor, "_environment_of", lambda run_id: "browser")
    assert (await frontdoor.run_status("r1"))["latest_screenshot"] == shot
    (step_dir / "policy_decision.json").write_text('{"text": "{{secret:PW}}"}', encoding="utf-8")
    assert (await frontdoor.run_status("r1"))["latest_screenshot"] is None
