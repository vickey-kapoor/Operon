"""KAN-571 (OPERON_SMART_CAPTURE): the settle wait, the small frames and the close-up."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from operon.agent.perception import smart_capture
from operon.agent.perception.settle import frame_signature, settle_after_action


def _png(box: tuple[int, int, int, int] | None = None, size: tuple[int, int] = (1280, 800)) -> bytes:
    image = Image.new("RGB", size, "white")
    if box is not None:
        ImageDraw.Draw(image).rectangle(box, fill="black")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _screen(tmp_path: Path, name: str, box=None, size=(1280, 800)) -> str:
    path = tmp_path / name
    path.write_bytes(_png(box, size))
    return str(path)


def _moving(count: int) -> list[bytes]:
    return [_png((50 + 100 * i, 100, 250 + 100 * i, 300)) for i in range(count)]


async def _wait(grab, fallback_delay, **_):
    """A settle wait that only takes the grabs it is told to."""
    for _ in range(int(fallback_delay)):
        await grab()


def _grab_of(frames: list[bytes]):
    queue = list(frames)

    async def grab(keep=None):
        frame = queue.pop(0)
        if keep is not None:
            keep(frame)
        return frame_signature(frame)

    return grab


@pytest.fixture
def on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPERON_SMART_CAPTURE", "true")


async def test_moving_frames_are_kept_small_and_at_most_four(on) -> None:
    frames = _moving(9)
    buffer = smart_capture.SmallFrameBuffer()
    await buffer.settle(_wait, _grab_of(frames), len(frames))
    kept = buffer.pop()
    assert len(kept) == 4
    images = [Image.open(io.BytesIO(data)) for data in kept]
    assert {(i.format, i.mode, max(i.size)) for i in images} == {("JPEG", "RGB", 384)}
    # The first and the last frame are among them: the box's left edge is where it started and ended (0.3 scale).
    lefts = [i.convert("L").point(lambda v: 255 if v < 128 else 0).getbbox()[0] for i in images]
    assert abs(lefts[0] - 15) <= 1 and abs(lefts[-1] - 255) <= 1 and lefts == sorted(lefts)
    assert buffer.pop() == []


async def test_a_still_screen_keeps_nothing_and_does_not_wipe_a_moving_one(on) -> None:
    buffer = smart_capture.SmallFrameBuffer()
    still = [_png((10, 10, 200, 200))] * 3
    await buffer.settle(_wait, _grab_of(still), 3)
    assert buffer.pop() == []
    await buffer.settle(_wait, _grab_of(_moving(3)), 3)
    await buffer.settle(_wait, _grab_of(still), 3)  # a later still wait in the same batch
    assert len(buffer.pop()) == 3


async def test_a_later_moving_wait_replaces_the_earlier_one(on) -> None:
    buffer = smart_capture.SmallFrameBuffer()
    await buffer.settle(_wait, _grab_of(_moving(4)), 4)
    await buffer.settle(_wait, _grab_of(_moving(2)), 2)
    assert len(buffer.pop()) == 2


async def test_off_passes_the_grab_through_and_keeps_nothing() -> None:
    seen = []

    async def grab(keep=None):
        seen.append(keep)
        return None

    buffer = smart_capture.SmallFrameBuffer()
    await buffer.settle(_wait, grab, 2)
    assert seen == [None, None] and buffer.pop() == []


async def test_the_flag_makes_the_wait_end_when_the_screen_is_still(on) -> None:
    async def grab():
        return b"\x00" * 100

    result = await settle_after_action(grab, 2.0)
    assert result is not None and result.settled and result.waited_s < 1.5


def test_close_up_crops_the_changed_part_at_full_resolution(tmp_path: Path) -> None:
    before = smart_capture.reduce_screen(_screen(tmp_path, "a.png"))
    path = _screen(tmp_path, "b.png", box=(900, 500, 960, 540))
    data = smart_capture.close_up(before, smart_capture.reduce_screen(path), path)
    assert data is not None
    crop = Image.open(io.BytesIO(data))
    assert crop.format == "PNG" and crop.size == (256, 256)
    black = crop.convert("L").point(lambda v: 255 if v < 128 else 0).getbbox()
    assert black is not None
    # Full resolution: the 61 x 41 box is that size in the crop.
    assert (black[2] - black[0], black[3] - black[1]) == (61, 41)


@pytest.mark.parametrize(
    "box,size",
    [
        (None, (1280, 800)),  # nothing changed
        ((0, 0, 1100, 700), (1280, 800)),  # most of the screen
        ((10, 10, 60, 60), (1024, 768)),  # another screen size
    ],
)
def test_close_up_is_none(tmp_path: Path, box, size) -> None:
    before = smart_capture.reduce_screen(_screen(tmp_path, "a.png"))
    path = _screen(tmp_path, "b.png", box=box, size=size)
    assert smart_capture.close_up(before, smart_capture.reduce_screen(path), path) is None


def test_close_up_is_none_on_the_first_step(tmp_path: Path) -> None:
    path = _screen(tmp_path, "b.png", box=(10, 10, 60, 60))
    assert smart_capture.close_up(None, smart_capture.reduce_screen(path), path) is None


async def test_the_desktop_executor_keeps_frames_of_a_moving_screen(on, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from types import SimpleNamespace

    from operon.executor import desktop

    screens = [Image.open(io.BytesIO(data)).convert("RGB") for data in _moving(3)]
    shots = [SimpleNamespace(rgb=image.tobytes(), size=image.size) for image in screens]

    class _Sct:
        monitors = [None, {}]

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    monkeypatch.setattr(desktop, "_mss", _Sct)
    monkeypatch.setattr(desktop, "_foreground_monitor", lambda: None)
    monkeypatch.setattr(desktop.screen_grab, "grab_rgb", lambda sct, monitor: shots.pop(0) if len(shots) > 1 else shots[0])
    executor = desktop.DesktopExecutor.__new__(desktop.DesktopExecutor)
    executor._change_notes = desktop.ChangeNoteBuffer()
    executor._small_frames = smart_capture.SmallFrameBuffer()
    await executor.settle_now(1.0)
    assert len(executor.pop_small_frames()) == 3
    assert executor.pop_small_frames() == []


async def test_the_browser_and_osworld_grabs_shrink_frames_off_the_event_loop(tmp_path: Path) -> None:
    import threading
    from types import SimpleNamespace

    import httpx

    from operon.environments.osworld import OSWorldExecutor
    from operon.executor.browser_native import NativeBrowserExecutor

    threads: list[threading.Thread] = []

    def keep(_frame: bytes) -> None:
        threads.append(threading.current_thread())

    async def screenshot(**_):
        return _png()

    async def current_page(**_):
        return SimpleNamespace(screenshot=screenshot)

    browser = NativeBrowserExecutor.__new__(NativeBrowserExecutor)
    browser._current_run_id, browser._sessions, browser._current_page = "r1", {"r1": None}, current_page
    vm = OSWorldExecutor("http://vm:5000", artifact_dir=tmp_path,
                         transport=httpx.MockTransport(lambda request: httpx.Response(200, content=_png())))

    assert await browser._grab_signature(keep=keep) is not None
    assert await vm._grab_signature(keep=keep) is not None
    assert len(threads) == 2 and threading.current_thread() not in threads
