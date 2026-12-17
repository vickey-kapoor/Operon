"""KAN-91: the capture backend switch (mss default, DXGI behind OPERON_CAPTURE_BACKEND) and its fallback."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pytest

from operon.core.settings import get_settings
from operon.executor import screen_grab


class FakeShot:
    def __init__(self, width: int, height: int, fill: int = 7) -> None:
        self.rgb = bytes([fill]) * (width * height * 3)
        self.width, self.height = width, height
        self.size = (width, height)


class FakeSct:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def grab(self, monitor: dict) -> FakeShot:
        self.calls.append(monitor)
        return FakeShot(monitor["width"], monitor["height"])


MON = {"left": 0, "top": 0, "width": 4, "height": 3}


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("OPERON_CAPTURE_BACKEND", raising=False)
    screen_grab.reset()
    yield
    screen_grab.reset()


def _fake_camera(rect: tuple[int, int, int, int], frame: np.ndarray | None):
    coords = SimpleNamespace(left=rect[0], top=rect[1], right=rect[2], bottom=rect[3])
    cam = SimpleNamespace(_output=SimpleNamespace(desc=SimpleNamespace(DesktopCoordinates=coords)))
    cam.grab = lambda new_frame_only=False: frame
    return cam


def _fake_dxcam(cameras: list):
    def create(output_idx: int, output_color: str = "RGB"):
        return cameras[output_idx]  # IndexError past the last output, like dxcam

    return SimpleNamespace(create=create)


def _go_dxgi(monkeypatch: pytest.MonkeyPatch, dxcam) -> None:
    monkeypatch.setenv("OPERON_CAPTURE_BACKEND", "dxgi")
    monkeypatch.setattr(screen_grab, "_is_windows", lambda: True)
    monkeypatch.setattr(screen_grab, "_import_dxcam", lambda: dxcam)


def test_default_is_mss_and_returns_the_mss_shot_untouched() -> None:
    assert get_settings().capture_backend == "mss"
    sct = FakeSct()
    shot = screen_grab.grab_rgb(sct, MON)
    assert isinstance(shot, FakeShot)  # the very object mss returned: byte-identical to main
    assert sct.calls == [MON]


def test_bad_value_warns_and_uses_mss(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPERON_CAPTURE_BACKEND", "gpu")
    assert get_settings().capture_backend == "mss"


def test_dxgi_off_windows_falls_back_and_logs_once(monkeypatch: pytest.MonkeyPatch, caplog) -> None:
    monkeypatch.setenv("OPERON_CAPTURE_BACKEND", "dxgi")
    monkeypatch.setattr(screen_grab, "_is_windows", lambda: False)
    sct = FakeSct()
    with caplog.at_level(logging.INFO, logger=screen_grab.logger.name):
        for _ in range(3):
            assert isinstance(screen_grab.grab_rgb(sct, MON), FakeShot)
    assert len(sct.calls) == 3
    assert len([r for r in caplog.records if "using mss" in r.getMessage()]) == 1


def test_dxgi_missing_package_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPERON_CAPTURE_BACKEND", "dxgi")
    monkeypatch.setattr(screen_grab, "_is_windows", lambda: True)

    def boom():
        raise ImportError("no dxcam")

    monkeypatch.setattr(screen_grab, "_import_dxcam", boom)
    sct = FakeSct()
    assert isinstance(screen_grab.grab_rgb(sct, MON), FakeShot)
    assert not screen_grab.dxgi_active()  # stays on mss for the process


def test_dxgi_runtime_error_falls_back_once_and_stays(monkeypatch: pytest.MonkeyPatch, caplog) -> None:
    cam = _fake_camera((0, 0, 4, 3), None)

    def raising(new_frame_only=False):
        raise OSError("device lost")

    cam.grab = raising
    _go_dxgi(monkeypatch, _fake_dxcam([cam]))
    sct = FakeSct()
    with caplog.at_level(logging.INFO, logger=screen_grab.logger.name):
        assert isinstance(screen_grab.grab_rgb(sct, MON), FakeShot)
        assert isinstance(screen_grab.grab_rgb(sct, MON), FakeShot)
    assert len(sct.calls) == 2
    assert len([r for r in caplog.records if "using mss" in r.getMessage()]) == 1


def test_dxgi_frame_matches_mss_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = np.arange(3 * 4 * 3, dtype=np.uint8).reshape(3, 4, 3)
    _go_dxgi(monkeypatch, _fake_dxcam([_fake_camera((0, 0, 4, 3), frame)]))
    sct = FakeSct()
    shot = screen_grab.grab_rgb(sct, MON)
    assert sct.calls == []
    assert shot.rgb == frame.tobytes()  # row-major RGB, same as mss .rgb
    assert shot.size == (4, 3) and (shot.width, shot.height) == (4, 3)


def test_dxgi_no_frame_uses_mss_for_that_grab_only(monkeypatch: pytest.MonkeyPatch) -> None:
    _go_dxgi(monkeypatch, _fake_dxcam([_fake_camera((0, 0, 4, 3), None)]))
    sct = FakeSct()
    assert isinstance(screen_grab.grab_rgb(sct, MON), FakeShot)
    assert screen_grab.dxgi_active()  # not a permanent failure


def test_negative_origin_monitor_maps_to_its_own_output(monkeypatch: pytest.MonkeyPatch) -> None:
    left = np.full((3, 4, 3), 11, dtype=np.uint8)  # monitor left of the primary: origin (-4, 0)
    primary = np.full((3, 4, 3), 22, dtype=np.uint8)
    _go_dxgi(monkeypatch, _fake_dxcam([_fake_camera((0, 0, 4, 3), primary), _fake_camera((-4, 0, 0, 3), left)]))
    sct = FakeSct()
    shot = screen_grab.grab_rgb(sct, {"left": -4, "top": 0, "width": 4, "height": 3})
    assert shot.rgb == left.tobytes()
    shot = screen_grab.grab_rgb(sct, {"left": 0, "top": 0, "width": 4, "height": 3})
    assert shot.rgb == primary.tobytes()
    assert sct.calls == []


def test_monitor_rect_no_output_holds_goes_to_mss(monkeypatch: pytest.MonkeyPatch) -> None:
    _go_dxgi(monkeypatch, _fake_dxcam([_fake_camera((0, 0, 4, 3), np.zeros((3, 4, 3), np.uint8))]))
    sct = FakeSct()
    assert isinstance(screen_grab.grab_rgb(sct, {"left": 10, "top": 0, "width": 4, "height": 3}), FakeShot)


def test_region_crop_is_the_same_rect_and_pixel_order_as_mss() -> None:
    frame = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)
    out_rect = (-8, -2, 0, 4)  # negative origin
    rect = (-6, 0, -3, 3)  # 3 x 3 region
    got = screen_grab.crop_rgb(frame, out_rect, rect)
    want = frame[2:5, 2:5]
    assert (got.width, got.height) == (3, 3)
    assert got.rgb == want.tobytes()


def test_find_output_needs_an_exact_rect() -> None:
    outs = [((0, 0, 10, 10), "a"), ((-10, 0, 0, 10), "b")]
    assert screen_grab.find_output(outs, (-10, 0, 0, 10))[1] == "b"
    assert screen_grab.find_output(outs, (-5, 0, 5, 10)) is None  # straddles two outputs
    assert screen_grab.find_output(outs, (0, 0, 6, 6)) is None  # inside an output, not equal


def test_dpi_virtualized_monitor_inside_a_bigger_output_goes_to_mss(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = np.full((6, 8, 3), 200, dtype=np.uint8)  # physical output 8 x 6, logical rect 4 x 3
    _go_dxgi(monkeypatch, _fake_dxcam([_fake_camera((0, 0, 8, 6), frame)]))
    sct = FakeSct()
    shot = screen_grab.grab_rgb(sct, MON)
    assert isinstance(shot, FakeShot) and sct.calls == [MON]
    assert screen_grab.dxgi_active()  # a per-grab fallback, not a permanent one


def test_exact_match_uses_dxgi(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = np.full((3, 4, 3), 9, dtype=np.uint8)
    _go_dxgi(monkeypatch, _fake_dxcam([_fake_camera((0, 0, 4, 3), frame)]))
    sct = FakeSct()
    assert screen_grab.grab_rgb(sct, MON).rgb == frame.tobytes()
    assert sct.calls == []


def test_save_png_default_uses_the_mss_encoder(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    import mss.tools

    seen: list = []
    monkeypatch.setattr(mss.tools, "to_png", lambda rgb, size, level, output: seen.append((rgb, size, level, output)))
    shot = FakeShot(4, 3)
    screen_grab.save_png(shot, tmp_path / "a.png")
    assert seen == [(shot.rgb, (4, 3), 6, str(tmp_path / "a.png"))]


def test_save_png_with_dxgi_uses_level_1_and_the_same_pixels(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    import mss.tools
    from PIL import Image

    _go_dxgi(monkeypatch, _fake_dxcam([]))
    levels: list[int] = []
    real = mss.tools.to_png

    def spy(rgb, size, level, output):
        levels.append(level)
        return real(rgb, size, level=level, output=output)

    monkeypatch.setattr(mss.tools, "to_png", spy)
    shot = FakeShot(4, 3, fill=200)
    screen_grab.save_png(shot, tmp_path / "b.png")
    assert levels == [1]
    with Image.open(tmp_path / "b.png") as img:
        assert img.convert("RGB").tobytes() == shot.rgb


# --- the executor's hot path goes through the switch --------------------------------------------------------


def _executor(tmp_path):
    from operon.executor.desktop import DesktopExecutor

    return DesktopExecutor(artifact_dir=tmp_path)


def _patch_mss(monkeypatch: pytest.MonkeyPatch, sct: FakeSct) -> None:
    from contextlib import nullcontext

    sct.monitors = [MON, MON]
    monkeypatch.setattr("operon.executor.desktop._mss", lambda: nullcontext(sct))


def test_burst_capture_uses_dxgi_and_writes_a_png(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    from PIL import Image

    frame = np.arange(3 * 4 * 3, dtype=np.uint8).reshape(3, 4, 3)
    _go_dxgi(monkeypatch, _fake_dxcam([_fake_camera((0, 0, 4, 3), frame)]))
    sct = FakeSct()
    _patch_mss(monkeypatch, sct)
    monkeypatch.setattr("time.sleep", lambda _s: None)
    result, velocity = _executor(tmp_path)._capture_burst_sync()
    assert sct.calls == [] and velocity == 0.0
    assert (result.width, result.height) == (4, 3)
    with Image.open(result.artifact_path) as img:
        assert img.convert("RGB").tobytes() == frame.tobytes()


def test_settle_signature_uses_dxgi(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    frame = np.full((3, 4, 3), 90, dtype=np.uint8)
    _go_dxgi(monkeypatch, _fake_dxcam([_fake_camera((0, 0, 4, 3), frame)]))
    sct = FakeSct()
    _patch_mss(monkeypatch, sct)
    assert _executor(tmp_path)._grab_signature_sync() is not None
    assert sct.calls == []


def test_burst_capture_default_is_mss(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    sct = FakeSct()
    _patch_mss(monkeypatch, sct)
    monkeypatch.setattr("time.sleep", lambda _s: None)
    result, _ = _executor(tmp_path)._capture_burst_sync()
    assert len(sct.calls) == 3 and result.artifact_path.endswith(".png")


def test_any_exception_from_the_camera_falls_back_to_mss_for_good(monkeypatch: pytest.MonkeyPatch) -> None:
    class COMErrorLike(Exception):  # comtypes' COMError is not an OSError or RuntimeError
        pass

    cam = _fake_camera((0, 0, 4, 3), None)

    def raising(new_frame_only=False):
        raise COMErrorLike("device removed")

    cam.grab = raising
    _go_dxgi(monkeypatch, _fake_dxcam([cam]))
    sct = FakeSct()
    assert isinstance(screen_grab.grab_rgb(sct, MON), FakeShot)
    assert not screen_grab.dxgi_active()


def test_dxgi_state_lives_on_the_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    from operon.core.runtime import current_runtime

    def boom():
        raise OSError("no dxcam")

    monkeypatch.setenv("OPERON_CAPTURE_BACKEND", "dxgi")
    monkeypatch.setattr(screen_grab, "_is_windows", lambda: True)
    monkeypatch.setattr(screen_grab, "_import_dxcam", boom)
    screen_grab.grab_rgb(FakeSct(), MON)
    assert current_runtime().capture_disabled is True
    screen_grab.reset()
    assert current_runtime().capture_disabled is False and current_runtime().capture_outputs is None
