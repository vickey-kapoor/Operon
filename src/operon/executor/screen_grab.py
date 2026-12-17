"""Screen capture backend for the desktop executor (KAN-91).

``mss`` is the default and the fallback. With ``OPERON_CAPTURE_BACKEND=dxgi`` on Windows and the optional
``fastcapture`` extra (``dxcam``, DXGI Desktop Duplication on the GPU) installed, the hot-path grabs go through
DXGI instead. Any import error, non-Windows OS, a monitor no output matches exactly, or runtime error falls back to mss: an
unusable backend is logged once at info and mss is used for the rest of the process.

Both paths return an object with ``.rgb`` (RGB bytes, row-major, 3 bytes a pixel), ``.size`` (width, height),
``.width`` and ``.height``, for the same monitor rect, so callers do not care which one answered.

Grabs that use this (the hot path): the burst screenshot (``DesktopExecutor._capture_burst_sync``) and the
settle signature (``_grab_signature_sync``). The visual servo, region grabs, click-text OCR, the foreground
monitor lookup, the live view and the screen recorder stay on mss.

Only DXGI device 0 (the first GPU) is walked. A monitor on another GPU matches no output, so it is grabbed with mss.
"""

from __future__ import annotations

import logging
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from operon.core.runtime import current_runtime
from operon.core.settings import get_settings

logger = logging.getLogger(__name__)

Rect = tuple[int, int, int, int]  # left, top, right, bottom


@dataclass(frozen=True)
class RgbFrame:
    """A grabbed frame shaped like an ``mss`` screenshot (the fields Operon reads)."""

    rgb: bytes
    width: int
    height: int

    @property
    def size(self) -> tuple[int, int]:
        return (self.width, self.height)


class _NoFrame(Exception):
    """DXGI had nothing for this one grab (no cached frame yet, or the shape did not match): use mss now."""


_lock = threading.Lock()  # guards the DXGI state, which lives on the process runtime (KAN-156)


def _is_windows() -> bool:
    return sys.platform == "win32"


def _import_dxcam() -> Any:
    import dxcam  # optional extra "fastcapture"

    return dxcam


def reset() -> None:
    """Forget the fallback decision and the cached cameras (tests, and a settings change)."""
    runtime = current_runtime()
    with _lock:
        runtime.capture_disabled = False
        runtime.capture_outputs = None


def _disable(reason: str) -> None:
    runtime = current_runtime()
    with _lock:
        if runtime.capture_disabled:
            return
        runtime.capture_disabled = True
        runtime.capture_outputs = None
    logger.info("OPERON_CAPTURE_BACKEND=dxgi unavailable (%s); using mss", reason)


def dxgi_active() -> bool:
    """True when this process should try DXGI for the hot-path grabs."""
    if get_settings().capture_backend != "dxgi" or current_runtime().capture_disabled:
        return False
    if not _is_windows():
        _disable("not Windows")
        return False
    return True


def monitor_rect(monitor: dict) -> Rect:
    """An mss monitor dict as (left, top, right, bottom); origins may be negative."""
    left, top = int(monitor["left"]), int(monitor["top"])
    return (left, top, left + int(monitor["width"]), top + int(monitor["height"]))


def find_output(outputs: list[tuple[Rect, Any]], rect: Rect) -> tuple[Rect, Any] | None:
    """The DXGI output whose desktop rect equals ``rect`` exactly, else None.

    Only an exact match is safe: a DPI-virtualized monitor has a smaller logical rect than its physical output, and
    cropping the physical frame to it would return the wrong part of the screen. mss answers for those."""
    for out_rect, camera in outputs:
        if out_rect == rect:
            return out_rect, camera
    return None


def crop_rgb(frame: Any, out_rect: Rect, rect: Rect) -> RgbFrame:
    """Cut ``rect`` (desktop coordinates) out of a full-output frame (H x W x 3, RGB) of ``out_rect``.

    The pixel order and the rect are exactly what ``mss.grab(rect)`` returns."""
    x0, y0 = rect[0] - out_rect[0], rect[1] - out_rect[1]
    width, height = rect[2] - rect[0], rect[3] - rect[1]
    if frame.shape[1] != out_rect[2] - out_rect[0] or frame.shape[0] != out_rect[3] - out_rect[1]:
        raise _NoFrame("frame size differs from the output rect")
    part = frame[y0 : y0 + height, x0 : x0 + width]
    return RgbFrame(rgb=part.tobytes(), width=width, height=height)


def _enumerate_outputs() -> list[tuple[Rect, Any]]:
    dxcam = _import_dxcam()
    found: list[tuple[Rect, Any]] = []
    idx = 0
    while True:
        try:
            camera = dxcam.create(output_idx=idx, output_color="RGB")  # device 0 only: see the module docstring
        except (IndexError, ValueError):
            break  # past the last output
        coords = camera._output.desc.DesktopCoordinates  # the output's rect on the virtual desktop
        found.append(((int(coords.left), int(coords.top), int(coords.right), int(coords.bottom)), camera))
        idx += 1
    if not found:
        raise RuntimeError("no DXGI outputs")
    return found


def _grab_dxgi(rect: Rect) -> RgbFrame:
    runtime = current_runtime()
    outputs = runtime.capture_outputs
    if outputs is None:
        outputs = _enumerate_outputs()
        with _lock:
            runtime.capture_outputs = outputs
    match = find_output(outputs, rect)
    if match is None:
        raise _NoFrame("no DXGI output has exactly this monitor rect")
    out_rect, camera = match
    frame = camera.grab(new_frame_only=False)  # an unchanged screen returns the last frame, not None
    if frame is None:
        raise _NoFrame("no frame yet")
    return crop_rgb(frame, out_rect, rect)


def grab_rgb(sct: Any, monitor: dict) -> Any:
    """One frame of ``monitor``: DXGI when active, else (or on any failure) ``sct.grab(monitor)``."""
    if dxgi_active():
        try:
            return _grab_dxgi(monitor_rect(monitor))
        except _NoFrame as exc:
            logger.debug("dxgi grab skipped for this frame: %s", exc)
        except Exception as exc:
            # any other DXGI error (a missing package, a lost device, comtypes' COMError, ...): mss from now on
            _disable(f"{type(exc).__name__}: {exc}")
    return sct.grab(monitor)


def save_png(shot: Any, path: Path | str) -> None:
    """Write a grabbed frame as PNG with the mss encoder: zlib level 6 by default, level 1 with DXGI.

    Level 1 measured about 28% faster than 6 on a 1920x1080 desktop-like frame on Linux (22.5 vs 31.5 ms),
    the file about 3% larger, pixels identical. Pillow (compress_level 1) was slower (50 ms), so it is not used."""
    import mss.tools

    level = 1 if dxgi_active() else 6
    mss.tools.to_png(shot.rgb, shot.size, level=level, output=str(path))
