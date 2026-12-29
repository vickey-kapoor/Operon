"""Extra pictures for the model: small frames of what moved and a sharp close-up (KAN-571).

Behind ``OPERON_SMART_CAPTURE`` (off by default). While an action's effect settles, the executor keeps small
colour frames of a moving screen; at the next step the loop crops the part of the screenshot that changed. Both
go out beside the screenshot for that one request, never into the stored conversation. Plain PIL, no model call,
and nothing here reads screen structure.
"""

from __future__ import annotations

import base64
import io
import logging
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageChops

from operon.agent.perception.change_note import grid_regions
from operon.agent.perception.settle import (
    PIXEL_DIFF,
    QUIET_THRESHOLD,
    SIGNATURE_SIZE,
    change_ratio,
)
from operon.core.settings import get_settings

logger = logging.getLogger(__name__)

LABEL = (
    "Extra pictures from Operon, for information only: small frames taken while the screen was moving after your "
    "last action (oldest first), and a sharp close-up of the part of the screen that changed, when there are any. "
    "Coordinates always refer to the full screenshot only, never to these pictures."
)

# The small frames: long edge in pixels, how many are sent, and their JPEG quality.
SMALL_FRAME_LONG_EDGE = 384
MAX_SMALL_FRAMES = 4
SMALL_FRAME_QUALITY = 70

# The close-up. Screens are compared as small grayscale copies cut into square cells.
COMPARE_LONG_EDGE = 480
CELL = 8
CELL_CHANGE_RATIO = 0.04
CLOSE_UP_PAD = 32
CLOSE_UP_MIN = 256
CLOSE_UP_MAX_SHARE = 1 / 3  # a bigger change is better read on the screenshot itself
CLOSE_UP_MAX_LONG_EDGE = 1568  # a very large screen's crop is shrunk to this


@dataclass(frozen=True)
class ExtraImage:
    """One picture sent beside the screenshot; ``name`` is its file name in the step folder."""

    data: bytes
    media_type: str
    name: str

    @property
    def b64(self) -> str:
        return base64.b64encode(self.data).decode("ascii")

    @property
    def data_url(self) -> str:
        return f"data:{self.media_type};base64,{self.b64}"


# ── small frames ──────────────────────────────────────────────────────────


class _FrameCollector:
    """The frames of one settle wait. A grab that finishes after the wait adds only to its own wait's list."""

    def __init__(self) -> None:
        self._frames: list[tuple[bytes, bytes]] = []  # (signature, JPEG)

    def add(self, frame: bytes | Image.Image) -> None:
        """Keep a small copy of one grab (an encoded image, or a PIL image). Never raises."""
        try:
            image = Image.open(io.BytesIO(frame)) if isinstance(frame, bytes) else frame
            small = image.convert("RGB")
            small.thumbnail((SMALL_FRAME_LONG_EDGE, SMALL_FRAME_LONG_EDGE), Image.Resampling.BILINEAR)
            buffer = io.BytesIO()
            small.save(buffer, format="JPEG", quality=SMALL_FRAME_QUALITY)
            signature = small.convert("L").resize(SIGNATURE_SIZE, Image.Resampling.BILINEAR).tobytes()
            self._frames.append((signature, buffer.getvalue()))
        except Exception:  # a lost frame must never break an action
            logger.debug("smart capture: could not keep a frame", exc_info=True)

    def pick(self) -> list[bytes]:
        """At most ``MAX_SMALL_FRAMES`` of the frames that differ, evenly spaced, first and last included.
        Empty when the screen did not move."""
        distinct: list[tuple[bytes, bytes]] = []
        for signature, data in list(self._frames):
            if not distinct or change_ratio(distinct[-1][0], signature) > QUIET_THRESHOLD:
                distinct.append((signature, data))
        count = len(distinct)
        if count < 2:
            return []
        if count > MAX_SMALL_FRAMES:
            step = (count - 1) / (MAX_SMALL_FRAMES - 1)
            distinct = [distinct[round(i * step)] for i in range(MAX_SMALL_FRAMES)]
        return [data for _, data in distinct]


class SmallFrameBuffer:
    """Holds the small frames an executor collected, until the loop takes them."""

    def __init__(self) -> None:
        self._kept: list[bytes] = []

    async def settle(
        self,
        wait: Callable[..., Awaitable[Any]],
        grab: Callable[..., Awaitable[bytes | None]],
        fallback_delay: float,
        **options: Any,
    ) -> Any:
        """``wait(grab, fallback_delay)``, keeping small frames of its grabs with the flag on. ``grab`` then
        takes ``keep``, a callback for the frame it grabbed. A still wait leaves an earlier moving one's
        frames; a moving one replaces them."""
        if not get_settings().smart_capture:
            return await wait(grab, fallback_delay, **options)
        frames = _FrameCollector()

        async def keeping() -> bytes | None:
            return await grab(keep=frames.add)

        result = await wait(keeping, fallback_delay, **options)
        picked = frames.pick()
        if picked:
            self._kept = picked
        return result

    def pop(self) -> list[bytes]:
        kept, self._kept = self._kept, []
        return kept


def frame_images(frames: list[bytes]) -> list[ExtraImage]:
    return [ExtraImage(data, "image/jpeg", f"smart_frame_{i}.jpg") for i, data in enumerate(frames, 1)]


# ── close-up ──────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ReducedScreen:
    """The small grayscale copy of a step's screenshot, kept for the next step."""

    size: tuple[int, int]  # of the full screenshot
    origin: tuple[int, int]  # the monitor it shows
    gray: Image.Image


def reduce_screen(path: str, origin: tuple[int, int] = (0, 0)) -> ReducedScreen:
    with Image.open(path) as image:
        gray = image.convert("L")
        size = gray.size
    gray.thumbnail((COMPARE_LONG_EDGE, COMPARE_LONG_EDGE), Image.Resampling.BILINEAR)
    return ReducedScreen(size, origin, gray)


def close_up(previous: ReducedScreen | None, current: ReducedScreen, path: str) -> bytes | None:
    """A full-resolution PNG crop of the largest part of ``path`` that changed since ``previous``. None on the
    first step, when nothing changed, when the screen is another one, or when the change is too large."""
    if previous is None or (previous.size, previous.origin) != (current.size, current.origin):
        return None
    box = _changed_box(previous.gray, current.gray)
    if box is None:
        return None
    width, height = current.size
    scale_x, scale_y = width / current.gray.width, height / current.gray.height
    left = max(0, math.floor(box[0] * scale_x) - CLOSE_UP_PAD)
    top = max(0, math.floor(box[1] * scale_y) - CLOSE_UP_PAD)
    right = min(width, math.ceil(box[2] * scale_x) + CLOSE_UP_PAD)
    bottom = min(height, math.ceil(box[3] * scale_y) + CLOSE_UP_PAD)
    if (right - left) * (bottom - top) > CLOSE_UP_MAX_SHARE * width * height:
        return None
    left, right = _at_least(left, right, width)
    top, bottom = _at_least(top, bottom, height)
    with Image.open(path) as image:
        crop = image.crop((left, top, right, bottom)).convert("RGB")
    crop.thumbnail((CLOSE_UP_MAX_LONG_EDGE, CLOSE_UP_MAX_LONG_EDGE), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    crop.save(buffer, format="PNG")
    return buffer.getvalue()


def _at_least(low: int, high: int, limit: int) -> tuple[int, int]:
    """Widen ``low``..``high`` to ``CLOSE_UP_MIN`` around its middle, inside ``0``..``limit``."""
    size = min(limit, max(high - low, CLOSE_UP_MIN))
    low = min(max(0, (low + high - size) // 2), limit - size)
    return low, low + size


def _changed_box(before: Image.Image, after: Image.Image) -> tuple[int, int, int, int] | None:
    """The box, in small-copy pixels, around the largest group of touching cells that changed."""
    moved = ImageChops.difference(before, after).point([255 if v > PIXEL_DIFF else 0 for v in range(256)])
    width, height = moved.size
    cols, rows = math.ceil(width / CELL), math.ceil(height / CELL)
    changed: set[int] = set()
    for row in range(rows):
        for col in range(cols):
            cell = moved.crop((col * CELL, row * CELL, min(width, (col + 1) * CELL), min(height, (row + 1) * CELL)))
            if cell.histogram()[255] > CELL_CHANGE_RATIO * cell.width * cell.height:
                changed.add(row * cols + col)
    if not changed:
        return None
    region = max(grid_regions(changed, cols, rows), key=len)
    xs = [cell % cols for cell in region]
    ys = [cell // cols for cell in region]
    return min(xs) * CELL, min(ys) * CELL, min(width, (max(xs) + 1) * CELL), min(height, (max(ys) + 1) * CELL)
