"""Has the screen a person said yes on changed in a way that matters? (KAN-538)

Pure and local: pixels in, boxes out. The loop asks again when a box is left. Three kinds of change do not
count: one blinking text caret, a clock time that reads as a clock in both pictures, and a small animation
(inside a region ``moving_regions`` found). The gap and size limits below were tested on rendered text.
"""

from __future__ import annotations

import io
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from operon.agent.perception.settle import PIXEL_DIFF

logger = logging.getLogger(__name__)

ImageSource = str | Path | bytes
Box = tuple[int, int, int, int]  # (x, y, width, height) in picture pixels

# A gap between glyph parts of this fraction of the line's height or more starts a new word.
WORD_GAP = 0.40
# A moving region is at most this big on each side, and is grown by MOVING_GROW.
MOVING_MAX = 64
MOVING_GROW = 8


def screen_changed(
    before: ImageSource,
    fresh: ImageSource,
    area: Box | None = None,
    still_moving: Sequence[Box] = (),
) -> list[Box] | None:
    """The boxes of ``fresh`` that differ from ``before`` in a way that matters; empty when none do.

    ``area`` (the window in front) limits the comparison; an area outside the picture is ignored.
    None when the two cannot be compared (unreadable, another size). Never raises."""
    try:
        import numpy as np

        a, b = _load(before), _load(fresh)
        if a.shape != b.shape:
            return None
        mask = _diff(a, b)
        if area is not None:
            x, y, w, h = area
            inside = np.zeros(mask.shape, bool)
            inside[max(0, y) : max(0, y + h), max(0, x) : max(0, x + w)] = True
            if inside.any():
                mask &= inside
        caret_used = False
        left: list[Box] = []
        for box in _boxes(mask):
            if not caret_used and _is_caret(mask, box):
                caret_used = True
            elif not any(_inside(box, region) for region in still_moving) and not _same_clock(a, b, box):
                left.append(box)
        return left
    except Exception as exc:  # no answer, never a failure
        logger.debug("approved screen: compare failed: %s", exc)
        return None


def moving_regions(frames: Sequence[ImageSource]) -> list[Box]:
    """Small regions that differ between EVERY consecutive pair of ``frames`` (taken about 0.25 s apart),
    each grown by ``MOVING_GROW``. Something that ticks once a second changes in one pair only, so it is
    not one. Empty when the frames cannot be compared. Never raises."""
    try:
        images = [_load(frame) for frame in frames]
        if len(images) < 3 or any(image.shape != images[0].shape for image in images):
            return []
        pairs = [_diff(a, b) for a, b in zip(images, images[1:])]
        union = pairs[0].copy()
        for mask in pairs[1:]:
            union |= mask
        found: list[Box] = []
        for x, y, w, h in _boxes(union):
            if w > MOVING_MAX or h > MOVING_MAX or not all(mask[y : y + h, x : x + w].any() for mask in pairs):
                continue
            found.append((x - MOVING_GROW, y - MOVING_GROW, w + 2 * MOVING_GROW, h + 2 * MOVING_GROW))
        return found
    except Exception as exc:
        logger.debug("approved screen: moving regions failed: %s", exc)
        return []


def _load(source: ImageSource) -> Any:
    import numpy as np

    with Image.open(io.BytesIO(source) if isinstance(source, bytes) else source) as image:
        return np.asarray(image.convert("RGB"), dtype=np.int16)


def _diff(a: Any, b: Any) -> Any:
    """Pixels where any RGB channel differs by more than ``PIXEL_DIFF``."""
    return abs(a - b).max(axis=2) > PIXEL_DIFF


def _boxes(mask: Any) -> list[Box]:
    """One box per group of nearby changed pixels, tight around the pixels themselves."""
    import cv2
    import numpy as np

    grown = cv2.dilate(mask.astype(np.uint8), np.ones((5, 9), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
    boxes: list[Box] = []
    for i in range(1, count):
        x, y, w, h = (int(v) for v in stats[i, :4])
        ys, xs = np.nonzero(mask[y : y + h, x : x + w] & (labels[y : y + h, x : x + w] == i))
        boxes.append((x + int(xs.min()), y + int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1))
    return boxes


def _inside(box: Box, region: Box) -> bool:
    x, y, w, h = box
    rx, ry, rw, rh = region
    return rx <= x and ry <= y and x + w <= rx + rw and y + h <= ry + rh


def _is_caret(mask: Any, box: Box) -> bool:
    """A thin solid upright bar."""
    x, y, w, h = box
    return w <= 4 and 10 <= h <= 48 and h >= 4 * w and bool(mask[y : y + h, x : x + w].mean() >= 0.9)


def _same_clock(a: Any, b: Any, box: Box) -> bool:
    """Whether ``box`` lies in a clock time of the same shape in both pictures."""
    first, second = _clock_at(a, box), _clock_at(b, box)
    if first is None or second is None or first[0] != second[0]:
        return False
    x, y, w, h = box
    return (
        min(first[1], second[1]) - 1 <= x
        and min(first[2], second[2]) - 1 <= y
        and max(first[3], second[3]) + 1 >= x + w
        and max(first[4], second[4]) + 1 >= y + h
    )


def _runs(line: Any) -> list[tuple[int, int]]:
    """(start, end) of each run of True in a 1-D boolean array."""
    import numpy as np

    edges = np.flatnonzero(np.diff(np.concatenate(([0], line.astype(np.int8), [0]))))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _clock_at(image: Any, box: Box) -> tuple[int, int, int, int, int] | None:
    """When the text run holding ``box`` reads d:dd, dd:dd or either with :dd: (number of parts, and the
    run's left, top, right, bottom). Else None."""
    import cv2
    import numpy as np

    x, y, w, h = box
    left, right = max(0, x - 150), min(image.shape[1], x + w + 150)
    top, bottom = max(0, y - 30), min(image.shape[0], y + h + 30)
    crop = image[top:bottom, left:right]
    # The background is the most common colour around the box.
    packed = (crop[..., 0].astype(np.int32) << 16) | (crop[..., 1].astype(np.int32) << 8) | crop[..., 2]
    values, counts = np.unique(packed, return_counts=True)
    common = int(values[counts.argmax()])
    background = np.array([common >> 16, (common >> 8) & 255, common & 255], dtype=np.int16)
    contrast = np.abs(crop - background).max(axis=2)
    lx, ly = x - left, y - top
    peak = int(contrast[ly : ly + h, lx : lx + w].max())
    if peak < 60:
        return None
    ink = contrast > peak * 0.45
    # Glyph parts only: drop borders and boxes, then keep the line the change is on.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    keep = np.zeros(count, bool)
    for i in range(1, count):
        keep[i] = stats[i, 2] <= 48 and stats[i, 3] <= 60
    ink = keep[labels]
    near = ink[:, max(0, lx - 3 * h) : lx + w + 3 * h]
    bands = [run for run in _runs(near.any(axis=1)) if run[0] < ly + h and run[1] > ly]
    if len(bands) != 1:
        return None
    t, b = bands[0]
    height = b - t
    if not 6 <= height <= 60:
        return None
    line = ink[t:b]
    glyphs = _runs(line.any(axis=0))
    if not glyphs:
        return None
    gap = max(3, round(WORD_GAP * height))
    words = [[glyphs[0]]]
    for glyph in glyphs[1:]:
        if glyph[0] - words[-1][-1][1] < gap:
            words[-1].append(glyph)
        else:
            words.append([glyph])
    hit = [word for word in words if word[0][0] < lx + w and word[-1][1] > lx]
    if len(hit) != 1:
        return None
    word = hit[0]
    dot = max(2, 0.35 * height)

    def is_colon(glyph: tuple[int, int]) -> bool:
        rows = _runs(line[:, glyph[0] : glyph[1]].any(axis=1))
        return glyph[1] - glyph[0] <= dot and len(rows) == 2 and all(end - start <= dot for start, end in rows)

    parts: list[list[tuple[int, int]]] = [[]]
    for glyph in word:
        if is_colon(glyph):
            parts.append([])
        else:
            parts[-1].append(glyph)
    if len(parts) not in (2, 3) or not all(parts):
        return None
    for k, part in enumerate(parts):
        for glyph in part:
            rows = np.flatnonzero(line[:, glyph[0] : glyph[1]].any(axis=1))
            if rows[-1] - rows[0] + 1 < 0.85 * height:
                return None
        width = part[-1][1] - part[0][0]
        if not (0.15 * height if k == 0 else 0.6 * height) <= width <= 1.7 * height:
            return None
    return len(parts), left + word[0][0], top + t, left + word[-1][1], top + b
