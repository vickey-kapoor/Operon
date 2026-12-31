"""Has the screen a person said yes on changed in a way that matters? (KAN-538)

Pure and local: pixels in, boxes out. The loop asks again when a box is left. Three kinds of change do not
count: one blinking text caret; a clock time that reads as a clock in both pictures and moved on by the time
that passed between them; and a small animation that does not look like text (inside a region
``moving_regions`` found). A change that only might be one of these counts. The gap and size limits below were
tested on rendered text.
"""

from __future__ import annotations

import io
import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from operon.agent.perception.digits import read_digit
from operon.agent.perception.settle import PIXEL_DIFF

logger = logging.getLogger(__name__)

ImageSource = str | Path | bytes
Box = tuple[int, int, int, int]  # (x, y, width, height) in picture pixels

# A gap between glyph parts of this fraction of the line's height or more starts a new word.
WORD_GAP = 0.40
# A moving region is at most this big on each side, and is grown by MOVING_GROW.
MOVING_MAX = 64
MOVING_GROW = 2
# Ink is a pixel this far from the background colour around it.
INK_CONTRAST = 60
# A moving region is no text when it is a ring (a spinner): near square, with no ink near its middle or in its
# corners; or when every ink part in it is a solid blob (a dot, a block): it fills this much of its own box with
# no gap in any row or column. Digits and letters are neither. Near square alone is not enough: a bold or slanted
# digit is near square too.
SQUARE = (0.87, 1.15)
HUB = 0.25  # no ink this close to a ring's middle, as a fraction of its size
SOLID_FILL = 0.7
# Parts closer sideways than this fraction of the changed box's height (at least 3 px) are one thing.
JOIN_GAP = 0.35
# A clock may be off by this many seconds against the time between the two pictures.
CLOCK_SLACK_S = 5
# An h:mm time that jumped this many minutes between two multiples of five is a booked slot, not a clock.
SLOT_MINUTES = 5


def screen_changed(
    before: ImageSource,
    fresh: ImageSource,
    area: Box | None = None,
    still_moving: Sequence[Box] = (),
    elapsed: float | None = None,
) -> list[Box] | None:
    """The boxes of ``fresh`` that differ from ``before`` in a way that matters; empty when none do.

    ``area`` (the window in front) limits the comparison; an area outside the picture is ignored.
    ``elapsed`` is the seconds between the two pictures; with None no clock is ignored.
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
            elif not any(_inside(box, region) for region in still_moving) and not _clock_moved_on(a, b, box, elapsed):
                left.append(box)
        return left
    except Exception as exc:  # no answer, never a failure
        logger.debug("approved screen: compare failed: %s", exc)
        return None


def moving_regions(frames: Sequence[ImageSource], shown: ImageSource) -> list[Box]:
    """Small regions that differ between EVERY consecutive pair of ``frames`` (taken about 0.25 s apart) and
    do not look like text, in the frames or in ``shown`` (the approved picture): a ring, or nothing but
    solid blobs. So a count-up is not one. Each is grown by ``MOVING_GROW``. Something that ticks once a
    second changes in one pair only, so it is not one either. Empty when the pictures cannot be compared.
    Never raises."""
    try:
        images = [_load(frame) for frame in frames]
        before = _load(shown)
        if len(images) < 3 or any(image.shape != before.shape for image in images):
            return []
        pairs = [_diff(a, b) for a, b in zip(images, images[1:])]
        union = pairs[0].copy()
        for mask in pairs[1:]:
            union |= mask
        found: list[Box] = []
        for x, y, w, h in _boxes(union):
            if w > MOVING_MAX or h > MOVING_MAX or not all(mask[y : y + h, x : x + w].any() for mask in pairs):
                continue
            region = _animation_at([before, *images], (x, y, w, h))
            if region is not None:
                found.append(region)
        return found
    except Exception as exc:
        logger.debug("approved screen: moving regions failed: %s", exc)
        return []


def _animation_at(images: Sequence[Any], box: Box) -> Box | None:
    """The region of the thing that changes at ``box``, grown by ``MOVING_GROW``, when it does not look like
    text in any of ``images``; else None."""
    import cv2
    import numpy as np

    x, y, w, h = box
    height, width = images[0].shape[:2]
    # Wide enough that something longer than MOVING_MAX is still seen to be.
    reach = MOVING_MAX + 2
    left, top = max(0, x - reach), max(0, y - reach)
    right, bottom = min(width, x + w + reach), min(height, y + h + reach)
    inks = []
    for image in images:
        background = _background(image[max(0, y - 8) : y + h + 8, max(0, x - 8) : x + w + 8])
        inks.append(np.abs(image[top:bottom, left:right] - background).max(axis=2) > INK_CONTRAST)
    union = np.logical_or.reduce(inks)
    gap = max(3, round(JOIN_GAP * h))
    _, labels = cv2.connectedComponents(cv2.dilate(union.astype(np.uint8), np.ones((1, gap), np.uint8)))
    changed = np.s_[y - top : y - top + h, x - left : x - left + w]
    ids = np.unique(labels[changed][union[changed]])
    if not ids.size:
        return None  # too faint to judge
    ys, xs = np.nonzero(np.isin(labels, ids) & union)
    bx, by = int(xs.min()), int(ys.min())
    bw, bh = int(xs.max()) - bx + 1, int(ys.max()) - by + 1
    if bw > MOVING_MAX or bh > MOVING_MAX:
        return None
    region = (left + bx - MOVING_GROW, top + by - MOVING_GROW, bw + 2 * MOVING_GROW, bh + 2 * MOVING_GROW)
    if not _inside(box, region):
        return None  # part of the change is something fainter than the ink
    if SQUARE[0] <= bw / bh <= SQUARE[1] and _is_ring(union[by : by + bh, bx : bx + bw]):
        return region
    if all(_all_solid(ink[by : by + bh, bx : bx + bw]) for ink in inks):
        return region
    return None


def _all_solid(ink: Any) -> bool:
    """Every part of ``ink`` is a dot or a block: it fills its own box and no row or column of it has a gap.
    A small bold digit can fill its box too, but it has notches."""
    import cv2
    import numpy as np

    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    for i in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[i, :5])
        part = labels[y : y + h, x : x + w] == i
        if area < SOLID_FILL * w * h or any(len(_runs(line)) > 1 for line in (*part, *part.T)):
            return False
    return True


def _is_ring(ink: Any) -> bool:
    """All ink inside the circle that fits the box, and none near its middle."""
    import numpy as np

    height, width = ink.shape
    size = max(height, width)
    ys, xs = np.nonzero(ink)
    radius = np.hypot(ys - (height - 1) / 2, xs - (width - 1) / 2)
    return bool(radius.max() <= size / 2 + 1 and radius.min() >= HUB * size)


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


def _clock_moved_on(a: Any, b: Any, box: Box, elapsed: float | None) -> bool:
    """Whether ``box`` lies in a clock time that reads in both pictures and moved on by ``elapsed`` seconds."""
    if elapsed is None:
        return False
    first, second = _clock_at(a, box), _clock_at(b, box)
    if first is None or second is None or len(first[0]) != len(second[0]):
        return False
    x, y, w, h = box
    (l1, t1, r1, b1), (l2, t2, r2, b2) = first[1], second[1]
    if not (min(l1, l2) - 1 <= x and min(t1, t2) - 1 <= y and max(r1, r2) + 1 >= x + w and max(b1, b2) + 1 >= y + h):
        return False
    return _moved_by(first[0], second[0], elapsed)


def _moved_by(before: tuple[int, ...], after: tuple[int, ...], elapsed: float) -> bool:
    """Whether a 12 or 24 hour clock reading ``before`` reads ``after`` once ``elapsed`` seconds passed.
    ``before`` and ``after`` are (h, mm) or (h, mm, ss)."""
    unit = 60 if len(before) == 2 else 1  # the seconds one step of the last part takes
    half_day = 12 * 60 * 60 // unit
    values = [sum(part * 60**k for k, part in enumerate(reversed(time))) for time in (before, after)]
    ahead = (values[1] - values[0]) % half_day
    if ahead == 0:
        return False  # the pixels changed and the time did not
    if len(before) == 2 and ahead >= SLOT_MINUTES and before[1] % 5 == 0 and after[1] % 5 == 0:
        return False
    return math.floor((elapsed - CLOCK_SLACK_S) / unit) <= ahead <= math.ceil((elapsed + CLOCK_SLACK_S) / unit)


def _runs(line: Any) -> list[tuple[int, int]]:
    """(start, end) of each run of True in a 1-D boolean array."""
    import numpy as np

    edges = np.flatnonzero(np.diff(np.concatenate(([0], line.astype(np.int8), [0]))))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _background(crop: Any) -> Any:
    """The most common colour of ``crop``."""
    import numpy as np

    packed = (crop[..., 0].astype(np.int32) << 16) | (crop[..., 1].astype(np.int32) << 8) | crop[..., 2]
    values, counts = np.unique(packed, return_counts=True)
    common = int(values[counts.argmax()])
    return np.array([common >> 16, (common >> 8) & 255, common & 255], dtype=np.int16)


def _clock_at(image: Any, box: Box) -> tuple[tuple[int, ...], Box] | None:
    """When the text run holding ``box`` reads as a time, d:dd, dd:dd or either with :dd: (its numbers, and the
    run's left, top, right, bottom). Else None."""
    import cv2
    import numpy as np

    x, y, w, h = box
    left, right = max(0, x - 150), min(image.shape[1], x + w + 150)
    top, bottom = max(0, y - 30), min(image.shape[0], y + h + 30)
    crop = image[top:bottom, left:right]
    contrast = np.abs(crop - _background(crop)).max(axis=2)
    lx, ly = x - left, y - top
    peak = int(contrast[ly : ly + h, lx : lx + w].max())
    if peak < INK_CONTRAST:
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
    numbers: list[int] = []
    for k, part in enumerate(parts):
        # One or two separate digits (two for minutes and seconds); touching ones are too wide to be one.
        if len(part) > 2 or (k and len(part) != 2):
            return None
        number = 0
        for start, end in part:
            rows = np.flatnonzero(line[:, start:end].any(axis=1))
            if rows[-1] - rows[0] + 1 < 0.85 * height or end - start > height:
                return None
            digit = read_digit(np.minimum(contrast[t:b, start:end] / peak, 1.0))
            if digit is None:
                return None
            number = 10 * number + digit
        if number >= (24 if k == 0 else 60):
            return None
        numbers.append(number)
    return tuple(numbers), (left + word[0][0], top + t, left + word[-1][1], top + b)
