"""Read one printed digit from its ink, for the approved-screen clock check (KAN-538).

Pure and local: the glyph is matched against digits drawn with Pillow's default font and OpenCV's built-in
fonts. A doubtful match is no answer.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

from PIL import Image, ImageDraw, ImageFont

# A match below either limit is not a digit.
MIN_SCORE = 0.5
MIN_MARGIN = 0.02
# The size every glyph and template is compared at.
_WIDTH, _HEIGHT = 12, 18
# Pixels above this fraction of full ink bound the glyph.
_EDGE = 0.45
# Score lost per unit of log width/height mismatch between glyph and template.
_ASPECT_COST = 0.35


def read_digit(ink: Any) -> int | None:
    """The digit ``ink`` shows (one glyph, 2-D, 0 = background, 1 = full ink); None when unsure."""
    import numpy as np

    glyph = _tight(ink)
    if glyph is None:
        return None
    vectors, labels = _templates()
    aspect = glyph.shape[1] / glyph.shape[0]
    best = [-1.0] * 10
    for likeness, (digit, template_aspect) in zip((vectors @ _normalised(glyph)).tolist(), labels):
        score = likeness - _ASPECT_COST * abs(math.log(aspect / template_aspect))
        best[digit] = max(best[digit], score)
    first, second = np.argsort(best)[::-1][:2].tolist()
    if best[first] < MIN_SCORE or best[first] - best[second] < MIN_MARGIN:
        return None
    return int(first)


def _tight(ink: Any) -> Any:
    import numpy as np

    ys, xs = np.nonzero(ink > _EDGE)
    if not len(ys):
        return None
    return ink[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def _normalised(glyph: Any) -> Any:
    """``glyph`` as a unit vector with zero mean, so a dot product is the correlation."""
    import cv2
    import numpy as np

    how = cv2.INTER_AREA if glyph.shape[0] > _HEIGHT else cv2.INTER_LINEAR
    out = cv2.resize(glyph.astype(np.float32), (_WIDTH, _HEIGHT), interpolation=how)
    out = cv2.GaussianBlur(out, (3, 3), 0.8)
    out -= out.mean()
    return out.ravel() / (float(np.linalg.norm(out)) or 1.0)


@lru_cache(maxsize=1)
def _templates() -> tuple[Any, list[tuple[int, float]]]:
    """(one normalised vector per template, its (digit, width/height))."""
    import cv2
    import numpy as np

    vectors: list[Any] = []
    labels: list[tuple[int, float]] = []
    for digit in range(10):
        drawn: list[Any] = []
        for size in (14, 28):
            image = Image.new("L", (60, 60))
            ImageDraw.Draw(image).text((15, 10), str(digit), fill=255, font=ImageFont.load_default(size))
            drawn.append(np.asarray(image) / 255.0)
        for face in (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX):
            for thickness in (2, 3):
                canvas = np.zeros((60, 60), np.uint8)
                cv2.putText(canvas, str(digit), (15, 45), face, 1.0, 255, thickness, cv2.LINE_AA)
                drawn.append(canvas / 255.0)
        for image_ink in drawn:
            glyph = _tight(image_ink)
            vectors.append(_normalised(glyph))
            labels.append((digit, glyph.shape[1] / glyph.shape[0]))
    return np.array(vectors), labels
