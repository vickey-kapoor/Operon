"""Fresh look: has the spot the model is about to click changed since it saw it? (KAN-207)

The model takes seconds to decide. Just before a pointer action runs, the loop takes one
fresh frame and compares a small square around the target point with the same square in
the screenshot the model saw. A popup, a page that finished loading or a shifted layout
shows up as a large change there; a blinking caret does not.

Pure and local: no model call. The loop decides what to do with the answer (skip the
action and let the model look again); this module never moves or replaces coordinates.

Off by default: ``OPERON_FRESH_LOOK``. ``watch`` (KAN-537) takes the same look but always
lets the action run, and keeps what ``on`` would have done.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageChops

from operon.agent.perception.settle import PIXEL_DIFF
from operon.models.policy import ActionType, AgentAction

logger = logging.getLogger(__name__)

# OPERON_FRESH_LOOK: "on" skips an action on a changed spot; "watch" only records that it would.
OFF, WATCH, ON = "off", "watch", "on"
MODES = (OFF, WATCH, ON)

# Half the side of the square compared around the target: an 80x80 square.
REGION_RADIUS = 40

# Fraction of pixels in the square that must move by more than PIXEL_DIFF for the spot to
# count as changed. A blinking caret in an 80x80 square is well under this.
CHANGED_THRESHOLD = 0.10

# Longest the extra look may hold a click. It measured about 0.2-0.5 s on the local desktop;
# a hung guest or page must not hold the click, so a timeout fails open (the action runs).
PEEK_TIMEOUT_S = 3.0

# The loop's PEEK_TIMEOUT_S is the real limit. Executors give their own request a slightly
# shorter timeout (the browser also wraps its call in its own wait_for). httpx and Playwright
# timeouts are per phase (connect, read, ...), not a total, so they cannot be relied on to cut a hang.
PEEK_REQUEST_TIMEOUT_S = 2.5

_POINTER_ACTIONS = frozenset(
    {
        ActionType.CLICK,
        ActionType.DOUBLE_CLICK,
        ActionType.TRIPLE_CLICK,
        ActionType.RIGHT_CLICK,
        ActionType.DRAG,
        ActionType.TYPE,
        ActionType.HOVER,
    }
)

ImageSource = Image.Image | bytes | str | Path


def pointer_point(action: AgentAction) -> tuple[int, int] | None:
    """The point a pointer action targets, or None when there is nothing to check.

    A BATCH is judged by its first child only."""
    if action.action_type is ActionType.BATCH:
        children = action.actions or []
        return pointer_point(children[0]) if children and children[0].action_type is not ActionType.BATCH else None
    if action.action_type not in _POINTER_ACTIONS or action.x is None or action.y is None:
        return None
    return action.x, action.y


@dataclass
class FreshLookNote:
    """Watch mode (KAN-537): what the look found for one action."""

    action: str
    x: int
    y: int
    changed: float | None = None  # None: the look gave no answer
    would_skip: bool = False
    look_ms: float | None = None  # None: no look was taken
    other_monitor: bool = False
    pictures: tuple[bytes, bytes] | None = None  # the square the model saw, and the fresh one


def _load(source: ImageSource) -> Image.Image:
    if isinstance(source, Image.Image):
        return source
    if isinstance(source, bytes):
        return Image.open(io.BytesIO(source))
    return Image.open(source)


def spot_changed(
    before: ImageSource, fresh: ImageSource, x: int, y: int, radius: int = REGION_RADIUS
) -> float | None:
    """Fraction of pixels in the square around (x, y) that differ between the two images.

    (x, y) are pixels of the images. The square is clamped to the image. None when either
    image can't be read, the sizes differ, or the point is outside the image. Never raises."""
    try:
        a = _load(before)
        b = _load(fresh)
        if a.size != b.size:
            return None
        width, height = a.size
        if not (0 <= x < width and 0 <= y < height):
            return None
        box = (max(0, x - radius), max(0, y - radius), min(width, x + radius), min(height, y + radius))
        diff = ImageChops.difference(a.crop(box).convert("L"), b.crop(box).convert("L"))
        data = diff.tobytes()
        if not data:
            return None
        return sum(1 for v in data if v > PIXEL_DIFF) / len(data)
    except Exception as exc:  # an unreadable image means "no answer", never a failure
        logger.debug("fresh look: compare failed: %s", exc)
        return None


def spot_picture(source: ImageSource, x: int, y: int, radius: int = REGION_RADIUS) -> bytes:
    """The square around (x, y) as a PNG. Not clamped: what is outside the image is black."""
    out = io.BytesIO()
    _load(source).convert("RGB").crop((x - radius, y - radius, x + radius, y + radius)).save(out, "PNG")
    return out.getvalue()
