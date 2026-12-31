"""Small screens drawn with PIL for the approved-screen tests (KAN-538)."""

from __future__ import annotations

import io

from PIL import Image, ImageDraw

SIZE = (800, 500)


def screen(
    *,
    total: str = "49.00",
    clock: str | None = None,
    caret: tuple[int, int] | None = None,
    dot: int | None = None,
    button: str = "blue",
    label: str | None = None,
    spinner: int | None = None,
) -> Image.Image:
    """An order page: a total far from the buy button at (610, 420), and optionally a clock, a text caret and a
    small spinner whose arm is at position ``dot``, or an arc spinner that starts at ``spinner`` degrees."""
    image = Image.new("RGB", SIZE, "white")
    draw = ImageDraw.Draw(image)
    draw.text((40, 60), f"Order total ${total}", fill="black", font_size=16)
    draw.rectangle((560, 400, 660, 440), fill=button)
    if spinner is not None:
        draw.arc((300, 200, 323, 223), spinner, spinner + 270, fill="#2563eb", width=3)
    if label is not None:
        draw.text((570, 412), label, fill="black", font_size=16)
    if clock is not None:
        draw.text((700, 10), clock, fill="black", font_size=16)
    if caret is not None:
        x, y = caret
        draw.rectangle((x, y, x + 1, y + 17), fill="black")
    if dot is not None:
        x, y = 300 + 10 * (dot % 3), 300
        draw.rectangle((x, y, x + 8, y + 8), fill="gray")
    return image


def png(image: Image.Image) -> bytes:
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()
