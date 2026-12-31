"""Which screen changes matter after a person's yes (KAN-538): the pixel rules alone."""

from __future__ import annotations

import pytest
from PIL import Image, ImageDraw

from operon.agent.perception.approved_screen import moving_regions, screen_changed
from tests.fixtures.screens import png, screen


def _changed(before, fresh, **kwargs):
    return screen_changed(png(before), png(fresh), **kwargs)


def test_an_identical_screen_has_no_changes() -> None:
    assert _changed(screen(), screen()) == []


def test_a_changed_total_far_from_the_button_counts() -> None:
    boxes = _changed(screen(total="49.00"), screen(total="449.00"))
    assert boxes and all(y < 100 for _x, y, _w, _h in boxes)


def test_a_change_around_the_button_counts() -> None:
    assert _changed(screen(), screen(button="red"))


def test_one_blinking_caret_does_not_count() -> None:
    assert _changed(screen(), screen(caret=(200, 200))) == []


def test_a_second_caret_counts() -> None:
    after = screen(caret=(200, 200))
    after.paste(screen(caret=(400, 200)).crop((390, 190, 420, 230)), (390, 190))
    assert len(_changed(screen(), after) or []) == 1


def test_a_clock_time_does_not_count() -> None:
    assert _changed(screen(clock="10:41"), screen(clock="10:42"), elapsed=30) == []
    assert _changed(screen(clock="9:59:07"), screen(clock="9:59:08"), elapsed=1) == []


def test_a_number_that_is_no_clock_counts() -> None:
    assert _changed(screen(clock="1041"), screen(clock="1042"))
    assert _changed(screen(total="10.41"), screen(total="10.42"))


def test_a_small_animation_does_not_count_and_a_tick_is_not_one() -> None:
    frames = [png(screen(dot=n)) for n in range(3)]
    regions = moving_regions(frames, png(screen(dot=0)))
    assert regions
    assert screen_changed(png(screen(dot=0)), frames[-1], still_moving=regions) == []
    assert screen_changed(png(screen(dot=0)), frames[-1])  # without the regions it counts
    ticked = [png(screen(total=t)) for t in ("49.00", "48.00", "48.00")]
    assert moving_regions(ticked, ticked[0]) == []


def test_a_change_outside_the_animation_still_counts() -> None:
    frames = [png(screen(dot=n, total="449.00")) for n in range(3)]
    assert screen_changed(png(screen(dot=0)), frames[-1], still_moving=moving_regions(frames, png(screen(dot=0))))


def test_only_the_window_area_is_compared() -> None:
    area = (500, 350, 300, 150)
    assert _changed(screen(), screen(total="449.00"), area=area) == []
    assert _changed(screen(), screen(button="red"), area=area)


def test_what_cannot_be_compared_is_no_answer() -> None:
    other_size = screen().resize((400, 250))
    assert _changed(screen(), other_size) is None
    assert screen_changed(b"not a picture", png(screen())) is None
    assert screen_changed("/no/such/file.png", png(screen())) is None
    assert moving_regions([b"x", b"y", b"z"], b"w") == []


@pytest.mark.parametrize(
    "before, after, elapsed, ignored",
    [
        ("10:41", "10:53", 720, True),
        ("10:41", "10:53", 20, False),  # jumped
        ("10:42", "10:41", 20, False),  # backwards
        ("12:59", "1:00", 20, True),
        ("23:59", "0:00", 20, True),
        ("9:59:07", "9:59:37", 30, True),
        ("9:59:07", "9:59:37", 2, False),
        ("10:30", "14:30", 20, False),
        ("10:30", "10:45", 900, False),  # a booked slot, even after that long
        ("10:30", "10:45", 20, False),
        ("10:61", "10:62", 60, False),  # no such time
        ("10:41", "10:42", None, False),  # the time between the pictures is unknown
    ],
)
def test_a_clock_is_ignored_only_when_it_moved_on_by_the_time_that_passed(before, after, elapsed, ignored) -> None:
    assert (_changed(screen(clock=before), screen(clock=after), elapsed=elapsed) == []) is ignored


def _text(text: str, size: int, fg: str = "black", bg: str = "white") -> bytes:
    image = Image.new("RGB", (400, 120), bg)
    ImageDraw.Draw(image).text((100, 30), text, fill=fg, font_size=size)
    return png(image)


@pytest.mark.parametrize("size", [10, 12, 14, 16, 20, 24, 32, 48])
@pytest.mark.parametrize(
    "values",
    [
        ("$149.00", "$187.20", "$301.55", "$449.00"),
        ("12", "18", "47", "92"),
        ("1", "2", "3", "4"),
        ("3", "5", "3", "8"),
        ("0", "9", "5", "9"),
        ("6", "9", "8", "0"),
        ("8", "0", "6", "9"),
    ],
    ids=["amount", "two-digits", "one-to-four", "digits-a", "digits-b", "digits-c", "round-digits"],
)
def test_a_count_up_is_never_an_animation(values, size) -> None:
    for fg, bg in (("black", "white"), ("white", "#1d3557")):
        shown, *frames = [_text(value, size, fg, bg) for value in values]
        assert screen_changed(shown, frames[-1], still_moving=moving_regions(frames, shown))


def _arc(start: int, size: int) -> bytes:
    image = Image.new("RGB", (400, 200), "white")
    ImageDraw.Draw(image).arc((100, 80, 99 + size, 79 + size), start, start + 270, fill="black", width=2)
    return png(image)


def _pulse(radius: int) -> bytes:
    image = Image.new("RGB", (400, 200), "white")
    ImageDraw.Draw(image).ellipse((100 - radius, 80 - radius, 100 + radius, 80 + radius), fill="gray")
    return png(image)


@pytest.mark.parametrize(
    "pictures",
    [[_arc(start, size) for start in (0, 100, 200, 300)] for size in (16, 20, 24, 28, 32)]
    + [[_pulse(radius) for radius in (4, 6, 8, 6)]],
    ids=["arc-16", "arc-20", "arc-24", "arc-28", "arc-32", "pulsing-dot"],
)
def test_a_spinner_or_a_pulsing_dot_does_not_count(pictures) -> None:
    shown, *frames = pictures
    assert screen_changed(shown, frames[-1], still_moving=moving_regions(frames, shown)) == []
    assert screen_changed(shown, frames[-1])  # without the regions it counts
