"""Which screen changes matter after a person's yes (KAN-538): the pixel rules alone."""

from __future__ import annotations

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
    assert _changed(screen(clock="10:41"), screen(clock="10:42")) == []
    assert _changed(screen(clock="9:59:07"), screen(clock="9:59:08")) == []


def test_a_number_that_is_no_clock_counts() -> None:
    assert _changed(screen(clock="1041"), screen(clock="1042"))
    assert _changed(screen(total="10.41"), screen(total="10.42"))


def test_a_small_animation_does_not_count_and_a_tick_is_not_one() -> None:
    frames = [png(screen(dot=n)) for n in range(3)]
    regions = moving_regions(frames)
    assert regions
    assert screen_changed(png(screen(dot=0)), frames[-1], still_moving=regions) == []
    assert screen_changed(png(screen(dot=0)), frames[-1])  # without the regions it counts
    ticked = [png(screen(total=t)) for t in ("49.00", "48.00", "48.00")]
    assert moving_regions(ticked) == []


def test_a_change_outside_the_animation_still_counts() -> None:
    frames = [png(screen(dot=n, total="449.00")) for n in range(3)]
    assert screen_changed(png(screen(dot=0)), frames[-1], still_moving=moving_regions(frames))


def test_only_the_window_area_is_compared() -> None:
    area = (500, 350, 300, 150)
    assert _changed(screen(), screen(total="449.00"), area=area) == []
    assert _changed(screen(), screen(button="red"), area=area)


def test_what_cannot_be_compared_is_no_answer() -> None:
    other_size = screen().resize((400, 250))
    assert _changed(screen(), other_size) is None
    assert screen_changed(b"not a picture", png(screen())) is None
    assert screen_changed("/no/such/file.png", png(screen())) is None
    assert moving_regions([b"x", b"y", b"z"]) == []
