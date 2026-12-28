"""KAN-571: what the model receives with OPERON_SMART_CAPTURE on, on the real loop and headless Chromium ($0)."""

from __future__ import annotations

import asyncio
import base64
import io

import pytest
from PIL import Image

from operon.agent.perception import smart_capture
from operon.models.common import RunStatus

from .harness import call, run_script, say
from .site import grid_xy

SCRIPT = [call("click_at", **grid_xy(120, 70)), say("The task is complete.")]


def _run(tmp_path, site):
    return asyncio.run(
        run_script(tmp_path, "Click the blue button", list(SCRIPT), start_url=site.url("/t/timed"))
    )


def _pictures(result) -> list[Image.Image]:
    """The extra pictures of the turn after the click (the last one the model saw)."""
    parts = result.client.sent[-1]["parts"] if isinstance(result.client.sent[-1], dict) else []
    labels = [i for i, part in enumerate(parts) if part.get("text") == smart_capture.LABEL]
    if not labels:
        return []
    return [
        Image.open(io.BytesIO(base64.b64decode(part["inline_data"]["data"]))) for part in parts[labels[0] + 1 :]
    ]


@pytest.fixture
def on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPERON_SMART_CAPTURE", "true")


def test_the_model_receives_small_frames_of_the_movement_and_a_sharp_close_up(on, tmp_path, site, app):
    result = _run(tmp_path, site)
    assert result.status is RunStatus.SUCCEEDED

    pictures = _pictures(result)
    frames = [p for p in pictures if p.format == "JPEG"]
    close_ups = [p for p in pictures if p.format == "PNG"]
    assert 2 <= len(frames) <= 4 and len(close_ups) == 1, [(p.format, p.size) for p in pictures]
    assert {max(p.size) for p in frames} == {384}
    # The box moved right between the first and the last small frame.
    lefts = [_red_left(p) for p in frames]
    assert lefts == sorted(lefts) and lefts[-1] > lefts[0], lefts
    # The close-up is a part of the screen at full size that holds the changed box.
    crop = close_ups[0]
    assert 256 <= crop.width < 1000 and 256 <= crop.height < 800
    assert _red_left(crop) is not None
    # Nothing extra before the first action, and what was sent is saved with its step.
    assert smart_capture.LABEL not in repr(result.client.sent[0])
    step = result.run_dir / "step_2"
    assert (step / "smart_closeup.png").is_file() and (step / "smart_frame_1.jpg").is_file()


def test_with_the_flag_off_the_model_receives_only_the_screenshot(tmp_path, site, app):
    result = _run(tmp_path, site)
    assert result.status is RunStatus.SUCCEEDED
    assert smart_capture.LABEL not in repr(result.client.sent)
    assert not list(result.run_dir.glob("step_*/smart_*"))


def test_a_failure_making_the_pictures_never_fails_the_step(on, monkeypatch, tmp_path, site, app):
    def broken(*args, **kwargs):
        raise OSError("disk trouble")

    monkeypatch.setattr(smart_capture, "close_up", broken)
    result = _run(tmp_path, site)
    assert result.status is RunStatus.SUCCEEDED
    assert result.state.recovered_errors.get("smart_close_up") == 2


def _red_left(image: Image.Image) -> int | None:
    rgb = image.convert("RGB")
    xs = [
        x
        for x in range(rgb.width)
        for y in range(0, rgb.height, 4)
        if (lambda r, g, b: r > 150 and g < 90 and b < 90)(*rgb.getpixel((x, y)))
    ]
    return min(xs) if xs else None
