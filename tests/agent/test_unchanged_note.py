"""KAN-613 (OPERON_UNCHANGED_NOTE): equal screens around an input action put one line in the next prompt.

Through the real loop and the Gemini backend with a scripted model: no server, screen or model key."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
from PIL import Image

from evals import harness
from evals.harness import (
    Element,
    Scenario,
    Screen,
    Transition,
    clicks,
    cu_call,
    cu_text,
    run_scenario,
)
from operon.core.secret_text import mark_private_step
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction

NOTE = "The screen did not change after your last action."
BUTTON = Element("button", "Run", 40, 80)
CLICK = cu_call("click_at", x=BUTTON.center[0], y=BUTTON.center[1])


def _scenario(first=CLICK, *, works: bool = False, flag: str = "on") -> Scenario:
    start = Screen("start", "A window with a Run button", (BUTTON,))
    after = Screen("after", "The command ran", (), goal=True)
    return Scenario(
        name="unchanged_note",
        intent="Press Run",
        backend="computer_use",
        screens=[start, after],
        transitions=[Transition("start", clicks(BUTTON), "after")] if works else [],
        model={"start": [first, cu_text("Done.")], "after": cu_text("Done.")},
        env={"OPERON_UNCHANGED_NOTE": flag},
    )


async def _second_turn(scenario: Scenario) -> str:
    """The newest content of the model's second request: the answer to its first action."""
    result = await run_scenario(scenario)
    assert result.error is None and len(result.model_requests) >= 2, result.summary()
    return json.dumps(result.model_requests[1][-1])


async def test_equal_screens_after_a_click_tell_the_model() -> None:
    assert (await _second_turn(_scenario())).count(NOTE) == 1


async def test_a_changed_screen_adds_no_note() -> None:
    assert NOTE not in await _second_turn(_scenario(works=True))


async def test_the_flag_off_adds_no_note() -> None:
    assert NOTE not in await _second_turn(_scenario(flag="off"))


@pytest.mark.parametrize("call", [cu_call("wait_5_seconds"), cu_call("hover_at", x=100, y=96)], ids=["wait", "hover"])
async def test_an_action_that_need_not_show_anything_adds_no_note(call) -> None:
    assert NOTE not in await _second_turn(_scenario(call))


async def test_a_failed_action_adds_no_note(monkeypatch) -> None:
    original = harness.FakeExecutor.execute

    async def failed(self, action):
        return (await original(self, action)).model_copy(update={"success": False, "detail": "it failed"})

    monkeypatch.setattr(harness.FakeExecutor, "execute", failed)
    assert NOTE not in await _second_turn(_scenario())


async def test_no_after_screenshot_adds_no_note(monkeypatch) -> None:
    async def no_shot(self, action):
        return ExecutedAction(action=action, success=True, detail="ran")

    monkeypatch.setattr(harness.FakeExecutor, "execute", no_shot)
    assert NOTE not in await _second_turn(_scenario())


async def test_a_step_whose_screen_is_private_adds_no_note(monkeypatch) -> None:
    """A password or card field shows dots: equal pictures there do not mean nothing was entered."""
    original = harness.FakeExecutor.execute

    async def private(self, action):
        mark_private_step()
        return await original(self, action)

    monkeypatch.setattr(harness.FakeExecutor, "execute", private)
    assert NOTE not in await _second_turn(_scenario())


async def test_a_late_redraw_adds_no_note(monkeypatch) -> None:
    """The after shot is taken early: the app redraws before the screenshot the model gets."""
    original = harness.FakeExecutor.execute

    async def slow_app(self, action):
        result = await original(self, action)  # its after shot still shows the old screen
        self._world.current = "after"
        return result

    monkeypatch.setattr(harness.FakeExecutor, "execute", slow_app)
    assert NOTE not in await _second_turn(_scenario())


async def test_a_cancelled_dialog_adds_no_note(monkeypatch) -> None:
    """Operon itself cancelled the page's dialog, so the unchanged screen is its own doing."""
    original = harness.FakeExecutor.execute
    pending: list[tuple[str, str, None]] = []

    async def raises_a_dialog(self, action):
        if self.actions:  # the replay after the person's yes fails, so only the cancelled step could add a note
            return (await original(self, action)).model_copy(update={"success": False})
        pending.append(("confirm", "Sure?", None))
        return await original(self, action)

    monkeypatch.setattr(harness.FakeExecutor, "execute", raises_a_dialog)
    monkeypatch.setattr(
        harness.FakeExecutor, "pop_pending_dialog", lambda self, run_id: pending.pop() if pending else None,
        raising=False,
    )
    result = await run_scenario(dataclasses.replace(_scenario(), on_pause="approve"))
    assert result.error is None and result.pauses == 1 and len(result.model_requests) >= 2, result.summary()
    assert NOTE not in json.dumps(result.model_requests)


# ── the comparison itself ────────────────────────────────────────────────


def _png(path: Path, color=(10, 20, 30), size=(40, 30), dot: tuple[int, int] | None = None) -> str:
    image = Image.new("RGB", size, color)
    if dot is not None:
        image.putpixel(dot, (color[0] + 1, color[1], color[2]))
    image.save(path)
    return str(path)


def test_only_exactly_equal_pixels_count_as_unchanged(tmp_path: Path) -> None:
    from operon.agent.perception.unchanged_note import same_pixels

    before = _png(tmp_path / "before.png")
    assert same_pixels(before, _png(tmp_path / "same.png"))
    assert not same_pixels(before, _png(tmp_path / "one_pixel.png", dot=(3, 3)))
    assert not same_pixels(before, _png(tmp_path / "bigger.png", size=(41, 30)))
    (tmp_path / "broken.png").write_bytes(b"not an image")
    assert not same_pixels(before, str(tmp_path / "broken.png"))
    assert not same_pixels(before, str(tmp_path / "missing.png"))


def test_which_actions_are_expected_to_show_something() -> None:
    from operon.agent.perception.unchanged_note import expects_change

    click = AgentAction(action_type=ActionType.CLICK, x=1, y=1)
    wait = AgentAction(action_type=ActionType.WAIT, wait_ms=10)
    assert expects_change(click)
    assert expects_change(AgentAction(action_type=ActionType.BATCH, actions=[wait, click]))
    assert not expects_change(AgentAction(action_type=ActionType.BATCH, actions=[wait, wait]))
    assert not expects_change(wait)


def test_a_typed_secret_is_never_judged() -> None:
    from operon.agent.perception.unchanged_note import expects_change

    assert not expects_change(AgentAction(action_type=ActionType.TYPE, text="{{secret:PIN}}", x=1, y=1))
