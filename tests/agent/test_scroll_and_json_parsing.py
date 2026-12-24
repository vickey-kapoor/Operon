"""Scrolling goes where and which way the model asked; JSON help requests parse (KAN-49)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from operon.agent.actions.translation import normalize_computer_use_function_call
from operon.agent.policy.service import parse_policy_output
from operon.models.policy import ActionType, AgentAction

# G12: the browser wheel scrolls what's under the model's point.


class _Mouse:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    async def move(self, x, y):
        self.calls.append(("move", x, y))

    async def wheel(self, dx, dy):
        self.calls.append(("wheel", dx, dy))


async def _scroll_in_browser(tmp_path: Path, action: AgentAction) -> list[tuple]:
    from operon.executor.browser_native import NativeBrowserExecutor

    executor = NativeBrowserExecutor(artifact_dir=tmp_path)
    mouse = _Mouse()
    page = SimpleNamespace(mouse=mouse, url="about:blank")
    executor._current_page = AsyncMock(return_value=page)
    executor._capture_after = AsyncMock(return_value=str(tmp_path / "after.png"))
    try:
        await executor.execute(action)
    except Exception:
        pass  # only the mouse calls matter here
    return mouse.calls


async def test_browser_scroll_moves_to_the_point_first(tmp_path: Path) -> None:
    calls = await _scroll_in_browser(tmp_path, AgentAction(action_type=ActionType.SCROLL, x=900, y=300, scroll_amount=-400))

    assert calls[:2] == [("move", 900, 300), ("wheel", 0, 400)]


async def test_browser_horizontal_scroll_uses_delta_x(tmp_path: Path) -> None:
    calls = await _scroll_in_browser(
        tmp_path, AgentAction(action_type=ActionType.SCROLL, x=10, y=20, scroll_amount=300, horizontal=True)
    )

    assert calls[:2] == [("move", 10, 20), ("wheel", 300, 0)]


# G13: JSON "direction" follows the executors' convention (positive = up).


def _parse(action: dict):
    return parse_policy_output(json.dumps({"action": action, "rationale": "r", "confidence": 0.9, "active_subgoal": "s"}))


@pytest.mark.parametrize(
    ("direction", "amount", "expected", "horizontal"),
    [("up", 500, 500, None), ("up", -500, 500, None), ("down", 500, -500, None), ("left", 200, -200, True), ("right", 200, 200, True)],
)
def test_json_scroll_direction_sets_the_sign(direction, amount, expected, horizontal) -> None:
    decision = _parse({"action_type": "scroll", "x": 5, "y": 5, "scroll_amount": amount, "direction": direction})

    assert decision.action.scroll_amount == expected
    assert decision.action.horizontal is horizontal


# G16: WAIT_FOR_USER keeps its reason and STOP keeps its answer.


def test_json_wait_for_user_keeps_its_reason() -> None:
    decision = _parse({"action_type": "wait_for_user", "text": "Please solve the CAPTCHA", "x": 1, "y": 2})

    assert decision.action.action_type is ActionType.WAIT_FOR_USER
    assert decision.action.text == "Please solve the CAPTCHA"
    assert decision.action.x is None


def test_json_stop_keeps_its_answer() -> None:
    decision = _parse({"action_type": "stop", "text": "1991", "url": "https://x.test"})

    assert decision.action.text == "1991"
    assert decision.action.url is None


# G22: sideways scrolls stay sideways.


@pytest.mark.parametrize(
    ("call", "sign"),
    [
        ({"name": "scroll_at", "args": {"x": 500, "y": 500, "direction": "right", "magnitude": 400}}, 1),
        ({"name": "scroll_at", "args": {"x": 500, "y": 500, "direction": "left", "magnitude": 400}}, -1),
        ({"name": "scroll_document", "args": {"direction": "left"}}, -1),
        ({"name": "scroll", "args": {"x": 500, "y": 500, "direction": "right"}}, 1),
    ],
)
def test_gemini_sideways_scroll_is_horizontal(call, sign) -> None:
    action = normalize_computer_use_function_call(call, screen_width=1000, screen_height=800)

    assert action["horizontal"] is True
    assert (action["scroll_amount"] > 0) == (sign > 0)


def test_gemini_vertical_scroll_is_unchanged() -> None:
    action = normalize_computer_use_function_call(
        {"name": "scroll_at", "args": {"x": 500, "y": 500, "direction": "down", "magnitude": 400}}, screen_width=1000, screen_height=800
    )

    assert "horizontal" not in action
    assert action["scroll_amount"] < 0


def test_desktop_horizontal_scroll_does_not_scroll_vertically(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import MagicMock

    from operon.executor import desktop

    fake = MagicMock()
    monkeypatch.setattr(desktop, "pyautogui", fake)
    user32 = MagicMock()
    monkeypatch.setattr(desktop.sys, "platform", "win32")
    monkeypatch.setattr(desktop.ctypes, "windll", SimpleNamespace(user32=user32), raising=False)

    desktop._hscroll(200, 10, 20)  # 200 px = 2 notches = 240 wheel units

    fake.moveTo.assert_called_once_with(10, 20)
    user32.mouse_event.assert_called_once_with(desktop._MOUSEEVENTF_HWHEEL, 0, 0, 240, 0)
    fake.scroll.assert_not_called()
    fake.hscroll.assert_not_called()


def test_desktop_horizontal_scroll_uses_clicks_off_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import MagicMock, call

    from operon.executor import desktop

    fake = MagicMock()
    monkeypatch.setattr(desktop, "pyautogui", fake)
    monkeypatch.setattr(desktop.sys, "platform", "linux")

    desktop._hscroll(800, 10, 20)

    assert fake.hscroll.call_args_list == [call(1, x=10, y=20)] * 8  # one call a notch (KAN-451)


@pytest.mark.parametrize("pixels, notch", [(300, 1), (-300, -1)])
@pytest.mark.parametrize("name", ["scroll", "hscroll"])
def test_linux_wheel_clicks_are_sent_one_at_a_time_with_a_pause(
    monkeypatch: pytest.MonkeyPatch, name: str, pixels: int, notch: int
) -> None:
    """KAN-451: wheel clicks sent back to back can lose one while the window manager activates the window."""
    from unittest.mock import MagicMock, call

    from operon.executor import desktop

    log = MagicMock(FAILSAFE_POINTS=[(0, 0)])
    monkeypatch.setattr(desktop, "pyautogui", log)
    monkeypatch.setattr(desktop, "time", log)
    monkeypatch.setattr(desktop.sys, "platform", "linux")

    (desktop._vscroll if name == "scroll" else desktop._hscroll)(pixels, 10, 20)

    turn, pause = getattr(call, name)(notch, x=10, y=20), call.sleep(desktop._NOTCH_GAP_S)
    assert [c for c in log.mock_calls if c != call.moveTo(10, 20)] == [turn, pause, turn, pause, turn]
    assert desktop._NOTCH_GAP_S >= 0.02  # 5 ms lost none in 94 scrolls; keep a margin for a slower machine


class _CornerStop(Exception):
    """Stands in for pyautogui's FailSafeException."""


def _pyautogui_with_corner_check(pointer: list[tuple[int, int]], clicks: list[int], on_click=lambda: None) -> SimpleNamespace:
    """A pyautogui that, like the real one, refuses a call while the pointer is in a screen corner, and whose
    wheel clicks move the pointer. ``pointer`` holds where the pointer is; ``on_click`` runs after each click."""
    import functools

    corners = [(0, 0), (0, 799), (1279, 0), (1279, 799)]

    def checked(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if pointer[0] in corners:
                raise _CornerStop
            return fn(*args, **kwargs)

        return wrapper

    def move_to(x, y):
        pointer[0] = (x, y)

    def turn(n, x, y):
        pointer[0] = (x, y)
        clicks.append(n)
        on_click()

    return SimpleNamespace(
        FAILSAFE=True, FAILSAFE_POINTS=corners, moveTo=checked(move_to), scroll=checked(turn), hscroll=checked(turn)
    )


@pytest.mark.parametrize("corner", [(0, 0), (0, 799), (1279, 0), (1279, 799)])
@pytest.mark.parametrize("name", ["_vscroll", "_hscroll"])
def test_a_linux_scroll_in_a_screen_corner_sends_every_click(
    monkeypatch: pytest.MonkeyPatch, name: str, corner: tuple[int, int]
) -> None:
    """KAN-475: the scroll itself puts the pointer in the corner, where pyautogui's emergency stop refused the
    next click: one click of a vertical scroll was sent, and none of a sideways one."""
    from operon.executor import desktop

    clicks: list[int] = []
    fake = _pyautogui_with_corner_check([(500, 400)], clicks)
    monkeypatch.setattr(desktop, "pyautogui", fake)
    monkeypatch.setattr(desktop, "_NOTCH_GAP_S", 0)
    monkeypatch.setattr(desktop.sys, "platform", "linux")

    getattr(desktop, name)(-300, *corner)

    assert clicks == [-1, -1, -1]
    assert fake.FAILSAFE is True


def test_a_windows_vertical_scroll_in_a_screen_corner_turns_the_wheel(monkeypatch: pytest.MonkeyPatch) -> None:
    """KAN-475: the move to the spot put the pointer in the corner, so the wheel turn after it was refused. A
    person's pointer already in the corner still stops the scroll."""
    from operon.executor import desktop

    clicks: list[int] = []
    monkeypatch.setattr(desktop.sys, "platform", "win32")
    monkeypatch.setattr(desktop, "pyautogui", _pyautogui_with_corner_check([(500, 400)], clicks))
    desktop._vscroll(-300, 0, 0)
    assert clicks == [-360]

    monkeypatch.setattr(desktop, "pyautogui", _pyautogui_with_corner_check([(0, 0)], clicks))
    with pytest.raises(_CornerStop):
        desktop._vscroll(-300, 0, 0)
    assert clicks == [-360]


@pytest.mark.parametrize("name", ["_vscroll", "_hscroll"])
def test_the_emergency_stop_still_stops_a_linux_scroll(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """KAN-475: a person's pointer in the corner stops a scroll before its first click, wherever it is aimed, and
    stops one aimed elsewhere part-way."""
    from operon.executor import desktop

    monkeypatch.setattr(desktop, "_NOTCH_GAP_S", 0)
    monkeypatch.setattr(desktop.sys, "platform", "linux")
    clicks: list[int] = []

    for spot in [(0, 0), (500, 400)]:
        monkeypatch.setattr(desktop, "pyautogui", _pyautogui_with_corner_check([(0, 0)], clicks))
        with pytest.raises(_CornerStop):
            getattr(desktop, name)(-300, *spot)
        assert clicks == []

    pointer = [(500, 400)]

    def person_goes_to_the_corner() -> None:
        pointer[0] = (0, 0)

    monkeypatch.setattr(desktop, "pyautogui", _pyautogui_with_corner_check(pointer, clicks, person_goes_to_the_corner))
    with pytest.raises(_CornerStop):
        getattr(desktop, name)(-300, 500, 400)
    assert clicks == [-1]


@pytest.mark.parametrize("platform, turns", [("win32", [240]), ("linux", [1, 1])])
def test_desktop_vertical_scroll_moves_the_pointer_to_the_spot_first(
    monkeypatch: pytest.MonkeyPatch, platform: str, turns: list[int]
) -> None:
    """KAN-399: Windows ignores the x and y of a wheel event sent without the move flag, so the wheel turned
    wherever the pointer already was. The pointer goes to the model's spot before the wheel turns."""
    from unittest.mock import MagicMock, call

    from operon.executor import desktop

    fake = MagicMock(FAILSAFE_POINTS=[(0, 0)])
    monkeypatch.setattr(desktop, "pyautogui", fake)
    monkeypatch.setattr(desktop.sys, "platform", platform)

    desktop._vscroll(200, 10, 20)  # 200 px = 2 notches

    moved = [call.moveTo(10, 20)] if platform == "win32" else []  # X11 presses each wheel button at the spot
    assert fake.mock_calls == [*moved, *(call.scroll(n, x=10, y=20) for n in turns)]


@pytest.mark.parametrize(
    "platform, delta_y, turns",
    [("win32", 300, [-360]), ("win32", -300, [360]), ("win32", 20, [-120]), ("linux", 300, [-1] * 3), ("linux", -20, [1])],
)
async def test_takeover_scroll_moves_the_pointer_and_sends_wheel_units(
    monkeypatch: pytest.MonkeyPatch, platform: str, delta_y: int, turns: list[int]
) -> None:
    """KAN-399: the live view's takeover scroll never moved the pointer, and on Windows sent raw clicks (3 of 120
    for a 300 px scroll). It goes through the agent's scroll rule: pointer first, then wheel units, down positive."""
    from unittest.mock import MagicMock, call

    from operon.executor import desktop
    from operon.executor.live_view import LiveViewMixin

    fake = MagicMock(FAILSAFE_POINTS=[(0, 0)])
    monkeypatch.setattr(desktop, "pyautogui", fake)
    monkeypatch.setattr(desktop.sys, "platform", platform)

    class Viewer(LiveViewMixin):
        _current_run_id = "run-1"
        _live_frame = None

        def _screen(self) -> dict[str, int]:
            return {"left": 0, "top": 0, "width": 1001, "height": 501}

    assert await Viewer().user_input("run-1", input_type="scroll", x_ratio=0.5, y_ratio=0.5, delta_y=delta_y)

    moved = [call.moveTo(500, 250)] if platform == "win32" else []  # X11 presses each wheel button at the spot
    assert fake.mock_calls == [*moved, *(call.scroll(n, x=500, y=250) for n in turns)]
