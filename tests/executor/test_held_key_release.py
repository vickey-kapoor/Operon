"""KAN-292 review notes: one canonical held-key set on every executor, a masked lone Win/Alt
release, a plain click that touches no global state, and a release block that is thread-safe."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from operon.environments.osworld import pyautogui_snippet
from operon.executor.browser_native import NativeBrowserExecutor
from operon.executor.desktop import _held_keys, _with_keys_held
from operon.models.policy import ActionType, AgentAction

# every allowed spelling -> (pyautogui name, Playwright name)
SPELLINGS = {
    "shift": ("shift", "Shift"), "shiftleft": ("shift", "Shift"), "Shift_Right": ("shift", "Shift"),
    "ctrl": ("ctrl", "Control"), "control": ("ctrl", "Control"), "ctrlright": ("ctrl", "Control"),
    "alt": ("alt", "Alt"), "option": ("alt", "Alt"), "altleft": ("alt", "Alt"),
    "win": ("win", "Meta"), "windows": ("win", "Meta"), "command": ("win", "Meta"),
    "cmd": ("win", "Meta"), "super": ("win", "Meta"), "meta": ("win", "Meta"), "winleft": ("win", "Meta"),
    # xdotool-style names, the ones Claude's computer-use tool sends
    "Shift_L": ("shift", "Shift"), "SHIFT_R": ("shift", "Shift"),
    "Control_L": ("ctrl", "Control"), "control_r": ("ctrl", "Control"),
    "Alt_L": ("alt", "Alt"), "Alt_R": ("alt", "Alt"),
    "Super_L": ("win", "Meta"), "Super_R": ("win", "Meta"),
    "Meta_L": ("win", "Meta"), "Meta_R": ("win", "Meta"),
}


def _click(*mods: str) -> AgentAction:
    return AgentAction(action_type=ActionType.CLICK, x=1, y=2, modifiers=list(mods))


@pytest.mark.parametrize("spelling", sorted(SPELLINGS))
def test_every_allowed_spelling_is_pressed_with_a_name_the_desktop_has(spelling: str) -> None:
    keys, refusal = _held_keys(_click(spelling))
    assert refusal is None
    assert keys == [SPELLINGS[spelling][0]]


@pytest.mark.parametrize("spelling", sorted(SPELLINGS))
def test_every_allowed_spelling_is_pressed_with_a_name_the_vm_has(spelling: str) -> None:
    snippet = pyautogui_snippet(_click(spelling))
    assert f"pyautogui.keyDown({SPELLINGS[spelling][0]!r})" in snippet


@pytest.mark.asyncio
@pytest.mark.parametrize("spelling", sorted(SPELLINGS))
async def test_every_allowed_spelling_is_pressed_with_a_name_playwright_has(tmp_path, spelling: str) -> None:
    downs: list[str] = []

    async def down(name):
        downs.append(name)

    page = SimpleNamespace(
        mouse=SimpleNamespace(click=AsyncMock(), move=AsyncMock(), wheel=AsyncMock()),
        keyboard=SimpleNamespace(down=down, up=AsyncMock(), press=AsyncMock()),
        wait_for_load_state=AsyncMock(),
    )
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True)
    executor._current_page = AsyncMock(return_value=page)
    executor._capture_after = AsyncMock(return_value=None)
    executor._adopt_new_tab_if_opened = AsyncMock()

    result = await executor.execute(_click(spelling))

    assert result.success is True
    assert downs == [SPELLINGS[spelling][1]]


def test_the_vm_snippet_releases_each_key_in_its_own_try() -> None:
    snippet = pyautogui_snippet(_click("Control", "Shift"))
    assert "        try: pyautogui.keyUp(_k)" in snippet
    assert "        except Exception: pass" in snippet


def _fake_pyautogui(calls: list[str]) -> SimpleNamespace:
    return SimpleNamespace(
        FAILSAFE=True,
        keyDown=lambda k: calls.append(f"down:{k}"),
        keyUp=lambda k: calls.append(f"up:{k}"),
    )


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        (["win"], ["down:win", "click", "down:ctrl", "up:ctrl", "up:win"]),
        (["alt"], ["down:alt", "click", "down:ctrl", "up:ctrl", "up:alt"]),
        (["ctrl", "win"], ["down:ctrl", "down:win", "click", "up:win", "up:ctrl"]),
        (["shift"], ["down:shift", "click", "up:shift"]),
    ],
)
def test_a_lone_win_or_alt_release_is_masked_with_a_ctrl_tap(keys: list[str], expected: list[str]) -> None:
    calls: list[str] = []
    with patch("operon.executor.desktop.pyautogui", _fake_pyautogui(calls)):
        _with_keys_held(keys, lambda: calls.append("click"))
    assert calls == expected


def test_a_plain_click_never_writes_the_fail_safe() -> None:
    writes: list[bool] = []

    class Fake:
        FAILSAFE = True
        keyDown = staticmethod(lambda k: None)
        keyUp = staticmethod(lambda k: None)

        def __setattr__(self, name, value):
            if name == "FAILSAFE":
                writes.append(value)
            object.__setattr__(self, name, value)

    with patch("operon.executor.desktop.pyautogui", Fake()):
        _with_keys_held([], lambda: None)
    assert writes == []


def test_overlapping_releases_leave_the_fail_safe_on() -> None:
    gates = {"first": threading.Event(), "second": threading.Event()}
    entered = threading.Event()
    second_released = threading.Event()
    fake = SimpleNamespace(FAILSAFE=True, keyDown=lambda k: None)

    def key_up(key: str) -> None:
        if threading.current_thread().name == "first":
            entered.set()
        else:
            second_released.set()
        gates[threading.current_thread().name].wait(timeout=5)

    fake.keyUp = key_up
    with patch("operon.executor.desktop.pyautogui", fake):
        first = threading.Thread(target=_with_keys_held, args=(["shift"], lambda: None), name="first")
        second = threading.Thread(target=_with_keys_held, args=(["shift"], lambda: None), name="second")
        first.start()
        assert entered.wait(timeout=5)
        second.start()
        # Without the lock the second reaches keyUp at once (event-driven: it sets the event, taking
        # well under 0.05 s here) and holds FAILSAFE=False as "the original". With the lock it waits,
        # and this 0.3 s (several times that) is only the window in which it must stay out.
        second_released.wait(timeout=0.3)
        gates["first"].set()
        first.join(timeout=5)
        gates["second"].set()  # the second restores last
        second.join(timeout=5)
    assert fake.FAILSAFE is True


@pytest.mark.asyncio
@pytest.mark.parametrize("action_type", [ActionType.SCROLL, ActionType.RIGHT_CLICK])
async def test_a_refused_held_key_makes_no_mouse_call_and_takes_no_screenshot(tmp_path, action_type) -> None:
    mouse = SimpleNamespace(click=AsyncMock(), move=AsyncMock(), wheel=AsyncMock())
    page = SimpleNamespace(
        mouse=mouse, keyboard=SimpleNamespace(down=AsyncMock(), up=AsyncMock(), press=AsyncMock()),
        screenshot=AsyncMock(), wait_for_load_state=AsyncMock(),
    )
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True)
    executor._current_page = AsyncMock(return_value=page)
    executor._capture_after = AsyncMock(return_value=None)

    extra = {"scroll_amount": -300} if action_type is ActionType.SCROLL else {}
    result = await executor.execute(
        AgentAction(action_type=action_type, x=10, y=20, modifiers=["Alt", "F4"], **extra)
    )

    assert result.success is False
    assert not (mouse.click.await_count or mouse.move.await_count or mouse.wheel.await_count)
    page.screenshot.assert_not_awaited()


# KAN-292 round 5: a stop cancels the awaiting task, never the worker thread, so every key the
# worker pressed must be released by the worker itself.


@pytest.mark.asyncio
async def test_a_drag_stopped_mid_press_still_releases_every_held_key(tmp_path) -> None:
    import asyncio

    from operon.executor.desktop import DesktopExecutor

    down: list[str] = []
    up: list[str] = []
    in_mouse_down = threading.Event()
    let_go = threading.Event()
    finished = threading.Event()

    def mouse_down() -> None:
        in_mouse_down.set()
        let_go.wait(5)

    class Fake:
        FAILSAFE = True
        KEYBOARD_KEYS = ["shift", "ctrl", "alt", "win"]
        keyDown = staticmethod(down.append)
        keyUp = staticmethod(up.append)
        moveTo = staticmethod(lambda *a, **k: None)
        mouseDown = staticmethod(mouse_down)
        mouseUp = staticmethod(lambda: finished.set())

    with patch("operon.executor.desktop._set_dpi_awareness"):
        executor = DesktopExecutor(artifact_dir=tmp_path)
    executor._capture_after = AsyncMock(return_value=None)
    executor._click_preamble = AsyncMock(return_value=(None, 1.0))
    action = AgentAction(action_type=ActionType.DRAG, x=1, y=2, x_end=30, y_end=40, modifiers=["shift", "ctrl"])

    with patch("operon.executor.desktop.pyautogui", Fake()):
        task = asyncio.create_task(executor.execute(action))
        assert await asyncio.to_thread(in_mouse_down.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        let_go.set()
        assert await asyncio.to_thread(finished.wait, 5)
        for _ in range(100):  # the worker releases the keys right after mouseUp
            if len(up) >= 2:
                break
            await asyncio.sleep(0.05)

    assert down == ["shift", "ctrl"]
    assert up == ["ctrl", "shift"]


@pytest.mark.asyncio
async def test_a_browser_key_whose_press_is_cancelled_is_still_released(tmp_path) -> None:
    import asyncio

    from operon.executor.browser_native import _keys_held

    ups: list[str] = []
    started = asyncio.Event()

    async def down(name: str) -> None:
        started.set()
        await asyncio.sleep(30)

    async def up(name: str) -> None:
        ups.append(name)

    page = SimpleNamespace(keyboard=SimpleNamespace(down=down, up=up))

    async def run() -> None:
        async with _keys_held(page, AgentAction(action_type=ActionType.CLICK, x=1, y=2, modifiers=["shift"])):
            pass

    task = asyncio.create_task(run())
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert ups == ["Shift"]
