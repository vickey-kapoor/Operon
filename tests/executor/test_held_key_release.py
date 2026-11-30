"""KAN-292 review notes: one canonical held-key set on every executor, a masked release for the
keys that would fire a Windows hotkey, a release that never touches the global fail-safe flag,
and overlapping releases that do not break each other."""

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
        (["ctrl"], ["down:ctrl", "click", "up:ctrl"]),
        (["ctrl", "alt"], ["down:ctrl", "down:alt", "click", "up:alt", "up:ctrl"]),
        # Windows only (Sticky Keys after five shifts, the layout switch on ctrl+shift and alt+shift):
        # any shift gets an unbound key tapped while it is still down
        (["shift"], ["down:shift", "click", "down:f15", "up:f15", "up:shift"]),
        (["ctrl", "shift"], ["down:ctrl", "down:shift", "click", "down:f15", "up:f15", "up:shift", "up:ctrl"]),
        (["alt", "shift"], ["down:alt", "down:shift", "click", "down:f15", "up:f15", "up:shift", "up:alt"]),
        (["shift", "win"], ["down:shift", "down:win", "click", "down:f15", "up:f15", "up:win", "up:shift"]),
    ],
)
def test_a_release_that_would_fire_a_windows_hotkey_is_masked(keys: list[str], expected: list[str]) -> None:
    calls: list[str] = []
    with patch("operon.executor.desktop.pyautogui", _fake_pyautogui(calls)), patch(
        "operon.executor.desktop._is_windows", return_value=True
    ):
        _with_keys_held(keys, lambda: calls.append("click"))
    assert calls == expected


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        (["shift"], ["down:shift", "click", "up:shift"]),
        (["ctrl", "shift"], ["down:ctrl", "down:shift", "click", "up:shift", "up:ctrl"]),
        (["alt", "shift"], ["down:alt", "down:shift", "click", "down:ctrl", "up:ctrl", "up:shift", "up:alt"]),
    ],
)
def test_off_windows_only_a_lone_win_or_alt_is_masked(keys: list[str], expected: list[str]) -> None:
    calls: list[str] = []
    with patch("operon.executor.desktop.pyautogui", _fake_pyautogui(calls)), patch(
        "operon.executor.desktop._is_windows", return_value=False
    ):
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


def test_overlapping_releases_never_see_the_fail_safe_off_and_both_finish() -> None:
    both_in_key_up = threading.Barrier(2, timeout=5)
    released: list[str] = []
    fail_safe_seen: list[bool] = []
    fake = SimpleNamespace(FAILSAFE=True, keyDown=lambda k: None)

    def key_up(key: str) -> None:
        fail_safe_seen.append(fake.FAILSAFE)
        both_in_key_up.wait()  # only passes when the two releases really overlap
        released.append(key)

    def checked(key: str) -> None:
        raise AssertionError("the checked keyUp must not be used by a release")

    checked.__wrapped__ = key_up  # type: ignore[attr-defined]
    fake.keyUp = checked
    with patch("operon.executor.desktop.pyautogui", fake), patch("operon.executor.desktop._is_windows", return_value=False):
        threads = [threading.Thread(target=_with_keys_held, args=(["shift"], lambda: None)) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
        assert not any(thread.is_alive() for thread in threads)

    assert released == ["shift", "shift"]
    assert fail_safe_seen == [True, True]  # no release ever turned the process-wide flag off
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

    with patch("operon.executor.desktop.pyautogui", Fake()), patch("operon.executor.desktop._is_windows", return_value=True):
        task = asyncio.create_task(executor.execute(action))
        assert await asyncio.to_thread(in_mouse_down.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        let_go.set()
        assert await asyncio.to_thread(finished.wait, 5)
        for _ in range(100):  # the worker releases the keys right after mouseUp
            if len(up) >= 3:
                break
            await asyncio.sleep(0.05)

    assert down == ["shift", "ctrl", "f15"]  # ctrl+shift: a tapped f15 keeps the pair from switching layout
    assert up == ["f15", "ctrl", "shift"]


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


# ── KAN-292 round 8: the mask tap ────────────────────────────────


def _record_keybd(calls: list[str], *, fail_on: str | None = None):
    def keybd_event(vk: int, scan: int, flags: int, extra: int) -> None:
        name = f"{'up' if flags & 2 else 'down'}:vk{vk:#04x}"
        calls.append(name)
        if name == fail_on:
            raise OSError("keybd_event failed")

    return patch("operon.executor.desktop._keybd_event", return_value=keybd_event)


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        (["shift"], ["down:shift", "click", "down:vk0xe8", "up:vk0xe8", "up:shift"]),
        (["ctrl", "shift"], ["down:ctrl", "down:shift", "click", "down:vk0xe8", "up:vk0xe8", "up:shift", "up:ctrl"]),
    ],
)
def test_on_windows_a_shift_is_masked_with_the_unassigned_virtual_key_not_f15(keys, expected) -> None:
    """F15 is a real key that apps and global hotkeys receive; 0xE8 is assigned to nothing."""
    calls: list[str] = []
    with (
        patch("operon.executor.desktop.pyautogui", _fake_pyautogui(calls)),
        patch("operon.executor.desktop._is_windows", return_value=True),
        _record_keybd(calls),
    ):
        _with_keys_held(keys, lambda: calls.append("click"))
    assert calls == expected


def test_a_failed_virtual_key_tap_falls_back_to_f15(caplog) -> None:
    calls: list[str] = []
    with (
        patch("operon.executor.desktop.pyautogui", _fake_pyautogui(calls)),
        patch("operon.executor.desktop._is_windows", return_value=True),
        _record_keybd([], fail_on="down:vk0xe8"),
        caplog.at_level("WARNING", logger="operon.executor.desktop"),
    ):
        _with_keys_held(["shift"], lambda: calls.append("click"))
    assert calls == ["down:shift", "click", "down:f15", "up:f15", "up:shift"]
    assert "could not tap virtual key 0xE8" in caplog.text


def test_a_virtual_key_that_went_down_is_released_even_when_its_release_event_fails(caplog) -> None:
    calls: list[str] = []
    keybd: list[str] = []
    with (
        patch("operon.executor.desktop.pyautogui", _fake_pyautogui(calls)),
        patch("operon.executor.desktop._is_windows", return_value=True),
        _record_keybd(keybd, fail_on="up:vk0xe8"),
        caplog.at_level("WARNING", logger="operon.executor.desktop"),
    ):
        _with_keys_held(["shift"], lambda: calls.append("click"))
    assert keybd == ["down:vk0xe8", "up:vk0xe8"]
    assert calls == ["down:shift", "click", "up:shift"]  # the held key is let go regardless, f15 is not tapped too
    assert "could not release mask key 0xE8" in caplog.text


def _mask_fails(mask: str, *, on: str, error: BaseException) -> SimpleNamespace:
    calls: list[str] = []

    def down(key):
        calls.append(f"down:{key}")
        if on == "down" and key == mask:
            raise error

    def up(key):
        calls.append(f"up:{key}")
        if on == "up" and key == mask:
            raise error

    return SimpleNamespace(FAILSAFE=True, keyDown=down, keyUp=up, calls=calls)


def test_a_mask_key_whose_press_is_interrupted_is_still_released_and_so_are_the_held_keys() -> None:
    """A stop landing after the mask key went down must not leave it, or the held alt, down."""
    fake = _mask_fails("ctrl", on="down", error=KeyboardInterrupt())
    with patch("operon.executor.desktop.pyautogui", fake), patch("operon.executor.desktop._is_windows", return_value=False):
        with pytest.raises(KeyboardInterrupt):
            _with_keys_held(["alt"], lambda: fake.calls.append("click"))
    assert fake.calls == ["down:alt", "click", "down:ctrl", "up:ctrl", "up:alt"]


def test_a_mask_key_that_fails_to_release_still_lets_go_of_the_held_keys(caplog) -> None:
    fake = _mask_fails("ctrl", on="up", error=RuntimeError("keyUp failed"))
    with (
        patch("operon.executor.desktop.pyautogui", fake),
        patch("operon.executor.desktop._is_windows", return_value=False),
        caplog.at_level("WARNING", logger="operon.executor.desktop"),
    ):
        _with_keys_held(["alt"], lambda: fake.calls.append("click"))
    assert fake.calls == ["down:alt", "click", "down:ctrl", "up:ctrl", "up:alt"]
    assert "could not release mask key ctrl" in caplog.text


# ── KAN-292 round 8: pyautogui's undecorated release ─────────────


def test_a_pyautogui_without_wrapped_is_noticed(caplog) -> None:
    from operon.executor.desktop import _unchecked

    def plain(key):  # no __wrapped__
        return key

    with caplog.at_level("WARNING", logger="operon.executor.desktop"):
        assert _unchecked(plain) is plain
    assert "pyautogui.plain has no __wrapped__" in caplog.text


def test_the_undecorated_function_is_used_silently_when_it_exists(caplog) -> None:
    from operon.executor.desktop import _unchecked

    def inner(key):
        return key

    def outer(key):
        return inner(key)

    outer.__wrapped__ = inner
    with caplog.at_level("WARNING", logger="operon.executor.desktop"):
        assert _unchecked(outer) is inner
    assert caplog.text == ""


def test_the_installed_pyautogui_wraps_the_release_functions_with_functools_wraps() -> None:
    """The release path depends on ``__wrapped__`` (functools.wraps in pyautogui's own decorator).
    Importing pyautogui needs a display on Linux, so read the installed source instead: keyUp,
    keyDown and mouseUp are decorated, and the decorator uses functools.wraps."""
    import ast
    import importlib.util

    spec = importlib.util.find_spec("pyautogui")
    if spec is None or spec.origin is None:
        pytest.skip("pyautogui is not installed")
    with open(spec.origin, encoding="utf-8") as handle:
        tree = ast.parse(handle.read())
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}

    def decorators(node: ast.AST) -> list[str]:
        return [ast.unparse(d) for d in getattr(node, "decorator_list", [])]

    for name in ("keyUp", "keyDown", "mouseUp"):
        assert "_genericPyAutoGUIChecks" in decorators(functions[name]), f"pyautogui.{name} is no longer decorated"
    inner = [n for n in ast.walk(functions["_genericPyAutoGUIChecks"]) if isinstance(n, ast.FunctionDef) and n.name == "wrapper"]
    assert inner and any(d.startswith("functools.wraps") for d in decorators(inner[0]))


@pytest.mark.asyncio
async def test_a_browser_drag_whose_mouse_down_is_cancelled_still_releases_the_button(tmp_path) -> None:
    """``mouse.down()`` is inside the try that calls ``mouse.up()``: a stop landing after the button
    went down but before ``down`` returned must not leave it pressed."""
    import asyncio

    started = asyncio.Event()
    events: list[str] = []

    async def mouse_down() -> None:
        events.append("down")
        started.set()
        await asyncio.sleep(30)

    async def mouse_up() -> None:
        events.append("up")

    page = SimpleNamespace(
        mouse=SimpleNamespace(move=AsyncMock(), down=mouse_down, up=mouse_up),
        keyboard=SimpleNamespace(down=AsyncMock(), up=AsyncMock()),
    )
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True)
    executor._current_page = AsyncMock(return_value=page)
    executor._capture_after = AsyncMock(return_value=None)
    action = AgentAction(action_type=ActionType.DRAG, x=1, y=2, x_end=30, y_end=40, modifiers=["shift"])

    task = asyncio.create_task(executor.execute(action))
    await asyncio.wait_for(started.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert events == ["down", "up"]
    page.keyboard.up.assert_awaited_once_with("Shift")


def _tab_executor(tmp_path, *, opens_tab: bool):
    first, new_tab = SimpleNamespace(name="first"), SimpleNamespace(name="new_tab", url="https://e.test/", wait_for_load_state=AsyncMock())
    context = SimpleNamespace(pages=[first])
    first.mouse = SimpleNamespace(click=AsyncMock(side_effect=lambda *a, **k: context.pages.append(new_tab) if opens_tab else None))
    first.keyboard = SimpleNamespace(down=AsyncMock(), up=AsyncMock())
    first.wait_for_load_state = AsyncMock()
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True)
    executor._current_page = AsyncMock(return_value=first)
    executor._capture_after = AsyncMock(return_value=None)
    executor._ensure_open_page = AsyncMock()
    executor._follow_in_live_view = AsyncMock()
    from operon.executor.browser_native import _BrowserSession

    session = _BrowserSession.__new__(_BrowserSession)
    session.page, session.context = first, context
    executor._sessions["r1"] = session
    executor.set_current_run_id("r1")
    return executor, session, first, new_tab


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["ctrl", "win"])
async def test_a_ctrl_or_os_key_click_that_opens_a_tab_stays_on_the_current_page(tmp_path, key: str) -> None:
    executor, session, first, _ = _tab_executor(tmp_path, opens_tab=True)

    result = await executor.execute(_click(key))

    assert result.success is True
    assert session.page is first
    assert "background tab was opened" in result.detail


@pytest.mark.asyncio
async def test_a_ctrl_click_that_opens_nothing_says_nothing_about_a_tab(tmp_path) -> None:
    executor, session, first, _ = _tab_executor(tmp_path, opens_tab=False)

    result = await executor.execute(_click("ctrl"))

    assert session.page is first
    assert "background tab" not in result.detail


@pytest.mark.asyncio
async def test_a_plain_click_that_opens_a_tab_still_adopts_it(tmp_path) -> None:
    executor, session, _, new_tab = _tab_executor(tmp_path, opens_tab=True)

    result = await executor.execute(AgentAction(action_type=ActionType.CLICK, x=1, y=2))

    assert session.page is new_tab
    assert "background tab" not in result.detail
