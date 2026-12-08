from __future__ import annotations

import io
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image

from operon.agent.perception.settle import SIGNATURE_SIZE
from operon.executor.browser_native import NativeBrowserExecutor, _BrowserSession
from operon.models.common import FailureCategory
from operon.models.execution import ExecutedAction
from operon.models.policy import ActionType, AgentAction


@pytest.fixture(autouse=True)
def _no_window_settle_delays(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests fake the browser, so skip the real-window pauses (1.5 s per headed launch) and the
    PowerShell Chrome-process listing a headed launch runs on Windows (~0.5 s, and a real subprocess)."""
    monkeypatch.setattr(NativeBrowserExecutor, "_foreground_settle_s", 0.0)
    monkeypatch.setattr(NativeBrowserExecutor, "_focus_retry_s", 0.0)
    monkeypatch.setattr(NativeBrowserExecutor, "_chrome_process_ids", staticmethod(lambda _path: set()))


@pytest.mark.asyncio
async def test_close_session_finalizes_single_recorded_video(tmp_path: Path) -> None:
    video_dir = tmp_path / "run-1" / "session_video"
    video_dir.mkdir(parents=True)
    raw_video = video_dir / "playwright-video.webm"
    raw_video.write_bytes(b"video")

    session = _BrowserSession(
        playwright=SimpleNamespace(stop=AsyncMock()),
        browser=SimpleNamespace(close=AsyncMock()),
        context=SimpleNamespace(close=AsyncMock()),
        page=object(),
        video_dir=video_dir,
    )
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True, record_video=True)

    await executor._close_session(session)

    assert not raw_video.exists()
    assert (video_dir / "session.webm").exists()
    session.context.close.assert_awaited_once()
    session.browser.close.assert_awaited_once()
    session.playwright.stop.assert_awaited_once()


@pytest.mark.asyncio
async def test_ensure_session_enables_recording_for_all_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPERON_TEST_SAFE_MODE", raising=False)

    class FakePage:
        url = "about:blank"

        def __init__(self) -> None:
            self.bring_to_front = AsyncMock()
            self.goto = AsyncMock()
            self.evaluate = AsyncMock()
            self.keyboard = SimpleNamespace(press=AsyncMock())
            self.wait_for_load_state = AsyncMock()
            self.on = lambda *_args, **_kwargs: None

    class FakeContext:
        def __init__(self) -> None:
            self.page = FakePage()

        async def new_page(self):
            return self.page

    class FakeBrowser:
        def __init__(self) -> None:
            self.new_context = AsyncMock(side_effect=self._new_context)
            self.context_kwargs = None

        async def _new_context(self, **kwargs):
            self.context_kwargs = kwargs
            return FakeContext()

    class FakePlaywright:
        def __init__(self) -> None:
            self.browser = FakeBrowser()
            self.chromium = SimpleNamespace(
                launch=AsyncMock(return_value=self.browser),
                executable_path="C:\\playwright\\chrome.exe",
            )

    class FakeManager:
        def __init__(self) -> None:
            self.playwright = FakePlaywright()

        async def start(self):
            return self.playwright

    manager = FakeManager()
    fake_module = SimpleNamespace(async_playwright=lambda: manager)
    monkeypatch.setitem(__import__("sys").modules, "playwright.async_api", fake_module)

    executor = NativeBrowserExecutor(
        artifact_dir=tmp_path,
        viewport_width=1920,
        viewport_height=1080,
        headless=False,
    )
    executor._bring_browser_to_foreground = AsyncMock()
    executor._detect_browser_pid = lambda *_args: 4321

    session = await executor._ensure_session("run-123")

    assert session.video_dir == tmp_path / "run-123" / "session_video"
    assert session.browser_pid == 4321
    assert session.video_dir.exists()
    assert manager.playwright.browser.context_kwargs["viewport"] == {"width": 1920, "height": 1080}
    assert manager.playwright.browser.context_kwargs["record_video_dir"] == str(session.video_dir)
    assert manager.playwright.browser.context_kwargs["record_video_size"] == {"width": 1920, "height": 1080}
    manager.playwright.chromium.launch.assert_awaited_once_with(
        headless=False,
        args=["--window-size=1920,1080", "--window-position=0,0"],
    )
    session.page.bring_to_front.assert_awaited_once()
    session.page.keyboard.press.assert_awaited_once_with("Control+0")
    executor._bring_browser_to_foreground.assert_awaited_once_with(4321)


@pytest.mark.asyncio
async def test_ensure_session_uses_per_run_headless_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class FakePage:
        url = "about:blank"

        def __init__(self) -> None:
            self.bring_to_front = AsyncMock()
            self.goto = AsyncMock()
            self.evaluate = AsyncMock()
            self.keyboard = SimpleNamespace(press=AsyncMock())
            self.wait_for_load_state = AsyncMock()
            self.on = lambda *_args, **_kwargs: None

    class FakeContext:
        def __init__(self) -> None:
            self.page = FakePage()

        async def new_page(self):
            return self.page

    class FakeBrowser:
        def __init__(self) -> None:
            self.new_context = AsyncMock(return_value=FakeContext())

    class FakePlaywright:
        def __init__(self) -> None:
            self.browser = FakeBrowser()
            self.chromium = SimpleNamespace(
                launch=AsyncMock(return_value=self.browser),
                executable_path="C:\\playwright\\chrome.exe",
            )

    class FakeManager:
        def __init__(self) -> None:
            self.playwright = FakePlaywright()

        async def start(self):
            return self.playwright

    manager = FakeManager()
    fake_module = SimpleNamespace(async_playwright=lambda: manager)
    monkeypatch.setitem(__import__("sys").modules, "playwright.async_api", fake_module)

    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=False, viewport_width=1440, viewport_height=900)
    executor.configure_run("run-override", headless=True)

    await executor._ensure_session("run-override")

    manager.playwright.chromium.launch.assert_awaited_once_with(
        headless=True,
        args=["--window-size=1440,900", "--window-position=0,0"],
    )


@pytest.mark.asyncio
async def test_ensure_session_closes_stale_sessions_before_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPERON_TEST_SAFE_MODE", raising=False)

    class FakePage:
        url = "about:blank"

        def __init__(self) -> None:
            self.bring_to_front = AsyncMock()
            self.goto = AsyncMock()
            self.evaluate = AsyncMock()
            self.keyboard = SimpleNamespace(press=AsyncMock())
            self.wait_for_load_state = AsyncMock()
            self.on = lambda *_args, **_kwargs: None

    class FakeContext:
        def __init__(self) -> None:
            self.page = FakePage()

        async def new_page(self):
            return self.page

    class FakeBrowser:
        def __init__(self) -> None:
            self.new_context = AsyncMock(return_value=FakeContext())

    class FakePlaywright:
        def __init__(self) -> None:
            self.browser = FakeBrowser()
            self.chromium = SimpleNamespace(
                launch=AsyncMock(return_value=self.browser),
                executable_path="C:\\playwright\\chrome.exe",
            )

    class FakeManager:
        def __init__(self) -> None:
            self.playwright = FakePlaywright()

        async def start(self):
            return self.playwright

    manager = FakeManager()
    fake_module = SimpleNamespace(async_playwright=lambda: manager)
    monkeypatch.setitem(__import__("sys").modules, "playwright.async_api", fake_module)

    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=False)
    stale_session = _BrowserSession(
        playwright=SimpleNamespace(stop=AsyncMock()),
        browser=SimpleNamespace(close=AsyncMock()),
        context=SimpleNamespace(close=AsyncMock()),
        page=object(),
        video_dir=None,
        browser_pid=None,
    )
    executor._sessions["run-old"] = stale_session
    executor.configure_run("run-old", headless=False)
    executor._bring_browser_to_foreground = AsyncMock()
    executor._detect_browser_pid = lambda *_args: 99

    await executor._ensure_session("run-new")

    assert "run-old" not in executor._sessions
    stale_session.context.close.assert_awaited_once()
    stale_session.browser.close.assert_awaited_once()
    stale_session.playwright.stop.assert_awaited_once()
    assert "run-new" in executor._sessions
    executor._bring_browser_to_foreground.assert_awaited_once_with(99)


@pytest.mark.asyncio
async def test_ensure_session_forces_headless_in_test_safe_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakePage:
        url = "about:blank"

        def __init__(self) -> None:
            self.bring_to_front = AsyncMock()
            self.goto = AsyncMock()
            self.evaluate = AsyncMock()
            self.keyboard = SimpleNamespace(press=AsyncMock())
            self.wait_for_load_state = AsyncMock()
            self.on = lambda *_args, **_kwargs: None

    class FakeContext:
        def __init__(self) -> None:
            self.page = FakePage()

        async def new_page(self):
            return self.page

    class FakeBrowser:
        def __init__(self) -> None:
            self.new_context = AsyncMock(return_value=FakeContext())
            self.context_kwargs = None

        async def _new_context(self, **kwargs):
            self.context_kwargs = kwargs
            return FakeContext()

    class FakePlaywright:
        def __init__(self) -> None:
            self.browser = FakeBrowser()
            self.chromium = SimpleNamespace(launch=AsyncMock(return_value=self.browser))

    class FakeManager:
        def __init__(self) -> None:
            self.playwright = FakePlaywright()

        async def start(self):
            return self.playwright

    manager = FakeManager()
    fake_module = SimpleNamespace(async_playwright=lambda: manager)
    monkeypatch.setitem(__import__("sys").modules, "playwright.async_api", fake_module)
    monkeypatch.setenv("OPERON_TEST_SAFE_MODE", "true")

    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=False, viewport_width=1440, viewport_height=900)

    await executor._ensure_session("run-safe")

    manager.playwright.chromium.launch.assert_awaited_once_with(
        headless=True,
        args=["--window-size=1440,900", "--window-position=0,0"],
    )


@pytest.mark.asyncio
async def test_bring_browser_to_foreground_retries_until_success(tmp_path: Path) -> None:
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=False)
    attempts = {"count": 0}

    def fake_focus() -> bool:
        attempts["count"] += 1
        return attempts["count"] >= 3

    executor._focus_browser_window = lambda _pid=None: fake_focus()

    await executor._bring_browser_to_foreground()

    assert attempts["count"] == 3


@pytest.mark.asyncio
async def test_bring_browser_to_foreground_uses_app_activate_fallback(tmp_path: Path) -> None:
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=False)
    executor._focus_browser_window = lambda _pid=None: False
    executor._app_activate_browser_window = Mock(return_value=True)  # type: ignore[method-assign]

    await executor._bring_browser_to_foreground()

    executor._app_activate_browser_window.assert_called_once()  # type: ignore[attr-defined]


def test_recorded_video_path_prefers_finalized_session_name(tmp_path: Path) -> None:
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True)
    video_dir = tmp_path / "run-xyz" / "session_video"
    video_dir.mkdir(parents=True)
    final_path = video_dir / "session.webm"
    final_path.write_bytes(b"video")

    assert executor.recorded_video_path_for_run("run-xyz") == final_path


@pytest.mark.asyncio
async def test_launch_app_reports_opened_browser_session_for_fresh_run(tmp_path: Path) -> None:
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=False)
    executor.set_current_run_id("run-fresh")
    executor._fresh_session_run_id = "run-fresh"
    executor._current_page = AsyncMock(return_value=SimpleNamespace())
    executor._capture_after = AsyncMock(return_value=str(tmp_path / "after.png"))

    result = await executor.execute(AgentAction(action_type=ActionType.LAUNCH_APP, text="browser"))

    assert result.success is True
    assert result.detail == "Opened browser session"


@pytest.mark.asyncio
async def test_click_uses_target_context_center_when_coordinates_missing(tmp_path: Path) -> None:
    mouse = SimpleNamespace(click=AsyncMock())
    page = SimpleNamespace(mouse=mouse, wait_for_load_state=AsyncMock())
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True)
    executor._current_page = AsyncMock(return_value=page)
    executor._capture_after = AsyncMock(return_value=str(tmp_path / "after.png"))

    result = await executor.execute(
        AgentAction(
            action_type=ActionType.CLICK,
            target_element_id="search_input",
            target_context={
                "intent": {"action": "click", "target_text": "Search", "expected_element_types": ["input"]},
                "original_target": {
                    "element_id": "search_input",
                    "element_type": "input",
                    "primary_name": "Search",
                    "x": 100,
                    "y": 200,
                    "width": 80,
                    "height": 20,
                },
                "selected_candidate_evidence": {
                    "element_id": "search_input",
                    "element_type": "input",
                    "primary_name": "Search",
                    "total_score": 1.0,
                    "matched_signals": [],
                    "rejected_by": [],
                    "action_compatible": True,
                    "exact_semantic_match": True,
                    "uses_unlabeled_fallback": False,
                    "nearest_matched_text_candidate_id": None,
                    "spatial_grounding_contributed": False,
                    "confidence_band": "high",
                },
            },
        )
    )

    assert result.success is True
    mouse.click.assert_awaited_once_with(140, 210)


@pytest.mark.asyncio
async def test_press_key_focuses_target_context_before_keypress(tmp_path: Path) -> None:
    mouse = SimpleNamespace(click=AsyncMock())
    keyboard = SimpleNamespace(press=AsyncMock())
    page = SimpleNamespace(mouse=mouse, keyboard=keyboard, wait_for_load_state=AsyncMock())
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True)
    executor._current_page = AsyncMock(return_value=page)
    executor._capture_after = AsyncMock(return_value=str(tmp_path / "after.png"))

    result = await executor.execute(
        AgentAction(
            action_type=ActionType.PRESS_KEY,
            key="Enter",
            target_element_id="search_input",
            target_context={
                "intent": {"action": "click", "target_text": "Search", "expected_element_types": ["input"]},
                "original_target": {
                    "element_id": "search_input",
                    "element_type": "input",
                    "primary_name": "Search",
                    "x": 50,
                    "y": 60,
                    "width": 100,
                    "height": 40,
                },
                "selected_candidate_evidence": {
                    "element_id": "search_input",
                    "element_type": "input",
                    "primary_name": "Search",
                    "total_score": 1.0,
                    "matched_signals": [],
                    "rejected_by": [],
                    "action_compatible": True,
                    "exact_semantic_match": True,
                    "uses_unlabeled_fallback": False,
                    "nearest_matched_text_candidate_id": None,
                    "spatial_grounding_contributed": False,
                    "confidence_band": "high",
                },
            },
        )
    )

    assert result.success is True
    mouse.click.assert_awaited_once_with(100, 80)
    keyboard.press.assert_awaited_once_with("Enter")


@pytest.mark.asyncio
async def test_type_enters_text_without_clear_before_typing(tmp_path: Path) -> None:
    mouse = SimpleNamespace(click=AsyncMock())
    keyboard = SimpleNamespace(type=AsyncMock(), press=AsyncMock())
    page = SimpleNamespace(mouse=mouse, keyboard=keyboard, wait_for_load_state=AsyncMock())
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True)
    executor._current_page = AsyncMock(return_value=page)
    executor._capture_after = AsyncMock(return_value=str(tmp_path / "after.png"))

    result = await executor.execute(
        AgentAction(
            action_type=ActionType.TYPE,
            target_element_id="search_input",
            text="MacBook under $2000",
            press_enter=True,
            target_context={
                "intent": {"action": "type", "target_text": "Search", "expected_element_types": ["input"]},
                "original_target": {
                    "element_id": "search_input",
                    "element_type": "input",
                    "primary_name": "Search",
                    "x": 50,
                    "y": 60,
                    "width": 100,
                    "height": 40,
                },
                "selected_candidate_evidence": {
                    "element_id": "search_input",
                    "element_type": "input",
                    "primary_name": "Search",
                    "total_score": 1.0,
                    "matched_signals": [],
                    "rejected_by": [],
                    "action_compatible": True,
                    "exact_semantic_match": True,
                    "uses_unlabeled_fallback": False,
                    "nearest_matched_text_candidate_id": None,
                    "spatial_grounding_contributed": False,
                    "confidence_band": "high",
                },
            },
        )
    )

    assert result.success is True
    mouse.click.assert_awaited_once_with(100, 80)
    keyboard.type.assert_awaited_once_with("MacBook under $2000")
    keyboard.press.assert_awaited_once_with("Enter")


@pytest.mark.asyncio
async def test_type_clears_before_typing_when_requested(tmp_path: Path) -> None:
    keyboard = SimpleNamespace(type=AsyncMock(), press=AsyncMock())
    page = SimpleNamespace(mouse=SimpleNamespace(click=AsyncMock()), keyboard=keyboard, wait_for_load_state=AsyncMock())
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True)
    executor._current_page = AsyncMock(return_value=page)
    executor._capture_after = AsyncMock(return_value=str(tmp_path / "after.png"))

    result = await executor.execute(
        AgentAction(
            action_type=ActionType.TYPE,
            x=10,
            y=20,
            text="updated query",
            clear_before_typing=True,
        )
    )

    assert result.success is True
    assert keyboard.press.await_args_list[0].args == ("Control+A",)
    assert keyboard.press.await_args_list[1].args == ("Backspace",)
    keyboard.type.assert_awaited_once_with("updated query")


# ── vision-only contract tests ────────────────────────────────────
#
# Per project invariants, the executor's action paths must NOT consult the DOM
# (no selectors, no elementFromPoint, no element-name heuristics). These
# tests lock the contract so future regressions are caught.


@pytest.mark.asyncio
async def test_click_rejects_selector_only_action(tmp_path: Path) -> None:
    """A CLICK with only a CSS selector and no coordinates must fail —
    the executor no longer falls back to page.locator()."""
    from operon.models.common import FailureCategory

    locator_called: list[str] = []
    page = SimpleNamespace(
        mouse=SimpleNamespace(click=AsyncMock()),
        wait_for_load_state=AsyncMock(),
        locator=lambda sel: locator_called.append(sel) or Mock(),
    )
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True)
    executor._current_page = AsyncMock(return_value=page)
    executor._capture_after = AsyncMock(return_value=str(tmp_path / "after.png"))

    result = await executor.execute(
        AgentAction(action_type=ActionType.CLICK, selector="#submit-button")
    )

    assert result.success is False
    assert result.failure_category is FailureCategory.EXECUTION_TARGET_NOT_FOUND
    assert "x,y coordinates" in result.detail
    assert locator_called == [], "page.locator must NOT be called in vision-only CLICK path"
    page.mouse.click.assert_not_awaited()


@pytest.mark.asyncio
async def test_type_does_not_consult_dom_via_element_from_point(tmp_path: Path) -> None:
    """The TYPE path must not call page.evaluate_handle('document.elementFromPoint(...)')
    or page.evaluate. A clean atomic mouse.click + keyboard.type sequence is the
    only allowed primitive."""
    mouse = SimpleNamespace(click=AsyncMock())
    keyboard = SimpleNamespace(type=AsyncMock(), press=AsyncMock())
    evaluate = AsyncMock()
    evaluate_handle = AsyncMock()
    page = SimpleNamespace(
        mouse=mouse,
        keyboard=keyboard,
        evaluate=evaluate,
        evaluate_handle=evaluate_handle,
        wait_for_load_state=AsyncMock(),
    )
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True)
    executor._current_page = AsyncMock(return_value=page)
    executor._capture_after = AsyncMock(return_value=str(tmp_path / "after.png"))

    result = await executor.execute(
        AgentAction(action_type=ActionType.TYPE, x=200, y=300, text="alice@example.com"),
    )

    assert result.success is True
    mouse.click.assert_awaited_once_with(200, 300)
    keyboard.type.assert_awaited_once_with("alice@example.com")
    # No DOM consultation, even though the text contains "@" (the old email heuristic).
    evaluate.assert_not_awaited()
    evaluate_handle.assert_not_awaited()


@pytest.mark.asyncio
async def test_type_no_coords_uses_bare_keyboard_type(tmp_path: Path) -> None:
    """When TYPE arrives without coordinates the executor must NOT click anywhere
    (relying on prior focus) and must NOT consult the DOM."""
    mouse = SimpleNamespace(click=AsyncMock())
    keyboard = SimpleNamespace(type=AsyncMock(), press=AsyncMock())
    evaluate_handle = AsyncMock()
    page = SimpleNamespace(
        mouse=mouse,
        keyboard=keyboard,
        evaluate_handle=evaluate_handle,
        wait_for_load_state=AsyncMock(),
    )
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True)
    executor._current_page = AsyncMock(return_value=page)
    executor._capture_after = AsyncMock(return_value=str(tmp_path / "after.png"))

    result = await executor.execute(
        AgentAction(action_type=ActionType.TYPE, text="hello"),
    )

    assert result.success is True
    mouse.click.assert_not_awaited()
    keyboard.type.assert_awaited_once_with("hello")
    evaluate_handle.assert_not_awaited()


# ── CDP port invariant tests ─────────────────────────────────────────────────


def _make_fake_playwright_manager(monkeypatch: pytest.MonkeyPatch, viewport_width: int = 1920, viewport_height: int = 1080):
    """Return a (manager, executor) pair wired up with a fake Playwright."""

    class FakePage:
        url = "about:blank"

        def __init__(self) -> None:
            self.bring_to_front = AsyncMock()
            self.goto = AsyncMock()
            self.evaluate = AsyncMock()
            self.keyboard = SimpleNamespace(press=AsyncMock())
            self.wait_for_load_state = AsyncMock()
            self.on = lambda *_args, **_kwargs: None

    class FakeContext:
        def __init__(self) -> None:
            self.page = FakePage()
            self.close = AsyncMock()

        async def new_page(self):
            return self.page

    class FakeBrowser:
        def __init__(self) -> None:
            self.new_context = AsyncMock(return_value=FakeContext())
            self.close = AsyncMock()

    class FakePlaywright:
        def __init__(self) -> None:
            self.browser = FakeBrowser()
            self.chromium = SimpleNamespace(
                launch=AsyncMock(return_value=self.browser),
                executable_path="C:\\playwright\\chrome.exe",
            )
            self.stop = AsyncMock()

    class FakeManager:
        def __init__(self) -> None:
            self.playwright = FakePlaywright()

        async def start(self):
            return self.playwright

    manager = FakeManager()
    fake_module = SimpleNamespace(async_playwright=lambda: manager)
    monkeypatch.setitem(__import__("sys").modules, "playwright.async_api", fake_module)
    monkeypatch.delenv("OPERON_TEST_SAFE_MODE", raising=False)

    tmp = Path(tempfile.mkdtemp())
    executor = NativeBrowserExecutor(
        artifact_dir=tmp, headless=False, viewport_width=viewport_width, viewport_height=viewport_height
    )
    executor._bring_browser_to_foreground = AsyncMock()
    executor._detect_browser_pid = lambda *_args: 1234
    return manager, executor


@pytest.mark.asyncio
async def test_batch_launch_opens_no_debug_port(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A batch Chromium never opens a CDP debug port: nothing attaches to it, and an
    open port would let any local process read and drive the agent's browser."""
    for env_value in ("true", "false", None):
        monkeypatch.delenv("OPERON_COMMAND_CENTER_MODE", raising=False)
        if env_value is not None:
            monkeypatch.setenv("OPERON_COMMAND_CENTER_MODE", env_value)

        manager, executor = _make_fake_playwright_manager(monkeypatch)
        await executor._ensure_session(f"run-cdp-{env_value}")

        call_kwargs = manager.playwright.chromium.launch.call_args
        assert call_kwargs is not None, f"launch not called for env={env_value}"
        launch_args: list[str] = call_kwargs.kwargs.get("args", [])
        assert not any(a.startswith("--remote-debugging") for a in launch_args), (
            f"batch launch opened a debug port: {launch_args} (OPERON_COMMAND_CENTER_MODE={env_value!r})"
        )


# ── Observable mode tests ────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_observable_mode_launches_browser_once_then_reuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Second observable run must NOT call chromium.launch again — it reuses _obs_browser."""
    manager, executor = _make_fake_playwright_manager(monkeypatch)

    executor.configure_run("run-obs-1", mode="observable")
    await executor._ensure_session("run-obs-1")
    first_launch_count = manager.playwright.chromium.launch.call_count

    executor.configure_run("run-obs-2", mode="observable")
    await executor._ensure_session("run-obs-2")
    second_launch_count = manager.playwright.chromium.launch.call_count

    assert first_launch_count == 1, "first observable run must launch once"
    assert second_launch_count == 1, "second observable run must NOT launch again — reuses persistent browser"


@pytest.mark.asyncio
async def test_observable_mode_close_session_keeps_browser_alive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Closing an observable session must close the context but NOT the browser or playwright."""
    manager, executor = _make_fake_playwright_manager(monkeypatch)

    executor.configure_run("run-obs", mode="observable")
    session = await executor._ensure_session("run-obs")

    await executor._close_session(session, observable=True)

    session.context.close.assert_awaited_once()
    session.browser.close.assert_not_awaited()
    session.playwright.stop.assert_not_awaited()


@pytest.mark.asyncio
async def test_batch_mode_close_session_kills_browser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Closing a batch session must fully tear down browser and playwright."""
    manager, executor = _make_fake_playwright_manager(monkeypatch)

    executor.configure_run("run-batch", mode="batch")
    session = await executor._ensure_session("run-batch")

    await executor._close_session(session, observable=False)

    session.context.close.assert_awaited_once()
    session.browser.close.assert_awaited_once()
    session.playwright.stop.assert_awaited_once()


@pytest.mark.asyncio
async def test_aclose_tears_down_persistent_observable_browser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """aclose() (the server-shutdown hook) must release the shared observable browser."""
    manager, executor = _make_fake_playwright_manager(monkeypatch)

    executor.configure_run("run-obs", mode="observable")
    await executor._ensure_session("run-obs")
    obs_browser = executor._obs_browser
    obs_playwright = executor._obs_playwright
    assert obs_browser is not None and obs_playwright is not None

    await executor.aclose()

    obs_browser.close.assert_awaited_once()
    obs_playwright.stop.assert_awaited_once()
    # References cleared so a second shutdown can't double-close.
    assert executor._obs_browser is None
    assert executor._obs_playwright is None

    # Idempotent: a second aclose() on an already-torn-down executor must not raise.
    await executor.aclose()
    obs_browser.close.assert_awaited_once()
    obs_playwright.stop.assert_awaited_once()


@pytest.mark.asyncio
async def test_aclose_is_noop_when_no_persistent_browser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """aclose() on an executor that never launched an observable browser is a safe no-op."""
    _manager, executor = _make_fake_playwright_manager(monkeypatch)

    assert executor._obs_browser is None
    await executor.aclose()  # must not raise
    assert executor._obs_browser is None
    assert executor._obs_playwright is None



@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action_type", "click_kwargs"),
    [
        (ActionType.DOUBLE_CLICK, {"click_count": 2}),
        (ActionType.TRIPLE_CLICK, {"click_count": 3}),
    ],
)
async def test_multi_clicks_run_as_the_model_asked(tmp_path: Path, action_type, click_kwargs) -> None:
    mouse = SimpleNamespace(click=AsyncMock())
    page = SimpleNamespace(mouse=mouse, wait_for_load_state=AsyncMock())
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True)
    executor._current_page = AsyncMock(return_value=page)
    executor._capture_after = AsyncMock(return_value=str(tmp_path / "after.png"))

    result = await executor.execute(AgentAction(action_type=action_type, x=120, y=45))

    assert result.success is True
    mouse.click.assert_awaited_once_with(120, 45, **click_kwargs)


async def test_batch_child_check_stops_a_batch_before_a_blocked_child(tmp_path: Path) -> None:
    """A later batch child may run on a page an earlier one opened; the loop's check
    gets a say before it runs."""
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True)
    ran: list[str] = []

    async def fake_execute(action: AgentAction) -> ExecutedAction:
        if action.action_type is ActionType.BATCH:
            return await NativeBrowserExecutor.execute(executor, action)
        ran.append(action.text or action.action_type.value)
        return ExecutedAction(action=action, success=True, detail="ok")

    async def check(child: AgentAction) -> str | None:
        return "page left the allowlist" if child.text == "secret" else None

    executor.execute = fake_execute  # type: ignore[method-assign]
    executor.batch_child_check = check
    batch = AgentAction(
        action_type=ActionType.BATCH,
        actions=[AgentAction(action_type=ActionType.CLICK, x=1, y=1), AgentAction(action_type=ActionType.TYPE, text="secret")],
    )

    result = await executor._execute_batch(batch)

    assert ran == ["click"]
    assert result.success is False and "page left the allowlist" in result.detail
    assert result.batch_failed_index == 1


def _png(draw_menu: bool = False) -> bytes:
    from PIL import ImageDraw

    image = Image.new("RGB", (400, 300), "white")
    if draw_menu:
        ImageDraw.Draw(image).rectangle((120, 45, 260, 200), fill="#dddddd", outline="black")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _right_click_executor(tmp_path: Path, screens: list[bytes]):
    mouse = SimpleNamespace(click=AsyncMock(), move=AsyncMock())
    page = SimpleNamespace(mouse=mouse, screenshot=AsyncMock(side_effect=screens), wait_for_load_state=AsyncMock())
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True)
    executor._current_page = AsyncMock(return_value=page)
    executor._capture_after = AsyncMock(return_value=str(tmp_path / "after.png"))
    return executor, mouse


@pytest.mark.asyncio
async def test_a_right_click_that_opens_a_page_menu_succeeds(tmp_path: Path) -> None:
    executor, mouse = _right_click_executor(tmp_path, [_png(), _png(draw_menu=True)])

    result = await executor.execute(AgentAction(action_type=ActionType.RIGHT_CLICK, x=120, y=45))

    assert result.success is True
    mouse.click.assert_awaited_once_with(120, 45, button="right")


@pytest.mark.asyncio
async def test_a_right_click_that_shows_nothing_says_the_native_menu_is_invisible(tmp_path: Path) -> None:
    """Chromium's own context menu never appears in page screenshots; calling that a
    success left the model acting against a menu it could not see."""
    executor, _ = _right_click_executor(tmp_path, [_png(), _png()])

    result = await executor.execute(AgentAction(action_type=ActionType.RIGHT_CLICK, x=120, y=45))

    assert result.success is False
    assert result.failure_category is FailureCategory.CLICK_NO_EFFECT
    assert "not visible in screenshots" in result.detail


# ── keys held during a click, scroll or drag (KAN-292) ────────────────


def _recording_page(order: list[tuple], *, click_error: Exception | None = None):
    def record(name: str, error: Exception | None = None):
        async def call(*args, **kwargs):
            order.append((name, *args))
            if error is not None:
                raise error
        return AsyncMock(side_effect=call)

    mouse = SimpleNamespace(click=record("click", click_error), move=record("move"), wheel=record("wheel"))
    keyboard = SimpleNamespace(down=record("down"), up=record("up"), press=record("press"))
    return SimpleNamespace(mouse=mouse, keyboard=keyboard, wait_for_load_state=AsyncMock())


def _held_key_executor(tmp_path: Path, page) -> NativeBrowserExecutor:
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True)
    executor._current_page = AsyncMock(return_value=page)
    executor._capture_after = AsyncMock(return_value=str(tmp_path / "after.png"))
    return executor


@pytest.mark.asyncio
@pytest.mark.parametrize("action_type", [ActionType.CLICK, ActionType.DOUBLE_CLICK, ActionType.TRIPLE_CLICK])
async def test_a_click_holds_its_keys_and_releases_them_in_reverse(tmp_path: Path, action_type: ActionType) -> None:
    order: list[tuple] = []
    executor = _held_key_executor(tmp_path, _recording_page(order))

    result = await executor.execute(AgentAction(action_type=action_type, x=10, y=20, modifiers=["Control", "Shift"]))

    assert result.success is True
    assert [entry[:2] for entry in order] == [("down", "Control"), ("down", "Shift"), ("click", 10), ("up", "Shift"), ("up", "Control")]


@pytest.mark.asyncio
async def test_held_keys_are_released_when_the_click_raises(tmp_path: Path) -> None:
    order: list[tuple] = []
    executor = _held_key_executor(tmp_path, _recording_page(order, click_error=RuntimeError("page closed")))

    result = await executor.execute(AgentAction(action_type=ActionType.CLICK, x=10, y=20, modifiers=["Shift"]))

    assert result.success is False
    assert [entry[0] for entry in order] == ["down", "click", "up"]


@pytest.mark.asyncio
@pytest.mark.parametrize("action_type", [ActionType.CLICK, ActionType.RIGHT_CLICK, ActionType.SCROLL])
async def test_a_held_key_that_is_not_a_modifier_is_refused_before_anything_is_pressed(
    tmp_path: Path, action_type: ActionType
) -> None:
    order: list[tuple] = []
    page = _recording_page(order)
    page.screenshot = AsyncMock(return_value=_png())
    executor = _held_key_executor(tmp_path, page)

    result = await executor.execute(
        AgentAction(
            action_type=action_type, x=10, y=20, modifiers=["Alt", "F4"],
            **({"scroll_amount": -300} if action_type is ActionType.SCROLL else {}),
        )
    )

    assert result.success is False
    assert "only shift, ctrl, alt or the Windows/command key can be held" in result.detail
    assert not [e for e in order if e[0] in ("down", "up", "click", "wheel")]


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["Shift", "Control", "Alt", "Meta", "win"])
async def test_every_real_modifier_can_still_be_held(tmp_path: Path, name: str) -> None:
    order: list[tuple] = []
    executor = _held_key_executor(tmp_path, _recording_page(order))

    result = await executor.execute(AgentAction(action_type=ActionType.CLICK, x=10, y=20, modifiers=[name]))

    assert result.success is True
    assert [e[0] for e in order] == ["down", "click", "up"]


@pytest.mark.asyncio
async def test_a_right_click_holds_its_keys(tmp_path: Path) -> None:
    order: list[tuple] = []
    page = _recording_page(order)
    page.screenshot = AsyncMock(side_effect=[_png(), _png(draw_menu=True)])
    executor = _held_key_executor(tmp_path, page)

    result = await executor.execute(AgentAction(action_type=ActionType.RIGHT_CLICK, x=120, y=45, modifiers=["Alt"]))

    assert result.success is True
    assert [entry[0] for entry in order] == ["move", "down", "click", "up"]


@pytest.mark.asyncio
async def test_a_scroll_holds_its_keys_around_the_wheel(tmp_path: Path) -> None:
    order: list[tuple] = []
    executor = _held_key_executor(tmp_path, _recording_page(order))

    result = await executor.execute(
        AgentAction(action_type=ActionType.SCROLL, x=10, y=20, scroll_amount=-300, modifiers=["Control"])
    )

    assert result.success is True
    assert order == [("move", 10, 20), ("down", "Control"), ("wheel", 0, 300), ("up", "Control")]


@pytest.mark.asyncio
async def test_a_failed_batch_names_the_action_it_stopped_on(tmp_path: Path) -> None:
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True)
    ok = SimpleNamespace(success=True, artifact_path=None)
    executor.execute = AsyncMock(
        side_effect=[
            ok,
            ExecutedAction(
                action=AgentAction(action_type=ActionType.PRESS_KEY, key="Enter"), success=False, detail="no page"
            ),
        ]
    )
    batch = AgentAction(
        action_type=ActionType.BATCH,
        actions=[
            AgentAction(action_type=ActionType.TYPE, text="hello", x=5, y=5),
            AgentAction(action_type=ActionType.PRESS_KEY, key="Enter"),
        ],
    )

    result = await executor._execute_batch(batch)

    assert result.success is False
    assert result.batch_failed_index == 1


@pytest.mark.asyncio
async def test_a_right_click_hovers_before_its_first_screenshot(tmp_path: Path) -> None:
    """A hover highlight under the pointer must already be in the 'before' screen, or
    it is mistaken for a menu and an invisible native menu goes unreported."""
    executor, mouse = _right_click_executor(tmp_path, [_png(), _png()])
    page = await executor._current_page()
    order: list[str] = []
    mouse.move.side_effect = lambda *a, **k: order.append("move")
    screenshot = page.screenshot.side_effect

    async def tracked_screenshot(**kwargs):
        order.append("screenshot")
        return next(screenshot)

    page.screenshot = AsyncMock(side_effect=tracked_screenshot)
    screenshot = iter([_png(), _png()])

    await executor.execute(AgentAction(action_type=ActionType.RIGHT_CLICK, x=120, y=45))

    assert order[:2] == ["move", "screenshot"]


async def test_settle_grab_does_not_launch_a_browser(tmp_path) -> None:
    """KAN-203: with no browser open for the run, a settle frame grab returns None
    (the wait sleeps its fixed time) instead of starting the browser inside the wait."""
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True)
    executor._current_run_id = "run-1"
    executor._ensure_session = AsyncMock(side_effect=AssertionError("must not launch a browser"))

    assert await executor._grab_signature() is None
    executor._ensure_session.assert_not_awaited()


async def test_settle_grab_reads_the_open_page(tmp_path) -> None:
    """With a browser open, the settle grab still reads a small frame of the page."""
    buf = io.BytesIO()
    Image.new("RGB", (40, 30), "white").save(buf, format="JPEG")
    page = SimpleNamespace(screenshot=AsyncMock(return_value=buf.getvalue()))
    executor = NativeBrowserExecutor(artifact_dir=tmp_path, headless=True)
    executor._current_run_id = "run-1"
    executor._sessions["run-1"] = SimpleNamespace(page=page)
    executor._current_page = AsyncMock(return_value=page)

    signature = await executor._grab_signature()

    assert signature is not None and len(signature) == SIGNATURE_SIZE[0] * SIGNATURE_SIZE[1]


@pytest.mark.asyncio
async def test_a_drag_holds_its_keys_around_the_press_and_release(tmp_path: Path) -> None:
    order: list[tuple] = []
    page = _recording_page(order)
    page.mouse.down = AsyncMock(side_effect=lambda: order.append(("mousedown",)))
    page.mouse.up = AsyncMock(side_effect=lambda: order.append(("mouseup",)))
    executor = _held_key_executor(tmp_path, page)

    result = await executor.execute(
        AgentAction(action_type=ActionType.DRAG, x=1, y=2, x_end=30, y_end=40, modifiers=["Shift"])
    )

    assert result.success is True
    assert order == [
        ("move", 1, 2), ("down", "Shift"), ("mousedown",), ("move", 30, 40), ("mouseup",), ("up", "Shift"),
    ]


@pytest.mark.asyncio
async def test_a_hover_with_held_keys_is_refused_before_anything_moves(tmp_path: Path) -> None:
    order: list[tuple] = []
    executor = _held_key_executor(tmp_path, _recording_page(order))

    result = await executor.execute(AgentAction(action_type=ActionType.HOVER, x=10, y=20, modifiers=["Alt"]))

    assert result.success is False
    assert "keys cannot be held during a hover" in result.detail
    assert order == []


@pytest.mark.asyncio
@pytest.mark.parametrize("action_type", [ActionType.CLICK, ActionType.SCROLL, ActionType.DRAG])
async def test_a_held_key_success_detail_names_the_keys(tmp_path: Path, action_type: ActionType) -> None:
    page = _recording_page([])
    page.mouse.down = AsyncMock()
    page.mouse.up = AsyncMock()
    executor = _held_key_executor(tmp_path, page)
    extra = {
        ActionType.SCROLL: {"scroll_amount": -300},
        ActionType.DRAG: {"x_end": 5, "y_end": 6},
    }.get(action_type, {})

    result = await executor.execute(
        AgentAction(action_type=action_type, x=10, y=20, modifiers=["Control", "Shift"], **extra)
    )

    assert result.success is True
    assert result.detail == f"Executed {action_type.value} holding ctrl+shift"


@pytest.mark.asyncio
async def test_a_held_key_right_click_detail_names_the_keys(tmp_path: Path) -> None:
    page = _recording_page([])
    page.screenshot = AsyncMock(side_effect=[_png(), _png(draw_menu=True)])
    executor = _held_key_executor(tmp_path, page)

    result = await executor.execute(
        AgentAction(action_type=ActionType.RIGHT_CLICK, x=120, y=45, modifiers=["Control", "Shift"])
    )

    assert result.success is True
    assert result.detail == "Executed right_click holding ctrl+shift"


@pytest.mark.asyncio
@pytest.mark.parametrize("chord", ["ctrl-l", "ctrl l", "alt-l", "shift-r", "win-r", "win r"])
async def test_a_chord_shaped_held_key_is_refused_not_read_as_a_bare_modifier(tmp_path: Path, chord: str) -> None:
    order: list[tuple] = []
    executor = _held_key_executor(tmp_path, _recording_page(order))

    result = await executor.execute(AgentAction(action_type=ActionType.CLICK, x=10, y=20, modifiers=[chord]))

    assert result.success is False
    assert f"got {chord!r}" in result.detail
    assert order == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action_type", "extra", "word"),
    [(ActionType.DRAG, {"x_end": 5, "y_end": 6}, "a drag")],
)
async def test_a_drag_refuses_a_non_modifier_before_anything_moves(
    tmp_path: Path, action_type: ActionType, extra: dict, word: str
) -> None:
    order: list[tuple] = []
    page = _recording_page(order)
    page.mouse.down = AsyncMock(side_effect=lambda: order.append(("mousedown",)))
    executor = _held_key_executor(tmp_path, page)

    result = await executor.execute(AgentAction(action_type=action_type, x=1, y=2, modifiers=["Alt", "F4"], **extra))

    assert result.success is False
    assert f"can be held during {word}; got 'f4'" in result.detail
    assert order == []
