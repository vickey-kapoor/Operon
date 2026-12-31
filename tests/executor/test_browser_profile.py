"""Operon's own persistent browser profile (KAN-406). Mocked Playwright: no browser, no network."""
from __future__ import annotations

import asyncio
import stat
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from operon import browser_profile_command
from operon.browser import profile as profile_mod
from operon.core.paths import browser_profile_dir

pytestmark = pytest.mark.usefixtures("fake_proxy_sign_in")

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")


@pytest.fixture()
def runtime_root(tmp_path, monkeypatch):
    monkeypatch.setenv("OPERON_RUNTIME_ROOT", str(tmp_path / "rt"))
    return tmp_path / "rt"


@pytest.fixture()
def executor(tmp_path, runtime_root):
    from operon.executor.browser_native import NativeBrowserExecutor

    return NativeBrowserExecutor(artifact_dir=tmp_path / "art", headless=True, record_video=False)


def _fake_pw():
    page = AsyncMock()
    context = AsyncMock()
    context.new_page = AsyncMock(return_value=page)
    context.pages = []
    browser = AsyncMock()
    browser.new_context = AsyncMock(return_value=context)
    chromium = AsyncMock()
    chromium.launch = AsyncMock(return_value=browser)
    chromium.launch_persistent_context = AsyncMock(return_value=context)
    pw = AsyncMock()
    pw.chromium = chromium
    pw.start = AsyncMock(return_value=pw)
    pw.stop = AsyncMock()
    return pw


def _patches(executor, pw):
    return (
        patch("playwright.async_api.async_playwright", return_value=pw),
        patch.object(executor, "_attach_page_listeners"),
        patch.object(executor, "_close_other_sessions", new=AsyncMock()),
    )


async def _start(executor, pw, run_id="r1"):
    a, b, c = _patches(executor, pw)
    with a, b, c:
        return await executor._ensure_session_batch(run_id, foreground=False)


def test_the_profile_folder_is_under_the_runtime_root(runtime_root):
    assert browser_profile_dir() == runtime_root / "browser-profile"


@posix_only
def test_the_profile_folder_is_created_owner_only(runtime_root):
    path = profile_mod.ensure_profile_dir()
    assert path == runtime_root / "browser-profile"
    assert stat.S_IMODE(path.stat().st_mode) == 0o700


@posix_only
def test_an_existing_wide_open_profile_folder_is_tightened(runtime_root):
    path = runtime_root / "browser-profile"
    path.mkdir(parents=True)
    path.chmod(0o755)
    profile_mod.ensure_profile_dir()
    assert stat.S_IMODE(path.stat().st_mode) == 0o700


@posix_only
def test_the_lock_file_is_owner_only(runtime_root):
    lock = profile_mod.ProfileLock()
    assert lock.try_acquire()
    try:
        mode = stat.S_IMODE((runtime_root / "browser-profile.lock").stat().st_mode)
        assert mode == 0o600
    finally:
        lock.release()


_SYSTEM_FOLDERS = [
    (".config", "google-chrome"),
    (".config", "google-chrome-beta"),
    (".config", "google-chrome-unstable"),
    (".config", "vivaldi"),
    (".config", "opera"),
    (".config", "microsoft-edge-beta"),
    (".config", "microsoft-edge-dev"),
    ("AppData", "Local", "Microsoft", "Edge Beta"),
    ("AppData", "Local", "Microsoft", "Edge Dev"),
    ("AppData", "Local", "Google", "Chrome SxS"),
    ("AppData", "Local", "Google", "Chrome Beta"),
    ("Library", "Application Support", "Microsoft Edge Beta"),
    ("Library", "Application Support", "Microsoft Edge Dev"),
    ("Library", "Application Support", "Arc"),
    (".CONFIG", "Google-Chrome"),
    (".var", "app", "com.google.Chrome"),
    (".var", "app", "org.chromium.Chromium"),
    (".var", "app", "com.brave.Browser"),
    (".var", "app", "com.microsoft.Edge"),
    ("Library", "Application Support", "Vivaldi"),
    ("AppData", "Roaming", "Opera Software"),
]


@pytest.fixture()
def refused_root(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    root = tmp_path / ".config" / "google-chrome" / "Default"
    monkeypatch.setenv("OPERON_RUNTIME_ROOT", str(root))
    return root


@pytest.mark.parametrize("parts", _SYSTEM_FOLDERS)
def test_a_folder_inside_a_system_browser_profile_is_refused(tmp_path, monkeypatch, parts):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    root = tmp_path.joinpath(*parts) / "Default"
    monkeypatch.setenv("OPERON_RUNTIME_ROOT", str(root))
    with pytest.raises(profile_mod.ProfileError):
        profile_mod.ensure_profile_dir()
    assert not (root / "browser-profile").exists()


@pytest.mark.asyncio
async def test_a_refused_folder_makes_the_run_use_a_fresh_browser(executor, monkeypatch, refused_root, caplog):
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "on")
    pw = _fake_pw()
    with caplog.at_level("WARNING"):
        session = await _start(executor, pw)
    pw.chromium.launch.assert_awaited_once()
    pw.chromium.launch_persistent_context.assert_not_called()
    assert session.profile_lock is None
    assert "fresh, empty browser" in caplog.text and "will not use it" in caplog.text


def test_open_refuses_a_folder_inside_a_system_browser_profile(refused_root, capsys):
    pw, _context, _page = _closing_pw()
    assert _open_with(pw) == 1
    pw.chromium.launch_persistent_context.assert_not_called()
    assert "will not use it" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_a_cancelled_start_closes_everything_and_releases_the_profile(executor, monkeypatch):
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "on")
    pw = _fake_pw()
    context = pw.chromium.launch_persistent_context.return_value
    page = context.new_page.return_value
    page.bring_to_front = AsyncMock(side_effect=asyncio.CancelledError())
    a, b, c = _patches(executor, pw)
    with a, b, c, pytest.raises(asyncio.CancelledError):
        await executor._ensure_session_batch("r1", foreground=True)
    context.close.assert_awaited()
    pw.stop.assert_awaited()
    again = profile_mod.ProfileLock()
    assert again.try_acquire()
    again.release()


@pytest.mark.skipif(sys.platform == "win32", reason="chmod runs only off Windows")
def test_a_lock_that_fails_while_being_taken_closes_its_file_and_raises(runtime_root):
    """Fable note 4 on #534: an error after the lock file is opened must not leak its handle."""
    import os

    opened: list = []
    real_fdopen = os.fdopen

    def tracking_fdopen(*args, **kwargs):
        handle = real_fdopen(*args, **kwargs)
        opened.append(handle)
        return handle

    lock = profile_mod.ProfileLock()
    with (
        patch.object(profile_mod.os, "fdopen", tracking_fdopen),
        patch.object(profile_mod.os, "chmod", side_effect=PermissionError("denied")),
        pytest.raises(PermissionError),
    ):
        lock.try_acquire()
    assert len(opened) == 1 and opened[0].closed
    assert not lock.held


def test_a_second_holder_cannot_take_the_lock_until_the_first_lets_go(runtime_root):
    first, second = profile_mod.ProfileLock(), profile_mod.ProfileLock()
    assert first.try_acquire()
    assert not second.try_acquire()
    first.release()
    assert second.try_acquire()
    second.release()


@pytest.mark.asyncio
async def test_flag_off_launches_a_fresh_context_as_before(executor, monkeypatch):
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "off")
    pw = _fake_pw()
    session = await _start(executor, pw)
    pw.chromium.launch.assert_awaited_once()
    pw.chromium.launch_persistent_context.assert_not_called()
    assert session.profile_lock is None
    assert not browser_profile_dir().exists()


@pytest.mark.asyncio
async def test_flag_on_uses_the_persistent_context_on_operons_own_folder(executor, monkeypatch, runtime_root):
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "on")
    pw = _fake_pw()
    session = await _start(executor, pw)
    pw.chromium.launch.assert_not_called()
    pw.chromium.launch_persistent_context.assert_awaited_once()
    kwargs = pw.chromium.launch_persistent_context.await_args.kwargs
    assert kwargs["user_data_dir"] == str(runtime_root / "browser-profile")
    assert kwargs["headless"] is True
    assert "viewport" in kwargs
    assert session.browser is None
    assert session.profile_lock is not None and session.profile_lock.held
    # Closing the session closes the context and lets go of the profile.
    await executor.aclose_run("r1")
    session.context.close.assert_awaited()
    assert not session.profile_lock.held


@pytest.mark.asyncio
async def test_a_second_run_while_the_profile_is_held_gets_a_fresh_browser(executor, monkeypatch, caplog):
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "on")
    holder = profile_mod.ProfileLock()
    assert holder.try_acquire()
    try:
        pw = _fake_pw()
        with caplog.at_level("WARNING"):
            session = await _start(executor, pw, "r2")
        pw.chromium.launch.assert_awaited_once()
        pw.chromium.launch_persistent_context.assert_not_called()
        assert session.profile_lock is None
        assert "fresh, empty browser" in caplog.text
    finally:
        holder.release()


@pytest.mark.asyncio
async def test_a_failed_persistent_launch_lets_go_of_the_profile(executor, monkeypatch):
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "on")
    pw = _fake_pw()
    pw.chromium.launch_persistent_context = AsyncMock(side_effect=RuntimeError("boom"))
    with pytest.raises(RuntimeError):
        await _start(executor, pw)
    again = profile_mod.ProfileLock()
    assert again.try_acquire()
    again.release()


# -- operon browser-profile open ---------------------------------------------------------


def _open_with(pw, url=None):
    async def start():
        return pw

    with patch.object(browser_profile_command, "_start_playwright", start):
        return asyncio.run(browser_profile_command._open(url))


def _closing_pw():
    pw = _fake_pw()
    context = pw.chromium.launch_persistent_context.return_value
    page = AsyncMock()
    context.pages = [page]
    context.on = MagicMock(side_effect=lambda event, cb: cb())  # the person closes the window at once
    return pw, context, page


def test_open_launches_the_profile_headed_goes_to_the_url_and_exits_on_close(runtime_root):
    pw, context, page = _closing_pw()
    assert _open_with(pw, "https://example.com/login") == 0
    kwargs = pw.chromium.launch_persistent_context.await_args.kwargs
    assert kwargs["user_data_dir"] == str(runtime_root / "browser-profile")
    assert kwargs["headless"] is False
    page.goto.assert_awaited_once_with("https://example.com/login")
    # The lock is free again once the window is closed.
    again = profile_mod.ProfileLock()
    assert again.try_acquire()
    again.release()


def test_open_refuses_a_url_that_is_not_http_or_https(runtime_root, capsys):
    pw, _context, _page = _closing_pw()
    assert _open_with(pw, "file:///etc/passwd") == 2
    pw.chromium.launch_persistent_context.assert_not_called()
    assert "only http and https" in capsys.readouterr().err


def test_open_refuses_while_a_run_holds_the_profile(runtime_root, capsys):
    pw, _context, _page = _closing_pw()
    holder = profile_mod.ProfileLock()
    assert holder.try_acquire()
    try:
        assert _open_with(pw) == 1
    finally:
        holder.release()
    pw.chromium.launch_persistent_context.assert_not_called()
    assert "in use" in capsys.readouterr().err


def test_the_command_is_listed_and_its_help_says_how_to_turn_the_profile_off():
    from operon.cli import build_parser

    args = build_parser().parse_args(["browser-profile", "open", "--url", "https://example.com"])
    assert args.url == "https://example.com"
    parser = build_parser()
    sub = next(a for a in parser._actions if getattr(a, "choices", None) and "browser-profile" in a.choices)
    help_text = sub.choices["browser-profile"].format_help()
    assert "OPERON_BROWSER_PROFILE=off" in " ".join(help_text.split())


def test_the_profile_is_on_by_default_and_off_turns_it_off():
    from operon.core.settings import Settings

    assert Settings.from_env({}).browser_profile is True
    assert Settings.from_env({"OPERON_BROWSER_PROFILE": ""}).browser_profile is True
    assert Settings.from_env({"OPERON_BROWSER_PROFILE": "on"}).browser_profile is True
    assert Settings.from_env({"OPERON_BROWSER_PROFILE": "off"}).browser_profile is False


@pytest.mark.asyncio
async def test_replacing_a_profile_run_stops_its_playwright_driver(executor, monkeypatch):
    """A profile session has no browser; with no observable browser either, it is still a batch close."""
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "on")
    pw = _fake_pw()
    session = await _start(executor, pw, "old")
    executor._sessions["old"] = session
    assert executor._obs_browser is None and session.browser is None
    await executor._close_other_sessions("new")
    pw.stop.assert_awaited()
    assert not session.profile_lock.held


@pytest.mark.parametrize("failure", [RuntimeError("boom"), asyncio.CancelledError()])
@pytest.mark.asyncio
async def test_a_context_close_that_fails_still_stops_playwright_before_freeing_the_profile(
    executor, monkeypatch, failure
):
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "on")
    pw = _fake_pw()
    session = await _start(executor, pw)
    order: list[str] = []
    session.context.close = AsyncMock(side_effect=failure)

    async def stopped():
        order.append(f"stop (lock held: {session.profile_lock.held})")

    pw.stop = AsyncMock(side_effect=stopped)
    with pytest.raises(type(failure)):
        await executor._close_session(session)
    assert order == ["stop (lock held: True)"]
    assert not session.profile_lock.held


@pytest.mark.parametrize("failure", [RuntimeError("boom"), asyncio.CancelledError()])
@pytest.mark.asyncio
async def test_a_failed_persistent_launch_keeps_the_profile_locked_until_cleanup_ends(executor, monkeypatch, failure):
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "on")
    pw = _fake_pw()
    pw.chromium.launch_persistent_context = AsyncMock(side_effect=failure)
    holders: list[profile_mod.ProfileLock] = []
    seen: list[bool] = []
    real = profile_mod.ProfileLock
    monkeypatch.setattr("operon.executor.browser_native.ProfileLock", lambda: holders.append(real()) or holders[-1])

    async def stopped():
        seen.append(holders[0].held)

    pw.stop = AsyncMock(side_effect=stopped)
    a, b, c = _patches(executor, pw)
    with a, b, c, pytest.raises(type(failure)):
        await executor._ensure_session_batch("r1", foreground=False)
    assert seen == [True]
    assert not holders[0].held


@pytest.mark.asyncio
async def test_a_cancelled_context_close_during_a_failed_start_still_stops_playwright(executor, monkeypatch):
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "on")
    pw = _fake_pw()
    context = pw.chromium.launch_persistent_context.return_value
    context.new_page.return_value.bring_to_front = AsyncMock(side_effect=RuntimeError("boom"))
    context.close = AsyncMock(side_effect=asyncio.CancelledError())
    a, b, c = _patches(executor, pw)
    with a, b, c, pytest.raises(asyncio.CancelledError):
        await executor._ensure_session_batch("r1", foreground=True)
    pw.stop.assert_awaited()
    again = profile_mod.ProfileLock()
    assert again.try_acquire()
    again.release()


@pytest.mark.asyncio
async def test_any_os_error_preparing_the_profile_falls_back_to_a_fresh_browser(executor, monkeypatch, caplog):
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "on")
    monkeypatch.setattr("operon.executor.browser_native.ensure_profile_dir", MagicMock(side_effect=FileExistsError("a file is in the way")))
    pw = _fake_pw()
    with caplog.at_level("WARNING"):
        session = await _start(executor, pw)
    pw.chromium.launch.assert_awaited_once()
    pw.chromium.launch_persistent_context.assert_not_called()
    assert session.profile_lock is None
    assert "fresh, empty browser" in caplog.text


@pytest.mark.asyncio
async def test_an_os_error_taking_the_lock_falls_back_to_a_fresh_browser(executor, monkeypatch):
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "on")
    monkeypatch.setattr(profile_mod.os, "open", MagicMock(side_effect=PermissionError("no")))
    pw = _fake_pw()
    session = await _start(executor, pw)
    pw.chromium.launch.assert_awaited_once()
    assert session.profile_lock is None


def test_open_prints_one_line_and_exits_1_on_an_os_error(runtime_root, monkeypatch, capsys):
    pw, _context, _page = _closing_pw()
    monkeypatch.setattr(browser_profile_command, "ensure_profile_dir", MagicMock(side_effect=FileExistsError("in the way")))
    assert _open_with(pw) == 1
    err = capsys.readouterr().err
    assert "in the way" in err and "Traceback" not in err


def test_open_prints_one_line_and_exits_1_when_the_lock_file_cannot_be_made(runtime_root, monkeypatch, capsys):
    pw, _context, _page = _closing_pw()
    monkeypatch.setattr(profile_mod.os, "open", MagicMock(side_effect=PermissionError("no lock")))
    assert _open_with(pw) == 1
    assert "no lock" in capsys.readouterr().err


def test_a_page_that_fails_to_load_keeps_the_sign_in_window_open(runtime_root, capsys):
    pw, _context, page = _closing_pw()
    page.goto = AsyncMock(side_effect=RuntimeError("net::ERR_NAME_NOT_RESOLVED"))
    assert _open_with(pw, "https://example.com/login") == 0
    err = capsys.readouterr().err
    assert "ERR_NAME_NOT_RESOLVED" in err and "window stays open" in err


@pytest.mark.asyncio
async def test_a_cancelled_page_close_in_a_cdp_session_still_runs_the_later_steps(executor):
    from operon.executor.browser_native import _BrowserSession

    session = _BrowserSession.__new__(_BrowserSession)
    session.page = AsyncMock()
    session.page.close = AsyncMock(side_effect=asyncio.CancelledError())
    session.owns_context = False
    session.context = AsyncMock()
    session.browser = None
    session.playwright = None
    session.profile_lock = MagicMock()
    session.video_dir = None
    with patch.object(executor, "_stop_live_view", AsyncMock()), pytest.raises(asyncio.CancelledError):
        await executor._close_session(session, observable=True)
    session.profile_lock.release.assert_called_once()  # the step after the cancelled page close still ran


@posix_only
def test_the_profile_folder_is_made_with_owner_only_mode_from_the_start(runtime_root, monkeypatch):
    modes: list[int] = []
    real = Path.mkdir

    def spy(self, mode=0o777, parents=False, exist_ok=False):
        modes.append(mode)
        return real(self, mode, parents, exist_ok)

    monkeypatch.setattr(Path, "mkdir", spy)
    profile_mod.ensure_profile_dir()
    assert modes and modes[-1] == 0o700


# -- observable runs (the chat page and app window, KAN-573) -------------------------------


class _LiveView:
    """Stands in for the BrowserManager that shows a run's Chromium on the chat page."""

    def __init__(self) -> None:
        self.disconnects = 0

    async def disconnect(self) -> None:
        self.disconnects += 1


async def _start_observable(executor, pw, run_id="o1", foreground=False):
    executor.configure_run(run_id, mode="observable")
    a, b, c = _patches(executor, pw)
    with a, b, c, patch.object(executor, "_attach_live_view", new=AsyncMock()) as attach:
        session = await executor._ensure_session_observable(run_id, foreground=foreground)
    session_attach = attach.await_args_list
    return session, session_attach


@pytest.mark.asyncio
async def test_an_observable_run_uses_the_profile_and_keeps_the_live_view_port(executor, monkeypatch, runtime_root):
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "on")
    pw = _fake_pw()
    session, attached = await _start_observable(executor, pw)
    pw.chromium.launch.assert_not_called()
    kwargs = pw.chromium.launch_persistent_context.await_args.kwargs
    assert kwargs["user_data_dir"] == str(runtime_root / "browser-profile")
    assert kwargs["headless"] is False
    assert {"--headless=new", "--remote-debugging-port=9222"} <= set(kwargs["args"])
    assert "viewport" in kwargs
    assert [c.args for c in attached] == [(session.page, 9222)]
    assert session.profile_lock is not None and session.profile_lock.held
    assert executor._obs_browser is None


@pytest.mark.asyncio
async def test_closing_an_observable_profile_run_stops_its_chromium_before_freeing_the_profile(executor, monkeypatch):
    from operon.browser.manager import set_active_manager

    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "on")
    pw = _fake_pw()
    session, _ = await _start_observable(executor, pw)
    executor._sessions["o1"] = session
    view = _LiveView()
    set_active_manager(view)
    order: list[str] = []

    async def closed():
        order.append(f"context (lock held: {session.profile_lock.held})")

    async def stopped():
        order.append(f"driver (lock held: {session.profile_lock.held})")

    session.context.close = AsyncMock(side_effect=closed)
    pw.stop = AsyncMock(side_effect=stopped)
    await executor.aclose_run("o1")
    assert order == ["context (lock held: True)", "driver (lock held: True)"]
    assert not session.profile_lock.held
    assert view.disconnects == 1  # the next run connects to its own Chromium, not this dead one


@pytest.mark.asyncio
async def test_replacing_an_observable_profile_run_stops_its_playwright_driver(executor, monkeypatch):
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "on")
    pw = _fake_pw()
    session, _ = await _start_observable(executor, pw, "old")
    await executor._close_other_sessions("new")
    pw.stop.assert_awaited()
    assert not session.profile_lock.held


@pytest.mark.asyncio
async def test_the_shared_observable_browser_is_closed_before_the_profile_takes_its_port(executor, monkeypatch):
    from operon.browser.manager import set_active_manager

    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "on")
    pw = _fake_pw()
    order: list[str] = []
    shared, driver = AsyncMock(), AsyncMock()
    shared.close = AsyncMock(side_effect=lambda: order.append("shared closed"))
    executor._obs_browser, executor._obs_playwright = shared, driver
    context = pw.chromium.launch_persistent_context.return_value
    pw.chromium.launch_persistent_context = AsyncMock(side_effect=lambda **kw: order.append("profile launched") or context)
    view = _LiveView()
    set_active_manager(view)
    await _start_observable(executor, pw)
    assert order == ["shared closed", "profile launched"]
    assert executor._obs_browser is None and executor._obs_playwright is None
    driver.stop.assert_awaited()
    assert view.disconnects == 1


@pytest.mark.asyncio
async def test_an_observable_run_while_the_profile_is_held_uses_the_shared_browser(executor, monkeypatch, caplog):
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "on")
    holder = profile_mod.ProfileLock()
    assert holder.try_acquire()
    try:
        pw = _fake_pw()
        with caplog.at_level("WARNING"):
            session, _ = await _start_observable(executor, pw)
        pw.chromium.launch.assert_awaited_once()
        pw.chromium.launch_persistent_context.assert_not_called()
        assert session.profile_lock is None and session.browser is executor._obs_browser
        assert "fresh, empty browser" in caplog.text
    finally:
        holder.release()


@pytest.mark.parametrize("failure", [RuntimeError("boom"), asyncio.CancelledError()])
@pytest.mark.asyncio
async def test_a_failed_observable_start_keeps_the_profile_locked_until_cleanup_ends(executor, monkeypatch, failure):
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "on")
    pw = _fake_pw()
    context = pw.chromium.launch_persistent_context.return_value
    context.new_page.return_value.bring_to_front = AsyncMock(side_effect=failure)
    holders: list[profile_mod.ProfileLock] = []
    seen: list[bool] = []
    real = profile_mod.ProfileLock
    monkeypatch.setattr("operon.executor.browser_native.ProfileLock", lambda: holders.append(real()) or holders[-1])

    async def stopped():
        seen.append(holders[0].held)

    pw.stop = AsyncMock(side_effect=stopped)
    with pytest.raises(type(failure)):
        await _start_observable(executor, pw, foreground=True)
    context.close.assert_awaited()
    assert seen == [True]
    assert not holders[0].held


@pytest.mark.asyncio
async def test_an_observable_run_with_the_profile_off_uses_the_shared_browser(executor, monkeypatch):
    monkeypatch.setenv("OPERON_BROWSER_PROFILE", "off")
    pw = _fake_pw()
    session, _ = await _start_observable(executor, pw)
    pw.chromium.launch.assert_awaited_once()
    pw.chromium.launch_persistent_context.assert_not_called()
    assert session.profile_lock is None
    assert not browser_profile_dir().exists()
