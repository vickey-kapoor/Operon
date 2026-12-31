"""Executor tests do not enumerate the real machine's windows."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from operon.executor.desktop import _executable_missing as REAL_EXECUTABLE_MISSING  # noqa: F401


@pytest.fixture(autouse=True)
def _no_real_window_listing():
    """Launch confirmation reads the window list; None means "cannot check", so the
    older tests that mock Popen keep trusting the call. Tests of the check patch it."""
    with patch("operon.executor.desktop._visible_windows", return_value=None):
        with patch("operon.executor.desktop._executable_missing", return_value=False):
            yield


@pytest.fixture(autouse=True)
def _no_real_mask_tap():
    """The Windows mask tap sends a real key through ``user32.keybd_event``; a test must never press
    a key on the machine running it. Raising selects the F15 fallback, which the older tests
    record through their fake pyautogui. Tests of the 0xE8 tap patch ``_keybd_event`` themselves."""
    with patch("operon.executor.desktop._keybd_event", side_effect=OSError("no keybd_event in tests")):
        yield


@pytest.fixture
def fake_playwright():
    """Fresh Playwright chain for tests that patch launch and teardown failures."""
    page = AsyncMock()
    page.bring_to_front = AsyncMock()
    context = AsyncMock()
    context.new_page = AsyncMock(return_value=page)
    browser = AsyncMock()
    browser.is_connected = MagicMock(return_value=True)  # sync in Playwright
    browser.new_context = AsyncMock(return_value=context)
    pw = AsyncMock()
    pw.chromium.launch = AsyncMock(return_value=browser)
    pw.start = AsyncMock(return_value=pw)
    pw.stop = AsyncMock()
    return pw


@pytest.fixture
def fake_proxy_sign_in(monkeypatch):
    """A fake browser cannot sign in to the guard proxy (KAN-356): record each sign-in instead. The real one is
    tested in ``tests/browser_e2e/test_private_addresses.py``."""
    from operon.executor.browser_native import NativeBrowserExecutor

    signed_in = []

    async def sign_in(self, context, page):
        signed_in.append((context, page))

    monkeypatch.setattr(NativeBrowserExecutor, "_sign_in_to_proxy", sign_in)
    return signed_in

