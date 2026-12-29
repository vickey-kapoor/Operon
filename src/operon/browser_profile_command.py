"""``operon browser-profile``: sign in once to the sites you choose (KAN-406).

``open`` shows a window on Operon's own profile folder. Browser runs use that profile unless
``OPERON_BROWSER_PROFILE=off``. It is never your everyday Chrome or Edge profile.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from typing import Any

from operon.browser.profile import ProfileError, ProfileLock, ensure_profile_dir
from operon.core.urls import is_web_url, web_url_refusal


async def _start_playwright() -> Any:
    from playwright.async_api import async_playwright

    return await async_playwright().start()


async def _open(url: str | None) -> int:
    if url is not None and not is_web_url(url):
        print(web_url_refusal(url, "browser-profile open"), file=sys.stderr)
        return 2
    try:
        folder = ensure_profile_dir()
    except (ProfileError, OSError) as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return 1
    lock = ProfileLock()
    try:
        acquired = lock.try_acquire()
    except OSError as exc:
        print(f"Could not lock the profile: {exc}", file=sys.stderr)
        return 1
    if not acquired:
        print("The profile is in use by a run or another window. Try again when it is closed.", file=sys.stderr)
        return 1
    playwright = None
    try:
        try:
            playwright = await _start_playwright()
            context = await playwright.chromium.launch_persistent_context(
                user_data_dir=str(folder), headless=False, no_viewport=True,
            )
        except Exception as exc:
            print(f"Could not open the browser: {exc}", file=sys.stderr)
            return 1
        closed = asyncio.Event()
        context.on("close", lambda *_: closed.set())
        page = context.pages[0] if context.pages else await context.new_page()
        if url is not None:
            try:
                await page.goto(url)
            except Exception as exc:
                # A page that does not load (offline, DNS, timeout) must not end the sign-in window.
                print(f"Could not load that page ({str(exc).splitlines()[0] if str(exc) else type(exc).__name__}); the window stays open.", file=sys.stderr)
        print("Sign in to the sites you want, then close the window. Browser runs use this profile unless OPERON_BROWSER_PROFILE=off.")
        await closed.wait()
        return 0
    finally:
        if playwright is not None:
            try:
                await playwright.stop()
            except Exception:
                pass
        lock.release()


def _open_entry(args: argparse.Namespace) -> int:
    return asyncio.run(_open(args.url))


def add_parser(sub) -> None:
    parser = sub.add_parser(
        "browser-profile",
        help="manage Operon's own signed-in browser profile (browser runs use it unless OPERON_BROWSER_PROFILE=off)",
    )
    actions = parser.add_subparsers(dest="browser_profile_command", required=True)
    open_parser = actions.add_parser(
        "open",
        help="open Operon's own browser profile in a window so you can sign in; exits when you close it. "
        "Browser runs use this profile unless OPERON_BROWSER_PROFILE=off. Never your everyday Chrome profile.",
    )
    open_parser.add_argument("--url", default=None, help="page to open first (http or https)")
    open_parser.set_defaults(func=_open_entry)
