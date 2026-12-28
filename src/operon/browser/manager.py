"""BrowserManager: CDP-attached Chrome session with live screencast and input injection.

Connects to an existing Chrome instance (user's real browser) via Playwright's
connect_over_cdp. Streams JPEG frames using the CDP Page.startScreencast protocol
and publishes them to all connected WebSocket clients via ws_stream.publish_frame().

Input injection translates normalised client coordinates (0.0–1.0) into real
browser mouse/keyboard events on the actual page viewport.
"""

from __future__ import annotations

import asyncio
import base64
import logging
from collections.abc import Callable
from typing import Any

from operon.browser.keys import normalize_key

logger = logging.getLogger(__name__)

# What a person is told when their click or keys cannot reach the task's page.
NO_LIVE_PAGE_MESSAGE = (
    "The live picture is not on the task's page right now, so nothing was sent. Try again in a moment."
)
_FOLLOW_POLL_S = 0.05  # between looks for a tab this connection has not heard of yet
_TARGET_LOOKUP_S = 1.0  # the most one page's target lookup may take
_CDP_STEP_S = 2.0  # the most one screencast or teardown call may take
_CONNECT_TIMEOUT_MS = 10_000


class NoLivePageError(RuntimeError):
    """Input arrived while the live view is on no page of the task, so nothing was sent."""


# Lazy import to avoid circular dependency at module load time.
# ws_stream is imported inside methods that use it.
_ws_stream_module: Any = None


def _ws_stream():
    global _ws_stream_module
    if _ws_stream_module is None:
        from operon.api import ws_stream as _m
        _ws_stream_module = _m
    return _ws_stream_module


async def _target_id(page: Any) -> str | None:
    """The CDP target id of a Playwright page, or None if it can't be read."""
    try:
        cdp = await page.context.new_cdp_session(page)
        try:
            info = await cdp.send("Target.getTargetInfo")
        finally:
            await asyncio.wait_for(cdp.detach(), _CDP_STEP_S)
        return info["targetInfo"]["targetId"]
    except Exception:
        return None


def get_active_manager() -> "BrowserManager | None":
    """Return the currently connected BrowserManager, or None.

    It lives on the process runtime (KAN-156), so NativeBrowserExecutor can discover
    the active CDP connection without importing from operon.api."""
    from operon.core.runtime import current_runtime

    return current_runtime().active_browser_manager


def set_active_manager(manager: "BrowserManager | None") -> None:
    """Register (or clear) the active BrowserManager singleton."""
    from operon.core.runtime import current_runtime

    current_runtime().active_browser_manager = manager


class BrowserManager:
    """Manages a CDP-attached Chrome session with live screencast streaming."""

    def __init__(self) -> None:
        self._playwright: Any = None
        self._browser: Any = None
        self._page: Any = None
        self._page_target: str | None = None     # CDP target id of _page, once follow_target set it
        self._cdp: Any = None                   # CDPSession for Page.startScreencast
        self._screencast_running: bool = False
        self._frame_count: int = 0
        self._frame_timer: asyncio.TimerHandle | None = None
        self._pending_frame: bytes | None = None
        self._latest_frame: bytes | None = None
        self._viewport_w: int = 1920
        self._viewport_h: int = 1080
        self._task_page: Any = None             # Last task page; closed on next new_task_context()

    @property
    def is_connected(self) -> bool:
        return self._browser is not None and bool(self._browser.is_connected())

    def _has_live_page(self) -> bool:
        """Whether there is an open page of a live browser to show and send input to."""
        return self._page is not None and self.is_connected and self._page.is_closed() is not True

    @property
    def showing_live_page(self) -> bool:
        """Whether viewers get a moving picture: a live page with its screencast running."""
        return self._has_live_page() and self._screencast_running

    def leave_page(self) -> None:
        """Forget the page and its frames at once, so no old picture is served and no input reaches it."""
        self._page = None
        self._page_target = None
        self._latest_frame = None
        self._pending_frame = None

    @property
    def latest_frame(self) -> bytes | None:
        """Last published frame of the active stream, for newly connected viewers."""
        return self._latest_frame if self._has_live_page() else None

    # ── Connection ──────────────────────────────────────────────────────────

    async def new_task_context(self) -> "tuple[Any, Any]":
        """Open a new tab in the existing Chrome window for an Operon task.

        Reuses the default browser context so the task tab appears inside the
        user's existing Chrome window (not a new incognito window). Closes any
        leftover task page from a prior run, then opens a fresh tab, brings
        Chrome to the foreground, and maximizes it. Returns (context, page);
        caller should close only the page, not the context.
        """
        if self._browser is None:
            raise RuntimeError("BrowserManager is not connected — call connect() first")

        # Close the previous task page if it wasn't cleaned up (e.g. run stopped mid-flight).
        if self._task_page is not None:
            try:
                await self._task_page.close()
            except Exception:
                pass
            self._task_page = None

        # Reuse the default Chrome context so we open a tab, not a new window.
        contexts = self._browser.contexts
        ctx = contexts[0] if contexts else await self._browser.new_context()
        page = await ctx.new_page()
        self._task_page = page

        # Switch screencast to follow the new task page.
        was_running = self._screencast_running
        if was_running:
            await self.stop_screencast()
        self._page = page
        self._page_target = None
        if was_running:
            await self.start_screencast()

        # Bring the Chrome window to the foreground and maximize it.
        await self._focus_and_maximize(page)

        return ctx, page

    async def follow_target(
        self, target_id: str, *, timeout_s: float = 0.0, wanted: Callable[[], bool] | None = None
    ) -> bool:
        """Stream and steer the page whose CDP target is ``target_id``.

        The executor drives its pages through its own Playwright connection, so its
        page objects aren't ours: match by target id. This connection can hear of a
        new tab a little late, so look again until ``timeout_s`` has passed or
        ``wanted()`` says the caller no longer needs it. The old page is left first:
        when this returns False (no such page, or another Chrome holds the port),
        nothing is streamed."""
        if self._browser is None:
            return False
        if self._page_target == target_id and self._has_live_page():
            return True
        was_running = self._screencast_running
        self.leave_page()
        await self.stop_screencast()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s if timeout_s > 0 else None
        while True:
            page = await self._find_page(target_id, deadline)
            if wanted is not None and not wanted():
                return False
            if page is not None:
                break
            if deadline is None or loop.time() >= deadline:
                return False
            await asyncio.sleep(_FOLLOW_POLL_S)
        self._page = page
        self._page_target = target_id
        size = page.viewport_size
        if size:
            self._viewport_w, self._viewport_h = size["width"], size["height"]
        if was_running:
            await self.start_screencast()
        return self._page is page  # leave_page() may have run while the screencast started

    async def _find_page(self, target_id: str, deadline: float | None) -> Any:
        """One look through the connected browser's open pages, newest first; None if not there."""
        if not self.is_connected:
            return None
        loop = asyncio.get_running_loop()
        for ctx in self._browser.contexts:
            for page in reversed(ctx.pages):
                if page.is_closed() is True:
                    continue
                limit = _TARGET_LOOKUP_S if deadline is None else min(_TARGET_LOOKUP_S, deadline - loop.time())
                if limit <= 0:
                    return None
                try:
                    found = await asyncio.wait_for(_target_id(page), limit)
                except TimeoutError:  # a hung page must not hang the search
                    continue
                if found == target_id:
                    return page
        return None

    async def _focus_and_maximize(self, page: Any) -> None:
        """Bring the task tab to front and maximize the Chrome OS window via CDP."""
        try:
            await page.bring_to_front()
        except Exception:
            pass
        try:
            cdp = await page.context.new_cdp_session(page)
            target_info = await cdp.send("Target.getTargetInfo")
            target_id = target_info["targetInfo"]["targetId"]
            win = await cdp.send("Browser.getWindowForTarget", {"targetId": target_id})
            await cdp.send(
                "Browser.setWindowBounds",
                {"windowId": win["windowId"], "bounds": {"windowState": "maximized"}},
            )
            await cdp.detach()
        except Exception as exc:
            logger.debug("focus_and_maximize: CDP window maximize failed — %s", exc)

    async def connect(self, port: int) -> None:
        """Attach to an existing Chrome instance via CDP on the given port."""
        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:
            raise RuntimeError("playwright is not installed") from exc

        if self._playwright is not None:
            await self.disconnect()

        self._playwright = await async_playwright().start()
        try:
            await self._connect_started(port)
        except BaseException:  # never leave a driver or a half-made connection behind
            await self.disconnect()
            raise

    async def _connect_started(self, port: int) -> None:
        """The rest of ``connect``, once the Playwright driver runs."""
        endpoint = f"http://localhost:{port}"

        logger.info("BrowserManager: connecting to %s", endpoint)
        self._browser = await self._playwright.chromium.connect_over_cdp(endpoint, timeout=_CONNECT_TIMEOUT_MS)

        # Use the first page that already exists in the user's browser.
        contexts = self._browser.contexts
        if contexts:
            pages = contexts[0].pages
            self._page = pages[0] if pages else await contexts[0].new_page()
        else:
            ctx = await self._browser.new_context()
            self._page = await ctx.new_page()

        # Discover actual rendered viewport dimensions.
        size = self._page.viewport_size
        if size:
            self._viewport_w = size["width"]
            self._viewport_h = size["height"]
        else:
            # Fallback: query via JS (works when Playwright can't report the size).
            try:
                dims = await asyncio.wait_for(self._page.evaluate(
                    "() => ({ w: window.innerWidth, h: window.innerHeight })"
                ), _CDP_STEP_S)
                self._viewport_w = dims.get("w", 1920)
                self._viewport_h = dims.get("h", 1080)
            except Exception:
                # inject_input maps UI clicks through this size, so say when it is a guess.
                logger.warning(
                    "viewport probe failed; inject_input assumes %dx%d",
                    self._viewport_w, self._viewport_h, exc_info=True,
                )

        logger.info(
            "BrowserManager: attached — %s  viewport=%dx%d",
            self._page.url,
            self._viewport_w,
            self._viewport_h,
        )

    async def disconnect(self) -> None:
        """Stop the screencast and release the Playwright handle.

        Does NOT close the user's Chrome — we only clean up our own resources.
        """
        await self.stop_screencast()
        if self._playwright is not None:
            try:
                await asyncio.wait_for(self._playwright.stop(), _CDP_STEP_S)
            except Exception:
                pass
            self._playwright = None
        self._browser = None
        self.leave_page()
        self._cdp = None
        self._task_page = None
        logger.info("BrowserManager: disconnected")

    # ── Screencast ──────────────────────────────────────────────────────────

    async def start_screencast(self, fps: int = 15) -> None:
        """Begin streaming JPEG frames via CDP Page.startScreencast.

        Request every changed frame from Chrome, then throttle publication to
        the requested fps. Chrome may emit just one frame for a static page,
        so skipping every Nth frame can leave the live view blank or stale.
        """
        if self._page is None:
            raise RuntimeError("Not connected — call connect() first")
        if self._screencast_running:
            return

        page = self._page
        cdp = await asyncio.wait_for(page.context.new_cdp_session(page), _CDP_STEP_S)
        self._cdp = cdp
        self._screencast_running = True
        self._frame_count = 0
        self._pending_frame = None
        self._latest_frame = None
        loop = asyncio.get_running_loop()
        interval = 1 / max(1, fps)
        last_published = 0.0

        def _publish_pending() -> None:
            nonlocal last_published
            self._frame_timer = None
            if not self._screencast_running or self._cdp is not cdp or self._page is not page:
                return
            frame = self._pending_frame
            self._pending_frame = None
            if frame is not None:
                self._latest_frame = frame
                _ws_stream().publish_frame(frame)
                last_published = loop.time()
                self._frame_count += 1

        async def _on_frame(params: dict) -> None:
            if not self._screencast_running or self._cdp is not cdp:
                return

            # ACK immediately — Chrome stops sending if we don't ACK promptly.
            session_id = params.get("sessionId", 0)
            try:
                await cdp.send("Page.screencastFrameAck", {"sessionId": session_id})
            except Exception:
                pass

            if not self._screencast_running or self._cdp is not cdp or self._page is not page:
                return
            raw_b64 = params.get("data", "")
            if not raw_b64:
                return

            self._pending_frame = base64.b64decode(raw_b64)
            if self._frame_timer is None:
                delay = max(0.0, interval - (loop.time() - last_published))
                self._frame_timer = loop.call_later(delay, _publish_pending)

        try:
            cdp.on("Page.screencastFrame", _on_frame)

            await asyncio.wait_for(cdp.send("Page.startScreencast", {
                "format": "jpeg",
                "quality": 75,
                "maxWidth": self._viewport_w,
                "maxHeight": self._viewport_h,
                "everyNthFrame": 1,
            }), _CDP_STEP_S)
        except BaseException:  # half started: stop, so a later start is not skipped as already running
            await self.stop_screencast()
            raise

        logger.info("BrowserManager: screencast started at up to %dfps", max(1, fps))

    async def stop_screencast(self) -> None:
        self._latest_frame = None
        if not self._screencast_running:
            return
        self._screencast_running = False
        if self._frame_timer is not None:
            self._frame_timer.cancel()
            self._frame_timer = None
        self._pending_frame = None
        cdp = self._cdp
        self._cdp = None
        if cdp is not None:
            try:
                await asyncio.wait_for(cdp.send("Page.stopScreencast"), _CDP_STEP_S)
            except Exception:
                pass
            try:
                await asyncio.wait_for(cdp.detach(), _CDP_STEP_S)
            except Exception:
                pass
        logger.info("BrowserManager: screencast stopped after %d frames", self._frame_count)

    # ── Input injection ─────────────────────────────────────────────────────

    async def inject_input(
        self,
        x_ratio: float,
        y_ratio: float,
        input_type: str,
        **kwargs: Any,
    ) -> None:
        """Translate normalised client coordinates into real browser input events.

        Args:
            x_ratio: Horizontal position as a fraction of viewport width (0.0–1.0).
            y_ratio: Vertical position as a fraction of viewport height (0.0–1.0).
            input_type: "click" | "dblclick" | "type" | "text" | "scroll" | "key" | "hover"
            **kwargs:
                text (str)     — for input_type=="type"
                key (str)      — for input_type=="key" (Playwright key name)
                button (str)   — for input_type=="click" ("left"|"right"|"middle")
                delta_y (int)  — for input_type=="scroll" (positive = down)

        Raises:
            NoLivePageError: there is no live page to send to.
        """
        if not self._has_live_page():
            raise NoLivePageError(NO_LIVE_PAGE_MESSAGE)
        page = self._page  # one input stays on one page, even if the view moves meanwhile

        page_x = x_ratio * self._viewport_w
        page_y = y_ratio * self._viewport_h

        try:
            if input_type == "click":
                button = kwargs.get("button", "left")
                await page.mouse.click(page_x, page_y, button=button)

            elif input_type == "dblclick":
                await page.mouse.dblclick(page_x, page_y)

            elif input_type == "hover":
                await page.mouse.move(page_x, page_y)

            elif input_type == "type":
                text = kwargs.get("text", "")
                # Click to focus, then type. Mirrors the atomic behaviour in
                # NativeBrowserExecutor: click → 50ms → keyboard dispatch.
                await page.mouse.click(page_x, page_y)
                await asyncio.sleep(0.05)
                await page.keyboard.type(text)

            elif input_type == "text":
                # Keys into whatever has focus: no click first.
                await page.keyboard.type(kwargs.get("text", ""))

            elif input_type == "scroll":
                delta_y = int(kwargs.get("delta_y", 300))
                await page.mouse.move(page_x, page_y)
                await page.mouse.wheel(0, delta_y)

            elif input_type == "key":
                key = normalize_key(kwargs.get("key", "Enter"))
                await page.keyboard.press(key)

            else:
                logger.warning("inject_input: unknown input type, ignored")
                return

            logger.debug(
                "inject_input: %s at (%.3f, %.3f) → page (%.1f, %.1f)",
                input_type, x_ratio, y_ratio, page_x, page_y,
            )
        except Exception as exc:
            # The exception can name a typed key, which need not be a stored secret (KAN-430).
            logger.warning("inject_input failed: %s", type(exc).__name__)

