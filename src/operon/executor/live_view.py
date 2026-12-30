"""The live view of a desktop the person is not sitting at.

Shared by the Linux desktop executor and the guest agent inside a run
environment (KAN-80): JPEG frames of the screen for ``/ws/stream``
(``live_frame_png``) and the person's own clicks and keys during a takeover
(``user_input``). Mixed into a ``DesktopExecutor`` subclass, before it.
"""

from __future__ import annotations

import asyncio
import io
import time
from typing import TYPE_CHECKING

from operon.core.key_names import empty_key_message, hotkey_keys, unknown_key_message
from operon.executor import desktop as _desktop

# Live view: at most this many frames a second, at most this wide, this JPEG quality.
_LIVE_FPS = 4.0
_LIVE_MAX_WIDTH = 1280
_LIVE_JPEG_QUALITY = 60


class LiveViewMixin:
    """``live_frame_png`` and ``user_input`` for a ``DesktopExecutor``."""

    _current_run_id: str | None
    if TYPE_CHECKING:
        # Provided by DesktopExecutor (the class this mixin is combined with).
        async def _enter_text(self, text: str) -> None: ...

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._live_frame: bytes | None = None
        self._live_frame_at = 0.0
        self._live_lock = asyncio.Lock()

    def _screen(self) -> dict:
        with _desktop._mss() as sct:
            return dict(sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0])

    def _grab_jpeg(self) -> bytes:
        from PIL import Image

        with _desktop._mss() as sct:
            monitor = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
            shot = sct.grab(monitor)
        image = Image.frombytes("RGB", shot.size, shot.rgb)
        if image.width > _LIVE_MAX_WIDTH:
            image = image.resize((_LIVE_MAX_WIDTH, round(image.height * _LIVE_MAX_WIDTH / image.width)))
        out = io.BytesIO()
        image.save(out, format="JPEG", quality=_LIVE_JPEG_QUALITY)
        return out.getvalue()

    async def live_frame_png(self, run_id: str) -> bytes | None:
        """A JPEG of the screen for the run on this desktop, or None for any other run.

        (The name matches the browser executor's hook that ``/ws/stream`` polls.)
        Every viewer polls, so frames are shared and taken at most ``_LIVE_FPS`` a second.
        """
        if run_id is None or run_id != self._current_run_id:
            return None
        async with self._live_lock:
            if self._live_frame is None or time.monotonic() - self._live_frame_at >= 1.0 / _LIVE_FPS:
                self._live_frame = await asyncio.to_thread(self._grab_jpeg)
                self._live_frame_at = time.monotonic()
            return self._live_frame

    async def user_input(
        self,
        run_id: str,
        *,
        input_type: str,
        x_ratio: float = 0.0,
        y_ratio: float = 0.0,
        text: str = "",
        key: str = "",
        delta_y: int = 300,
    ) -> bool:
        """The person's own input during a takeover, sent from the live view.

        Coordinates are fractions of the screen. This is the person, not the agent,
        so it skips the policy path and the visual servo, like the browser's takeover.
        Returns False when ``run_id`` is not the run on this desktop.
        """
        if run_id != self._current_run_id:
            return False
        gui = _desktop.pyautogui
        screen = await asyncio.to_thread(self._screen)
        x = screen["left"] + round(max(0.0, min(1.0, x_ratio)) * (screen["width"] - 1))
        y = screen["top"] + round(max(0.0, min(1.0, y_ratio)) * (screen["height"] - 1))
        if input_type == "click":
            await asyncio.to_thread(gui.click, *_desktop._off_corner(x, y))
        elif input_type == "dblclick":
            await asyncio.to_thread(gui.doubleClick, *_desktop._off_corner(x, y))
        elif input_type == "type":
            # The same way the agent's TYPE enters text (pasted, or typed key by key
            # where the platform needs it).
            await self._enter_text(text)
        elif input_type == "key":
            keys = hotkey_keys(key, _desktop._normalize_key_pyautogui)
            # Reject empty chord parts rather than pressing a different key than requested.
            if "" in keys:
                raise ValueError(empty_key_message(key))
            unknown = _desktop._unknown_keys(keys)
            if unknown:
                raise ValueError(unknown_key_message(unknown, key))
            await asyncio.to_thread(gui.hotkey, *keys)
        elif input_type == "scroll":
            # The page sends pixels, down positive; the agent's scroll takes up positive. It moves the pointer to
            # the spot first and converts pixels to this platform's wheel units (KAN-399).
            if delta_y:
                await asyncio.to_thread(_desktop._vscroll, -round(delta_y), x, y)
        else:
            raise ValueError(f"unsupported input_type {input_type!r}")
        self._live_frame = None  # show the result on the next frame, not a stale one
        return True
