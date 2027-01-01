"""Native browser executor using Playwright for browser-only automation."""

from __future__ import annotations

import asyncio
import ctypes
import inspect
import io
import json
import logging
import os
import re
import subprocess
import sys
import time
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image

from operon.agent.perception.change_note import ChangeNoteBuffer
from operon.agent.perception.fresh_look import PEEK_REQUEST_TIMEOUT_S
from operon.agent.perception.screen_diff import (
    BLANK_REGION_RADIUS,
    WIDE_REGION_RADIUS,
    first_blank_point,
    is_plain_background,
    png_dominant_color,
    png_region_rgb,
    reset_click_candidates,
)
from operon.agent.perception.settle import frame_signature
from operon.agent.perception.smart_capture import SmallFrameBuffer
from operon.agent.structure.backend import StructureBackend
from operon.browser.guard_proxy import SIGN_IN_URL, GuardProxy, sign_in
from operon.browser.keys import normalize_key
from operon.browser.profile import ProfileError, ProfileLock, ensure_profile_dir
from operon.core.addresses import browser_url_refusal
from operon.core.held_keys import (
    held_key_playwright,
    held_key_refusal,
    holding_phrase,
    hover_refusal,
)
from operon.core.key_names import history_direction
from operon.core.logging_utils import url_origin_for_log
from operon.core.paths import (
    browser_artifacts_dir,
    desktop_artifacts_dir,
    runs_dir,
    safe_run_dir,
)
from operon.core.secret_text import (
    cut_without_fragment,
    note_step_frame,
    register_typed_secret,
)
from operon.core.settings import get_settings
from operon.core.urls import is_web_url, web_url_refusal
from operon.core.vault import SecretError, redact, resolve_text
from operon.executor.batch_detail import (
    batch_blocked_fields,
    batch_failure_fields,
    batch_stop_fields,
)
from operon.executor.browser import Executor
from operon.executor.browser_structure import focused_field_is_secret
from operon.executor.os_picker_macro import PickerOutcome, run_os_picker_macro
from operon.models.capture import CaptureFrame
from operon.models.common import FailureCategory, LoopStage
from operon.models.execution import (
    DRAG_BUTTON_WENT_DOWN,
    POINT_CLICKED,
    UPLOAD_CLICKED,
    ExecutedAction,
    ExecutionAttemptTrace,
    ExecutionTrace,
)
from operon.models.policy import ActionType, AgentAction

if TYPE_CHECKING:
    from playwright.async_api import (
        Browser,
        BrowserContext,
        Page,
        Playwright,
        ProxySettings,
    )

logger = logging.getLogger(__name__)

# KAN-356: WebRTC would otherwise send UDP around the guard proxy. The headless shell (batch) obeys only the
# first spelling, full Chromium (observable) only the second.
_WEBRTC_ARGS = (
    "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
    "--webrtc-ip-handling-policy=disable_non_proxied_udp",
)

# Windows-only: pass to subprocess.run/Popen so the spawned process does NOT
# allocate a conhost.exe console window — that flash steals focus from the
# user's foreground app on every PowerShell/taskkill call. 0 on non-Windows
# is a no-op (creationflags is ignored outside win32).
_NO_CONSOLE = 0
if sys.platform == "win32":
    _NO_CONSOLE = subprocess.CREATE_NO_WINDOW


def _normalize_key_playwright(key: str) -> str:
    return normalize_key(key)


def _upload_clicked_note(at: ActionType) -> str:
    """What already ran when an upload fails after its control was clicked (KAN-458)."""
    note = (
        "and the file window may still be open with part of the path in it"
        if at is ActionType.UPLOAD_FILE_NATIVE
        else "but the file may not have been chosen"
    )
    return f"{UPLOAD_CLICKED}, {note}"


def _require_holdable(action: AgentAction) -> None:
    """Refuse a held key that is not a modifier before the action touches the page at all."""
    refusal = hover_refusal(action.modifiers) if action.action_type is ActionType.HOVER else None
    refusal = refusal or held_key_refusal(action.modifiers, action.action_type.value.replace("_", " "))
    if refusal is not None:
        raise ValueError(refusal)


@asynccontextmanager
async def _keys_held(page, action: AgentAction) -> AsyncIterator[None]:
    """Hold ``action.modifiers`` down around the block (a shift-click, KAN-292) and
    release them in reverse order even when it raises. ``_require_holdable`` refuses a key that
    is not a modifier first, so an unknown key fails the action instead of clicking plainly."""
    _require_holdable(action)
    pressed: list[str] = []
    try:
        for key in action.modifiers or []:
            name = held_key_playwright(key)
            # Recorded before the await: a stop that cancels it may still have pressed the key,
            # and up() on a key that is not down is harmless.
            pressed.append(name)
            await page.keyboard.down(name)
        yield
    finally:
        for name in reversed(pressed):
            try:
                await page.keyboard.up(name)
            except Exception:  # release the rest regardless
                logger.warning("could not release held key %r", name, exc_info=True)


# Chromium adds the page a held-key click opens (ctrl-click: background tab; shift-click: new window;
# ctrl+shift-click: foreground tab) shortly after mouse.click() returns, and sends no popup event for
# it. Measured on Linux, 2026-12-02: 11-30 ms headless; headed (Xvfb, 10 clicks each) ctrl 10-37 ms,
# ctrl+shift 21-32 ms, shift 32-74 ms (a real window). After a held-key click the executor waits up to
# this long for such a page, counted from the click (the settle wait counts toward it): almost 7 times
# the slowest sample. Any new page in that time that no background tab opened is taken for the click's,
# including one the clicked page opens on its own then (rare; no event tells them apart, as a held-key
# click's page can also come with a popup event). A popup event after the wait is the page's own and is
# followed. Not measured on Windows or a Mac: a page that comes later still (with no popup event) is
# claimed for the click by the late-page watch below, as a background tab the model is told about at
# its next step; the run stays on the clicked page.
_NEW_PAGE_WAIT_S = 0.5
_NEW_PAGE_POLL_S = 0.02
# A held-key click that found no page in the wait still claims one that comes later, up to this long
# after the click (an unmeasured platform, such as headed Windows, may add it later): such a page is
# treated as a background tab the click opened, and the model is told at its next step.
_LATE_PAGE_WATCH_S = 5.0
# One live-view frame gives up after this long (a frame is 0.02 to 0.3 s when measured; KAN-391).
_VIEWER_SHOT_TIMEOUT_MS = 2000
# Chromium's own words when it could not take one picture though the page is open (KAN-641: seen on a Mac, right
# after a page that refused the connection), and how long capture() waits before its one second try.
_NO_PICTURE = "Unable to capture screenshot"
_NO_PICTURE_WAIT_S = 0.5
# How long a shutdown waits for browser closes before it goes on (KAN-496): a stuck Chromium must not keep the
# rest of the shutdown (which stops a billed desktop) from running. One deadline covers the run sessions and then
# the persistent browser, which always gets at least _SHUTDOWN_STEP_LIMIT_S: aclose() takes at most 40 s (the
# last 5 s are the guard proxy's close, KAN-690).
_SHUTDOWN_CLOSE_LIMIT_S = 30.0
# Once shutdown gave up on a close, each of its remaining steps gets this long, so the process can still exit
# (a context whose HAR is being written gets up to twice this).
_SHUTDOWN_STEP_LIMIT_S = 5.0


def _clean_har(recorded: Path) -> None:
    """Save a recorded ``<run>.har.unclean`` as ``<run>.har`` without the Proxy-Authorization request headers,
    which hold the guard proxy's password (KAN-356). A file that cannot be cleaned is deleted."""
    try:
        har = json.loads(recorded.read_bytes())
        for entry in har["log"]["entries"]:
            headers = entry["request"]["headers"]
            headers[:] = [h for h in headers if h["name"].lower() != "proxy-authorization"]
        # backslashreplace: a lone surrogate goes back to the \udxxx escape it was read from.
        recorded.write_text(
            json.dumps(har, ensure_ascii=False, indent=2), encoding="utf-8", errors="backslashreplace"
        )
        recorded.replace(recorded.with_suffix(""))
    except FileNotFoundError:
        return  # the browser wrote none
    except Exception:
        logger.error("Could not remove the proxy password from %s: the HAR is deleted", recorded, exc_info=True)
        recorded.unlink(missing_ok=True)


@dataclass(frozen=True)
class _PendingTabs:
    """A held-key click whose new page is looked for after the settle wait (KAN-314)."""

    clicked_page: Page
    pages_before: list[Any]
    background: bool
    run_id: str | None
    clicked_at: float


def _in_background_click(session: Any) -> bool:
    """A background-tab click is being handled and its page wait has not ended: a popup event now
    is that click's background tab. A script popup after the wait is the page's own and is followed."""
    return bool(getattr(session, "background_click", False)) and time.monotonic() <= getattr(
        session, "background_click_until", 0.0
    )


def _new_tab_key() -> str:
    """Playwright's name for the key that opens a link in a background tab: Command on Mac,
    Control elsewhere (a ctrl-click on a Mac is a right-click). This reads the platform this process
    runs on, which is the browser's: the executor always launches Chromium locally. A browser on
    another machine would need its own platform here."""
    return "Meta" if sys.platform == "darwin" else "Control"


def _opens_background_tab(action: AgentAction) -> bool:
    """A click holding the new-tab key opens a link in a background tab. With shift also held
    (ctrl+shift-click) the browser opens a foreground tab instead, which the run follows.
    Only called after ``_require_holdable`` passed, so every held key has a Playwright name."""
    held = {held_key_playwright(k) for k in action.modifiers or []}
    return _new_tab_key() in held and "Shift" not in held


@dataclass(slots=True)
class _BrowserSession:
    playwright: Playwright
    browser: Browser | None  # None on Operon's persistent profile: its context owns the browser (KAN-406)
    context: BrowserContext
    page: Page
    video_dir: Path | None = None
    browser_pid: int | None = None
    owns_context: bool = True   # False for CDP mode — context is the shared default, only page is ours
    # True only while a background-tab click (ctrl-click) runs and waits for its tab: a popup event
    # in that window is the background tab and is never adopted. Cleared when the click is handled,
    # and again before every action and every input from the person.
    background_click: bool = False
    # Pages a popup event brought while background_click was set: this click's own background tabs,
    # marked background at once (so their dialogs stay quiet) and still counted as this click's.
    click_popups: list[Any] = field(default_factory=list)
    # When the click's page wait ends (time.monotonic()): a popup event after it is not this click's.
    background_click_until: float = 0.0
    # The person acted (input or takeover) while this click was being handled, so a new page may be theirs.
    click_person_acted: bool = False
    # A held-key click that opened nothing within the page wait: (pages before it, its held-key phrase,
    # until when a late page still counts as its own, the clicked page). Checked at the next note and
    # the next action.
    late_watch: tuple[list[Any], str, float, Any] | None = None
    # The context's page event is wired to record when each new page arrived (for the late-page watch).
    arrivals_wired: bool = False
    # Held while this session has Operon's persistent profile open; released when it closes (KAN-406).
    profile_lock: ProfileLock | None = None


# How long the live view looks for the run's page: when a session starts, and after a tab switch (that one
# runs in the background). Each connect and teardown call under the live view's lock is limited too.
_LIVE_VIEW_WAIT_S = 1.0
_LIVE_VIEW_SWITCH_WAIT_S = 3.0
_LIVE_VIEW_RETRY_S = 0.05
_LIVE_VIEW_CONNECT_S = 15.0
_LIVE_VIEW_CLOSE_S = 5.0


class NativeBrowserExecutor(Executor):
    """Browser executor backed by a controlled Playwright Chromium session."""

    # Pause after raising a headed window so the first screenshot sees it in front, and the gap
    # between focus attempts. Class attributes so tests with fake browsers can set them to 0.
    _foreground_settle_s = 1.5
    # Class defaults, so an executor built without __init__ (some tests do) still works.
    _acting = 0  # actions running now (a batch's children count too)
    _viewer_shot: asyncio.Future[bytes] | None = None  # the live view's screenshot in flight
    _live_view_page: object | None = None  # the run's page the live view was last put on
    _guard_proxy: GuardProxy | None = None  # every launched browser's requests go through it (KAN-356)
    _focus_retry_s = 0.2

    def __init__(
        self,
        *,
        artifact_dir: str | Path | None = None,
        viewport_width: int | None = None,
        viewport_height: int | None = None,
        headless: bool | None = None,
        record_video: bool | None = None,
        post_action_delay: float = 0.5,
    ) -> None:
        self._artifact_dir = Path(artifact_dir) if artifact_dir is not None else browser_artifacts_dir()
        self._artifact_dir.mkdir(parents=True, exist_ok=True)
        settings = get_settings()
        self._viewport_width = viewport_width or settings.browser_width
        self._viewport_height = viewport_height or settings.browser_height
        if headless is None:
            headless = settings.browser_headless
        self._headless = headless
        if record_video is None:
            record_video = True
        self._record_video = record_video
        self._post_action_delay = post_action_delay
        self._change_notes = ChangeNoteBuffer()
        self._small_frames = SmallFrameBuffer()
        # Per run: what the model should hear about tabs its clicks opened (KAN-314), handed to it
        # with the change notes at the next step.
        self._tab_notes: dict[str, list[str]] = {}
        # Pages that already have the run's listeners, so a tab found both by a popup event and by
        # the after-click check never gets a second dialog handler.
        self._listened_pages: weakref.WeakSet[Any] = weakref.WeakSet()
        # Tabs a background-tab click opened: never adopted by a popup event, and their dialogs are
        # dismissed quietly while the run is not on them (the screenshot does not show them).
        self._background_pages: weakref.WeakSet[Any] = weakref.WeakSet()
        # When each page a watched context opened arrived, so a late page counts by when it came,
        # not by when the run next looked (a model turn can outlast the watch).
        self._page_arrivals: weakref.WeakKeyDictionary[Any, float] = weakref.WeakKeyDictionary()
        # The page whose popup event announced each popup, so the late-page watch never credits a
        # held-key click with a popup another page opened.
        self._popup_openers: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
        self._current_run_id: str | None = None
        # What the last context_reset/session_reset pressed, clicked or skipped (for the run trace).
        self.last_reset_actions: list[str] = []
        # Set by the loop for one step: called before each child of a batch runs,
        # returns why that child must not run (e.g. the page left the allowed
        # domains after an earlier child), or None to go on.
        self.batch_child_check: Callable[[AgentAction], Awaitable[str | None]] | None = None
        self._sessions: dict[str, _BrowserSession] = {}
        # The HAR each open context records, cleaned once the context closes (KAN-356).
        self._har_files: dict[BrowserContext, Path] = {}
        # Serializes opening and closing sessions: a run that starts while the
        # previous run's browser is still closing otherwise hangs its launch.
        self._session_lock = asyncio.Lock()
        self._run_headless: dict[str, bool | None] = {}
        self._run_mode: dict[str, str] = {}
        self._live_view_tasks: set[asyncio.Task] = set()  # live-view switches for late popups
        # In-loop closes from cleanup_run. The loop only keeps a weak reference, so without this
        # set the task can be collected before the browser shuts down (KAN-193).
        self._close_tasks: set[asyncio.Task] = set()
        # Shutdown's own closes, kept referenced when they outlast _SHUTDOWN_CLOSE_LIMIT_S.
        self._shutdown_tasks: set[asyncio.Task] = set()
        self._shutdown_gave_up = False
        # Profile locks of closes cut short at shutdown, referenced so that only the process's end frees them.
        self._kept_profile_locks: list[ProfileLock] = []
        self._live_view_lock = asyncio.Lock()
        self._fresh_session_run_id: str | None = None
        # Stores the last JavaScript dialog message per run_id so the loop can
        # surface form-submit success alerts that headless mode auto-dismisses.
        self._last_dialog_message: dict[str, str] = {}
        # JavaScript dialogs that ask the person something (confirm, prompt, beforeunload)
        # are cancelled unless the loop says to accept them (KAN-172). Per run_id, cleared
        # when the run's session closes: the loop's dialog policy for the run (what the loop decides: True in auto
        # permission mode unless the intent check is on with the trust gate), a one-shot "accept the next dialog" the loop arms after the
        # person approved, the cancelled dialog waiting for the loop, and the secret values
        # typed in the run (a page can echo one back in a dialog message).
        self._dialog_accept_all: dict[str, bool] = {}
        self._dialog_accept_next: dict[str, tuple[str, str]] = {}  # run -> the approved (type, message)
        self._pending_dialogs: dict[str, tuple[str, str, int | None]] = {}  # (type, message, batch child)
        # Plaintext secret values typed in the run, held in memory only for masking dialog
        # messages; cleared in _forget_run_dialogs when the run's session closes.
        self._run_secret_values: dict[str, set[str]] = {}
        # Runs whose person is driving (takeover, or input they send through user_input): a dialog
        # their input raises is theirs to answer, so it is accepted as before.
        self._person_input: set[str] = set()
        self._person_driving: set[str] = set()
        # The top-level batch child being executed (None outside a batch): where a dialog came from.
        self._executing_child: int | None = None
        # Shared Playwright+Browser instance kept alive across observable-mode tasks.
        # Batch-mode runs always launch and close their own isolated instances.
        self._obs_playwright: Playwright | None = None
        self._obs_browser: Browser | None = None

    async def _browser_proxy(self) -> ProxySettings:
        """Playwright's ``proxy`` for a launch: the guard proxy, loopback included (Chromium would
        otherwise connect to it directly)."""
        if self._guard_proxy is None:
            self._guard_proxy = GuardProxy()
        return {"server": await self._guard_proxy.start(), "bypass": "<-loopback>"}

    async def _sign_in_to_proxy(self, context: BrowserContext, page: Page) -> None:
        """Every new context signs in before it is used (``guard_proxy.sign_in`` says why not Playwright)."""
        if self._guard_proxy is not None:
            await sign_in(context, page, self._guard_proxy.password)

    @property
    def viewport_size(self) -> tuple[int, int]:
        """(width, height) of the browser viewport that action coordinates refer to."""
        return self._viewport_width, self._viewport_height

    def set_current_run_id(self, run_id: str) -> None:
        self._current_run_id = run_id

    def configure_run(
        self,
        run_id: str,
        *,
        headless: bool | None = None,
        mode: str = "batch",
    ) -> None:
        self._run_headless[run_id] = headless
        self._run_mode[run_id] = mode

    async def reset_desktop(self) -> None:
        """No-op for native browser control."""
        return None

    def _detach_session(self, run_id: str) -> tuple[_BrowserSession | None, bool]:
        """Take the run's session and settings off the executor; returns ``(session, observable)``."""
        session = self._sessions.pop(run_id, None)
        self._run_headless.pop(run_id, None)
        self._forget_run_dialogs(run_id)
        return session, self._run_mode.pop(run_id, "batch") in {"observable", "cdp"}

    async def aclose_run(self, run_id: str) -> int:
        async with self._session_lock:
            session, observable = self._detach_session(run_id)
            if session is None:
                return 0
            await self._close_session(session, observable=observable)
            return 1

    def cleanup_run(self, run_id: str) -> int:
        session, observable = self._detach_session(run_id)
        if session is None:
            return 0
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No running loop: wait for the close, and let its errors (including
            # RuntimeError) propagate. A close that failed is not "0 sessions".
            asyncio.run(self._close_session(session, observable=observable))
            return 1
        task = loop.create_task(self._close_session(session, observable=observable))
        self._close_tasks.add(task)
        task.add_done_callback(self._forget_close_task)
        return 1

    def _forget_close_task(self, task: asyncio.Task) -> None:
        """Drop a finished in-loop close and log its error. Does not cancel the task."""
        self._close_tasks.discard(task)
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            logger.warning("background browser close error: %s", error)

    async def _close_started_parts(
        self,
        *,
        context: Any = None,
        browser: Any = None,
        playwright: Any = None,
    ) -> None:
        """Close pieces a start opened before the session was stored. Best-effort, in order.

        An ordinary error from a close is logged and skipped. A cancellation does not skip the later
        parts: it is re-raised once all of them are closed. The caller's own exception still
        propagates otherwise. Skip anything that was never created.
        """
        cancelled: BaseException | None = None
        for name, part, close in (
            ("context", context, lambda: self._close_context(context)),
            ("browser", browser, lambda: browser.close()),
            ("playwright", playwright, lambda: playwright.stop()),
        ):
            if part is None:
                continue
            try:
                await close()
            except Exception:
                logger.debug("a failed start could not close its %s", name, exc_info=True)
            except BaseException as exc:
                # A cancellation must not skip the later parts (the driver, and so the profile lock).
                cancelled = cancelled or exc
        if cancelled is not None:
            raise cancelled

    async def capture(self) -> CaptureFrame:
        filename = f"browser_{uuid4().hex[:8]}.png"
        filepath = self._artifact_dir / filename
        if self._current_run_id is None or self._current_run_id not in self._sessions:
            self._write_blank_png(filepath)
        else:
            page = await self._current_page(foreground=False)
            try:
                await page.screenshot(path=str(filepath))
            except Exception as exc:
                if _NO_PICTURE not in str(exc):
                    raise
                # One failed picture must not end the whole task; a second one still does (KAN-641).
                logger.warning("the browser could not take a screenshot; trying once more: %s", exc)
                await asyncio.sleep(_NO_PICTURE_WAIT_S)
                page = await self._current_page(foreground=False)  # the tab may have closed during the wait
                await page.screenshot(path=str(filepath))
        return CaptureFrame(
            artifact_path=str(filepath),
            width=self._viewport_width,
            height=self._viewport_height,
            mime_type="image/png",
        )

    async def peek_frame(self) -> CaptureFrame | None:
        """A fresh page screenshot for the fresh look (KAN-207). Never opens a browser: None when
        the run has no session or its page is missing or closed. Other errors propagate: the loop
        counts them and fails open."""
        run_id = self._current_run_id
        session = self._sessions.get(run_id) if run_id is not None else None
        if session is None:
            return None
        # The run's own page as it stands: the peek never moves the run or the live view to
        # another tab (the action's own page lookup does that). A closed page skips the look.
        page = session.page
        if page is None or self._page_closed(page):
            logger.info(
                "fresh look: the run's tab is missing or closed; the look is skipped and the action finds the next tab"
            )
            return None
        filepath = self._artifact_dir / f"browser_{uuid4().hex[:8]}.png"
        # No path: Playwright writes a file in a thread that a cancel cannot stop.
        data = await asyncio.wait_for(page.screenshot(timeout=PEEK_REQUEST_TIMEOUT_S * 1000), PEEK_REQUEST_TIMEOUT_S)
        try:
            filepath.write_bytes(data)  # small and synchronous: no thread left to write after a cancel
        except BaseException:
            filepath.unlink(missing_ok=True)
            raise
        return CaptureFrame(
            artifact_path=str(filepath),
            width=self._viewport_width,
            height=self._viewport_height,
            mime_type="image/png",
        )

    async def live_frame_png(self, run_id: str) -> bytes | None:
        session = self._sessions.get(run_id)
        if session is None:
            return None
        if self._acting:
            return None  # an action is running: its own screenshots come first
        shot = asyncio.ensure_future(session.page.screenshot(type="png", timeout=_VIEWER_SHOT_TIMEOUT_MS))
        self._viewer_shot = shot
        try:
            await asyncio.wait({shot})
        except asyncio.CancelledError:  # the viewer went away
            shot.cancel()
            raise
        finally:
            if self._viewer_shot is shot:
                self._viewer_shot = None
        if shot.cancelled():  # dropped because an action started
            return None
        try:
            return shot.result()
        except Exception as exc:  # a frame that timed out or raced a navigation: the next one will do
            logger.debug("live view: frame skipped: %s", exc)
            return None

    def _drop_viewer_shot(self) -> None:
        shot = self._viewer_shot
        if shot is not None and not shot.done():
            shot.cancel()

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
        """The person's input (see ``_user_input``); a dialog it raises is accepted (KAN-172)."""
        was_input = run_id in self._person_input
        self._person_input.add(run_id)
        self._clear_background_click(run_id)  # a popup the person's click opens is theirs to follow
        try:
            return await self._user_input(
                run_id, input_type=input_type, x_ratio=x_ratio, y_ratio=y_ratio, text=text, key=key, delta_y=delta_y
            )
        finally:
            if not was_input:
                self._person_input.discard(run_id)

    def set_person_driving(self, run_id: str, driving: bool) -> None:
        """The loop's takeover state: while the person drives, their dialogs are accepted."""
        was_driving = run_id in self._person_driving
        (self._person_driving.add if driving else self._person_driving.discard)(run_id)
        # The loop calls this with False before every action of its own: only a takeover, or its end,
        # is the person acting.
        self._clear_background_click(run_id, person_acted=driving or was_driving)

    async def _user_input(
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
        """Input from the person during a takeover (KAN-89), sent from the live view.

        Coordinates are fractions of the viewport so the page's scaled image maps
        back to real pixels. Returns False when the run has no browser session.
        This is the person's own input, not the agent's, so it bypasses the policy
        path entirely, so none of the agent-side click guards apply to it.
        """
        session = self._sessions.get(run_id)
        if session is None:
            return False
        page = session.page
        if self._run_mode.get(run_id) == "observable":
            self._require_live_view_on(run_id, page)
        x = max(0.0, min(1.0, x_ratio)) * self._viewport_width
        y = max(0.0, min(1.0, y_ratio)) * self._viewport_height
        if input_type == "click":
            await page.mouse.click(x, y)
        elif input_type == "dblclick":
            await page.mouse.dblclick(x, y)
        elif input_type == "type":
            await page.keyboard.type(text)
        elif input_type == "key":
            await page.keyboard.press(_normalize_key_playwright(key))
        elif input_type == "scroll":
            await page.mouse.move(x, y)
            await page.mouse.wheel(0, delta_y)
        else:
            raise ValueError(f"unsupported input_type {input_type!r}")
        return True

    def _require_live_view_on(self, run_id: str, page: object) -> None:
        """Refuse input when the person's live picture is not this page: what they clicked is something
        else. With no live view registered the picture is a screenshot of ``page`` itself."""
        from operon.browser.manager import NO_LIVE_PAGE_MESSAGE, get_active_manager

        manager = get_active_manager()
        if manager is None or (
            not self._page_closed(page) and self._live_view_page is page and manager.showing_live_page
        ):
            return  # a dropped connection or stopped stream is no live picture, so both count
        self.refollow_live_view(run_id)  # so that trying again works
        raise ValueError(NO_LIVE_PAGE_MESSAGE)

    def live_view_may_show(self, run_id: str) -> bool:
        """Whether the live view can only be showing ``run_id``: the page it is on is that run's, or
        while it is on none yet (a run being set up) no other run has a session here."""
        if self._live_view_page is not None:
            session = self._sessions.get(run_id)
            return session is not None and session.page is self._live_view_page
        return all(other == run_id for other in self._sessions)

    def refollow_live_view(self, run_id: str) -> None:
        """Put the live view back on the run's current page, in the background: observable runs only,
        and not while another switch is still pending."""
        session = self._sessions.get(run_id)
        if session is None or self._page_closed(session.page):
            return
        if all(task.done() for task in self._live_view_tasks):
            self._follow_in_live_view_soon(run_id, session.page)

    async def execute(self, action: AgentAction) -> ExecutedAction:
        # A live-view frame is never taken while an action runs, and one already in flight is dropped: a
        # screenshot that overlaps a navigation can hang in Chromium, and the step's own screenshot then
        # waits behind it (KAN-391: a step stalled until the viewer went away).
        self._acting += 1
        self._drop_viewer_shot()
        try:
            return await self._execute_action(action)
        finally:
            self._acting -= 1

    async def _execute_action(self, action: AgentAction) -> ExecutedAction:
        if action.action_type is ActionType.BATCH:
            return await self._execute_batch(action)
        at = action.action_type
        if self._current_run_id is not None:
            self._collect_late_pages(self._current_run_id, final=True)  # before this action's own pages and flags
        self._set_background_click(False)
        secret_values: tuple[str, ...] = ()
        tab_note: str | None = None
        # A held-key click looks for its new page after the settle wait, which then counts toward the
        # page wait, so a ctrl-click that opens nothing (picking list rows) costs little extra time.
        pending_tabs: _PendingTabs | None = None
        # KAN-400: set once the action's input reached the page. A failure after that point (settle, tab
        # follow, the screenshot) is not a failed action: the click, key or scroll already ran.
        input_sent = False
        # KAN-444: set once a type may have sent input (its focus click ran, or its first key is next). A
        # failure from there until the text is in is "Type failed:", as on the desktop; "type failed:" means
        # it was refused or its focus click failed, and the done check then counts no focus click.
        type_began = False
        drag_began = False  # KAN-469: mouse.down() was attempted
        # KAN-458: what already ran, set once an upload's control or a key press's point was clicked. A
        # failure after that says so: the done check counts that click, and the model must not click again
        # as if nothing happened.
        clicked_first: str | None = None
        try:
            if at is ActionType.NAVIGATE:
                if action.url is None:
                    return self._fail(action, "navigate requires url", FailureCategory.EXECUTION_ERROR)
                if not is_web_url(action.url):
                    return self._fail(action, web_url_refusal(action.url), FailureCategory.EXECUTION_ERROR)
                if refusal := await browser_url_refusal(action.url):
                    return self._fail(action, refusal, FailureCategory.EXECUTION_ERROR)
                page = await self._current_page(foreground=False)
                await page.goto(action.url)
                input_sent = True
                await self._foreground_if_fresh_session()
            elif at is ActionType.LAUNCH_APP:
                if not action.text or action.text.lower() != "browser":
                    return self._fail(action, "native browser executor only supports launch_app for browser", FailureCategory.EXECUTION_ERROR)
                existing = self._current_run_id is not None and self._current_run_id in self._sessions
                if not existing:
                    await self._current_page(foreground=False)
                detail = "Opened browser session" if not existing else "Browser session already active"
                return self._ok(action, detail, None)
            elif at is ActionType.CLICK:
                # Vision-only: coords from the perception layer are the single source
                # of truth. CSS-selector fallbacks are a project contract violation
                # ("no DOM, no selectors, no XPaths in policy/perception").
                page = await self._current_page()
                point = self._action_point(action)
                if point is None:
                    return self._fail(action, "click requires x,y coordinates", FailureCategory.EXECUTION_TARGET_NOT_FOUND)
                click_run = self._current_run_id  # taken once: another run may become current during the wait
                pages_before = self._open_pages()
                try:
                    async with _keys_held(page, action):  # refuses a bad held key before the flag is read
                        background = _opens_background_tab(action)
                        self._set_background_click(background, click_run)
                        await page.mouse.click(*point)
                        input_sent = True
                    if action.modifiers:
                        clicked_at = time.monotonic()
                        self._start_page_wait(click_run, clicked_at)
                        pending_tabs = _PendingTabs(page, pages_before, background, click_run, clicked_at)
                    else:
                        tab_note = await self._follow_click_tabs(action, page, pages_before, background, click_run)
                finally:
                    if pending_tabs is None:
                        self._set_background_click(False, click_run)
            elif at in {ActionType.DOUBLE_CLICK, ActionType.TRIPLE_CLICK, ActionType.RIGHT_CLICK}:
                page = await self._current_page()
                point = self._action_point(action)
                if point is None:
                    return self._fail(action, f"{at.value} requires x,y coordinates", FailureCategory.EXECUTION_TARGET_NOT_FOUND)
                if at is ActionType.RIGHT_CLICK:
                    _require_holdable(action)  # same check as _keys_held, here to refuse before the right-click starts
                    return await self._right_click(page, action, point)
                else:
                    click_run = self._current_run_id
                    pages_before = self._open_pages()
                    try:
                        async with _keys_held(page, action):
                            background = _opens_background_tab(action)
                            self._set_background_click(background, click_run)
                            await page.mouse.click(*point, click_count=2 if at is ActionType.DOUBLE_CLICK else 3)
                            input_sent = True
                        if action.modifiers:
                            # A plain double-click opens no tab of its own (main never followed one); a
                            # held-key one can, like a held-key click.
                            clicked_at = time.monotonic()
                            self._start_page_wait(click_run, clicked_at)
                            pending_tabs = _PendingTabs(page, pages_before, background, click_run, clicked_at)
                    finally:
                        if pending_tabs is None:
                            self._set_background_click(False, click_run)
            elif at is ActionType.HOVER:
                page = await self._current_page()
                point = self._action_point(action)
                if point is None:
                    return self._fail(action, "hover requires x,y coordinates", FailureCategory.EXECUTION_TARGET_NOT_FOUND)
                _require_holdable(action)  # keys on a hover are refused before anything moves
                await page.mouse.move(*point)
                input_sent = True
            elif at is ActionType.TYPE:
                # Atomic Focus+Type (project system invariant): when coordinates
                # are present, click then type in a single executor call so no
                # intervening state can steal focus. No DOM, no selectors, no
                # element-name heuristics — vision-only.
                page = await self._current_page()
                if action.text is None:
                    return self._fail(action, "type requires text", FailureCategory.EXECUTION_ERROR)
                # KAN-103: the value of a {{secret:NAME}} placeholder is resolved here; it is also
                # kept in memory for the run (_run_secret_values) only to mask it in dialog messages.
                try:
                    text, secret_values = resolve_text(action.text)
                    if secret_values and self._current_run_id is not None:
                        self._run_secret_values.setdefault(self._current_run_id, set()).update(secret_values)
                except SecretError as exc:
                    return self._fail(action, f"type failed: {exc}", FailureCategory.EXECUTION_ERROR)
                point = self._action_point(action)
                if point is not None:
                    await page.mouse.click(*point)
                    type_began = True
                    await asyncio.sleep(0.05)
                    if self._dialog_pending():
                        # The focus click raised a dialog that was cancelled: type nothing. The
                        # approved replay then focuses and types, once.
                        return self._ok(action, "Stopped before typing: the page asked a question", None).model_copy(
                            update={"stopped_before_typing": True}
                        )
                type_began = True
                if action.clear_before_typing:
                    await page.keyboard.press("Control+A")
                    await page.keyboard.press("Backspace")
                if await focused_field_is_secret(page):
                    register_typed_secret(text)  # KAN-553: masks records only
                await page.keyboard.type(text)
                if action.press_enter:
                    try:
                        await page.keyboard.press("Enter")
                    except Exception as exc:
                        # KAN-400: the text was typed and Enter was not. Not "type failed:" (the done
                        # check reads that as a refusal before any key) and not success (Enter did not run).
                        return self._fail(
                            action,
                            redact(f"type ran but Enter failed: {exc}", secret_values),
                            FailureCategory.EXECUTION_ERROR,
                        )
                # A failure between the focus click and here stays a failed type; after Enter it is a step after.
                input_sent = True
            elif at is ActionType.PRESS_KEY:
                page = await self._current_page()
                if action.key is None:
                    return self._fail(action, "press_key requires key", FailureCategory.EXECUTION_ERROR)
                key = _normalize_key_playwright(action.key)
                point = self._action_point(action)
                if point is not None:
                    await page.mouse.click(*point)
                    clicked_first = f"{POINT_CLICKED}, but the key may not have been pressed"
                await page.keyboard.press(key)
                input_sent = True
            elif at is ActionType.HOTKEY:
                page = await self._current_page()
                if action.key is None:
                    return self._fail(action, "hotkey requires key", FailureCategory.EXECUTION_ERROR)
                direction = history_direction(action.key)
                if direction == "back":
                    await page.go_back()
                elif direction == "forward":
                    await page.go_forward()
                else:
                    await page.keyboard.press(_normalize_key_playwright(action.key))
                input_sent = True
            elif at is ActionType.SCROLL:
                page = await self._current_page()
                amount = action.scroll_amount or 800
                _require_holdable(action)  # same check as _keys_held, here to refuse before the pointer moves
                if action.x is not None and action.y is not None:
                    # The wheel scrolls whatever is under the pointer: a dialog or side
                    # panel the model pointed at, not always the page.
                    await page.mouse.move(action.x, action.y)
                async with _keys_held(page, action):
                    if action.horizontal:
                        await page.mouse.wheel(amount, 0)  # positive = right
                    else:
                        await page.mouse.wheel(0, -amount)  # positive = up
                    input_sent = True
            elif at is ActionType.DRAG:
                page = await self._current_page()
                if action.x is None or action.y is None or action.x_end is None or action.y_end is None:
                    return self._fail(action, "drag requires x,y,x_end,y_end", FailureCategory.EXECUTION_TARGET_NOT_FOUND)
                _require_holdable(action)  # same check as _keys_held, here to refuse before the pointer moves
                await page.mouse.move(action.x, action.y)
                async with _keys_held(page, action):
                    try:
                        # down() is inside the try: a stop that cancels it after the button went
                        # down must still release it (up() on a button that is up is harmless).
                        drag_began = True
                        await page.mouse.down()
                        await page.mouse.move(action.x_end, action.y_end)
                    finally:
                        await page.mouse.up()
                    input_sent = True  # a gesture that broke part-way (move or release failed) is a failed drag
            elif at is ActionType.WAIT:
                await asyncio.sleep((action.wait_ms or 1000) / 1000)
            elif at in {ActionType.STOP, ActionType.WAIT_FOR_USER}:
                return self._ok(action, "Acknowledged stop" if at is ActionType.STOP else f"Waiting for user: {action.text}", None)
            elif at is ActionType.UPLOAD_FILE:
                file_path = action.text
                if not file_path:
                    return self._fail(action, "upload_file requires text (file path)", FailureCategory.EXECUTION_ERROR)
                page = await self._current_page()
                point = self._action_point(action)
                if point is None:
                    # Vision-only: the upload control is clicked where perception saw
                    # it, never found through the DOM.
                    return self._fail(
                        action,
                        "upload_file requires x/y of the upload control",
                        FailureCategory.EXECUTION_TARGET_NOT_FOUND,
                    )
                async with page.expect_file_chooser(timeout=8000) as fc_info:
                    await page.mouse.click(*point)
                    clicked_first = _upload_clicked_note(at)
                file_chooser = await fc_info.value
                await file_chooser.set_files(file_path)
                input_sent = True
            elif at is ActionType.READ_TEXT:
                # READ_TEXT is the explicit escape hatch from vision-only mode:
                # extracting paragraph innerText has no pixel equivalent, so this
                # path uses DOM selectors by design. All OTHER browser action paths
                # are pure mouse/keyboard primitives over coordinates.
                page = await self._current_page()
                css = action.selector or "main, article, #content, body"
                extracted: str = await page.evaluate(
                    """(sel) => {
                        const el = document.querySelector(sel);
                        if (!el) return "";
                        const paras = Array.from(el.querySelectorAll("p"))
                            .map(p => p.innerText.trim())
                            .filter(t => t.length > 20);
                        return paras.length > 0 ? paras.join("\\n\\n") : el.innerText.trim();
                    }""",
                    css,
                )
                if not extracted:
                    return self._fail(action, f"No text found at selector {css!r}", FailureCategory.EXECUTION_ERROR)
                output_path = action.text
                if output_path:
                    import os as _os
                    parent = _os.path.dirname(_os.path.abspath(output_path))
                    if parent:
                        _os.makedirs(parent, exist_ok=True)
                    with open(output_path, "w", encoding="utf-8") as fh:
                        fh.write(extracted)
                shown = cut_without_fragment(extracted, 500)  # KAN-440: never half a stored secret
                try:
                    after_path = await self._capture_after()
                except Exception as exc:  # the text was read (and written): keep it, say the screenshot failed
                    logger.debug("screenshot after read_text failed: %s", exc)
                    return self._ok(action, shown, None)
                return self._ok(action, shown, after_path)
            elif at is ActionType.UPLOAD_FILE_NATIVE:
                file_path = action.text
                if not file_path:
                    return self._fail(
                        action,
                        "upload_file_native requires text (absolute file path)",
                        FailureCategory.EXECUTION_ERROR,
                    )

                run_id = self._current_run_id or ""
                if self._browser_is_hidden(run_id):
                    return self._fail(
                        action,
                        "upload_file_native requires headed browser mode (OS file picker unavailable in headless)",
                        FailureCategory.EXECUTION_ERROR,
                    )

                # Click the upload control to trigger the native OS file picker.
                # Vision-only: coordinates are required; selector/element-id fallbacks
                # are project contract violations.
                page = await self._current_page()
                point = self._action_point(action)
                if point is None:
                    return self._fail(
                        action,
                        "upload_file_native requires x,y coordinates",
                        FailureCategory.EXECUTION_TARGET_NOT_FOUND,
                    )
                # KAN-548: known before the click, so a run that cannot tell its own file window opens none.
                browser_pid = await self._own_browser_pid(page)
                if browser_pid is None:
                    return self._fail(
                        action,
                        "upload_file_native failed: Operon could not tell which file window would be its own, "
                        "so nothing was clicked",
                        FailureCategory.EXECUTION_ERROR,
                    )
                await page.mouse.click(*point)
                clicked_first = _upload_clicked_note(at)

                # Wait for OS picker to appear, then run deterministic macro.
                await asyncio.sleep(1.0)
                macro_result = await asyncio.to_thread(run_os_picker_macro, file_path, browser_pid=browser_pid)

                if macro_result.outcome is PickerOutcome.SUCCESS:
                    # KAN-400: only a successful macro means the file was chosen; the click alone is not input.
                    input_sent = True
                    after_path = await self._capture_after()
                    return self._ok(action, macro_result.detail, after_path)

                category_map = {
                    PickerOutcome.PICKER_NOT_DETECTED: FailureCategory.PICKER_NOT_DETECTED,
                    PickerOutcome.FILE_NOT_REFLECTED: FailureCategory.FILE_NOT_REFLECTED,
                    PickerOutcome.NOT_IN_FRONT: FailureCategory.EXECUTION_ERROR,
                    PickerOutcome.UNAVAILABLE: FailureCategory.EXECUTION_ERROR,
                }
                why = f"{at.value} failed: {clicked_first}: {macro_result.detail}"
                failed = self._fail(action, why, category_map[macro_result.outcome])
                try:
                    after_path = await self._capture_after()
                except Exception as exc:  # keep the macro's own failure; no screenshot to name
                    logger.debug("screenshot after failed upload_file_native failed: %s", exc)
                    return failed
                return ExecutedAction(
                    action=failed.action,
                    success=False,
                    detail=failed.detail,
                    artifact_path=after_path,
                    execution_trace=failed.execution_trace,
                    failure_category=failed.failure_category,
                    failure_stage=failed.failure_stage,
                )
            else:
                return self._fail(action, f"Action '{at}' is not supported on native browser executor", FailureCategory.EXECUTION_ERROR)
            # Only wait for page load after actions that can trigger navigation. A type that presses
            # Enter, or whose text holds a line break (Playwright presses Enter for it), can submit a
            # form or a search (KAN-402); a type without Enter keeps the short pause.
            if at in {
                ActionType.NAVIGATE, ActionType.CLICK, ActionType.DOUBLE_CLICK, ActionType.TRIPLE_CLICK,
                ActionType.PRESS_KEY, ActionType.HOTKEY,
            } or (
                at is ActionType.TYPE
                and (action.press_enter or "\n" in (action.text or "") or "\r" in (action.text or ""))
            ):
                try:
                    await page.wait_for_load_state(timeout=5000)
                except Exception as exc:  # the action already ran
                    # A slow page (or a popup that closed itself) is not a failed
                    # click: the verifier judges the outcome from the screen.
                    logger.debug("wait_for_load_state after %s did not finish: %s", at.value, exc)
            run_page = (
                self._sessions[pending_tabs.run_id].page
                if pending_tabs is not None and pending_tabs.run_id in self._sessions else None
            )  # read before the settle, so a popup event that moves the run during it also counts
            await self.settle_now(self._action_delay(at))
            if pending_tabs is not None:
                tab_note = await self._follow_click_tabs(
                    action, pending_tabs.clicked_page, pending_tabs.pages_before, pending_tabs.background,
                    pending_tabs.run_id, clicked_at=pending_tabs.clicked_at,
                )
                session = self._sessions.get(pending_tabs.run_id) if pending_tabs.run_id is not None else None
                if session is not None and session.page is not run_page:
                    await self.settle_now(self._action_delay(at))  # the run moved to the new page: let it settle too
            after_path = await self._capture_after()
            detail = f"Executed {at.value}{holding_phrase(action.modifiers)}"
            # The detail is the run record; the model hears about the tab through pop_change_note (a
            # successful action's detail reaches it only when the agent ran another action than proposed).
            if tab_note is not None:
                detail += f". {tab_note}"
            return self._ok(action, detail, after_path)
        except Exception as exc:
            if input_sent:
                # KAN-400: the input ran; what failed is the step after it. Report the action as run, with
                # no after screenshot (artifact_path stays None: never name one that was not taken).
                return self._ok(action, redact(f"{at.value} ran; the step after it failed: {exc}", secret_values), None)
            why = f"{at.value} failed: {exc}"
            if type_began:
                why = f"Type failed: it broke off part-way, so the field may hold part of the text: {exc}"
            elif clicked_first:
                why = f"{at.value} failed: {clicked_first}: {exc}"
            elif drag_began:
                why = f"{at.value} failed: {DRAG_BUTTON_WENT_DOWN}: {exc}"
            return self._fail(action, redact(why, secret_values), FailureCategory.EXECUTION_ERROR)
        finally:
            if pending_tabs is not None:
                self._set_background_click(False, pending_tabs.run_id)

    async def _right_click(self, page, action: AgentAction, point: tuple[int, int]) -> ExecutedAction:
        """Right-click, and fail when nothing visible appeared.

        A page's own context menu shows up in the next screenshot. Chromium's native
        menu does not: page screenshots never include it. Reporting that as a plain
        success left the model acting against a menu it could not see, so an
        unchanged screen is reported as a failure that says why.
        """
        # Hover first and let hover effects settle, so a highlight under the pointer
        # is not mistaken for a menu.
        await page.mouse.move(*point)
        await asyncio.sleep(0.15)
        before = await page.screenshot(type="png")
        async with _keys_held(page, action):
            await page.mouse.click(*point, button="right")
        try:
            await asyncio.sleep(self._action_delay(ActionType.RIGHT_CLICK))
            after = await page.screenshot(type="png")
        except Exception as exc:  # KAN-400: the right-click ran; only the look at the result failed
            return self._ok(action, f"right_click ran; the step after it failed: {exc}", None)
        if not _screens_differ(before, after):
            return self._fail(
                action,
                "Right-click showed nothing on the page. A native browser context menu is not "
                "visible in screenshots; use a left-click, a keyboard shortcut or the page's own controls.",
                FailureCategory.CLICK_NO_EFFECT,
            )
        detail = f"Executed right_click{holding_phrase(action.modifiers)}"
        try:
            after_path = await self._capture_after()
        except Exception as exc:  # KAN-400
            return self._ok(action, f"right_click ran; the step after it failed: {exc}", None)
        return self._ok(action, detail, after_path)

    def _action_delay(self, action_type: ActionType) -> float:
        """Return the post-action settle delay appropriate for each action type."""
        delays = {
            ActionType.NAVIGATE: 1.0,
            ActionType.CLICK: 0.3,
            ActionType.DOUBLE_CLICK: 0.3,
            ActionType.TRIPLE_CLICK: 0.3,
            ActionType.RIGHT_CLICK: 0.3,
            ActionType.TYPE: 0.2,
            ActionType.UPLOAD_FILE: 0.5,
            ActionType.UPLOAD_FILE_NATIVE: 0.5,
            ActionType.PRESS_KEY: 0.15,
            ActionType.HOTKEY: 0.15,
            ActionType.SCROLL: 0.1,
            ActionType.DRAG: 0.2,
            ActionType.HOVER: 0.05,
            ActionType.SELECT: 0.2,
        }
        return delays.get(action_type, self._post_action_delay)

    def _clear_background_click(self, run_id: str, *, person_acted: bool = True) -> None:
        session = self._sessions.get(run_id)
        if session is not None:
            session.background_click = False
            if person_acted:
                session.click_person_acted = True

    def _set_background_click(self, value: bool, run_id: str | None = None) -> None:
        """Set the background-click flag on ``run_id``'s session (the current run when not given).
        Setting or clearing it starts or ends a click; once the click returns, a set flag claims popup
        events for ``_NEW_PAGE_WAIT_S`` more."""
        if run_id is None:
            run_id = self._current_run_id
        session = self._sessions.get(run_id) if run_id is not None else None
        if session is not None:
            session.background_click = value
            session.click_popups = []
            session.click_person_acted = False
            # Open-ended while the press runs (a busy page can hold mouse.click for a long time); the
            # page wait's end is set when the click returns (_start_page_wait).
            session.background_click_until = float("inf") if value else 0.0

    def _start_page_wait(self, run_id: str | None, clicked_at: float) -> None:
        """The click returned: a popup event counts as its background tab until the page wait ends."""
        session = self._sessions.get(run_id) if run_id is not None else None
        if session is not None and session.background_click:
            session.background_click_until = clicked_at + _NEW_PAGE_WAIT_S

    def _open_pages(self) -> list[Any]:
        """The pages the current run's context holds now (empty when there is no session)."""
        session = self._sessions.get(self._current_run_id) if self._current_run_id is not None else None
        return list(session.context.pages) if session is not None else []

    def _fresh_pages(self, session: _BrowserSession, pages_before: list[Any]) -> list[Any]:
        """Open pages the context holds now that it did not hold before the click. A page a background
        tab opened meanwhile is never this click's, whatever keys were held (the clicked page is the
        run's page, so it and its popups are never background)."""
        return [
            p for p in session.context.pages
            if not any(p is q for q in pages_before) and not self._page_closed(p)
            and (p not in self._background_pages or any(p is q for q in session.click_popups))
        ]

    async def _follow_click_tabs(
        self, action: AgentAction, clicked_page: Page, pages_before: list[Page], background: bool,
        run_id: str | None = None, *, clicked_at: float | None = None,
    ) -> str | None:
        """Handle a page the click just opened, as a person's browser does (KAN-314), and return
        what the model should be told, or None.

        Only a page that was not open before the click counts, so an older background tab is never
        taken for this click's. After a held-key click it waits briefly for that page (Chromium adds
        it after the click returns, with no popup event). A background-tab click (ctrl-click; Command
        on a Mac) leaves the new tab behind and the run stays; any other click moves to the new page
        (shift-click opens a window, ctrl+shift-click a foreground tab, a plain click a popup).
        The model is told about a held-key click's page, and about any click's page when the person
        also acted meanwhile (the page may be theirs, so the note says what the screen shows, not who
        opened it); a plain click's own popup gets no note, as before.
        """
        if run_id is None:
            run_id = self._current_run_id
        if run_id is None:
            return None
        session = self._sessions.get(run_id)
        if session is None:
            return None
        await self._ensure_open_page(run_id, session)
        fresh = self._fresh_pages(session, pages_before)
        if action.modifiers:
            # Counted from the click, so time already spent settling counts toward the wait.
            deadline = (clicked_at if clicked_at is not None else time.monotonic()) + _NEW_PAGE_WAIT_S
            # A double or triple click can open a page per click, on separate polls: keep collecting
            # until the wait ends (Codex). A single click stops at its page.
            multi = action.action_type in {ActionType.DOUBLE_CLICK, ActionType.TRIPLE_CLICK}
            while (multi or not fresh) and time.monotonic() < deadline:
                await asyncio.sleep(_NEW_PAGE_POLL_S)
                fresh = self._fresh_pages(session, pages_before)
        if not fresh:
            if action.modifiers and not getattr(session, "click_person_acted", False):
                self._record_page_arrivals(session)
                session.late_watch = (
                    list(pages_before), holding_phrase(action.modifiers),
                    (clicked_at if clicked_at is not None else time.monotonic()) + _LATE_PAGE_WATCH_S,
                    clicked_page,
                )
            return None
        if background and any(p is session.page for p in fresh):
            # The run is already on this click's page (the person's input cleared the background flag
            # and a popup event moved the run): it is not a background tab, so report what the screen shows.
            background = False
        if background:
            self._background_pages.update(fresh)
        for opened in fresh:  # a held-key double-click can open two
            self._attach_page_listeners(opened, run_id, opener=await self._real_opener(session, opened, clicked_page))
        new_page = fresh[-1]  # the newest, as main did (sibling popups: the run takes the last one; Codex)
        held = holding_phrase(action.modifiers)
        if background:
            tabs = "a new background tab" if len(fresh) == 1 else f"{len(fresh)} new background tabs"
            note = (
                f"The click{held} opened the link in {tabs}; "
                "the screen still shows the page that was clicked."
            )
            logger.info("Click%s opened a background tab at %s; staying on the current page", held, url_origin_for_log(getattr(new_page, "url", None)))
        else:
            page_before_load = session.page
            shown_page = page_before_load
            if session.page is not new_page and not self._page_closed(new_page):
                # Adopt it before its load wait, so a popup it opens while loading moves the run on
                # (its popup handler follows only from the run's page) and its closing sends the run back.
                session.page = new_page
                self._follow_in_live_view_soon(run_id, new_page)
                shown_page = new_page
            try:
                await new_page.wait_for_load_state("domcontentloaded", timeout=5000)
            except Exception:  # a slow page is still the page to work in
                pass
            moved_on = session.page
            if (
                moved_on is not new_page and not self._page_closed(moved_on)
                and not any(moved_on is p for p in fresh) and moved_on not in self._background_pages
                and not any(moved_on is p for p in pages_before)  # a close handler sending it back is not a child
            ):
                # A popup event moved the run during the load wait (the new page opened its own popup):
                # the run is on that child now, so keep it there.
                new_page = moved_on
            still_open = [p for p in fresh if not self._page_closed(p)]
            if not still_open:
                # Every page it opened closed itself while loading (an OAuth or payment popup): the
                # run is where it was (the clicked page, or where the close handler put it), so stay
                # there and claim nothing.
                if self._page_closed(session.page) and not self._page_closed(page_before_load):
                    session.page = page_before_load  # the close event has not come yet
                    self._follow_in_live_view_soon(run_id, page_before_load)
                return None
            if self._page_closed(new_page):
                new_page = still_open[-1]  # a held-key double-click opened two and one closed: take the other
            self._background_pages.discard(new_page)  # the run is on it now: no longer a background tab
            session.page = new_page
            if new_page is not page_before_load:
                logger.info("New tab detected after click — switched session to %s", url_origin_for_log(getattr(new_page, "url", None)))
            if new_page is not shown_page:
                self._follow_in_live_view_soon(run_id, new_page)
            if getattr(session, "click_person_acted", False):
                # The person also acted meanwhile, so a page may be theirs: say what the screen shows,
                # not which click opened it.
                note = (
                    "A new tab or window opened while the person was also acting, and the screen now shows it."
                    if len(still_open) == 1 else
                    f"{len(still_open)} new tabs or windows opened while the person was also acting, "
                    "and the screen now shows the newest."
                )
            elif held:
                opened_what = "a new tab or window, and the screen now shows it" if len(still_open) == 1 else (
                    f"{len(still_open)} new tabs or windows, and the screen now shows the newest"
                )
                note = f"The click{held} opened {opened_what}."
            else:
                note = None
        if note is not None:
            self._tab_notes.setdefault(run_id, []).append(note)
        return note

    @staticmethod
    async def _real_opener(session: _BrowserSession, opened: Page, clicked_page: Page) -> Page:
        """The page that really opened ``opened`` when the browser knows it and it is still one of this
        run's pages; otherwise the clicked page (a link opened with noopener has no opener)."""
        try:
            opener = await opened.opener()
        except Exception:  # a closed page or an old driver: fall back to the clicked page
            return clicked_page
        if opener is not None and any(opener is p for p in session.context.pages):
            return opener
        return clicked_page

    @staticmethod
    def _action_point(action: AgentAction) -> tuple[int, int] | None:
        if action.x is not None and action.y is not None:
            return action.x, action.y
        return None

    async def _execute_batch(self, action: AgentAction) -> ExecutedAction:
        if not action.actions:
            return self._fail(action, "batch requires actions", FailureCategory.EXECUTION_ERROR)
        outermost = self._executing_child is None
        try:
            return await self._execute_batch_children(action, outermost)
        finally:
            # Every exit (blocked child, a raising check, a failure) clears the index, or it
            # would leak and mislabel the next batch's dialogs.
            if outermost:
                self._executing_child = None

    async def _execute_batch_children(self, action: AgentAction, outermost: bool) -> ExecutedAction:
        completed: list[str] = []
        last_artifact_path: str | None = None
        for index, child_action in enumerate(action.actions or []):
            if outermost:
                self._executing_child = index
            # The first child was checked before the batch started; later ones may
            # run on a page an earlier child opened.
            blocked = None
            if index > 0 and self.batch_child_check is not None:
                blocked = await self.batch_child_check(child_action)
            if blocked is not None:
                return ExecutedAction(
                    action=action,
                    success=False,
                    artifact_path=last_artifact_path,
                    failure_category=FailureCategory.EXECUTION_ERROR,
                    **batch_blocked_fields(child_action, blocked, index),
                )
            try:
                result = await self.execute(child_action)
            finally:
                if outermost:
                    self._executing_child = None
            note_step_frame(result.artifact_path)  # KAN-552
            completed.append(f"{child_action.action_type.value}:{'ok' if result.success else 'failed'}")
            if not result.success:
                return ExecutedAction(
                    action=action,
                    success=False,
                    **batch_failure_fields(child_action, result, index),
                    artifact_path=result.artifact_path,
                    execution_trace=result.execution_trace,
                    failure_category=result.failure_category,
                    failure_stage=result.failure_stage,
                )
            last_artifact_path = result.artifact_path
            if self._dialog_pending():
                # A dialog was cancelled in this child: the later children must not run. The
                # person's answer then replays from this index exactly, and "not executed"
                # is true for the rest. (A second dialog cannot overwrite the first.)
                # The wording and the stop marks (a nested batch's, a type that never started) live in
                # batch_detail.py, shared with every executor.
                fields = batch_stop_fields(child_action, result, index, completed)
                return self._ok(action, fields["detail"], last_artifact_path).model_copy(update=fields)
        return self._ok(action, f"Executed batch: {', '.join(completed)}", last_artifact_path)

    def _dialog_pending(self) -> bool:
        """Whether a dialog was cancelled for the current run and not yet taken by the loop."""
        return self._current_run_id is not None and self._current_run_id in self._pending_dialogs

    def pop_last_dialog_message(self, run_id: str) -> str | None:
        """Return and clear the last JS dialog message for a run (or None)."""
        return self._last_dialog_message.pop(run_id, None)

    def set_dialog_policy(self, run_id: str, *, accept: bool) -> None:
        """The loop's rule for the run's confirm/prompt/beforeunload dialogs (KAN-172).

        ``accept`` is what the loop decides: True in auto permission mode (or with the trust gate off, unless
        the mode is ask), but not in auto mode when the intent check is on with the trust gate; otherwise
        such a dialog is cancelled and left for the person (see ``pop_pending_dialog``)."""
        self._dialog_accept_all[run_id] = accept

    def arm_accept_next_dialog(self, run_id: str, kind: str, message: str) -> None:
        """Accept the next dialog of the run, once, if it is this one: the person approved
        exactly this (type, message). Any other dialog is cancelled and asked about again."""
        self._dialog_accept_next[run_id] = (kind, message)

    def disarm_accept_next_dialog(self, run_id: str) -> None:
        self._dialog_accept_next.pop(run_id, None)

    def pop_pending_dialog(self, run_id: str) -> tuple[str, str, int | None] | None:
        """Return and clear the dialog cancelled for the run: (type, message, index of the
        top-level batch child that raised it, or None outside a batch), or None."""
        return self._pending_dialogs.pop(run_id, None)

    def _forget_run_dialogs(self, run_id: str) -> None:
        self._dialog_accept_all.pop(run_id, None)
        self._dialog_accept_next.pop(run_id, None)
        self._pending_dialogs.pop(run_id, None)
        self._last_dialog_message.pop(run_id, None)
        self._run_secret_values.pop(run_id, None)
        self._person_input.discard(run_id)
        self._person_driving.discard(run_id)
        self._tab_notes.pop(run_id, None)

    async def get_current_url(self) -> str | None:
        page = await self._current_page()
        return page.url

    async def current_url_for_run(self, run_id: str) -> str | None:
        session = self._sessions.get(run_id)
        if session is None:
            return None
        return session.page.url

    @property
    def structure_backend(self) -> StructureBackend | None:
        """The DOM-reading structure backend (KAN-271), only when a structure switch is on."""
        from operon.agent.structure import structure_enabled

        if not structure_enabled():
            return None
        backend = getattr(self, "_structure_backend", None)
        if backend is None:
            from operon.executor.browser_structure import BrowserStructureBackend

            backend = self._structure_backend = BrowserStructureBackend(self)
        return backend

    async def settle_now(self, fallback_delay: float, *, min_s: float | None = None) -> None:
        """Wait for the page to settle (OPERON_SETTLE_DETECT), else sleep ``fallback_delay``."""
        await self._small_frames.settle(self._change_notes.settle, self._grab_signature, fallback_delay, min_s=min_s)

    def pop_small_frames(self) -> list[bytes]:
        """The small frames of a moving screen since the last call (OPERON_SMART_CAPTURE)."""
        return self._small_frames.pop()

    def _record_page_arrivals(self, session: _BrowserSession) -> None:
        """Note when each new page of the session's context arrives (once per session)."""
        if session.arrivals_wired:
            return
        on = getattr(session.context, "on", None)
        if on is None:
            return
        arrivals = self._page_arrivals

        def _arrived(page: Any) -> None:
            try:
                arrivals[page] = time.monotonic()
            except TypeError:  # a page that cannot be weakly referenced is not recorded (see _weak_get)
                pass

        try:
            on("page", _arrived)
        except Exception:  # no page event: late pages count from when they are seen
            return
        session.arrivals_wired = True

    @staticmethod
    def _weak_get(table: weakref.WeakKeyDictionary[Any, Any], page: Any, default: Any) -> Any:
        """``table.get(page, default)``, with ``default`` for a page that cannot be weakly referenced."""
        try:
            return table.get(page, default)
        except TypeError:
            return default

    def _collect_late_pages(self, run_id: str, *, final: bool = False) -> None:
        """A held-key click's page that came after its wait (no popup event moved the run onto it) is
        a background tab: mark it so, wire it, and queue a note. A page counts if it arrived before the
        watch's deadline, however late the run looks (a model turn can outlast the watch); a page whose
        arrival was not recorded counts from when it is seen. The watch ends once it finds a page, at
        its deadline, when the person acts, or at the next action (``final``); a check that finds
        nothing before then keeps it (the loop asks for notes right after the click returns). A popup
        another page announced is never the click's, so it is left as it is."""
        session = self._sessions.get(run_id)
        watch = getattr(session, "late_watch", None) if session is not None else None
        if session is None or watch is None:
            return
        pages_before, held, until, clicked_page = watch
        if getattr(session, "click_person_acted", False):
            session.late_watch = None
            return
        now = time.monotonic()
        late = [
            p for p in session.context.pages
            if not any(p is q for q in pages_before) and not self._page_closed(p)
            and p is not session.page and p not in self._background_pages
            and self._weak_get(self._page_arrivals, p, now) <= until
            and self._weak_get(self._popup_openers, p, clicked_page) is clicked_page
        ]
        if not late:
            if final or now > until:
                session.late_watch = None
            return
        session.late_watch = None
        self._background_pages.update(late)
        for page in late:
            self._attach_page_listeners(page, run_id)
        what = "a new tab or window" if len(late) == 1 else f"{len(late)} new tabs or windows"
        self._tab_notes.setdefault(run_id, []).append(
            f"An earlier click{held} opened {what} after a delay, left in the background; "
            "the screen still shows the page the run was on."
        )

    def pop_change_note(self) -> str | None:
        """The change notes collected since the last call (OPERON_CHANGE_NOTE) and the current run's
        notes about tabs its clicks opened (KAN-314, always on), or None."""
        notes = [n for n in (self._change_notes.pop(),) if n]
        if self._current_run_id is not None:
            self._collect_late_pages(self._current_run_id)
            notes.extend(self._tab_notes.pop(self._current_run_id, []))
        return " ".join(notes) or None

    async def _grab_signature(self, keep: Callable[[bytes], None] | None = None) -> bytes | None:
        """One small grayscale frame of the page, for settle detection; ``keep`` also gets the grabbed image.

        With no browser open for the run yet, there is nothing to watch: return None (the
        settle wait then sleeps its fixed time) instead of launching the browser inside the
        wait's time limit, where a slow start would be cancelled half-way (KAN-203).
        """
        if self._current_run_id is None or self._current_run_id not in self._sessions:
            return None
        try:
            page = await self._current_page(foreground=False)
            shot = await page.screenshot(type="jpeg", quality=40)
        except Exception as exc:  # settle falls back to a plain sleep
            logger.debug("settle: page grab failed: %s", exc)
            return None
        if keep is not None:
            await asyncio.to_thread(keep, shot)  # decoding and shrinking stay off the event loop
        return frame_signature(shot)

    async def context_reset(self) -> None:
        """Dismiss open modals/dropdowns, clear focus traps, scroll to top.

        Never clicks blind: the click (which only puts focus on the page background) goes
        to a point that is blank in a fresh screenshot, or is skipped. What was pressed,
        clicked or skipped is noted in ``last_reset_actions`` for the run trace.
        """
        self.last_reset_actions = []
        try:
            page = await self._current_page(foreground=False)
        except Exception:
            self.last_reset_actions.append("no page: nothing reset")
            return
        try:
            await page.keyboard.press("Escape")
            await asyncio.sleep(0.2)
            self.last_reset_actions.append("pressed Escape")
            point = await self._blank_reset_point(page)
            if point is None:
                logger.info("context_reset: no blank region found; skipping the focus click")
                self.last_reset_actions.append("skipped focus click: no blank region among the candidate points")
            else:
                await page.mouse.click(point[0], point[1])
                await asyncio.sleep(0.1)
                self.last_reset_actions.append(f"clicked blank region at ({point[0]}, {point[1]})")
            await page.keyboard.press("Home")
            self.last_reset_actions.append("pressed Home")
        except Exception:
            logger.debug("context_reset: browser reset failed", exc_info=True)
            self.last_reset_actions.append("browser reset failed part-way")

    async def _blank_reset_point(self, page) -> tuple[int, int] | None:
        """A point (CSS px) on a plain-background part of the page, or None.

        The screenshot may be at a device scale other than 1: samples are taken at the
        scaled position and size, and the click stays in CSS px. A screenshot whose size
        cannot be read, or whose scale is not uniform, means no click.
        """
        try:
            png = await page.screenshot(type="png")
            with Image.open(io.BytesIO(png)) as img:
                img_w, img_h = img.size
            scale_x, scale_y = img_w / self._viewport_width, img_h / self._viewport_height
            if abs(scale_x - scale_y) > 0.02 or scale_x <= 0:
                logger.info("context_reset: screenshot scale %.2fx%.2f is not uniform; no click", scale_x, scale_y)
                return None
            background = png_dominant_color(png)
        except Exception:
            logger.debug("context_reset: screenshot failed", exc_info=True)
            return None
        candidates = reset_click_candidates(self._viewport_width, self._viewport_height)

        def has_content(x: int, y: int) -> bool:
            sx, sy = round(x * scale_x), round(y * scale_x)
            inner = png_region_rgb(png, sx, sy, round(BLANK_REGION_RADIUS * scale_x))
            wide = png_region_rgb(png, sx, sy, round(WIDE_REGION_RADIUS * scale_x))
            return not is_plain_background(inner, wide, background)

        try:
            return first_blank_point(candidates, has_content)
        except Exception:
            logger.debug("context_reset: blank-region check failed", exc_info=True)
            return None

    async def session_reset(self, start_url: str | None = None) -> None:
        """Go back to the run start URL, or reload the current page without one.

        The loop passes ``start_url`` only when the trust gate allows it. Without it the
        page is reloaded, never sent somewhere the agent did not choose.
        """
        self.last_reset_actions = []
        try:
            page = await self._current_page(foreground=False)
        except Exception:
            self.last_reset_actions.append("no page: nothing reset")
            return
        try:
            if start_url and not is_web_url(start_url):
                # KAN-191: never open a non-web start URL; behave as if there were none.
                self.last_reset_actions.append("start URL is not an http or https link: did not navigate to it")
                start_url = None
            if start_url and (refusal := await browser_url_refusal(start_url, "start URL")):
                self.last_reset_actions.append(f"did not navigate: {refusal}")
                start_url = None
            if start_url:
                await page.goto(start_url, wait_until="domcontentloaded", timeout=15000)
                self.last_reset_actions.append(f"navigated to the start URL {start_url}")
            elif page.url and page.url != "about:blank":
                await page.reload(wait_until="domcontentloaded", timeout=15000)
                self.last_reset_actions.append("reloaded the current page (no allowed start URL)")
            else:
                await self.context_reset()
                return
            await asyncio.sleep(0.5)
        except Exception:
            logger.debug("session_reset: navigation failed, falling back to context_reset", exc_info=True)
            await self.context_reset()
            self.last_reset_actions.insert(0, "navigation failed")

    async def _capture_after(self) -> str:
        session = self._sessions.get(self._current_run_id) if self._current_run_id is not None else None
        shot_page = session.page if session is not None else None
        try:
            frame = await self.capture()
        except Exception:
            # The page the run had moved to (a popup) closed itself while it was being captured.
            # The action ran, so capture the page the run is back on instead of failing the step.
            current = session.page if session is not None else None
            if not any(p is not None and self._page_closed(p) for p in (shot_page, current)):
                raise
            frame = await self.capture()  # _current_page moves the run off a closed page first
        return frame.artifact_path

    async def _own_browser_pid(self, page) -> int | None:
        """Process id of the browser that shows ``page``, as Chromium itself reports it (KAN-548)."""
        try:
            cdp = await page.context.browser.new_browser_cdp_session()
            try:
                info = await cdp.send("SystemInfo.getProcessInfo")
            finally:
                await cdp.detach()
            return next((int(p["id"]) for p in info["processInfo"] if p["type"] == "browser"), None)
        except Exception as exc:
            logger.debug("could not read the browser's process id: %s", exc)
            return None

    async def _current_page(self, *, foreground: bool = True) -> Page:
        if self._current_run_id is None:
            raise RuntimeError("No active browser run id set.")
        session = await self._ensure_session(self._current_run_id, foreground=foreground)
        await self._ensure_open_page(self._current_run_id, session)
        return session.page

    @staticmethod
    def _page_closed(page: object) -> bool:
        """Whether Playwright reports the page closed (anything else counts as open)."""
        try:
            closed = page.is_closed()  # type: ignore[attr-defined]
        except Exception:  # an unreadable page is treated as open
            return False
        if inspect.iscoroutine(closed):  # an async test double, never a real page
            closed.close()
            return False
        return closed is True

    def _open_page_after_close(self, session: _BrowserSession, opener: Page | None = None) -> Page | None:
        """The page to work in when the current one closed: the opener when still open,
        else the most recently opened page that is. None when no page is left."""
        if opener is not None and opener is not session.page and not self._page_closed(opener):
            return opener
        open_pages = [
            p for p in reversed(list(session.context.pages))
            if p is not session.page and not self._page_closed(p)
        ]
        # A tab a ctrl-click left in the background is the last choice: the run never moved there.
        for candidate in open_pages:
            if candidate not in self._background_pages:
                return candidate
        return open_pages[0] if open_pages else None

    async def _ensure_open_page(self, run_id: str, session: _BrowserSession) -> None:
        """Make session.page an open page: a popup that closed itself (OAuth, payment)
        leaves it on a closed one. Fails cleanly when the run has no page left."""
        if not self._page_closed(session.page):
            return
        replacement = self._open_page_after_close(session)
        if replacement is None:
            raise RuntimeError(
                "The browser has no open page left: the last tab was closed "
                "(for example a popup that closed itself)."
            )
        session.page = replacement
        self._background_pages.discard(replacement)  # the run is on it now: no longer background
        self._attach_page_listeners(replacement, run_id)  # a page that came late may have none yet
        logger.info("The current tab was closed — switched session to %s", url_origin_for_log(getattr(replacement, "url", None)))
        self._follow_in_live_view_soon(run_id, replacement)

    def _follow_in_live_view_soon(self, run_id: str, page: object) -> None:
        """Schedule the live view to follow ``page`` (observable mode); keeps a reference to the task.
        The old page is left at once, so its picture and input stop before the new one is found."""
        if self._run_mode.get(run_id) != "observable":
            return
        from operon.browser.manager import get_active_manager

        manager = get_active_manager()
        if manager is not None and not (page is self._live_view_page and manager.showing_live_page):
            manager.leave_page()
            self._live_view_page = None
        task = asyncio.get_running_loop().create_task(self._follow_in_live_view(run_id, page))
        self._live_view_tasks.add(task)
        task.add_done_callback(self._live_view_tasks.discard)

    async def _ensure_session(self, run_id: str, *, foreground: bool = True) -> _BrowserSession:
        existing = self._sessions.get(run_id)
        if existing is not None:
            return existing
        async with self._session_lock:
            existing = self._sessions.get(run_id)
            if existing is not None:
                return existing
            return await self._open_session(run_id, foreground=foreground)

    async def _open_session(self, run_id: str, *, foreground: bool) -> _BrowserSession:
        mode = self._run_mode.get(run_id, "batch")

        if mode == "observable":
            return await self._ensure_session_observable(run_id, foreground=foreground)

        # Batch mode: always use an isolated Playwright Chromium so the browser
        # closes cleanly when the task ends.
        return await self._ensure_session_batch(run_id, foreground=foreground)

    def _observable_launch_args(self) -> list[str]:
        # --headless=new renders to an off-screen surface that CDP
        # Page.startScreencast CAN capture — no OS window appears.
        # Launches pass headless=False to tell Playwright not to inject its own
        # --headless flag (which would force old headless mode); we manage it ourselves.
        # Caveat: some sites detect headless via JS fingerprinting.
        # --headless=new is far less detectable than old headless but not
        # invisible. If specific benchmarks regress with anti-bot blocks
        # after this change, browser fingerprint masking is the fix, not
        # reverting this flag.
        return [
            "--headless=new",
            f"--window-size={self._viewport_width},{self._viewport_height}",
            "--remote-debugging-port=9222",
            "--no-first-run",
            "--no-default-browser-check",
            *_WEBRTC_ARGS,
        ]

    def _take_profile(self, run_id: str) -> tuple[Path, ProfileLock] | None:
        """Operon's profile folder and its lock for this run, or None when it uses a fresh browser.

        One Chromium can hold the profile at a time (KAN-406): a run that cannot take the lock (another
        run, or the sign-in window) gets a fresh browser, as before."""
        if not get_settings().browser_profile:
            return None
        lock = ProfileLock()
        try:
            profile_dir = ensure_profile_dir()
            acquired = lock.try_acquire()
        except (ProfileError, OSError) as exc:
            # A folder or lock that cannot be prepared is the same outcome as a busy one.
            logger.warning(
                "OPERON_BROWSER_PROFILE is on but the profile cannot be prepared (%s): run %s uses a fresh, empty browser",
                exc, run_id,
            )
            return None
        if not acquired:
            logger.warning(
                "OPERON_BROWSER_PROFILE is on but the profile is in use (another run or "
                "`operon browser-profile open`): run %s uses a fresh, empty browser",
                run_id,
            )
            return None
        return profile_dir, lock

    async def _ensure_session_observable_profile(
        self, run_id: str, profile_dir: Path, profile_lock: ProfileLock, *, foreground: bool
    ) -> _BrowserSession:
        """An observable run on Operon's profile: its own Chromium on port 9222, closed with the run."""
        playwright = None
        context = None
        try:
            from playwright.async_api import async_playwright

            # The shared browser holds port 9222, which the live view connects to.
            if self._obs_browser is not None:
                await self._disconnect_live_view()
                await self.close_persistent_browser()
            playwright = await async_playwright().start()
            context_kwargs, video_dir = self._context_kwargs(run_id)
            context = await playwright.chromium.launch_persistent_context(
                user_data_dir=str(profile_dir),
                headless=False,  # as for the shared browser: --headless=new is in the args
                args=self._observable_launch_args(),
                proxy=await self._browser_proxy(),
                **context_kwargs,
            )
            self._note_har(context, context_kwargs)
            page = context.pages[0] if context.pages else await context.new_page()
            await self._sign_in_to_proxy(context, page)
            self._attach_page_listeners(page, run_id)
            if foreground and hasattr(page, "bring_to_front"):
                await page.bring_to_front()
            async with self._live_view_lock:  # after an earlier run's close has stopped its stream
                await self._attach_live_view(page, 9222)
            session = _BrowserSession(
                playwright=playwright,
                browser=None,
                context=context,
                page=page,
                video_dir=video_dir,
                browser_pid=None,
                profile_lock=profile_lock,
            )
        except BaseException:
            # As in batch mode: the lock is freed only after Chromium and the driver are stopped.
            try:
                await self._close_started_parts(context=context, playwright=playwright)
            finally:
                profile_lock.release()
                await self._disconnect_live_view()
            raise
        self._sessions[run_id] = session
        self._fresh_session_run_id = run_id
        return session

    async def _ensure_session_observable(self, run_id: str, *, foreground: bool = True) -> _BrowserSession:
        """Observable mode: reuse the persistent browser across tasks; only context+page are new.
        With Operon's browser profile, each run has its own Chromium on the profile instead (KAN-573)."""
        await self._close_other_sessions(run_id)
        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:
            raise RuntimeError("playwright is not installed for native browser execution.") from exc

        profile = self._take_profile(run_id)
        if profile is not None:
            return await self._ensure_session_observable_profile(run_id, *profile, foreground=foreground)

        # A shared browser that crashed or was closed stays stored, and no run can use it (KAN-604).
        if self._obs_browser is not None and not self._obs_browser.is_connected():
            logger.warning("Observable mode: the persistent browser is gone; starting a new one")
            await self._disconnect_live_view()
            await self.close_persistent_browser()

        # First observable run: launch Chromium and keep it alive.
        # Subsequent runs skip launch entirely and reuse _obs_browser.
        if self._obs_browser is None:
            obs_playwright = await async_playwright().start()
            try:
                obs_browser = await obs_playwright.chromium.launch(
                    headless=False,  # Playwright must not inject --headless; we own it
                    args=self._observable_launch_args(),
                    proxy=await self._browser_proxy(),
                )
            except Exception:
                await obs_playwright.stop()
                raise
            self._obs_playwright = obs_playwright
            self._obs_browser = obs_browser
            logger.info("Observable mode: persistent Chromium launched (port 9222, --headless=new)")
        else:
            # Set together with _obs_browser at launch, so neither is None here.
            if self._obs_playwright is None or self._obs_browser is None:
                raise RuntimeError("observable browser is not running: its Playwright driver or browser is missing")
            obs_playwright = self._obs_playwright
            obs_browser = self._obs_browser
            logger.info("Observable mode: reusing persistent browser for run %s", run_id)

        context_kwargs, video_dir = self._context_kwargs(run_id)
        # The persistent browser stays for the next task. A failure here closes only
        # the context this start created and did not store (KAN-193).
        context = None
        try:
            context = await obs_browser.new_context(**context_kwargs)
            self._note_har(context, context_kwargs)
            page = await context.new_page()
            await self._sign_in_to_proxy(context, page)
            self._attach_page_listeners(page, run_id)

            if foreground and hasattr(page, "bring_to_front"):
                await page.bring_to_front()
            # Once the page exists: connecting right after launch found no page of ours
            # and streamed a blank one the manager made for itself.
            async with self._live_view_lock:  # after an earlier run's close has stopped its stream
                await self._attach_live_view(page, 9222)

            session = _BrowserSession(
                playwright=obs_playwright,
                browser=obs_browser,
                context=context,
                page=page,
                video_dir=video_dir,
                browser_pid=None,
            )
        except Exception:
            await self._close_started_parts(context=context)
            raise
        self._sessions[run_id] = session
        self._fresh_session_run_id = run_id
        return session

    async def _ensure_session_batch(self, run_id: str, *, foreground: bool = True) -> _BrowserSession:
        """Batch mode: launch an isolated Chromium per task, close it when the task ends."""
        await self._close_other_sessions(run_id)
        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:
            raise RuntimeError("playwright is not installed for native browser execution.") from exc
        playwright = await async_playwright().start()
        # Anything raised after start(), up to storing the session, must close the
        # browser and Playwright this start opened. The foreground bring-to-front
        # stays outside: a stored session is closed later by aclose_run (KAN-193).
        browser = None
        context = None
        profile_lock: ProfileLock | None = None
        try:
            chromium_executable = getattr(playwright.chromium, "executable_path", None)
            launch_headless = self._browser_is_hidden(run_id)
            # browser_pid is only consumed by _bring_browser_to_foreground (gated
            # to non-headless runs). Skip the WMI/CIM PowerShell calls entirely
            # when launching headless — they fire twice per session, each can
            # briefly grab focus on some Windows configs even with
            # CREATE_NO_WINDOW (WMI initialization side-effect).
            if launch_headless:
                before_pids: set[int] = set()
            else:
                before_pids = self._chrome_process_ids(chromium_executable) if chromium_executable else set()
            # No --remote-debugging-port: nothing attaches to a batch browser over
            # CDP (observable mode owns port 9222), and an open port would let any
            # local process read and drive this browser.
            launch_args = [
                f"--window-size={self._viewport_width},{self._viewport_height}",
                "--window-position=0,0",
                *_WEBRTC_ARGS,
            ]
            context_kwargs, video_dir = self._context_kwargs(run_id)
            profile = self._take_profile(run_id)
            if profile is not None:
                profile_dir, profile_lock = profile
                # A failure here is cleaned up by the handler below, which frees the lock
                # only after Chromium and the driver are stopped.
                context = await playwright.chromium.launch_persistent_context(
                    user_data_dir=str(profile_dir),
                    headless=launch_headless,
                    args=launch_args,
                    proxy=await self._browser_proxy(),
                    **context_kwargs,
                )
                self._note_har(context, context_kwargs)
            if context is None:
                browser = await playwright.chromium.launch(
                    headless=launch_headless,
                    args=launch_args,
                    proxy=await self._browser_proxy(),
                )
                context = await browser.new_context(**context_kwargs)
                self._note_har(context, context_kwargs)
                page = await context.new_page()
            else:
                page = context.pages[0] if context.pages else await context.new_page()
            await self._sign_in_to_proxy(context, page)
            self._attach_page_listeners(page, run_id)

            if foreground and hasattr(page, "bring_to_front"):
                await page.bring_to_front()
            if not launch_headless and foreground:
                await self._reset_browser_zoom(page)
            session = _BrowserSession(
                playwright=playwright,
                browser=browser,
                context=context,
                page=page,
                video_dir=video_dir,
                # Only resolve browser_pid for non-headless launches — it is solely
                # consumed by _bring_browser_to_foreground, which is a no-op headless.
                browser_pid=(
                    self._detect_browser_pid(chromium_executable, before_pids)
                    if (chromium_executable and not launch_headless)
                    else None
                ),
                profile_lock=profile_lock,
            )
        except BaseException:
            # Any exit, a cancelled start included, closes what this start opened and lets go of the profile.
            try:
                await self._close_started_parts(context=context, browser=browser, playwright=playwright)
            finally:
                if profile_lock is not None:
                    profile_lock.release()
            raise
        self._sessions[run_id] = session
        self._fresh_session_run_id = run_id
        if not launch_headless and foreground:
            await self._bring_browser_to_foreground(session.browser_pid)
            await asyncio.sleep(self._foreground_settle_s)
        return session

    async def _attach_live_view(
        self, page: object, port: int, *, wait_s: float = _LIVE_VIEW_WAIT_S,
        wanted: Callable[[], bool] | None = None,
    ) -> None:
        """Point the live view (screencast and the user's input) at ``page``.

        Connects the BrowserManager to this executor's Chromium on ``port`` if it
        isn't connected (a manager whose browser is gone is replaced), then has it
        follow the run's page, trying again for up to ``wait_s`` while ``wanted()``.
        Best-effort: a failure stops the live picture, never the run."""
        from operon.api import ws_stream as _ws
        from operon.browser.manager import (
            BrowserManager,
            _target_id,
            get_active_manager,
            set_active_manager,
        )

        if self._live_view_page is not page:
            self._live_view_page = None
        loop = asyncio.get_running_loop()
        deadline = loop.time() + wait_s
        connected_here = False
        error: Exception | None = None
        manager = get_active_manager()
        while wanted is None or wanted():
            if manager is None or not manager.is_connected:
                if connected_here:
                    break
                try:
                    if manager is not None:  # its browser is gone
                        set_active_manager(None)
                        _ws.set_browser_manager(None)
                        await asyncio.wait_for(manager.disconnect(), _LIVE_VIEW_CLOSE_S)
                    manager = BrowserManager()
                    await asyncio.wait_for(manager.connect(port), _LIVE_VIEW_CONNECT_S)
                    manager.leave_page()  # its first page is not the run's
                    set_active_manager(manager)
                    _ws.set_browser_manager(manager)
                except Exception as exc:  # no retry: the screenshot fallback takes over
                    logger.warning("Observable mode: live view unavailable — %s", exc)
                    return
                connected_here = True
                deadline = loop.time() + wait_s
                logger.info("Observable mode: live view connected to the executor's Chromium on port %d", port)
            try:
                async with asyncio.timeout_at(deadline):
                    target_id = await _target_id(page)
                    if target_id is not None and await manager.follow_target(
                        target_id, timeout_s=deadline - loop.time(), wanted=wanted
                    ):
                        await manager.start_screencast(fps=15)
                        if wanted is None or wanted():
                            self._live_view_page = page
                            return
            except Exception as exc:  # a tab still being set up fails here; so does the time limit
                error = exc
            if loop.time() >= deadline:
                break
            await asyncio.sleep(_LIVE_VIEW_RETRY_S)
        self._live_view_page = None
        if manager is None:
            return
        manager.leave_page()
        try:
            await asyncio.wait_for(manager.stop_screencast(), _LIVE_VIEW_CLOSE_S)
        except Exception:
            logger.debug("Observable mode: stopping the screencast failed", exc_info=True)
        if wanted is None or wanted():
            logger.warning(
                "Observable mode: the browser on port %d did not show this run's page (%s); "
                "is another Chrome using the port? The live picture is stopped.",
                port,
                type(error).__name__ if error is not None else "no such page",
            )

    async def _follow_in_live_view(self, run_id: str, page: object) -> None:
        """Keep the live view on the page the run works in after it switches tabs.

        Switches run one at a time, and one whose page the run has already left
        is dropped: two quick popups must not leave the view on the older tab."""
        if self._run_mode.get(run_id) != "observable":
            return

        def wanted() -> bool:
            session = self._sessions.get(run_id)
            return session is not None and session.page is page

        async with self._live_view_lock:
            if wanted():
                await self._attach_live_view(page, 9222, wait_s=_LIVE_VIEW_SWITCH_WAIT_S, wanted=wanted)

    def _attach_page_listeners(self, page: Page, run_id: str, opener: Page | None = None) -> None:
        """Wire console/network/dialog/close listeners onto a newly created page.

        ``opener`` is the page that opened this one (a popup), where the run goes back to
        when this page closes itself."""
        if page in self._listened_pages:
            return  # found both by a popup event and by the after-click check: one set of listeners
        self._listened_pages.add(page)

        def _on_popup(popup) -> None:
            # Chromium can emit the popup after mouse.click() has returned, so
            # the immediate context.pages check in execute() can miss it.
            # Follow the event as well, including popups opened by a popup.
            session = self._sessions.get(run_id)
            if page in self._background_pages and (session is None or session.page is not page):
                self._background_pages.add(popup)  # opened by a tab the run is not on: background too
            self._attach_page_listeners(popup, run_id, opener=page)
            try:
                self._popup_openers[popup] = page
            except TypeError:  # a page that cannot be weakly referenced is not recorded
                pass
            in_click = session is not None and _in_background_click(session)
            if session is not None and in_click and popup not in self._background_pages:
                # This ctrl-click's own tab: background from the first moment, before the click's
                # page wait ends, so a dialog it shows at once is not put to the person.
                self._background_pages.add(popup)
                session.click_popups.append(popup)
            if session is not None and (in_click or popup in self._background_pages):
                return  # a ctrl-click (Command on a Mac) opened it: a background tab, the run stays
            if session is not None and session.page is page:
                session.page = popup
                self._follow_in_live_view_soon(run_id, popup)

        def _on_close(_closed=None) -> None:
            # The page the run works in closed (a popup closing itself after OAuth or
            # payment): go back to the opener, else the newest open page. With none left
            # session.page stays, and the next _current_page raises a clear error.
            session = self._sessions.get(run_id)
            if session is None or session.page is not page:
                return
            replacement = self._open_page_after_close(session, opener)
            if replacement is None:
                logger.warning("The run's last open page closed")
                return
            session.page = replacement
            self._background_pages.discard(replacement)  # the run is on it now: no longer background
            self._attach_page_listeners(replacement, run_id)  # a page that came late may have none yet
            logger.info("The current tab closed — switched session to %s", url_origin_for_log(getattr(replacement, "url", None)))
            self._follow_in_live_view_soon(run_id, replacement)

        page.on("popup", _on_popup)
        page.on("close", _on_close)
        page.on("console", lambda msg: logger.debug("BROWSER_LOG [%s]: %s", msg.type, msg.text))
        page.on("requestfailed", lambda req: logger.warning(
            "NETWORK_FAIL: %s — %s", url_origin_for_log(req.url), req.failure
        ))

        async def _on_dialog(dialog) -> None:
            kind = dialog.type
            msg = redact(dialog.message or "", self._run_secret_values.get(run_id, ()))
            session = self._sessions.get(run_id)
            if page in self._background_pages and (session is None or session.page is not page):
                # A tab a ctrl-click left in the background: the screenshot does not show it, so its
                # question is not put to the person or the model. Cancelled, as before KAN-314.
                logger.info("BROWSER_DIALOG [%s] in a background tab cancelled: %s", kind, msg)
                await dialog.dismiss()
                return
            if kind == "alert" or run_id in self._person_input or run_id in self._person_driving:
                accept = True  # it only informs, or the person is driving and answers it themselves
            elif self._dialog_accept_next.get(run_id) == (kind, msg):
                del self._dialog_accept_next[run_id]  # the person approved this very dialog: once
                accept = True
            else:
                accept = self._dialog_accept_all.get(run_id, False)
            logger.info("BROWSER_DIALOG [%s] %s: %s", kind, "accepted" if accept else "cancelled", msg)
            if accept:
                self._last_dialog_message[run_id] = msg
                await dialog.accept()  # a prompt takes its default value
            else:
                # Not the executor's call: cancel it, and leave it for the loop to ask the person.
                # Two dialogs in one action: the first one is what the person is asked about.
                # The later one is cancelled; if the action is replayed it asks again.
                self._pending_dialogs.setdefault(run_id, (kind, msg, self._executing_child))
                await dialog.dismiss()

        page.on("dialog", _on_dialog)

    def _browser_is_hidden(self, run_id: str) -> bool:
        """Whether the run's browser has no window on screen.

        Observable runs always use ``--headless=new``, whatever the request or BROWSER_HEADLESS says,
        and test-safe mode hides every browser.
        ``configure_run`` stores None for a request that did not choose, which means the default, not
        "visible" (KAN-547)."""
        if self._run_mode.get(run_id) == "observable" or get_settings().test_safe_mode:
            return True
        chosen = self._run_headless.get(run_id)
        return self._headless if chosen is None else chosen

    async def focus_window(self) -> None:
        """Bring the run's browser window to the foreground. No-op when the browser is hidden."""
        if self._current_run_id is None or self._browser_is_hidden(self._current_run_id):
            return
        session = self._sessions.get(self._current_run_id)
        if session is None:
            return
        await self._bring_browser_to_foreground(session.browser_pid)

    async def _foreground_if_fresh_session(self) -> None:
        if self._current_run_id is None:
            return
        if self._fresh_session_run_id != self._current_run_id:
            return
        session = self._sessions.get(self._current_run_id)
        if session is None or self._browser_is_hidden(self._current_run_id):
            return
        await self._bring_browser_to_foreground(session.browser_pid)
        await asyncio.sleep(0.5)

    def _write_blank_png(self, path: Path) -> None:
        frame = np.full((self._viewport_height, self._viewport_width, 3), 255, dtype=np.uint8)
        cv2.imwrite(str(path), frame)

    async def _bring_browser_to_foreground(self, browser_pid: int | None) -> None:
        if browser_pid is None:
            # Chrome, VS Code, ChatGPT and other Chromium-based apps share our window class, so
            # without a pid any window we picked could be one of the person's own apps (KAN-547).
            logger.debug("Browser window not brought to the front: its process id is unknown")
            return
        for _ in range(8):
            if self._focus_browser_window(browser_pid):
                return
            await asyncio.sleep(self._focus_retry_s)
        self._app_activate_browser_window(browser_pid)

    @staticmethod
    async def _reset_browser_zoom(page: object) -> None:
        keyboard = getattr(page, "keyboard", None)
        if keyboard is None or not hasattr(keyboard, "press"):
            return
        try:
            await keyboard.press("Control+0")
        except Exception:
            return

    def _focus_browser_window(self, browser_pid: int) -> bool:
        if os.name != "nt":
            return False
        handles = self._find_browser_window_handles(browser_pid)
        for hwnd in reversed(handles):
            if self._activate_window_handle(hwnd):
                return True
        return False

    @staticmethod
    def _find_browser_window_handles(browser_pid: int) -> list[int]:
        if sys.platform != "win32":
            return []
        user32 = ctypes.windll.user32
        handles: list[int] = []

        enum_windows_proc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

        def callback(hwnd, _lparam):
            if not user32.IsWindowVisible(hwnd):
                return True
            process_id = ctypes.c_ulong()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(process_id))
            if int(process_id.value) != browser_pid:
                return True
            class_buffer = ctypes.create_unicode_buffer(256)
            user32.GetClassNameW(hwnd, class_buffer, 256)
            window_class = class_buffer.value
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                if window_class.startswith("Chrome_WidgetWin"):
                    handles.append(int(hwnd))
                return True
            buffer = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buffer, length + 1)
            title = buffer.value
            if "Google Chrome for Testing" in title or window_class.startswith("Chrome_WidgetWin"):
                handles.append(int(hwnd))
            return True

        user32.EnumWindows(enum_windows_proc(callback), 0)
        return handles

    @staticmethod
    def _activate_window_handle(hwnd: int) -> bool:
        if sys.platform != "win32":
            return False
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        SW_RESTORE = 9
        SW_SHOW = 5
        ASFW_ANY = 0xFFFFFFFF
        VK_MENU = 0x12
        KEYEVENTF_KEYUP = 0x0002
        foreground = user32.GetForegroundWindow()
        foreground_thread = user32.GetWindowThreadProcessId(foreground, None) if foreground else 0
        current_thread = kernel32.GetCurrentThreadId()
        attached = False
        if hasattr(user32, "AllowSetForegroundWindow"):
            user32.AllowSetForegroundWindow(ASFW_ANY)
        if foreground_thread and foreground_thread != current_thread:
            attached = bool(user32.AttachThreadInput(foreground_thread, current_thread, True))
        if hasattr(user32, "IsIconic") and user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, SW_RESTORE)
        else:
            user32.ShowWindow(hwnd, SW_SHOW)
        if hasattr(user32, "keybd_event"):
            user32.keybd_event(VK_MENU, 0, 0, 0)
            user32.keybd_event(VK_MENU, 0, KEYEVENTF_KEYUP, 0)
        user32.BringWindowToTop(hwnd)
        if hasattr(user32, "SetActiveWindow"):
            user32.SetActiveWindow(hwnd)
        if hasattr(user32, "SetFocus"):
            user32.SetFocus(hwnd)
        result = bool(user32.SetForegroundWindow(hwnd))
        if attached:
            user32.AttachThreadInput(foreground_thread, current_thread, False)
        return result

    @staticmethod
    def _app_activate_browser_window(browser_pid: int) -> bool:
        if os.name != "nt":
            return False
        command = (
            "$wshell = New-Object -ComObject WScript.Shell; "
            # A number, not a quoted string: AppActivate reads a string as a window title.
            f"if ($wshell.AppActivate({browser_pid})) {{ exit 0 }} "
            "else { exit 1 }"
        )
        try:
            result = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-NonInteractive",
                    "-WindowStyle",
                    "Hidden",
                    "-Command",
                    command,
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
                creationflags=_NO_CONSOLE,
            )
        except Exception:
            return False
        return result.returncode == 0

    @staticmethod
    def _chrome_process_ids(executable_path: str) -> set[int]:
        if os.name != "nt":
            return set()
        escaped_path = executable_path.replace("'", "''")
        command = (
            "Get-CimInstance Win32_Process -Filter \"Name='chrome.exe'\" "
            f"| Where-Object {{ $_.ExecutablePath -eq '{escaped_path}' }} "
            "| Select-Object -ExpandProperty ProcessId "
            "| ConvertTo-Json -Compress"
        )
        try:
            result = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-NonInteractive",
                    "-WindowStyle",
                    "Hidden",
                    "-Command",
                    command,
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
                creationflags=_NO_CONSOLE,
            )
        except Exception:
            return set()
        if result.returncode != 0 or not result.stdout.strip():
            return set()
        try:
            parsed = json.loads(result.stdout)
        except Exception:
            return set()
        if isinstance(parsed, int):
            return {parsed}
        if isinstance(parsed, list):
            return {int(value) for value in parsed if isinstance(value, int)}
        return set()

    def _detect_browser_pid(self, executable_path: str, before_pids: set[int]) -> int | None:
        after_pids = self._chrome_process_ids(executable_path)
        new_pids = sorted(pid for pid in after_pids if pid not in before_pids)
        if new_pids:
            return new_pids[-1]
        existing_pids = sorted(after_pids)
        if existing_pids:
            return existing_pids[-1]
        return None

    async def _close_other_sessions(self, current_run_id: str) -> None:
        stale_run_ids = [run_id for run_id in self._sessions if run_id != current_run_id]
        for stale_run_id in stale_run_ids:
            session = self._sessions.pop(stale_run_id, None)
            self._run_headless.pop(stale_run_id, None)
            self._forget_run_dialogs(stale_run_id)
            stale_mode = self._run_mode.pop(stale_run_id, "batch")
            if session is None:
                continue
            # Observable and CDP sessions must not close the shared browser —
            # only the context is owned by the session.
            is_obs = stale_mode in {"observable", "cdp"} or (session.browser is not None and session.browser is self._obs_browser)
            try:
                await self._close_session(session, observable=is_obs)
            except Exception:
                continue

    def _context_kwargs(self, run_id: str) -> tuple[dict, Path | None]:
        """A run's browser context settings, with the session video when recording is on
        (batch and observable runs alike)."""
        video_dir = self._video_dir_for_run(run_id) if self._record_video else None
        context_kwargs: dict = {
            "viewport": {"width": self._viewport_width, "height": self._viewport_height},
            "device_scale_factor": 1,
        }
        if video_dir is not None:
            video_dir.mkdir(parents=True, exist_ok=True)
            context_kwargs["record_video_dir"] = str(video_dir)
            context_kwargs["record_video_size"] = {
                "width": self._viewport_width,
                "height": self._viewport_height,
            }
        headers = get_settings().browser_extra_headers
        if headers:
            context_kwargs["extra_http_headers"] = dict(headers)
        har_path = self._har_path(run_id)
        if har_path is not None:
            # Recorded under another name: only the cleaned file gets the .har one.
            context_kwargs["record_har_path"] = f"{har_path}.unclean"
            # "embed" and not "omit": "omit" also leaves out the text of what a request posted (KAN-496).
            context_kwargs["record_har_content"] = "embed"
            # Every request but the proxy sign-in, which is Operon's own and no part of the run.
            context_kwargs["record_har_url_filter"] = re.compile(f"^(?!{re.escape(SIGN_IN_URL)})")
        return context_kwargs, video_dir

    def _har_path(self, run_id: str) -> Path | None:
        """Where this run's HAR goes (written when its context closes), or None when off (KAN-496).

        A HAR holds cookies and sign-in headers, so a folder that exports or uploads read is refused, and so is an
        existing folder that other users of this machine can open."""
        configured = get_settings().browser_har_dir
        if configured is None:
            return None
        folder = configured.expanduser().resolve()
        for shared in (runs_dir(), browser_artifacts_dir(), desktop_artifacts_dir(), self._artifact_dir):
            if folder.is_relative_to(shared.resolve()):
                logger.warning(
                    "OPERON_BROWSER_HAR_DIR is inside a folder of run files (%s): no HAR is recorded", shared
                )
                return None
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        if os.name == "posix" and folder.stat().st_mode & 0o077:  # Windows has no such bits
            logger.warning(
                "OPERON_BROWSER_HAR_DIR (%s) is open to other users: no HAR is recorded. Make it private: chmod 700",
                folder,
            )
            return None
        return Path(f"{safe_run_dir(folder, run_id)}.har")

    def _note_har(self, context: BrowserContext, context_kwargs: dict) -> None:
        if "record_har_path" in context_kwargs:
            self._har_files[context] = Path(context_kwargs["record_har_path"])

    async def _close_context(self, context: BrowserContext) -> None:
        """Close a context, which writes its HAR, and clean that file even when the close fails or is cancelled."""
        recorded = getattr(self, "_har_files", {}).pop(context, None)
        if recorded is None:
            await context.close()
            return

        async def close_and_clean() -> None:
            try:
                await context.close()
            finally:
                await asyncio.to_thread(_clean_har, recorded)

        # A task of its own: a cancelled close would look for the file before Playwright has written it.
        task = asyncio.create_task(close_and_clean())
        self._close_tasks.add(task)  # shutdown waits for it
        task.add_done_callback(self._close_tasks.discard)
        try:
            await asyncio.wait({task})  # unlike awaiting it, this leaves the task running when cancelled
        except asyncio.CancelledError:
            task.add_done_callback(self._forget_close_task)  # nobody else will hear its error
            await asyncio.wait({task}, timeout=_SHUTDOWN_STEP_LIMIT_S)
            raise
        task.result()

    async def _stop_live_view(self) -> None:
        """Stop the screencast once an observable run's page closes, so its last frame
        isn't served to the next viewer (a desktop run's page, say). The next
        observable run restarts it when it attaches."""
        from operon.browser.manager import get_active_manager

        async with self._live_view_lock:  # a background switch must not restart it afterwards
            self._live_view_page = None
            manager = get_active_manager()
            if manager is None:
                return
            try:
                await asyncio.wait_for(manager.stop_screencast(), _LIVE_VIEW_CLOSE_S)
            except Exception:
                logger.debug("Observable mode: stopping the screencast failed", exc_info=True)

    async def _disconnect_live_view(self) -> None:
        """Drop the live view's connection to a Chromium that has been closed, so the next observable
        run connects to its own on the same port."""
        from operon.browser.manager import get_active_manager

        async with self._live_view_lock:
            self._live_view_page = None
            manager = get_active_manager()
            if manager is None:
                return
            try:
                await asyncio.wait_for(manager.disconnect(), _LIVE_VIEW_CLOSE_S)
            except Exception:
                logger.debug("Observable mode: disconnecting the live view failed", exc_info=True)

    async def _close_session(self, session: _BrowserSession, *, observable: bool = False) -> None:
        # Every step runs even when an earlier one fails or is cancelled, so Chromium is stopped before
        # the profile is freed; the first error (a cancellation too) is re-raised at the end (KAN-406).
        first_error: BaseException | None = None
        cut_short = False

        async def step(coro: Coroutine[Any, Any, Any]) -> None:
            nonlocal first_error, cut_short
            try:
                if not self._shutdown_gave_up:
                    await coro
                else:
                    limit = asyncio.timeout(_SHUTDOWN_STEP_LIMIT_S)
                    try:
                        async with limit:
                            await coro
                    finally:
                        cut_short = cut_short or limit.expired()
            except BaseException as exc:
                if first_error is None:
                    first_error = exc

        async def close_page() -> None:
            try:
                await session.page.close()
            except Exception:
                pass

        if observable:
            await step(self._stop_live_view())
        if observable and not session.owns_context:
            # CDP mode: the context is the user's default Chrome context — never close it.
            # Only close our task page (an ordinary error is ignored; a cancellation still runs the rest).
            await step(close_page())
        else:
            await step(self._close_context(session.context))
        # An observable run on the profile has a Chromium of its own, like a batch run (KAN-573).
        if not observable or session.profile_lock is not None:
            if session.browser is not None:
                await step(session.browser.close())
            if session.playwright is not None:
                await step(session.playwright.stop())
            if observable:
                await step(self._disconnect_live_view())
        # Only after Chromium is gone may another run or the sign-in window take the profile. After a step was cut
        # short it may still run, so the lock stays held: it is an OS file lock (profile.py) that the system frees
        # when this process, which is shutting down, ends.
        if session.profile_lock is not None:
            if cut_short:
                self._kept_profile_locks.append(session.profile_lock)
            else:
                session.profile_lock.release()
        if first_error is not None:
            raise first_error
        self._finalize_recorded_video(session)

    async def close_persistent_browser(self) -> None:
        """Tear down the shared observable-mode browser (call at server shutdown)."""
        if self._obs_browser is not None:
            try:
                await self._obs_browser.close()
            except Exception:
                pass
            self._obs_browser = None
        if self._obs_playwright is not None:
            try:
                await self._obs_playwright.stop()
            except Exception:
                pass
            self._obs_playwright = None

    async def aclose(self) -> None:
        """Uniform server-shutdown teardown: every run's session still open (a batch
        session owns its own Chromium and Playwright), then the persistent browser.
        Best-effort: one session's failure must not block the rest, and a close that hangs
        is left running after the shared deadline so the shutdown goes on."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _SHUTDOWN_CLOSE_LIMIT_S
        await self._wait_for_shutdown_close(self._close_sessions(), "the run sessions", _SHUTDOWN_CLOSE_LIMIT_S)
        await self._wait_for_shutdown_close(
            self.close_persistent_browser(), "the persistent browser",
            max(deadline - loop.time(), _SHUTDOWN_STEP_LIMIT_S),
        )
        if self._guard_proxy is not None:
            # KAN-690: limited too, since a client that stopped reading can hold the proxy's close for ever.
            await self._wait_for_shutdown_close(
                self._guard_proxy.aclose(), "the browser's proxy", _SHUTDOWN_STEP_LIMIT_S)

    async def _close_sessions(self) -> None:
        """Close every session side by side, so one stuck browser does not cost the others their HAR and video."""

        def detach_all() -> list[Coroutine[Any, Any, None]]:
            detached = [self._detach_session(run_id) for run_id in list(self._sessions)]
            return [self._close_session(s, observable=observable) for s, observable in detached if s is not None]

        async def close_all(closes: list[Coroutine[Any, Any, None]]) -> None:
            for result in await asyncio.gather(*closes, return_exceptions=True):
                if isinstance(result, BaseException):
                    logger.debug("aclose: closing a session failed", exc_info=result)

        async def after_the_lock() -> None:
            # A finished run's own close may still be running, with its session already taken off the list, or a
            # run may be starting. Both hold this lock: wait, then close what the start stored.
            async with self._session_lock:
                await close_all(detach_all())
            if self._close_tasks:  # a cancelled close may have left its HAR still being written
                await asyncio.wait(set(self._close_tasks))

        waits = [close_all(detach_all()), after_the_lock()]
        # cleanup_run's closes take no lock. asyncio.wait raises nothing: each error is logged by its done callback.
        closing = set(self._close_tasks)
        await asyncio.gather(*waits, *([asyncio.wait(closing)] if closing else []))

    async def _wait_for_shutdown_close(self, coro: Coroutine[Any, Any, None], what: str, limit_s: float) -> None:
        """Run one shutdown close, waiting at most ``limit_s``. A close that is still running then is not
        cancelled here: it keeps the profile lock until Chromium is really gone. From then on each step of a
        session close is limited, so the event loop's final cancel cannot leave the process hanging."""
        task = asyncio.create_task(coro)
        self._shutdown_tasks.add(task)
        task.add_done_callback(self._forget_shutdown_task)
        try:
            done, _ = await asyncio.wait({task}, timeout=limit_s)
        except asyncio.CancelledError:
            # The caller gave up: pass it on, and let the close run its remaining steps within the same limit.
            self._shutdown_gave_up = True
            task.cancel()
            await asyncio.wait({task}, timeout=limit_s)
            raise
        if not done:
            self._shutdown_gave_up = True
            logger.warning("aclose: closing %s took over %.0f s; going on without it", what, limit_s)

    def _forget_shutdown_task(self, task: asyncio.Task) -> None:
        self._shutdown_tasks.discard(task)
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            logger.warning("aclose: a browser close failed: %s", error)

    def _video_dir_for_run(self, run_id: str) -> Path:
        return safe_run_dir(self._artifact_dir, run_id) / "session_video"

    def recorded_video_path_for_run(self, run_id: str) -> Path | None:
        video_dir = self._video_dir_for_run(run_id)
        finalized_webm = video_dir / "session.webm"
        if finalized_webm.exists():
            return finalized_webm
        finalized_mp4 = video_dir / "session.mp4"
        if finalized_mp4.exists():
            return finalized_mp4
        candidates = sorted(video_dir.glob("*.webm")) + sorted(video_dir.glob("*.mp4"))
        if len(candidates) == 1:
            return candidates[0]
        return None

    @staticmethod
    def _finalize_recorded_video(session: _BrowserSession) -> None:
        if session.video_dir is None or not session.video_dir.exists():
            return
        video_files = sorted(session.video_dir.glob("*.webm")) + sorted(session.video_dir.glob("*.mp4"))
        if len(video_files) != 1:
            return
        source = video_files[0]
        final_path = session.video_dir / f"session{source.suffix}"
        if final_path.exists():
            return
        source.rename(final_path)

    @staticmethod
    def _ok(action: AgentAction, detail: str, after_path: str | None) -> ExecutedAction:
        trace = ExecutionTrace(
            attempts=[
                ExecutionAttemptTrace(
                    attempt_index=1,
                    revalidation_result="browser_action_no_revalidation",
                    verification_result="success",
                )
            ],
            final_outcome="success",
        )
        return ExecutedAction(
            action=action,
            success=True,
            detail=detail,
            artifact_path=after_path,
            execution_trace=trace,
        )

    @staticmethod
    def _fail(action: AgentAction, detail: str, failure_category: FailureCategory) -> ExecutedAction:
        trace = ExecutionTrace(
            attempts=[
                ExecutionAttemptTrace(
                    attempt_index=1,
                    revalidation_result="browser_action_no_revalidation",
                    verification_result="failure",
                    failure_category=failure_category,
                )
            ],
            final_outcome="failure",
            final_failure_category=failure_category,
        )
        return ExecutedAction(
            action=action,
            success=False,
            detail=detail,
            execution_trace=trace,
            failure_category=failure_category,
            failure_stage=LoopStage.EXECUTE,
        )


# A pixel counts as changed past this intensity difference (out of 255), and the
# screen as changed past this share of pixels. A blinking caret stays far below;
# any menu or popover is well above.
_PIXEL_DELTA = 16
_CHANGED_SHARE = 0.001


def _screens_differ(before: bytes, after: bytes) -> bool:
    """Whether two page screenshots differ by more than a caret blink."""
    if before == after:
        return False
    first = cv2.imdecode(np.frombuffer(before, np.uint8), cv2.IMREAD_GRAYSCALE)
    second = cv2.imdecode(np.frombuffer(after, np.uint8), cv2.IMREAD_GRAYSCALE)
    if first is None or second is None or first.shape != second.shape:
        return True  # cannot compare: do not claim that nothing happened
    changed = np.count_nonzero(cv2.absdiff(first, second) > _PIXEL_DELTA)
    return bool(changed / first.size > _CHANGED_SHARE)
