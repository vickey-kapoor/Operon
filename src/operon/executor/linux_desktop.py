"""Linux desktop executor: an X11 desktop, as in the Linux container.

Same pyautogui/mss executor as Windows (both work on an X11 display); this
subclass replaces only what is Windows-specific:

* apps come from ``LINUX_APP_LAUNCH_TARGETS`` and start as plain argv lists in
  their own process group, so cleanup can end the app and its children;
* "show desktop" is XFCE's ctrl+alt+d instead of win+d;
* the live view gets JPEG frames of the screen (``live_frame_png``) and
  the person's clicks and keys during a takeover (``user_input``), because the
  person is not sitting at this machine.

Opt in with ``OPERON_DESKTOP_PLATFORM=linux``.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import subprocess
import sys
import time
from typing import Any

from operon.agent.app_catalog import LINUX_APP_LAUNCH_TARGETS
from operon.agent.structure import structure_enabled
from operon.agent.structure.backend import StructureBackend
from operon.executor import desktop as _desktop
from operon.executor.live_view import LiveViewMixin
from operon.models.common import FailureCategory
from operon.models.execution import ExecutedAction
from operon.models.policy import AgentAction

logger = logging.getLogger(__name__)

# Typed key by key at 10 ms a key: at most about 5 s, well inside the guest timeout.
_MAX_KEYED_CHARS = 500


def _write_ascii(text: str, *, gui: Any = None, interval: float = 0.01) -> None:
    """Type printable ASCII, remapping a keycode for "<" on X11 (KAN-326)."""
    if gui is None:
        gui = _desktop.pyautogui
    if "<" not in text:
        gui.write(text, interval)
        return

    # Import lazily: the Linux executor is also imported on Windows.
    from Xlib import X, display
    from Xlib.ext import xtest

    d = display.Display()
    try:
        lo, hi = d.display.info.min_keycode, d.display.info.max_keycode
        table = d.get_keyboard_mapping(lo, hi - lo + 1)
        spare = next((lo + i for i, row in enumerate(table) if not any(row)), None)
        kc = spare if spare is not None else hi
        saved = tuple(table[kc - lo])
        try:
            for i, part in enumerate(text.split("<")):
                if i:
                    gui.failSafeCheck()
                    try:
                        d.change_keyboard_mapping(kc, [(0x3C,) * len(saved)])
                        d.sync()
                        time.sleep(0.05)
                        xtest.fake_input(d, X.KeyPress, kc)
                        xtest.fake_input(d, X.KeyRelease, kc)
                        d.sync()
                        time.sleep(0.05)  # Let the receiving app read the event before restoring.
                    finally:
                        if spare is None:
                            # The borrowed real key may be needed by the following ASCII run.
                            d.change_keyboard_mapping(kc, [saved])
                            d.sync()
                if part:
                    gui.write(part, interval)
        finally:
            if spare is not None:
                # Keep the spare mapped until the app has handled the entire text.
                try:
                    time.sleep(0.2)
                finally:
                    d.change_keyboard_mapping(kc, [saved])
                    d.sync()
    finally:
        d.close()


class LinuxDesktopExecutor(LiveViewMixin, _desktop.DesktopExecutor):
    """Desktop executor for an X11 Linux desktop (XFCE on the Azure VM)."""

    _focus_guard_platform = False
    _structure_backend: StructureBackend | None = None

    async def _focus_needs_masking(self) -> bool:
        """The accessibility tree's answer (KAN-553), whether or not a structure switch is on: records only."""
        from operon.executor.atspi_backend import LinuxAtspiBackend

        return await LinuxAtspiBackend().focus_needs_masking()

    @property
    def structure_backend(self) -> StructureBackend | None:
        """The Linux accessibility-tree backend (KAN-272), only when a structure switch is on."""
        if not structure_enabled():
            return None
        if self._structure_backend is None:
            from operon.executor.atspi_backend import LinuxAtspiBackend

            self._structure_backend = LinuxAtspiBackend()
        return self._structure_backend

    # ── resets ───────────────────────────────────────────────────

    async def reset_desktop(self) -> None:
        """Minimise all windows (XFCE's show-desktop shortcut) for a clean start."""
        try:
            await asyncio.to_thread(_desktop.pyautogui.hotkey, "ctrl", "alt", "d")
            await asyncio.sleep(1.0)
        except Exception:
            logger.debug("reset_desktop: ctrl+alt+d failed, continuing anyway", exc_info=True)
            await asyncio.sleep(0.5)

    # ── typing ───────────────────────────────────────────────────

    async def _enter_text(self, text: str) -> None:
        """Short, printable ASCII is typed key by key: a terminal does not paste on
        ctrl+v (it wants ctrl+shift+v), so the clipboard would drop the text there
        (KAN-166). Anything else is pasted: accents and emoji have no key, a tab or
        newline typed as a key would move focus or submit, and a long text typed key
        by key would outlast the guest's request timeout."""
        if text.isascii() and text.isprintable() and len(text) <= _MAX_KEYED_CHARS:
            await asyncio.to_thread(_write_ascii, text)
        else:
            await super()._enter_text(text)

    def _secret_problem(self, text: str) -> str | None:
        # _write_ascii types printable ASCII as keys, any length. Anything else (an accent,
        # a newline) would need the clipboard or be dropped, so a secret with it fails closed.
        if text.isascii() and text.isprintable():
            return None
        return "this secret has a character that cannot be typed without the clipboard"

    async def _enter_secret(self, text: str) -> None:
        if (problem := self._secret_problem(text)) is not None:
            raise _desktop.SecretError(problem)
        await asyncio.to_thread(_write_ascii, text)

    # ── apps ─────────────────────────────────────────────────────

    async def _exec_launch_app(self, action: AgentAction) -> ExecutedAction:
        if action.text is None:
            return self._fail(action, "launch_app requires text (app name)", FailureCategory.EXECUTION_ERROR)
        # SECURITY: only fixed catalog commands, run as an argv list (no shell).
        command = LINUX_APP_LAUNCH_TARGETS.get(action.text.strip().lower())
        if command is None:
            return self._fail(
                action,
                f"launch_app: '{action.text.strip()}' is not a recognized application; "
                "only catalog apps can be launched.",
                FailureCategory.EXECUTION_ERROR,
            )
        input_sent = False
        try:
            proc = await asyncio.to_thread(
                subprocess.Popen,
                command.split(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                env=_desktop._launch_env(),
            )
            input_sent = True
            if self._current_run_id is not None:
                self._launched_processes.setdefault(self._current_run_id, []).append(proc)
            await asyncio.sleep(self._post_launch_delay)
            # No window tooling here (no wmctrl/xdotool), so the check is the process:
            # one that already exited with an error did not start.
            code = proc.poll() if hasattr(proc, "poll") else None
            if isinstance(code, int) and code != 0:
                return self._fail(
                    action,
                    f"launched '{command}' but it exited with code {code}; the app may not be installed",
                    FailureCategory.EXECUTION_TARGET_NOT_FOUND,
                )
            after_path = await self._capture_after()
            return self._ok(action, f"Launched '{command}'", after_path)
        except FileNotFoundError as exc:
            if input_sent:  # raised after the app started, so it is not "not installed"
                return self._ran(action, exc)
            return self._fail(
                action,
                f"launch failed: '{command.split()[0]}' is not installed",
                FailureCategory.EXECUTION_TARGET_NOT_FOUND,
            )
        except Exception as exc:
            if input_sent:
                return self._ran(action, exc)
            return self._fail(action, f"Launch failed: {exc}", FailureCategory.EXECUTION_ERROR)

    def cleanup_run(self, run_id: str) -> int:
        """End the apps this run launched: each one's whole process group."""
        procs = self._launched_processes.pop(run_id, [])
        self._launched_app_names.pop(run_id, None)
        self._owned_pids.pop(run_id, None)
        if sys.platform == "win32":
            return 0  # process groups are POSIX-only; this executor targets Linux
        closed = 0
        for proc in procs:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                continue  # the app and its children are gone already
            except Exception:
                logger.debug("cleanup: SIGTERM failed for pid %d", proc.pid, exc_info=True)
                continue
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    logger.debug("cleanup: SIGKILL failed for pid %d", proc.pid, exc_info=True)
            closed += 1
        return closed
