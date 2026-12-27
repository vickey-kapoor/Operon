"""Windows Sandbox provider (KAN-80, stage 2): a clean, throwaway Windows on this PC.

``start()`` writes a ``.wsb`` configuration and opens Windows Sandbox with it. The
sandbox maps this machine's Python, Operon's virtualenv and Operon's source folder
read-only at the same paths, so the same interpreter and packages run inside with
nothing to install. Its logon command starts ``operon guest`` (``guest.py``), which
writes its address to a small writable "exchange" folder. The host then drives the
sandbox's desktop through ``RemoteDesktopExecutor``.

What crosses into the sandbox: the read-only folders above and a one-time guest
token. Not the repo root, so not ``.env``, and not ``~/.operon``: the Gemini key
stays on the host, which makes every model call. Clipboard, printer, microphone and
camera redirection are off. Everything inside is wiped when the sandbox closes.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from xml.sax.saxutils import escape

import operon
from operon.core.launch_env import launch_env
from operon.core.paths import user_config_dir
from operon.core.settings import get_settings
from operon.core.vault import private_ip_literal
from operon.environments.base import GuestProvider, ProviderCheck
from operon.environments.guest import DEFAULT_GUEST_PORT, new_token

logger = logging.getLogger(__name__)

ENABLE_COMMAND = "Enable-WindowsOptionalFeature -Online -FeatureName Containers-DisposableClientVM -All"
# Process names Windows Sandbox has used across Windows 10 and 11 releases.
# Only the windows and clients: closing the session window lets Windows tear the VM down cleanly
# (about 25 s). Killing WindowsSandboxServer.exe/vmwp.exe by hand orphans the VM, which then
# cannot be killed without admin rights.
#: Seconds taskkill may take before stop() moves on (it only ends the sandbox processes).
_TASKKILL_TIMEOUT_S = 30.0
_SANDBOX_PROCESSES = (
    "WindowsSandboxRemoteSession.exe",
    "WindowsSandboxClient.exe",
    "WindowsSandbox.exe",
)
# Written first thing by the logon script, so a timeout can tell "logon never ran" from "guest crashed".
LOGON_MARKER = "logon.txt"
# Once the logon command has run, the guest gets at least this long to report ready.
_AFTER_LOGON_GRACE_S = 150.0
# Where the guest keeps its own files inside the sandbox (wiped on close).
_GUEST_RUNTIME = r"C:\Users\WDAGUtilityAccount\operon-guest"


def host_memory_mb() -> int | None:
    """This PC's total physical memory in MB; None off Windows or when it cannot be read."""
    if sys.platform == "win32":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(status)
        try:
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys) // (1024 * 1024)
        except (OSError, AttributeError):
            logger.warning("windows-sandbox: could not read this PC's memory", exc_info=True)
    return None


def sandbox_memory_mb(setting: int) -> int:
    """A positive setting wins; otherwise pick what this PC can give (Windows closes a sandbox it cannot)."""
    if setting > 0:
        return setting
    total = host_memory_mb()
    return 2048 if total is not None and total < 12 * 1024 else 4096


class SandboxClosedEarly(RuntimeError):
    """The sandbox opened and then closed before the guest reported ready."""


def sandbox_exe() -> Path:
    return Path(os.getenv("SystemRoot", r"C:\Windows")) / "System32" / "WindowsSandbox.exe"


def sandbox_running() -> bool:
    """Whether a Windows Sandbox (or its tear-down) is still alive: its server process exists.

    A launch while one is alive (or still shutting down after a close) is silently ignored by
    Windows, so ``start()`` waits for this to clear instead of timing out blind.
    """
    if sys.platform != "win32" or not shutil.which("tasklist"):
        return False
    try:
        out = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq WindowsSandboxServer.exe", "/NH"],
            capture_output=True,
            text=True,
            errors="replace",  # localized tasklist output may not decode in the locale codec
            timeout=20,
            check=False,
            env=launch_env(),
        ).stdout
    except (OSError, ValueError, subprocess.SubprocessError):
        return False
    return "WindowsSandboxServer.exe" in out


def wait_for_sandbox_gone(timeout_s: float, *, interval_s: float = 2.0) -> bool:
    """Wait up to ``timeout_s`` for any previous sandbox to finish closing; True when gone."""
    deadline = time.monotonic() + timeout_s
    while sandbox_running():
        if time.monotonic() >= deadline:
            return False
        time.sleep(interval_s)
    return True


def source_dir() -> Path:
    """The folder that holds the ``operon`` package (``src`` in a checkout)."""
    return Path(operon.__file__).resolve().parent.parent


def mapped_folders() -> list[Path]:
    """Read-only folders the guest needs, at the same paths inside: base Python,
    the virtualenv (if any) and Operon's source folder (if not inside the venv)."""
    folders: list[Path] = []
    for raw in (sys.base_prefix, sys.prefix):
        path = Path(raw).resolve()
        if path not in folders:
            folders.append(path)
    src = source_dir()
    if not any(src == f or f in src.parents for f in folders):
        folders.append(src)
    return folders


def guest_python() -> Path:
    """The interpreter the guest runs: this one (the venv's, when there is one)."""
    exe = Path(sys.executable)
    windowless = exe.with_name("pythonw.exe")
    return windowless if windowless.exists() else exe


class WindowsSandboxProvider(GuestProvider):
    name = "windows-sandbox"
    summary = "A clean, throwaway Windows on this PC (Windows Sandbox), wiped when it closes."
    throwaway = True

    @property
    def start_budget_s(self) -> float:
        return float(self.start_timeout_s)

    def __init__(self, *, work_dir: Path | None = None) -> None:
        self.work_dir = work_dir or (user_config_dir() / "windows-sandbox")
        self.exchange = self.work_dir / "exchange"
        self.port = DEFAULT_GUEST_PORT
        settings = get_settings()
        self.memory_mb = sandbox_memory_mb(settings.sandbox_memory_mb)
        self.start_timeout_s = settings.sandbox_start_timeout
        self._guest_host: str | None = None
        self._started = False

    def platform(self) -> str:
        return "windows"

    # ── check ────────────────────────────────────────────────────

    def check(self) -> ProviderCheck:
        problems: list[str] = []
        if sys.platform != "win32":
            problems.append("Windows Sandbox runs only on Windows 10/11 Pro, Enterprise or Education.")
        elif not sandbox_exe().exists():
            problems.append(
                "Windows Sandbox is not turned on. In an administrator PowerShell run "
                f"`{ENABLE_COMMAND}`, then restart."
            )
        if "WindowsApps" in Path(sys.base_prefix).parts:
            problems.append(
                "Operon's Python is the Microsoft Store one, which cannot be shared with the sandbox; "
                "use Python from python.org."
            )
        return ProviderCheck(ok=not problems, problems=tuple(problems))

    # ── configuration files ──────────────────────────────────────

    def guest_command(self) -> str:
        """The batch file the sandbox runs at logon."""
        ex = self.exchange
        python = guest_python()
        dpi_aware = get_settings().dpi_aware
        return "\r\n".join(
            [
                "@echo off",
                f'echo %date% %time% > "{ex / LOGON_MARKER}"',
                f'netsh advfirewall firewall add rule name="Operon guest" dir=in action=allow protocol=TCP localport={self.port} >nul',
                "set PYTHONDONTWRITEBYTECODE=1",
                f"set OPERON_RUNTIME_ROOT={_GUEST_RUNTIME}",
                f"set OPERON_CONFIG_DIR={_GUEST_RUNTIME}",
                f'set PYTHONPATH={source_dir()}',
                *[f"set {key}={value}" for key, value in self.guest_env().items()],
                *(["set OPERON_DPI_AWARE=on"] if dpi_aware else []),
                f'"{python}" -m operon.cli guest --port {self.port} --token-file "{ex / "token.txt"}" '
                f'--ready-file "{ex / "ready.json"}" --log-file "{ex / "guest.log"}"',
                "",
            ]
        )

    def wsb_config(self) -> str:
        """The Windows Sandbox configuration (``.wsb``) XML."""
        rows = [
            "<MappedFolder>"
            f"<HostFolder>{escape(str(folder))}</HostFolder>"
            f"<SandboxFolder>{escape(str(folder))}</SandboxFolder>"
            "<ReadOnly>true</ReadOnly>"
            "</MappedFolder>"
            for folder in mapped_folders()
        ]
        rows.append(
            "<MappedFolder>"
            f"<HostFolder>{escape(str(self.exchange))}</HostFolder>"
            f"<SandboxFolder>{escape(str(self.exchange))}</SandboxFolder>"
            "<ReadOnly>false</ReadOnly>"
            "</MappedFolder>"
        )
        start = escape(f'cmd.exe /c "{self.exchange / "start-guest.cmd"}"')
        return "\n".join(
            [
                "<Configuration>",
                "  <VGpu>Default</VGpu>",
                "  <Networking>Enable</Networking>",
                f"  <MemoryInMB>{self.memory_mb}</MemoryInMB>",
                "  <ClipboardRedirection>Disable</ClipboardRedirection>",
                "  <PrinterRedirection>Disable</PrinterRedirection>",
                "  <AudioInput>Disable</AudioInput>",
                "  <VideoInput>Disable</VideoInput>",
                "  <MappedFolders>",
                *(f"    {row}" for row in rows),
                "  </MappedFolders>",
                f"  <LogonCommand><Command>{start}</Command></LogonCommand>",
                "</Configuration>",
                "",
            ]
        )

    def write_files(self) -> Path:
        """Fresh token, logon script and ``.wsb``; clears the last start's ready file."""
        self.exchange.mkdir(parents=True, exist_ok=True)
        for stale in ("ready.json", "ready.tmp", "guest.log", LOGON_MARKER):
            (self.exchange / stale).unlink(missing_ok=True)
        self._token = new_token()
        (self.exchange / "token.txt").write_text(self._token, encoding="utf-8")
        (self.exchange / "start-guest.cmd").write_text(self.guest_command(), encoding="utf-8")
        wsb = self.work_dir / "operon.wsb"
        wsb.write_text(self.wsb_config(), encoding="utf-8")
        return wsb

    # ── lifecycle ────────────────────────────────────────────────

    def _open(self, wsb: Path) -> None:  # pragma: no cover - needs Windows
        # Run WindowsSandbox.exe directly: the .wsb file association is not always registered
        # (`assoc .wsb` can say "not found"), and os.startfile then opens nothing without an error.
        exe = sandbox_exe()
        if exe.exists():
            subprocess.Popen(
                [str(exe), str(wsb)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                env=launch_env(),
            )
        elif sys.platform == "win32":
            os.startfile(str(wsb))
        else:
            raise OSError("Windows Sandbox is only available on Windows")

    def timeout_message(self) -> str:
        """What a start timeout observed: whether the logon command ran, and the guest log."""
        log = self.exchange / "guest.log"
        tail = log.read_text(encoding="utf-8", errors="replace")[-800:] if log.exists() else "(no guest log)"
        if (self.exchange / LOGON_MARKER).exists():
            seen = "The sandbox ran its logon command, so the guest process started but never reported ready."
        else:
            lower = " or lower OPERON_SANDBOX_MEMORY_MB (for example 2048)" if self.memory_mb > 2048 else ""
            seen = (
                "The sandbox never ran its logon command (no logon marker): it did not open, or it is still "
                f"booting. Windows closes a sandbox that cannot get its {self.memory_mb} MB of memory: close "
                f"other programs{lower}."
            )
        return (
            f"Windows Sandbox did not start Operon's guest within {self.start_timeout_s}s. {seen} "
            f"Sandbox still running: {sandbox_running()}. Guest log:\n{tail}"
        )

    def wait_until_ready(self, *, interval_s: float = 1.0) -> dict:
        """Wait for the guest's ready file, then for its ``/health``."""
        from operon.environments.remote import wait_for_guest

        ready = self.exchange / "ready.json"
        deadline = time.monotonic() + self.start_timeout_s
        seen_up, extended, next_check = False, False, time.monotonic() + 10
        while not ready.exists():
            now = time.monotonic()
            if now >= deadline:
                raise RuntimeError(self.timeout_message())
            if now >= next_check:
                next_check = now + 10
                logged_on = (self.exchange / LOGON_MARKER).exists()
                if logged_on and not extended:
                    # A slow boot (busy PC) can use up the budget before logon; the guest still
                    # gets a full grace period once the sandbox is actually up.
                    extended, deadline = True, max(deadline, now + _AFTER_LOGON_GRACE_S)
                running = sandbox_running()
                if running:
                    seen_up = True
                elif seen_up:
                    # On a loaded PC Windows can drop the sandbox before the guest is up; waiting
                    # out the rest of the budget for a sandbox that is gone only wastes minutes.
                    raise SandboxClosedEarly(
                        "Windows Sandbox closed "
                        + ("after its logon command ran but" if logged_on else "before its logon command ran and")
                        + " before the guest reported ready."
                    )
            time.sleep(interval_s)
        info = json.loads(ready.read_text(encoding="utf-8"))
        self._endpoint = f"http://{info['host']}:{info['port']}"
        # The guest wrote this file: a secret goes to its address only when that is an IP literal
        # on this machine's own networks. Anything else leaves it unset and secrets fail closed.
        host = str(info["host"])
        self._guest_host = host if private_ip_literal(host) else None
        remaining = max(5.0, deadline - time.monotonic())
        return wait_for_guest(self._endpoint, self._token or "", timeout_s=remaining, interval_s=interval_s)

    def start(self) -> None:
        if self._started:
            return
        if not wait_for_sandbox_gone(90):
            # A launch while one runs is silently ignored; fail fast instead of waiting blind.
            raise RuntimeError("Another Windows Sandbox is still running. Close it and start again.")
        wsb = self.write_files()
        logger.info("windows-sandbox: opening %s with %s MB of memory", wsb, self.memory_mb)
        self._open(wsb)
        self._started = True
        try:
            try:
                health = self.wait_until_ready()
            except SandboxClosedEarly as early:
                logger.warning("windows-sandbox: %s (PC busy or low on memory); retrying once", early)
                if not wait_for_sandbox_gone(90):
                    raise RuntimeError(
                        "Windows Sandbox closed early and the previous one is still shutting down; "
                        "not reopening. Wait a minute and start again."
                    ) from early
                self.write_files()
                self._open(wsb)
                health = self.wait_until_ready()
        except BaseException:  # includes cancel and Ctrl+C: never leave the sandbox open
            self.stop()
            raise
        logger.info("windows-sandbox: guest ready at %s (%s)", self._endpoint, health)

    def guest_trusted_host(self) -> str | None:
        return self._guest_host

    def stop(self) -> None:
        if not self._started:
            return
        self._started = False
        self._endpoint = None
        self._guest_host = None
        if sys.platform == "win32" and shutil.which("taskkill"):
            for name in _SANDBOX_PROCESSES:
                try:
                    subprocess.run(
                        ["taskkill", "/IM", name, "/F"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                        env=launch_env(),
                        timeout=_TASKKILL_TIMEOUT_S,
                    )
                except (OSError, subprocess.SubprocessError):
                    logger.warning("windows-sandbox: taskkill %s did not finish", name, exc_info=True)
            wait_for_sandbox_gone(60)  # let the VM finish closing so the next start is not ignored
        (self.exchange / "token.txt").unlink(missing_ok=True)
