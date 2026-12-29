"""`operon app` (KAN-405): the Run room in its own window.

A small pywebview window (Edge WebView2 on Windows 11, so no second browser engine) shows the Run room
page. The API runs in this process on loopback only, in a background thread, and stops when the window
closes. The API key reaches the page in the URL fragment, as for `operon open`, and is never printed.
`operon serve` and `operon run` are not touched.
"""

from __future__ import annotations

import socket
import sys
import threading
import time
from importlib import resources
from typing import Any

_HOST = "127.0.0.1"
_STOP_NOTICE_AFTER_S = 5.0
_START_NOTICE_AFTER_S = 30.0
# The app's own port when --port is not given: the Run room keeps its settings in the window's
# storage, which belongs to the page's origin, so a new random port each launch would lose them.
DEFAULT_APP_PORT = 8766
_RUN_VALUE = "Operon"
_RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
INSTALL_HINT = "Install the app extra: pip install operon-agent[app]"


def icon_path(name: str = "operon.ico") -> str:
    return str(resources.files("operon") / "app_assets" / name)


def _run_command() -> str:
    """pythonw.exe next to this interpreter when it exists, so signing in opens no console window."""
    from operon.environments.windows_sandbox import guest_python

    return f'"{guest_python()}" -m operon.cli app'


def _open_log_file_when_headless() -> None:
    """Under pythonw (autostart) stdout and stderr go nowhere, so a failed start would be silent: send
    them to an owner-only file under the runtime folder, stored secrets masked. This module never prints the key."""
    if sys.stderr is not None and sys.stdout is not None:
        return
    import logging
    import os

    from operon.core.paths import runtime_dir
    from operon.core.run_logging import MaskedLogStream

    path = runtime_dir() / "operon-app.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    os.chmod(path, 0o600)  # also tightens a file that already existed
    log = MaskedLogStream(os.fdopen(fd, "a", encoding="utf-8", buffering=1))  # lives as long as the process
    sys.stdout = sys.stderr = log
    logging.basicConfig(stream=log, level=logging.INFO, force=True)


def _set_taskbar_identity() -> None:
    """Windows: give the process its own AppUserModelID so the taskbar groups it as Operon, not Python.
    pywebview's start(icon=) is not used by its Windows backends. A no-op elsewhere."""
    if sys.platform == "win32":
        import ctypes

        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Operon.App")
        except (AttributeError, OSError):
            pass  # cosmetic only


def set_start_with_windows(enabled: bool) -> int:
    """Add or remove the one HKCU Run value "Operon". Windows only; touches nothing else."""
    if sys.platform != "win32":
        print("operon app: --start-with-windows is Windows only.", file=sys.stderr)
        return 2
    import winreg

    try:
        key = winreg.CreateKey(winreg.HKEY_CURRENT_USER, _RUN_KEY)
        try:
            if enabled:
                winreg.SetValueEx(key, _RUN_VALUE, 0, winreg.REG_SZ, _run_command())
            else:
                try:
                    winreg.DeleteValue(key, _RUN_VALUE)
                except FileNotFoundError:
                    pass  # already off
        finally:
            winreg.CloseKey(key)
    except OSError as exc:
        print(f"operon app: could not change the start-with-Windows setting: {exc}", file=sys.stderr)
        return 1
    print("Operon will start with Windows." if enabled else "Operon will not start with Windows.")
    return 0


def _wait_until_up(port: int, thread: threading.Thread, timeout: float | None = None) -> bool:
    """Wait until the server answers. No fixed time limit by default: the server's startup brings up the
    configured desktop environment, which can take minutes (a Windows Sandbox boot, a first container
    build), and has its own start budget; a startup that fails ends the server thread, which ends the wait."""
    started = time.monotonic()
    noticed = False
    while thread.is_alive():
        try:
            with socket.create_connection((_HOST, port), timeout=0.5):
                return True
        except OSError:
            waited = time.monotonic() - started
            if timeout is not None and waited >= timeout:
                return False
            if not noticed and waited >= _START_NOTICE_AFTER_S:
                print("Starting Operon (a desktop environment can take a few minutes to start)...", flush=True)
                noticed = True
            time.sleep(0.05)
    return False


def _webview_storage() -> str:
    """An owner-only folder for the window's storage, so the Run room's settings (permission mode, maximum
    steps, sidebar) survive a restart. pywebview's default private mode keeps nothing between launches."""
    import os

    from operon.core.paths import runtime_dir

    path = runtime_dir() / "app-webview"
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(path, 0o700)  # also tightens a folder that already existed
    return str(path)


def _bind(port: int | None) -> tuple[socket.socket | None, str]:
    """Bind the asked port, or the app's default port, falling back to a free one when the default is
    taken. Returns the socket (None on failure) and a note or an error to print."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if sys.platform != "win32":
        # A relaunch must get the same port while the last run's connections are in TIME_WAIT (KAN-617).
        # Not on Windows, where this would let two processes share the port.
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind((_HOST, port or DEFAULT_APP_PORT))
        return sock, ""
    except OSError as exc:
        sock.close()
        if port:
            return None, f"operon app: cannot listen on {_HOST}:{port}: {exc.strerror or exc}"
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind((_HOST, 0))
    return sock, (
        f"operon app: port {DEFAULT_APP_PORT} is in use, so another one is used; "
        "the Run room's saved settings will not load this time."
    )


def run_app(port: int | None = None) -> int:
    _open_log_file_when_headless()
    try:
        import webview
    except ImportError:
        print(INSTALL_HINT, file=sys.stderr)
        return 2

    import uvicorn

    from operon.api.auth import auth_disabled, client_api_key, local_api_key
    from operon.cli import _configure_server_logging, _load_server_env
    from operon.core.settings import get_settings

    _load_server_env()
    _configure_server_logging("info")
    if not get_settings().api_keys and not auth_disabled():
        local_api_key()  # creates the key file

    sock, note = _bind(port)
    if sock is None:
        print(note, file=sys.stderr)
        return 1
    if note:
        print(note, file=sys.stderr)
    chosen = sock.getsockname()[1]

    from operon.api.server import app as api_app
    from operon.core.runtime import current_runtime

    current_runtime().api_port = chosen  # KAN-557: the phone port must not take it
    server = uvicorn.Server(uvicorn.Config(api_app, host=_HOST, port=chosen, log_level="warning"))
    errors: list[BaseException] = []

    def serve() -> None:
        try:
            server.run(sockets=[sock])
        except BaseException as exc:  # reported by the main thread
            errors.append(exc)

    thread = threading.Thread(target=serve, name="operon-app-server", daemon=True)
    thread.start()
    try:
        if not _wait_until_up(chosen, thread) or errors:
            reason = f": {errors[0]}" if errors else ""
            print(f"operon app: the server did not start{reason}", file=sys.stderr)
            return 1
        from urllib.parse import quote

        key = client_api_key()
        url = f"http://{_HOST}:{chosen}/app" + (f"#key={quote(key, safe='')}" if key else "")
        _set_taskbar_identity()
        webview.create_window("Operon", url, width=1200, height=800)
        start_args: dict[str, Any] = {
            "icon": icon_path("operon.png"),
            "private_mode": False,
            "storage_path": _webview_storage(),
        }
        webview.start(**start_args)
    finally:
        server.should_exit = True
        # No time limit: the server's shutdown stops a billed machine (KAN-80), which can take minutes.
        thread.join(timeout=_STOP_NOTICE_AFTER_S)
        if thread.is_alive():
            print("Stopping Operon (a cloud machine may take a few minutes to stop). Please wait.", flush=True)
            thread.join()
        sock.close()
    return 0


def command(args: Any) -> int:
    flag = getattr(args, "start_with_windows", None)
    if flag is not None:
        return set_start_with_windows(flag == "on")
    return run_app(args.port)
