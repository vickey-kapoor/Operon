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
from pathlib import Path
from typing import Any

_HOST = "127.0.0.1"
_RUN_VALUE = "Operon"
_RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
INSTALL_HINT = "Install the app extra: pip install operon-agent[app]"


def icon_path(name: str = "operon.ico") -> str:
    return str(resources.files("operon") / "app_assets" / name)


def _run_command() -> str:
    """pythonw.exe next to this interpreter when it exists, so signing in opens no console window."""
    exe = Path(sys.executable)
    windowless = exe.with_name("pythonw.exe")
    chosen = windowless if windowless.exists() else exe
    return f'"{chosen}" -m operon.cli app'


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


def _wait_until_up(port: int, thread: threading.Thread, timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and thread.is_alive():
        try:
            with socket.create_connection((_HOST, port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.05)
    return False


def run_app(port: int | None = None) -> int:
    try:
        import webview
    except ImportError:
        print(INSTALL_HINT, file=sys.stderr)
        return 2

    import uvicorn
    from dotenv import find_dotenv, load_dotenv

    from operon.api.auth import auth_disabled, client_api_key, local_api_key
    from operon.core.paths import load_stored_keys, load_user_env, real_environment
    from operon.core.settings import get_settings

    # As `operon serve`: judge the configuration the server will run with.
    real = real_environment()
    load_dotenv(find_dotenv(usecwd=True), override=True)
    load_user_env()
    load_stored_keys(real)
    if not get_settings().api_keys and not auth_disabled():
        local_api_key()  # creates the key file

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind((_HOST, port or 0))
    except OSError as exc:
        sock.close()
        print(f"operon app: cannot listen on {_HOST}:{port}: {exc.strerror or exc}", file=sys.stderr)
        return 1
    chosen = sock.getsockname()[1]

    from operon.api.server import app as api_app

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
        start_args: dict[str, Any] = {"icon": icon_path("operon.png")}
        webview.start(**start_args)
    finally:
        server.should_exit = True
        thread.join(timeout=15)
        sock.close()
    return 0


def command(args: Any) -> int:
    flag = getattr(args, "start_with_windows", None)
    if flag is not None:
        return set_start_with_windows(flag == "on")
    return run_app(args.port)
