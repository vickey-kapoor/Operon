"""`operon app` (KAN-405): the window code with a fake webview and a fake winreg. No real window."""

from __future__ import annotations

import http.client
import random
import socket
import sys
import types

import httpx
import pytest

from operon import cli

_KEY = "app-test-key-0123456789abcdef"


def _answers(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


class FakeWebview(types.ModuleType):
    def __init__(self, on_start=None) -> None:
        super().__init__("webview")
        self.windows: list[tuple[tuple, dict]] = []
        self.started: list[dict] = []
        self.on_start = on_start

    def create_window(self, *args, **kwargs):
        self.windows.append((args, kwargs))

    def start(self, *args, **kwargs):
        self.started.append(kwargs)
        if self.on_start:
            self.on_start(self)


@pytest.fixture(autouse=True)
def _runtime_root(monkeypatch, tmp_path):
    monkeypatch.setenv("OPERON_RUNTIME_ROOT", str(tmp_path / "runtime"))


def test_the_window_starts_the_server_and_stops_it_when_it_closes(monkeypatch, capsys) -> None:
    monkeypatch.setenv("API_KEYS", _KEY)
    seen: dict = {}

    def while_open(fake: FakeWebview) -> None:
        url = fake.windows[0][0][1]
        seen["url"] = url
        port = int(url.split(":")[2].split("/")[0])
        seen["port"] = port
        seen["status"] = httpx.get(f"http://127.0.0.1:{port}/app", timeout=5).status_code

    fake = FakeWebview(while_open)
    monkeypatch.setitem(sys.modules, "webview", fake)
    assert cli.main(["app"]) == 0
    url = seen["url"]
    assert url.startswith("http://127.0.0.1:") and "/app#key=" in url
    assert url.split("#")[0].count(_KEY) == 0  # the key is only in the fragment
    assert seen["status"] == 200
    assert fake.windows[0][0][0] == "Operon"
    assert fake.started[0]["icon"].endswith("operon.png")
    assert not _answers(seen["port"])  # the server is stopped
    import logging

    assert logging.getLogger("operon").level == logging.INFO  # as `operon serve`
    shown = capsys.readouterr()
    assert _KEY not in shown.out + shown.err


def test_missing_pywebview_exits_2_with_the_hint(monkeypatch, capsys) -> None:
    monkeypatch.setitem(sys.modules, "webview", None)  # makes `import webview` fail
    assert cli.main(["app"]) == 2
    assert "Install the app extra: pip install operon-agent[app]" in capsys.readouterr().err


def test_a_port_that_is_taken_fails_cleanly_and_non_zero(monkeypatch, capsys) -> None:
    monkeypatch.setitem(sys.modules, "webview", FakeWebview())
    monkeypatch.setenv("API_KEYS", _KEY)
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        assert cli.main(["app", "--port", str(busy.getsockname()[1])]) == 1
    assert "cannot listen" in capsys.readouterr().err


class FakeWinreg(types.ModuleType):
    HKEY_CURRENT_USER = "HKCU"
    REG_SZ = 1

    def __init__(self) -> None:
        super().__init__("winreg")
        self.values: dict[tuple[str, str], str] = {}
        self.opened: list[tuple[str, str]] = []

    def CreateKey(self, root, path):
        self.opened.append((root, path))
        return (root, path)

    def SetValueEx(self, key, name, _reserved, _kind, value):
        self.values[(key[1], name)] = value

    def DeleteValue(self, key, name):
        if (key[1], name) not in self.values:
            raise FileNotFoundError(name)
        del self.values[(key[1], name)]

    def CloseKey(self, key):
        pass


def test_start_with_windows_sets_and_removes_only_the_operon_run_value(monkeypatch, capsys, tmp_path) -> None:
    python = tmp_path / "python.exe"  # a folder with no pythonw.exe, whatever the machine running the test has
    python.write_text("")
    monkeypatch.setattr(sys, "executable", str(python))
    fake = FakeWinreg()
    monkeypatch.setitem(sys.modules, "winreg", fake)
    monkeypatch.setattr(sys, "platform", "win32")
    run_key = r"Software\Microsoft\Windows\CurrentVersion\Run"
    assert cli.main(["app", "--start-with-windows", "on"]) == 0
    assert fake.values == {(run_key, "Operon"): f'"{python}" -m operon.cli app'}  # no pythonw next to it
    assert fake.opened == [("HKCU", run_key)]
    assert cli.main(["app", "--start-with-windows", "off"]) == 0
    assert fake.values == {}
    assert cli.main(["app", "--start-with-windows", "off"]) == 0  # already off is fine
    assert "start with Windows" in capsys.readouterr().out


@pytest.mark.skipif(sys.platform == "win32", reason="the refusal is for other platforms")
def test_start_with_windows_is_windows_only_elsewhere(capsys) -> None:
    assert cli.main(["app", "--start-with-windows", "on"]) == 2
    assert "Windows only" in capsys.readouterr().err


@pytest.mark.parametrize("has_pythonw", [True, False])
def test_the_autostart_command_uses_pythonw_only_when_it_exists(monkeypatch, tmp_path, has_pythonw) -> None:
    python = tmp_path / "python.exe"
    python.write_text("")
    if has_pythonw:
        (tmp_path / "pythonw.exe").write_text("")
    monkeypatch.setattr(sys, "executable", str(python))
    expected = tmp_path / ("pythonw.exe" if has_pythonw else "python.exe")
    from operon import app_window

    assert app_window._run_command() == f'"{expected}" -m operon.cli app'


def test_the_taskbar_identity_is_set_on_windows_and_a_no_op_elsewhere(monkeypatch) -> None:
    import ctypes

    from operon import app_window

    calls: list[str] = []
    shell32 = types.SimpleNamespace(SetCurrentProcessExplicitAppUserModelID=calls.append)
    monkeypatch.setattr(ctypes, "windll", types.SimpleNamespace(shell32=shell32), raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    app_window._set_taskbar_identity()
    assert calls == []
    monkeypatch.setattr(sys, "platform", "win32")
    app_window._set_taskbar_identity()
    assert calls == ["Operon.App"]


def test_shutdown_waits_for_a_slow_server_stop_with_no_time_limit(monkeypatch, capsys) -> None:
    import threading
    import time

    import uvicorn

    from operon import app_window

    monkeypatch.setenv("API_KEYS", _KEY)
    monkeypatch.setattr(app_window, "_STOP_NOTICE_AFTER_S", 0.2)
    monkeypatch.setitem(sys.modules, "webview", FakeWebview())
    finished = threading.Event()
    real_run = uvicorn.Server.run

    def slow_run(self, sockets=None):
        real_run(self, sockets)
        time.sleep(1.0)  # a provider.stop() that outlasts the notice (and any old fixed bound)
        finished.set()

    monkeypatch.setattr(uvicorn.Server, "run", slow_run)
    joins: list[float | None] = []
    real_join = threading.Thread.join

    def spy_join(self, timeout=None):
        joins.append(timeout)
        return real_join(self, timeout)

    monkeypatch.setattr(threading.Thread, "join", spy_join)
    assert cli.main(["app"]) == 0
    assert finished.is_set()  # main returned only after the stop finished
    assert None in joins  # the last wait has no timeout
    out = capsys.readouterr().out
    assert "Stopping Operon" in out and _KEY not in out


def test_headless_start_logs_to_an_owner_only_file_without_the_key(monkeypatch, tmp_path) -> None:
    import stat

    from operon import app_window

    monkeypatch.setenv("OPERON_RUNTIME_ROOT", str(tmp_path))
    monkeypatch.setattr(sys, "stderr", None)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setitem(sys.modules, "webview", None)  # fails fast with the hint
    log_holder = {}
    real_open = app_window._open_log_file_when_headless

    def capture() -> None:
        real_open()
        log_holder["out"] = sys.stderr

    monkeypatch.setattr(app_window, "_open_log_file_when_headless", capture)
    import logging

    saved = list(logging.getLogger().handlers)
    try:
        assert app_window.run_app() == 2
    finally:
        logging.getLogger().handlers[:] = saved
    log_holder["out"].flush()
    path = tmp_path / "operon-app.log"
    assert "Install the app extra" in path.read_text(encoding="utf-8")
    if sys.platform != "win32":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    log_holder["out"].close()


@pytest.mark.parametrize("unreadable", [False, True])
def test_the_headless_log_file_masks_log_records_and_prints(monkeypatch, tmp_path, unreadable) -> None:
    import logging

    from operon import app_window
    from operon.core import secret_text, vault

    monkeypatch.setenv("OPERON_RUNTIME_ROOT", str(tmp_path))
    monkeypatch.setenv("OPERON_CONFIG_DIR", str(tmp_path / "config"))
    value = "zq7" + "Xk9pw"
    multi = "mm4Tr8" + "\nvbQ2ws"
    vault.set_secret("a", value)
    vault.set_secret("b", multi)
    if unreadable:

        def fail(*_args, **_kwargs):
            raise vault.SecretError("could not read secret")

        monkeypatch.setattr(secret_text.Masker, "needles", fail)
    monkeypatch.setattr(sys, "stderr", None)
    monkeypatch.setattr(sys, "stdout", None)
    root = logging.getLogger()
    saved, level = list(root.handlers), root.level
    try:
        app_window._open_log_file_when_headless()
        log = sys.stderr
        logging.getLogger("operon.agent.loop").warning("JS dialog captured: %r", f"code {value}")
        print("printed", value)
        print(f"two lines {multi}")
        print(f"tail {value}", end="")
        sys.stdout.flush()
    finally:
        root.handlers[:] = saved
        root.setLevel(level)
    text = (tmp_path / "operon-app.log").read_text(encoding="utf-8")
    log.close()
    assert not [part for part in (value, "mm4Tr8", "vbQ2ws") if part in text]
    if unreadable:
        assert "[log line withheld: the secret vault could not be read]" in text
        assert "JS dialog captured" not in text and "printed" not in text
    else:
        assert "JS dialog captured" in text and "printed [secret]" in text and "two lines [secret]" in text
        assert "tail" not in text


def test_the_window_keeps_its_storage_in_an_owner_only_folder_between_launches(monkeypatch, tmp_path) -> None:
    """Codex on #536: pywebview's default private mode forgot the Run room's settings on every launch."""
    import os

    from operon import app_window

    monkeypatch.setenv("API_KEYS", _KEY)
    fake = FakeWebview()
    monkeypatch.setitem(sys.modules, "webview", fake)
    monkeypatch.setattr(app_window, "DEFAULT_APP_PORT", _free_port())
    assert cli.main(["app"]) == 0
    args = fake.started[0]
    assert args["private_mode"] is False
    storage = tmp_path / "runtime" / "app-webview"
    assert args["storage_path"] == str(storage)
    assert storage.is_dir()
    if sys.platform != "win32":
        assert (os.stat(storage).st_mode & 0o777) == 0o700


def _free_port() -> int:
    # Below every OS's ephemeral range, so another test's outgoing connection cannot take it between launches.
    for _ in range(50):
        port = random.randrange(20000, 30000)
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
        return port
    raise RuntimeError("no free port in 20000-29999")


def test_without_a_port_the_app_uses_the_same_port_each_launch(monkeypatch) -> None:
    """The window's storage belongs to the page's origin, so the port must not change between launches."""
    from operon import app_window

    monkeypatch.setenv("API_KEYS", _KEY)
    port = _free_port()
    monkeypatch.setattr(app_window, "DEFAULT_APP_PORT", port)
    ports = []
    for _ in range(2):
        fake = FakeWebview()
        monkeypatch.setitem(sys.modules, "webview", fake)
        assert cli.main(["app"]) == 0
        ports.append(int(fake.windows[0][0][1].split(":")[2].split("/")[0]))
    assert ports == [port, port]


def test_a_relaunch_gets_the_same_port_while_the_last_connection_is_in_time_wait(monkeypatch) -> None:
    """KAN-617: the server closes an open keep-alive connection first, which leaves its port in TIME_WAIT."""
    from operon import app_window

    monkeypatch.setenv("API_KEYS", _KEY)
    port = _free_port()
    monkeypatch.setattr(app_window, "DEFAULT_APP_PORT", port)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)

    def keep_a_connection_open(_fake: FakeWebview) -> None:
        conn.request("GET", "/app")
        conn.getresponse().read()

    first = FakeWebview(keep_a_connection_open)
    monkeypatch.setitem(sys.modules, "webview", first)
    try:
        assert cli.main(["app"]) == 0
    finally:
        conn.close()
    second = FakeWebview()
    monkeypatch.setitem(sys.modules, "webview", second)
    assert cli.main(["app"]) == 0
    assert int(second.windows[0][0][1].split(":")[2].split("/")[0]) == port


def test_a_taken_default_port_falls_back_to_a_free_one_and_says_so(monkeypatch, capsys) -> None:
    from operon import app_window

    monkeypatch.setenv("API_KEYS", _KEY)
    fake = FakeWebview()
    monkeypatch.setitem(sys.modules, "webview", fake)
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        taken = busy.getsockname()[1]
        monkeypatch.setattr(app_window, "DEFAULT_APP_PORT", taken)
        assert cli.main(["app"]) == 0
    used = int(fake.windows[0][0][1].split(":")[2].split("/")[0])
    assert used != taken
    assert "saved settings will not load" in capsys.readouterr().err


def test_startup_waits_past_30_seconds_while_the_server_is_still_starting(monkeypatch, capsys) -> None:
    """Codex on #536: a Windows Sandbox boot takes about two minutes, inside the server's own startup."""
    import threading

    from operon import app_window

    clock = {"now": 0.0}
    monkeypatch.setattr(app_window.time, "monotonic", lambda: clock["now"])

    def advance(_seconds: float) -> None:
        clock["now"] += 10.0  # each failed poll is 10 s later

    monkeypatch.setattr(app_window.time, "sleep", advance)
    attempts = {"n": 0}

    def connect(*_args, **_kwargs):
        attempts["n"] += 1
        if clock["now"] < 120.0:
            raise ConnectionRefusedError
        return socket.socket()

    monkeypatch.setattr(app_window.socket, "create_connection", connect)
    alive = threading.Thread(target=threading.Event().wait, args=(5,), daemon=True)
    alive.start()
    assert app_window._wait_until_up(1, alive) is True
    assert clock["now"] >= 120.0
    assert "can take a few minutes" in capsys.readouterr().out


def test_startup_stops_waiting_when_the_server_thread_ends(monkeypatch) -> None:
    import threading

    from operon import app_window

    done = threading.Thread(target=lambda: None)
    done.start()
    done.join()
    monkeypatch.setattr(app_window.socket, "create_connection", lambda *a, **k: (_ for _ in ()).throw(OSError()))
    assert app_window._wait_until_up(1, done) is False
