"""`operon app` (KAN-405): the window code with a fake webview and a fake winreg. No real window."""

from __future__ import annotations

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


def test_start_with_windows_sets_and_removes_only_the_operon_run_value(monkeypatch, capsys) -> None:
    fake = FakeWinreg()
    monkeypatch.setitem(sys.modules, "winreg", fake)
    monkeypatch.setattr(sys, "platform", "win32")
    run_key = r"Software\Microsoft\Windows\CurrentVersion\Run"
    assert cli.main(["app", "--start-with-windows", "on"]) == 0
    assert fake.values == {(run_key, "Operon"): f'"{sys.executable}" -m operon.cli app'}  # no pythonw next to it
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
