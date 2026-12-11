"""Shared fake X11 keyboard and pyautogui for typing tests."""

import sys
import types
from types import SimpleNamespace


class FakeX:
    """Fake pyautogui and Xlib modules that record what the X11 typers do."""

    def __init__(self, monkeypatch, *, xlib=True, spare=True, mock_sleep=True):
        self.calls = []
        calls = self.calls
        pyautogui = SimpleNamespace(write=lambda text, interval=0: calls.append(("write", text)), FAILSAFE=True)
        self.pyautogui = pyautogui
        if not xlib:
            monkeypatch.setitem(sys.modules, "Xlib", None)
            return
        rows = [(0, 0), (97, 65), (0, 0)] if spare else [(98, 66), (97, 65), (99, 67)]  # keycodes 8..10; 8 is spare

        class Display:
            display = SimpleNamespace(info=SimpleNamespace(min_keycode=8, max_keycode=10))

            def get_keyboard_mapping(self, first, count):
                return rows[first - 8:first - 8 + count]

            def change_keyboard_mapping(self, kc, mapping):
                calls.append(("map", kc, mapping[0]))

            def sync(self):
                pass

            def close(self):
                pass

        fake_x = SimpleNamespace(KeyPress=2, KeyRelease=3)
        xtest = SimpleNamespace(fake_input=lambda d, kind, kc: calls.append(("xtest", kind, kc)))
        pkg = types.ModuleType("Xlib")
        for name, mod in (("X", fake_x), ("display", SimpleNamespace(Display=Display)), ("ext", types.ModuleType("Xlib.ext"))):
            setattr(pkg, name, mod)
            monkeypatch.setitem(sys.modules, f"Xlib.{name}", mod)
        pkg.ext.xtest = xtest
        monkeypatch.setitem(sys.modules, "Xlib", pkg)
        monkeypatch.setitem(sys.modules, "Xlib.ext.xtest", xtest)
        if mock_sleep:
            monkeypatch.setattr("time.sleep", lambda s: calls.append(("sleep", s)))

    def run(self, snippet, monkeypatch):
        monkeypatch.setitem(sys.modules, "pyautogui", self.pyautogui)
        exec("import pyautogui; pyautogui.FAILSAFE = False\n" + snippet, {})
