"""Canonical desktop-application launch catalog.

Single source of truth mapping a spoken application alias (as a user might
phrase it — "google chrome", "vs code") to the command used to launch it.

This module deliberately imports nothing from the policy or executor layers so
both can depend on it without a circular import: the desktop executor
(:mod:`operon.executor.desktop`) uses ``.get()`` to resolve the alias to an
executable at launch time.

Previously each layer kept its own copy, which drifted: the policy map knew
about Office apps the executor could not launch, and the two disagreed on
``.exe`` suffixes.  Keep this the only place app aliases live.
"""

from __future__ import annotations

# Spoken alias / canonical token -> launch command.
APP_LAUNCH_TARGETS: dict[str, str] = {
    "notepad": "notepad.exe",
    "calculator": "calc.exe",
    "calc": "calc.exe",
    "paint": "mspaint.exe",
    "mspaint": "mspaint.exe",
    "explorer": "explorer.exe",
    "file explorer": "explorer.exe",
    "vs code": "code",
    "vscode": "code",
    "visual studio code": "code",
    "code": "code",
    "word": "winword.exe",
    "winword": "winword.exe",
    "excel": "excel.exe",
    "powerpoint": "powerpnt.exe",
    "powerpnt": "powerpnt.exe",
    "chrome": "chrome",
    "google chrome": "chrome",
    "browser": "chrome",
    "edge": "msedge",
    "microsoft edge": "msedge",
    "msedge": "msedge",
    "terminal": "wt.exe",
    "windows terminal": "wt.exe",
    "wt": "wt.exe",
    "powershell": "powershell.exe",
    "cmd": "cmd.exe",
    "command prompt": "cmd.exe",
    "task manager": "taskmgr.exe",
    "taskmgr": "taskmgr.exe",
    "settings": "ms-settings:",
}


# Linux desktop (an XFCE session on Debian, as in the Linux container). Same
# spoken aliases where the Linux machine has a matching app; Office and the
# Windows-only shells have none, so they are left out (and the model is never
# offered them). Each value is a fixed argv string, split on spaces, never a shell line.
LINUX_APP_LAUNCH_TARGETS: dict[str, str] = {
    "notepad": "mousepad",
    "text editor": "mousepad",
    "mousepad": "mousepad",
    "calculator": "galculator",
    "calc": "galculator",
    "file explorer": "thunar",
    "files": "thunar",
    "explorer": "thunar",
    "file manager": "thunar",
    "terminal": "xfce4-terminal",
    "chrome": "chromium",
    "google chrome": "chromium",
    "chromium": "chromium",
    "browser": "chromium",
    "firefox": "firefox-esr",
    "spreadsheet": "libreoffice --calc",
    "excel": "libreoffice --calc",
    "word": "libreoffice --writer",
    "document": "libreoffice --writer",
    "paint": "ristretto",
    "settings": "xfce4-settings-manager",
}

WINDOWS = "windows"
LINUX = "linux"

# OSWorld task machine (KAN-169): stock Ubuntu 22.04 GNOME with Google Chrome, LibreOffice,
# GIMP, VLC and VS Code, not Operon's Debian/XFCE desktop. Same rule: fixed argv strings.
OSWORLD_APP_LAUNCH_TARGETS: dict[str, str] = {
    "browser": "google-chrome",
    "chrome": "google-chrome",
    "google chrome": "google-chrome",
    "settings": "gnome-control-center",
    "terminal": "gnome-terminal",
    "files": "nautilus",
    "file manager": "nautilus",
    "text editor": "gedit",
    "notepad": "gedit",
    "calculator": "gnome-calculator",
    "calc": "libreoffice --calc",
    "libreoffice calc": "libreoffice --calc",
    "excel": "libreoffice --calc",
    "writer": "libreoffice --writer",
    "libreoffice writer": "libreoffice --writer",
    "word": "libreoffice --writer",
    "impress": "libreoffice --impress",
    "libreoffice impress": "libreoffice --impress",
    "powerpoint": "libreoffice --impress",
    "gimp": "gimp",
    "vlc": "vlc",
    "vs code": "code",
    "vscode": "code",
    "visual studio code": "code",
}

# Windows Agent Arena task VM (KAN-184): Windows 11 with Edge, Chrome, VS Code, LibreOffice, VLC and the
# stock apps, no Microsoft Office. A value is one program and its fixed arguments, started with
# `cmd /c start "" <program> <args>`. NOT YET CHECKED on a real WAA VM: these names are the expected ones.
WAA_APP_LAUNCH_TARGETS: dict[str, str] = {
    "notepad": "notepad.exe",
    "text editor": "notepad.exe",
    "paint": "mspaint.exe",
    "mspaint": "mspaint.exe",
    "calculator": "calc.exe",
    "file explorer": "explorer.exe",
    "explorer": "explorer.exe",
    "files": "explorer.exe",
    "edge": "msedge",
    "microsoft edge": "msedge",
    "msedge": "msedge",
    "browser": "msedge",
    "chrome": "chrome",
    "google chrome": "chrome",
    "vs code": "code",
    "vscode": "code",
    "code": "code",
    "libreoffice calc": "soffice --calc",
    "spreadsheet": "soffice --calc",
    "libreoffice writer": "soffice --writer",
    "writer": "soffice --writer",
    "vlc": "vlc",
    "clock": "ms-clock:",
    "settings": "ms-settings:",
}


def desktop_platform() -> str:
    """``linux`` or ``windows``: the chosen environment's own ``platform()`` (KAN-621).
    ``live`` follows ``OPERON_DESKTOP_PLATFORM``, as does an unknown environment name."""
    from operon.core.settings import get_settings
    from operon.environments import get_provider

    try:
        return get_provider().platform()
    except ValueError:  # an unknown OPERON_ENVIRONMENT
        return get_settings().desktop_platform


def on_osworld_machine() -> bool:
    """The OSWorld machine is Ubuntu GNOME whatever the host's desktop platform says."""
    from operon.core.settings import get_settings

    return get_settings().environment == "osworld"


def on_xfce_machine() -> bool:
    """The desktop driven is Linux XFCE: a benchmark VM (OSWorld, waa) is not, whatever the host's platform says."""
    from operon.core.settings import get_settings

    return get_settings().environment not in ("osworld", "waa") and desktop_platform() == LINUX


def launch_targets() -> dict[str, str]:
    """The launch catalog for the configured desktop platform (and the OSWorld machine)."""
    from operon.core.settings import get_settings

    environment = get_settings().environment
    if environment == "osworld":
        return OSWORLD_APP_LAUNCH_TARGETS
    if environment == "waa":
        # The Windows Agent Arena VM is Windows whatever the host runs on, and has no Office (KAN-184).
        return WAA_APP_LAUNCH_TARGETS
    return LINUX_APP_LAUNCH_TARGETS if desktop_platform() == LINUX else APP_LAUNCH_TARGETS
