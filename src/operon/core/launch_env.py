"""The environment a program the agent launches (an app or a shell command) starts with.

The child gets only this allowlist of known-safe names, so an oddly named key is hidden.
"""

from __future__ import annotations

import os

# A shell the model (or a prompt injection on screen) drives must not see the
# server's keys. Only names on the allowlist below are copied; anything else,
# including an oddly named key, is dropped.

# POSIX names, matched exactly. Environment names are case-sensitive there.
# Display and accessibility names stay so a launched GTK app and the AT-SPI
# helper can reach the session: the Linux desktop entrypoint exports
# DBUS_SESSION_BUS_ADDRESS, NO_AT_BRIDGE and GTK_A11Y. PYTHONPATH, OPERON_*,
# SSH_AUTH_SOCK and proxy variables are not on the list.
_POSIX_ALLOW = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "LC_MESSAGES",
        "LC_COLLATE",
        "LC_NUMERIC",
        "LC_TIME",
        "LC_MONETARY",
        "LC_PAPER",
        "LC_NAME",
        "LC_ADDRESS",
        "LC_TELEPHONE",
        "LC_MEASUREMENT",
        "LC_IDENTIFICATION",
        "TMPDIR",
        "TMP",
        "TEMP",
        "PWD",
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "XAUTHORITY",
        "XDG_RUNTIME_DIR",
        "XDG_SESSION_TYPE",
        "XDG_CURRENT_DESKTOP",
        "XDG_DATA_DIRS",
        "XDG_CONFIG_DIRS",
        "DBUS_SESSION_BUS_ADDRESS",
        "NO_AT_BRIDGE",
        "GTK_A11Y",
    }
)

# Windows names, stored uppercase and matched case-insensitively (Path and PATH
# are the same variable). Enough for PowerShell, cmd and a catalog app to start.
_WINDOWS_ALLOW = frozenset(
    {
        "PATH",
        "PATHEXT",
        "SYSTEMROOT",
        "WINDIR",
        "SYSTEMDRIVE",
        "COMSPEC",
        "TEMP",
        "TMP",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "HOME",
        "APPDATA",
        "LOCALAPPDATA",
        "PROGRAMDATA",
        "ALLUSERSPROFILE",
        "PUBLIC",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "COMMONPROGRAMFILES",
        "COMMONPROGRAMFILES(X86)",
        "USERNAME",
        "USERDOMAIN",
        "OS",
        "PROCESSOR_ARCHITECTURE",
        "PROCESSOR_ARCHITEW6432",
        "NUMBER_OF_PROCESSORS",
        "PSMODULEPATH",
    }
)


def launch_env() -> dict[str, str]:
    """Known-safe variables from this process that are actually set.

    Values are copied unchanged. A name that is not set is not inserted.
    """
    if os.name == "nt":
        return {name: value for name, value in os.environ.items() if name.upper() in _WINDOWS_ALLOW}
    return {name: value for name, value in os.environ.items() if name in _POSIX_ALLOW}
