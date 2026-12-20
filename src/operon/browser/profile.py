"""Operon's own persistent browser profile (KAN-406).

One folder, ``<runtime root>/browser-profile``, kept between batch-mode browser runs when
``OPERON_BROWSER_PROFILE`` is on, so a site the person signed in to stays signed in. It is owner-only
and never a system browser's user-data folder. A profile can be open in one Chromium at a time, so
the person's sign-in window and each run take :class:`ProfileLock` first: whoever cannot take it does
not touch the profile.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from operon.core.paths import browser_profile_dir, runtime_dir

# Where everyday browsers keep the person's own profile, relative to the home folder. Operon refuses
# to use a folder inside any of these, even if the runtime root is pointed at one.
_SYSTEM_PROFILE_PARTS: tuple[tuple[str, ...], ...] = (
    (".config", "google-chrome"),
    (".config", "chromium"),
    (".config", "microsoft-edge"),
    (".config", "microsoft-edge-beta"),
    (".config", "microsoft-edge-dev"),
    (".config", "BraveSoftware"),
    (".config", "google-chrome-beta"),
    (".config", "google-chrome-unstable"),
    (".config", "vivaldi"),
    (".config", "vivaldi-snapshot"),
    (".config", "opera"),
    (".config", "opera-beta"),
    ("snap", "chromium"),
    (".var", "app", "com.google.Chrome"),
    (".var", "app", "org.chromium.Chromium"),
    (".var", "app", "com.brave.Browser"),
    (".var", "app", "com.microsoft.Edge"),
    ("Library", "Application Support", "Google", "Chrome"),
    ("Library", "Application Support", "Chromium"),
    ("Library", "Application Support", "Microsoft Edge"),
    ("Library", "Application Support", "Microsoft Edge Beta"),
    ("Library", "Application Support", "Microsoft Edge Dev"),
    ("Library", "Application Support", "Arc"),
    ("Library", "Application Support", "BraveSoftware"),
    ("Library", "Application Support", "Google", "Chrome Beta"),
    ("Library", "Application Support", "Google", "Chrome Canary"),
    ("Library", "Application Support", "Vivaldi"),
    ("Library", "Application Support", "com.operasoftware.Opera"),
    ("AppData", "Local", "Google", "Chrome"),
    ("AppData", "Local", "Chromium"),
    ("AppData", "Local", "Microsoft", "Edge"),
    ("AppData", "Local", "Microsoft", "Edge Beta"),
    ("AppData", "Local", "Microsoft", "Edge Dev"),
    ("AppData", "Local", "Google", "Chrome SxS"),
    ("AppData", "Local", "Google", "Chrome Beta"),
    ("AppData", "Local", "BraveSoftware"),
    ("AppData", "Local", "Vivaldi"),
    ("AppData", "Roaming", "Opera Software"),
)


class ProfileError(RuntimeError):
    """The profile folder cannot be used safely."""


def is_system_browser_profile(path: Path) -> bool:
    """True when ``path`` is, or is inside, a known everyday-browser user-data folder."""
    resolved = tuple(part.lower() for part in path.expanduser().resolve().parts)
    home = tuple(part.lower() for part in Path.home().resolve().parts)
    for parts in _SYSTEM_PROFILE_PARTS:
        known = home + tuple(part.lower() for part in parts)
        if resolved[: len(known)] == known:
            return True
    return False


def ensure_profile_dir() -> Path:
    """Create Operon's profile folder owner-only, tighten it if it already exists, and return it."""
    path = browser_profile_dir()
    if is_system_browser_profile(path):
        raise ProfileError(f"{path} is inside a system browser's profile folder; Operon will not use it")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)  # owner-only from the first moment
    if sys.platform != "win32":
        os.chmod(path, 0o700)  # and also when an earlier version left it wider
    return path


def _lock_path() -> Path:
    return runtime_dir() / "browser-profile.lock"


class ProfileLock:
    """A cross-process lock on the profile, held while one Chromium has it open.

    ``try_acquire`` never waits: it returns False when another run or the sign-in window holds it.
    The operating system drops the lock if the holder dies, so a crash never leaves the profile stuck.
    """

    def __init__(self) -> None:
        self._handle: Any = None

    @property
    def held(self) -> bool:
        return self._handle is not None

    def try_acquire(self) -> bool:
        if self._handle is not None:
            return True
        path = _lock_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        handle = os.fdopen(fd, "r+b", buffering=0)
        try:
            if sys.platform != "win32":
                os.chmod(path, 0o600)
            if sys.platform == "win32":
                import msvcrt

                if os.fstat(fd).st_size == 0:
                    handle.write(b"x")
                handle.seek(0)
                try:
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                except OSError:
                    handle.close()
                    return False  # held by another holder
            else:
                import fcntl

                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    handle.close()
                    return False  # held by another holder
        except BaseException:
            handle.close()
            raise
        self._handle = handle
        return True

    def release(self) -> None:
        handle, self._handle = self._handle, None
        if handle is None:
            return
        try:
            if sys.platform == "win32":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        finally:
            handle.close()
