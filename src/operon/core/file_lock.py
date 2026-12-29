"""A cross-process lock on one file (KAN-406), dropped by the operating system if its holder dies."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any


class FileLock:
    """``try_acquire`` never waits: it returns False when another holder has the lock."""

    def __init__(self, path: Path | None = None) -> None:
        self._file = path
        self._handle: Any = None

    def _path(self) -> Path:
        assert self._file is not None
        return self._file

    @property
    def held(self) -> bool:
        return self._handle is not None

    def try_acquire(self) -> bool:
        if self._handle is not None:
            return True
        path = self._path()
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
