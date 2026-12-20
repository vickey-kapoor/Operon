"""Make a directory link in a test: a symlink, else (Windows without the right) a junction, else skip."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


def link_dir_or_skip(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=True)
        return
    except OSError:
        pass
    if sys.platform == "win32":
        try:
            import _winapi

            _winapi.CreateJunction(str(target), str(link))  # needs no privilege; realpath resolves it
            return
        except (ImportError, AttributeError, OSError):
            pass
    pytest.skip("this system cannot make a directory symlink or junction")
