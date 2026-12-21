"""Shared runtime validation helpers."""

from __future__ import annotations

import os as _os
import re as _re

from fastapi import HTTPException, status

from operon.core.settings import get_settings

_MAX_RUN_ID_LENGTH = 64
_RUN_ID_RE = _re.compile(r"^[A-Za-z0-9_\-]+$")


def validate_run_id(run_id: str) -> None:
    """Reject run IDs that would cause filesystem issues or path traversal."""
    if len(run_id) > _MAX_RUN_ID_LENGTH or not _RUN_ID_RE.match(run_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found")


def checked_run_id(run_id: str) -> str:
    """The run id, checked, and returned from the checked path (KAN-391).

    Same refusal as ``validate_run_id`` (404), but the value handed back is cut from a path that was
    normalised and checked to stay one folder below a root, so the folder a run id names can never
    leave the runs root, and a code scanner sees the check on the value that is used afterwards."""
    validate_run_id(run_id)
    root = _os.path.normpath("/operon-runs")
    folder = _os.path.normpath(_os.path.join(root, run_id))
    if not folder.startswith(root + _os.sep):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found")
    return folder[len(root) + 1 :]


def test_safe_mode_enabled() -> bool:
    return get_settings().test_safe_mode


def require_checkpoints() -> None:
    """404 unless OPERON_CHECKPOINTS is on: with it off no run is ever marked interrupted."""
    if not get_settings().checkpoints:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Checkpoints are off (set OPERON_CHECKPOINTS=on)"
        )
