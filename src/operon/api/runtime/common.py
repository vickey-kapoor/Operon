"""Shared runtime validation helpers."""

from __future__ import annotations

from fastapi import HTTPException, status

from operon.core.paths import RUN_ID_RE
from operon.core.settings import get_settings


def validate_run_id(run_id: str) -> None:
    """Reject run IDs that would cause filesystem issues or path traversal."""
    if not RUN_ID_RE.fullmatch(run_id):  # at most 64 characters, one plain name
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found")


def test_safe_mode_enabled() -> bool:
    return get_settings().test_safe_mode


def require_checkpoints() -> None:
    """404 unless OPERON_CHECKPOINTS is on: with it off no run is ever marked interrupted."""
    if not get_settings().checkpoints:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Checkpoints are off (set OPERON_CHECKPOINTS=on)"
        )
