"""Shared helpers used across agent service modules."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any

from operon.models.usage import ModelUsage
from operon.store.background_writer import bg_writer


def collect_latest_usage(client: Any, usage_artifact_path: Path):
    """Read the client's most-recent token-usage record and enqueue it for disk write."""
    if not hasattr(client, "latest_usage"):
        return None
    usage = client.latest_usage()
    if not isinstance(usage, ModelUsage):
        return None
    bg_writer.enqueue(usage_artifact_path, usage.model_dump_json(indent=2))
    return usage


def saved_usage(usage_path: Path) -> ModelUsage | None:
    """The usage an earlier call saved in this file; None when it is not there or cannot be read."""
    with contextlib.suppress(OSError, ValueError):
        return ModelUsage.model_validate_json(usage_path.read_text(encoding="utf-8"))
    return None


def saved_call(usage_path: Path, retries_path: Path) -> tuple[ModelUsage | None, list[dict[str, Any]]]:
    """The usage and attempts an earlier call saved in this step's folder; nothing for a file that is not there
    or cannot be read."""
    usage, retries = saved_usage(usage_path), []
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
        retries = list(json.loads(retries_path.read_text(encoding="utf-8"))["retries"])
    return usage, retries
