"""Structure backend that reads and acts on the Linux accessibility tree (KAN-272).

The tree is read by ``atspi_helper.py``, run with the system python (the project venv cannot
import ``gi``). Any failure (no helper, crash, timeout, garbage, no tree) gives an empty
snapshot or a failed ``ActResult``; nothing here raises into the run.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

from operon.agent.structure.backend import (
    UNCERTAIN_ACT_NOTE,
    ActResult,
    RawControl,
    StructureSnapshot,
)
from operon.core.launch_env import launch_env

logger = logging.getLogger(__name__)

SYSTEM_PYTHON = "/usr/bin/python3"
HELPER_PATH = Path(__file__).with_name("atspi_helper.py")
TIMEOUT_S = 10.0
FOCUS_TIMEOUT_S = 3.0  # KAN-553: a type waits no longer than this for the check
NO_TREE = "no-accessibility-tree"


class _NotStarted(Exception):
    """The helper process was never started, so nothing was sent to any control."""


def _empty() -> StructureSnapshot:
    return StructureSnapshot(window=NO_TREE, controls=(), truncated=False)


class LinuxAtspiBackend:
    last_artifact_path: str | None = None  # this backend takes no screenshot of its own

    def __init__(self, helper_cmd: list[str] | None = None) -> None:
        self._cmd = list(helper_cmd) if helper_cmd else [SYSTEM_PYTHON, str(HELPER_PATH)]

    async def _run(self, *args: str, raise_timeout: bool = False) -> dict[str, Any] | None:
        try:
            proc = await asyncio.create_subprocess_exec(
                *self._cmd, *args, env=launch_env(),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            )
        except Exception as exc:
            logger.debug("atspi helper did not start", exc_info=True)
            raise _NotStarted from exc
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=TIMEOUT_S)
        except (asyncio.TimeoutError, TimeoutError):
            logger.debug("atspi helper timed out")
            try:
                proc.kill()
                await asyncio.wait_for(proc.wait(), timeout=TIMEOUT_S)
            except Exception:
                logger.debug("atspi helper kill failed", exc_info=True)
            if raise_timeout:
                # An act that hung may or may not have happened: let the caller (the structure
                # runner) tell the model the outcome is uncertain, not that it failed.
                raise TimeoutError("accessibility helper timed out")
            return None
        except asyncio.CancelledError:
            # A stop cancels this await: end the helper now, so an act cannot land after the stop.
            if proc.returncode is None:
                proc.kill()
            raise
        except Exception:
            logger.debug("atspi helper failed", exc_info=True)
            return None
        if proc.returncode != 0:
            return None
        try:
            data = json.loads(out.decode("utf-8", errors="replace"))
        except ValueError:
            return None
        return data if isinstance(data, dict) else None

    async def focused_is_password(self) -> bool:
        """Whether the focused field is a password field (KAN-553). Only used to mask records, so a helper that
        does not start, hangs or fails reads as no."""
        try:
            data = await asyncio.wait_for(self._run("focused"), FOCUS_TIMEOUT_S)
        except Exception as exc:
            logger.debug("password field check did not finish: %s", type(exc).__name__)
            return False
        return data is not None and data.get("password") is True

    async def read(self) -> StructureSnapshot:
        try:
            data = await self._run("read")
        except _NotStarted:
            return _empty()
        if data is None or data.get("error"):
            return _empty()
        try:
            controls = tuple(
                RawControl(
                    handle=str(c["handle"]),
                    role=str(c["role"]),
                    name=str(c.get("name") or ""),
                    value=None if c.get("value") is None else str(c["value"]),
                    states=tuple(str(s) for s in c.get("states") or ()),
                    bounds=tuple(int(v) for v in c["bounds"]) if c.get("bounds") else None,  # type: ignore[arg-type]
                    options=tuple(str(o) for o in c.get("options") or ()),
                )
                for c in data.get("controls") or ()
            )
            return StructureSnapshot(
                window=str(data.get("window") or NO_TREE),
                controls=controls,
                truncated=bool(data.get("truncated")),
            )
        except (KeyError, TypeError, ValueError):
            return _empty()

    async def act(self, control: RawControl, op: str, value: str | None) -> ActResult:
        args = ["act", control.handle, op] + ([value] if value is not None else [])
        try:
            data = await self._run(*args, raise_timeout=True)
        except _NotStarted:
            return ActResult(False, "the accessibility helper did not start; nothing was sent")
        if data is None or "ok" not in data or data.get("uncertain"):
            # It ran, so it may have acted before it failed (KAN-435).
            return ActResult(False, UNCERTAIN_ACT_NOTE, uncertain=True)
        return ActResult(bool(data.get("ok")), str(data.get("note") or ""))
