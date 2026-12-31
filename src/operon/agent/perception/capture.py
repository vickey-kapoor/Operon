"""Capture service interface for producing screenshots."""

from __future__ import annotations

import asyncio
import logging
import shutil
from abc import ABC, abstractmethod
from pathlib import Path

from operon.core.paths import runs_dir, safe_run_dir
from operon.executor.browser import Executor
from operon.models.capture import CaptureFrame
from operon.models.state import AgentState

logger = logging.getLogger(__name__)

_VELOCITY_WARN_THRESHOLD = 0.02  # >2% pixel change → screen is actively animating
# Waits between tries to move the screenshot, about a second in all, as the background writer's (KAN-488).
_MOVE_WAITS_S = (0.01, 0.03, 0.1, 0.3, 0.6)


class CaptureService(ABC):
    """Typed interface for the capture stage of the control loop."""

    @abstractmethod
    async def capture(self, state: AgentState) -> CaptureFrame:
        """Return the current screen frame for the active run."""


class ScreenCaptureService(CaptureService):
    """Capture implementation backed by the executor."""

    def __init__(self, executor: Executor, root_dir: str | Path | None = None) -> None:
        self.executor = executor
        # Must match the run store root: the verifier and progress tracker expect
        # before.png to sit next to after.png in the same step directory.
        self.root_dir = Path(root_dir) if root_dir is not None else runs_dir()

    async def capture(self, state: AgentState) -> CaptureFrame:
        """Capture a screenshot into the planned run artifact path.

        The executor returns a 3-frame burst and attaches visual_velocity to the frame.
        If the screen is actively animating (velocity > threshold), log a warning so
        the loop can treat the perception as potentially unstable.
        """
        if state.step_count == 0 and hasattr(self.executor, "focus_window"):
            await self.executor.focus_window()
            await asyncio.sleep(0.5)
        frame = await self.executor.capture()
        if frame.visual_velocity > _VELOCITY_WARN_THRESHOLD:
            logger.warning(
                "High visual velocity %.3f at step %d — screen may still be animating; perception flagged as unstable",
                frame.visual_velocity,
                state.step_count + 1,
            )
        step_index = state.step_count + 1
        planned_path = safe_run_dir(self.root_dir, state.run_id) / f"step_{step_index}" / "before.png"
        planned_path.parent.mkdir(parents=True, exist_ok=True)
        if Path(frame.artifact_path) != planned_path:
            await _move_screenshot(frame.artifact_path, planned_path, step_index)
        return frame.model_copy(update={"artifact_path": str(planned_path)})


async def _move_screenshot(source: str, target: Path, step_index: int) -> None:
    """Move the step's screenshot into its folder. A locked file is often free again in a moment, so try
    again for about a second; a step cannot go on without it, so then raise an error that names the cause."""
    for wait in (*_MOVE_WAITS_S, None):
        try:
            shutil.move(source, target)
            return
        except OSError as exc:
            why = f"{type(exc).__name__}: {exc.strerror or exc}"
            if wait is not None:
                logger.warning("could not move the screenshot of step %d (%s); trying again", step_index, why)
                await asyncio.sleep(wait)
                continue
            try:
                target.unlink(missing_ok=True)  # a copy that broke off part-way
            except OSError as cleanup_exc:
                logger.warning("could not remove the partial screenshot %s: %s", target, cleanup_exc)
            raise OSError(f"The screenshot of step {step_index} could not be moved into the run folder: {why}") from exc
