"""Perception service interface for typed screen understanding."""

from __future__ import annotations

from abc import ABC, abstractmethod

from operon.models.capture import CaptureFrame
from operon.models.common import FailureCategory, StopReason
from operon.models.perception import ScreenPerception
from operon.models.state import AgentState


class PerceptionError(RuntimeError):
    """Raised when perception output cannot be parsed into strict schemas."""


class PerceptionLowQualityError(PerceptionError):
    """Raised when perception output is structurally valid but semantically unusable."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.failure_category = FailureCategory.PERCEPTION_LOW_QUALITY
        self.stop_reason = StopReason.PERCEPTION_LOW_QUALITY


class PerceptionService(ABC):
    @abstractmethod
    async def perceive(self, screenshot: CaptureFrame, state: AgentState) -> ScreenPerception:
        """Convert a captured frame into a typed screen perception."""
