"""The perception service's error types (the parsing code went with KAN-296)."""

from __future__ import annotations

from operon.agent.perception.service import PerceptionError, PerceptionLowQualityError
from operon.models.common import FailureCategory, StopReason


def test_low_quality_error_carries_its_category_and_stop_reason() -> None:
    error = PerceptionLowQualityError("bad")
    assert error.failure_category is FailureCategory.PERCEPTION_LOW_QUALITY
    assert error.stop_reason is StopReason.PERCEPTION_LOW_QUALITY
    assert isinstance(error, PerceptionError)
