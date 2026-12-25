"""Schema checks for PolicyDecision."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from operon.models.policy import PolicyDecision


def test_policy_decision_schema_rejects_invalid_action_payload() -> None:
    with pytest.raises(ValidationError):
        PolicyDecision.model_validate(
            {
                "action": {
                    "action_type": "stop",
                    "target_element_id": "submit-button",
                },
                "rationale": "Stop on success.",
                "confidence": 1.0,
                "active_subgoal": "verify_success",
            }
        )
