"""The run's outcome label, as the observer and the usage dashboard show it (a pure view helper)."""

from __future__ import annotations

from typing import Any

from operon.models.state import AgentState


def done_fields(state: AgentState) -> dict[str, Any]:
    """The run's outcome label and whether its "done" was checked (KAN-237), as the observer shows them.
    Imported here: the front door pulls in the live stream and loops, which must not load at import time."""
    from operon.api.frontdoor import done_checked, outcome_label

    return {"outcome": outcome_label(state), "done_checked": done_checked(state)}
