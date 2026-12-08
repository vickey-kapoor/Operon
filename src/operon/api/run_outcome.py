"""The run's outcome label, as the observer and the usage dashboard show it (a pure view helper)."""

from __future__ import annotations

from typing import Any

from operon.models.state import AgentState


def done_fields(state: AgentState) -> dict[str, Any]:
    """The run's outcome in words and whether its "done" was checked, the same way ``operon run``
    labels it (KAN-206, KAN-237): a succeeded run whose last saved verdict nobody checked reads
    "Model says done", not a plain success."""
    # Imported here: the front door pulls in the live stream and loops, which the observer
    # helpers must not load at import time.
    from operon.api.frontdoor import done_checked, outcome_label

    return {"outcome": outcome_label(state), "done_checked": done_checked(state)}
