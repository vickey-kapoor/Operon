"""Read a run's queued override note without taking it."""

from __future__ import annotations

from operon.core.runtime import current_runtime


def queued_hint(run_id: str) -> str | None:
    """The note queued for the run's next step, read without taking it."""
    # Reads the runtime directly, not control.peek_override_hint, which does not exist on main (keeps the tests red there).
    context = current_runtime().peek_run(run_id)
    return None if context is None else context.override_hint
