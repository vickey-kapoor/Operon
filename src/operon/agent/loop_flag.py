"""Flag a run that is stuck in a loop (KAN-85 part c). Off by default: ``OPERON_LOOP_FLAG``.

``ProgressTracker`` already reports a loop (``ProgressTrace.loop_pattern_detected``). With the flag
on, the loop records it on the run (``AgentRunState.loop_flag``) and gives the model one advisory
note with its next screenshot, the same channel as the change note. It never replaces, retries or
blocks the model's action and never stops a run: the thin harness stays as it is.
"""

from __future__ import annotations

from typing import Any


def record_loop_flag(state: Any, step_index: int, pattern: str) -> bool:
    """Count one flagged step on the run: how often, the first and last step, the last pattern.

    Returns True when this step starts a new loop episode (the previous flagged step is not the
    step just before this one), which is when the model gets its note."""
    flag = dict(getattr(state, "loop_flag", None) or {})
    last = flag.get("last_step")
    new_episode = not isinstance(last, int) or step_index - last > 1
    flag["count"] = int(flag.get("count") or 0) + 1
    flag.setdefault("first_step", step_index)
    flag["last_step"] = step_index
    flag["pattern"] = pattern
    state.loop_flag = flag
    return new_episode


def loop_note(no_progress_streak: int, pattern: str) -> str:
    """The advisory note for the model's next turn."""
    steps = f"{no_progress_streak} steps in a row" if no_progress_streak > 1 else "the last step"
    return (
        f"Note from Operon: you have repeated actions without progress for {steps} "
        f"({pattern.replace('_', ' ')}). Consider a different approach, or ask the user."
    )


def loop_flag_text(flag: Any) -> str | None:
    """"Loop flagged at step N (pattern)" for reports, or None when the run has no flag."""
    if not isinstance(flag, dict) or not isinstance(flag.get("first_step"), int):
        return None
    text = f"Loop flagged at step {flag['first_step']}"
    pattern = flag.get("pattern")
    if isinstance(pattern, str) and pattern:
        text += f" ({pattern.replace('_', ' ')})"
    count = flag.get("count")
    if isinstance(count, int) and count > 1:
        text += f", {count} times"
    return text
