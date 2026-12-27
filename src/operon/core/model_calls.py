"""One line in a run's ``model_calls.jsonl`` for every attempt of every model request (KAN-544).

The run folder and step come from the run's log scope (``core/run_logging.py``). A line holds numbers, times, fixed
words and the model id only: never request text, keys or anything the provider wrote.
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone
from typing import Literal

from operon.core.run_logging import current_run_dir, current_step

MODEL_CALLS_FILE_NAME = "model_calls.jsonl"

Provider = Literal["gemini", "anthropic", "openai", "openai_compat"]
Outcome = Literal[
    "ok", "timeout", "rate_limit", "server_error", "connection", "refused", "unusable", "cancelled"
]


def status_outcome(status: int) -> Outcome:
    """The outcome of an attempt answered by an HTTP status that is not a success."""
    if status == 429:
        return "rate_limit"
    if status in (408, 504):
        return "timeout"
    if status >= 500:
        return "server_error"
    return "refused" if status >= 400 else "unusable"


class ModelCallAttempt:
    """One attempt, timed from its creation. Only its first :meth:`record` or :meth:`failed` is written."""

    def __init__(self, provider: Provider, model: str, attempt: int) -> None:
        self.provider, self.model, self.attempt = provider, model, attempt
        self.at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self._started = time.monotonic()
        self._written = False

    def seconds(self) -> float:
        return round(time.monotonic() - self._started, 1)

    def record(self, outcome: Outcome, *, status: int | None = None, wait_s: float | None = None) -> None:
        """``wait_s`` is the sleep before the next attempt; None when there is none."""
        if self._written:
            return
        self._written = True
        _append({"at": self.at, "step": current_step(), "provider": self.provider, "model": self.model,
                 "attempt": self.attempt, "seconds": self.seconds(), "outcome": outcome, "status": status,
                 "wait_s": round(float(wait_s or 0.0), 1)})

    def failed(self, exc: BaseException) -> None:
        """An attempt that ended with no reply in an exception nothing else classified."""
        self.record("cancelled" if isinstance(exc, asyncio.CancelledError) else "connection")


def _append(line: dict[str, object]) -> None:
    run_dir = current_run_dir()
    if run_dir is None:
        return
    try:
        if not run_dir.is_dir():  # never re-create a removed run folder
            return
        with (run_dir / MODEL_CALLS_FILE_NAME).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(line) + "\n")
    except Exception:  # keeping the record must never break the model call
        return
