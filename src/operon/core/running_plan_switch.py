"""Whether the running plan (KAN-388) is on: the setting, or this one run asking for it (KAN-393).

A run started with ``review_plan`` needs the plan even when ``OPERON_RUNNING_PLAN`` is off. The loop turns it
on for that run's steps only, through a context variable, so no other run sees it.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from operon.core.settings import get_settings

_FOR_THIS_RUN: ContextVar[bool] = ContextVar("operon_running_plan_for_this_run", default=False)


def running_plan_on() -> bool:
    return get_settings().running_plan or _FOR_THIS_RUN.get()


@contextmanager
def running_plan_scope(on: bool) -> Iterator[None]:
    """Turn the running plan on (or leave it to the setting) until the block ends."""
    token = _FOR_THIS_RUN.set(on)
    try:
        yield
    finally:
        _FOR_THIS_RUN.reset(token)
