"""The shared note rollback for a refused decline or correction (KAN-308)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from operon.agent import control
from operon.models.common import RunStatus

RUN = "run-restore-hint"


@pytest.fixture(autouse=True)
def _clean():
    control.reset()
    yield
    control.reset()


def _store(status: RunStatus) -> SimpleNamespace:
    return SimpleNamespace(get_run=AsyncMock(return_value=SimpleNamespace(status=status)))


async def test_still_waiting_puts_the_previous_note_back():
    control.set_override_hint(RUN, "ours")
    await control.restore_override_hint_if_still_waiting(_store(RunStatus.WAITING_FOR_USER), RUN, "ours", "earlier", previous_seq=0)
    assert control.peek_override_hint(RUN) == "earlier"


async def test_still_waiting_with_no_previous_clears_the_note():
    control.set_override_hint(RUN, "ours")
    await control.restore_override_hint_if_still_waiting(_store(RunStatus.WAITING_FOR_USER), RUN, "ours", None, previous_seq=0)
    assert control.peek_override_hint(RUN) is None


async def test_accepted_resume_keeps_the_note():
    control.set_override_hint(RUN, "ours")
    await control.restore_override_hint_if_still_waiting(_store(RunStatus.RUNNING), RUN, "ours", "earlier", previous_seq=0)
    assert control.peek_override_hint(RUN) == "ours"


async def test_a_note_changed_meanwhile_is_kept():
    control.set_override_hint(RUN, "newer")
    await control.restore_override_hint_if_still_waiting(_store(RunStatus.WAITING_FOR_USER), RUN, "ours", "earlier", previous_seq=0)
    assert control.peek_override_hint(RUN) == "newer"


async def test_a_failed_read_keeps_the_note():
    control.set_override_hint(RUN, "ours")
    store = SimpleNamespace(get_run=AsyncMock(side_effect=OSError("disk")))
    await control.restore_override_hint_if_still_waiting(store, RUN, "ours", "earlier", previous_seq=0)
    assert control.peek_override_hint(RUN) == "ours"
