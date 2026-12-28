"""KAN-602: a file-guard pause has no yes, so Resume must ask the model again, not repeat the blocked call."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from operon.models.common import RunStatus
from tests.agent.backends.test_gemini_give_up import _click, _loop, _reply
from tests.agent.test_ask_user import _ran, _recording, _start, _step


@pytest.fixture(autouse=True)
def _quiet(monkeypatch: pytest.MonkeyPatch) -> None:
    from operon.agent import hitl

    monkeypatch.setattr(hitl, "notify_desktop", lambda *a, **k: None)
    monkeypatch.setattr(hitl, "post_hitl_webhook", AsyncMock())
    monkeypatch.setattr(hitl, "start_escalation_timer", AsyncMock())
    monkeypatch.delenv("OPERON_ALLOWED_FILE_ROOTS", raising=False)


@pytest.mark.parametrize("confirm", [False, True], ids=["plain", "model-asked-to-confirm"])
async def test_resume_after_a_blocked_path_takes_a_new_model_turn(tmp_path, confirm) -> None:
    args = {"path": "~"}
    if confirm:
        args["safety_decision"] = {"decision": "require_confirmation"}
    backend, client = _recording([_reply({"name": "list_dir", "args": args}), _reply(_click())])
    loop, _, executor = _loop(tmp_path, backend)
    run_id = await _start(loop)
    record = await _step(loop, run_id)
    if confirm and not record.pause_reason.startswith("Blocked"):
        await loop.resume_run(run_id)  # the yes to the model's own question; the guard then blocks it
        record = await _step(loop, run_id)
    assert record.status is RunStatus.WAITING_FOR_USER and record.pause_reason.startswith("Blocked tool"), record.pause_reason
    assert not backend.has_held_actions(run_id)
    approvals = record.approval_count

    await loop.resume_run(run_id)
    record = await _step(loop, run_id)

    assert client.turns == 2 and "Not executed: Blocked tool" in client.requests[1]
    assert record.approval_count == approvals
    assert [action.action_type.value for action in _ran(executor)] == ["click"]
