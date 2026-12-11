"""KAN-209: a stored secret is approved for the site Chrome opens, not the one urllib reads."""

from __future__ import annotations

import asyncio
from unittest.mock import Mock

import pytest

from operon.agent.loop import AgentLoop
from operon.agent.policy.trust_gate import TrustGate
from operon.core.runtime import current_runtime
from operon.models.policy import ActionType, AgentAction, PolicyDecision

pytestmark = pytest.mark.usefixtures("vault_dir")

VALUE = "hunter2-real-value"
TYPE = AgentAction(action_type=ActionType.TYPE, x=10, y=20, text="{{secret:pw}}")
_TRICK = "https://evil.com\\@good.com/login"


class _Browser:
    def __init__(self, url: str | None) -> None:
        self.url = url

    async def current_url_for_run(self, run_id: str) -> str | None:
        return self.url


def _loop(executor: _Browser, gate: TrustGate) -> AgentLoop:
    loop = AgentLoop(
        capture_service=Mock(),
        perception_service=Mock(),
        run_store=Mock(),
        policy_service=Mock(),
        executor=executor,
        verifier_service=Mock(),
        recovery_manager=Mock(),
    )
    loop._trust_gate = gate
    return loop


def _text(loop: AgentLoop) -> str | None:
    decision = PolicyDecision(action=TYPE, rationale="log in", confidence=0.9, active_subgoal="s")
    url = asyncio.run(loop._current_url_for_trust_gate("r", secret=True))
    return loop._pre_execution_gate_text(decision, intent="x", run_id="r", current_url=url)


@pytest.fixture(autouse=True)
def _no_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(current_runtime().control, "confidence_threshold", 0.0)


def test_trick_link_approval_names_the_chrome_site() -> None:
    text = _text(_loop(_Browser(_TRICK), TrustGate(enabled=True)))
    assert text is not None
    assert "on evil.com" in text
    assert "on good.com" not in text
    assert "{{secret:pw}}" in text and VALUE not in text


def test_trick_link_on_an_allowlisted_lookalike_is_not_silent() -> None:
    gate = TrustGate(enabled=True, allow_domains=("good.com",))
    text = _text(_loop(_Browser(_TRICK), gate))
    assert text is not None
    assert VALUE not in text
