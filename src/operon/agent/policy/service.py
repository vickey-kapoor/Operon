"""Policy service interface for next-action selection."""

from __future__ import annotations

from abc import ABC, abstractmethod

from operon.models.perception import ScreenPerception
from operon.models.policy import PolicyDecision
from operon.models.state import AgentState


class PolicyService(ABC):
    @abstractmethod
    async def choose_action(
        self,
        state: AgentState,
        perception: ScreenPerception,
    ) -> PolicyDecision:
        """Choose the next action from current state and perception."""

    def note_not_executed(self, run_id: str, reason: str, ran: int = 0) -> None:
        """The last decision was stopped by a gate before it ran. Wrappers pass it
        to their delegate; a backend holding open tool calls reports it to the model.
        ``ran``: the first actions of a stopped batch that did run (a page dialog)."""
        note = getattr(getattr(self, "delegate", None), "note_not_executed", None)
        if note is not None:
            note(run_id, reason, ran=ran) if ran else note(run_id, reason)

    def has_held_actions(self, run_id: str) -> bool:
        """Whether the delegate holds calls the model asked the user to confirm."""
        held = getattr(getattr(self, "delegate", None), "has_held_actions", None)
        return bool(held is not None and held(run_id))

    def discard_held_actions(self, run_id: str, reason: str) -> None:
        """The user resumed a confirmation pause with a correction: wrappers pass it
        to their delegate, and a backend holding the paused calls drops them."""
        discard = getattr(getattr(self, "delegate", None), "discard_held_actions", None)
        if discard is not None:
            discard(run_id, reason)
