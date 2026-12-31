"""One backend for a loop whose runs may use different companies' models (KAN-626).

A loop is built once, but each run has its own model. ``RoutedBackend`` stands where the loop's backend
stands: a run on a Gemini model uses the loop's own Gemini backend, and a run on a Claude or GPT model a
person picked uses a backend built for that model on first use. Every public ``AgentBackend`` method is
forwarded, and a test fails when one is missing: most of them do nothing by default, so a forgotten one
would be lost without a sound.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from operon.agent.backends.base import AgentBackend
from operon.agent.perception.smart_capture import ExtraImage
from operon.agent.short_context import PersonNote, SummaryCache
from operon.models import task_model
from operon.models.capture import CaptureFrame
from operon.models.logs import ModelDebugArtifacts
from operon.models.perception import ScreenPerception
from operon.models.policy import AgentAction, PolicyDecision
from operon.models.state import AgentState


class RoutedBackend(AgentBackend):
    def __init__(
        self,
        primary: AgentBackend,
        *,
        environment: str,
        model_of: Callable[[str], str | None],
        build: Callable[[str], AgentBackend],
    ) -> None:
        self.primary = primary
        self.environment = environment
        self._model_of = model_of
        self._build = build
        self._others: dict[str, AgentBackend] = {}
        # The backend of the latest model call: ``latest_debug_artifacts`` and ``model_label`` name no run.
        # One loop takes one step at a time.
        self._last = primary

    def _for_model(self, model: str | None) -> AgentBackend:
        if not model or task_model.provider_of(self.environment, model) == "gemini":
            return self.primary
        if model not in self._others:
            self._others[model] = self._build(model)
        return self._others[model]

    def backend_for(self, run_id: str) -> AgentBackend:
        return self._for_model(self._model_of(run_id))

    async def perceive(self, screenshot: CaptureFrame, state: AgentState) -> ScreenPerception:
        # The run's own saved model, never a lookup that could miss and fall back to another model.
        self._last = self._for_model(state.model)  # set first, so a failed call reports its own files
        return await self._last.perceive(screenshot, state)

    async def choose_action(self, state: AgentState, perception: ScreenPerception) -> PolicyDecision:
        self._last = self._for_model(state.model)
        return await self._last.choose_action(state, perception)

    def latest_debug_artifacts(self) -> ModelDebugArtifacts | None:
        return self._last.latest_debug_artifacts()

    @property
    def model_label(self) -> str | None:
        return self._last.model_label

    def prompt_texts(self) -> dict[str, str]:
        return self.primary.prompt_texts()  # for one run's prompts, ask ``backend_for(run_id)``

    def release_run(self, run_id: str) -> None:
        for backend in (self.primary, *self._others.values()):  # builds nothing just to release it
            backend.release_run(run_id)

    def note_person_words(self, words: str, run_id: str, step: int | None = None) -> None:
        self.backend_for(run_id).note_person_words(words, run_id, step)

    def note_person_decision(self, decision: str, run_id: str, step: int | None = None) -> None:
        self.backend_for(run_id).note_person_decision(decision, run_id, step)

    def person_notes_for(self, run_id: str) -> list[PersonNote]:
        return self.backend_for(run_id).person_notes_for(run_id)

    def summary_cache_for(self, run_id: str) -> SummaryCache:
        return self.backend_for(run_id).summary_cache_for(run_id)

    def add_step_images(self, images: list[ExtraImage], run_id: str, screenshot_path: str) -> None:
        self.backend_for(run_id).add_step_images(images, run_id, screenshot_path)

    def step_images_for(self, run_id: str, screenshot_path: str) -> list[ExtraImage]:
        return self.backend_for(run_id).step_images_for(run_id, screenshot_path)

    def add_advisory_hints(self, hints: list[str], source: str = "", run_id: str = "") -> None:
        self.backend_for(run_id).add_advisory_hints(hints, source=source, run_id=run_id)

    def clear_advisory_hints(self, run_id: str = "") -> None:
        self.backend_for(run_id).clear_advisory_hints(run_id=run_id)

    def note_not_executed(
        self, run_id: str, reason: str, ran: int = 0, *, part_ran: bool = False, untyped: bool = False
    ) -> None:
        self.backend_for(run_id).note_not_executed(run_id, reason, ran, part_ran=part_ran, untyped=untyped)

    def refuse_last_call(self, run_id: str, reason: str) -> None:
        self.backend_for(run_id).refuse_last_call(run_id, reason)

    def use_stronger_model(self, run_id: str, on: bool) -> str | None:
        return self.backend_for(run_id).use_stronger_model(run_id, on)

    def take_stronger_call(self, run_id: str) -> dict[str, Any] | None:
        return self.backend_for(run_id).take_stronger_call(run_id)

    def has_held_actions(self, run_id: str) -> bool:
        return self.backend_for(run_id).has_held_actions(run_id)

    def drop_held_calls_before(self, run_id: str, index: int, action_count: int) -> bool:
        return self.backend_for(run_id).drop_held_calls_before(run_id, index, action_count)

    def held_action(self, run_id: str, index: int = 0, action_count: int | None = None) -> AgentAction | None:
        return self.backend_for(run_id).held_action(run_id, index, action_count)

    def ran_before_held_calls(self, run_id: str, actions_ran: int = 0) -> int:
        return self.backend_for(run_id).ran_before_held_calls(run_id, actions_ran)

    def held_call_untyped(self, run_id: str) -> bool:
        return self.backend_for(run_id).held_call_untyped(run_id)

    def held_call_part_ran(self, run_id: str) -> bool:
        return self.backend_for(run_id).held_call_part_ran(run_id)

    def discard_held_actions(self, run_id: str, reason: str) -> None:
        self.backend_for(run_id).discard_held_actions(run_id, reason)
