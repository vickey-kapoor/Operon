from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from operon.agent.perception.smart_capture import ExtraImage
from operon.agent.short_context import PersonNote, SummaryCache
from operon.models.capture import CaptureFrame
from operon.models.logs import ModelDebugArtifacts
from operon.models.perception import ScreenPerception
from operon.models.policy import AgentAction, PolicyDecision
from operon.models.state import AgentState


class BackendCompatibilityError(RuntimeError):
    """Raised when a backend cannot serve the current request contract."""


class ModelBlockedError(BackendCompatibilityError):
    """The model declined or blocked the request (not a screen-reading failure).

    Gemini raises it after one retry; a Claude refusal raises it on the declined turn.
    """

    def __init__(self, block_reason: str, *, message: str | None = None) -> None:
        super().__init__(message if message is not None else f"Gemini blocked the request ({block_reason})")
        self.block_reason = block_reason


def snapshot_hints(hints: dict[str, list[tuple[str, str]]], run_id: str) -> dict[str, list[tuple[str, str]] | None]:
    """What is queued for this run and in the shared ``""`` bucket, before a step pops it."""
    return {key: hints.get(key) for key in (run_id, "")}


def restore_hints(hints: dict[str, list[tuple[str, str]]], saved: dict[str, list[tuple[str, str]] | None]) -> None:
    """Put back hints a failed model call popped, in the bucket they came from, ahead of newer ones."""
    for key, before in saved.items():
        if before and hints.get(key) is not before:
            hints.setdefault(key, [])[:0] = before


# Notes where only the newest counts: a queued one is replaced, never stacked, when no model turn ran.
REPLACED_SOURCES = frozenset({"subtask", "lessons"})


def drop_replaced(bucket: list[tuple[str, str]], source: str) -> None:
    """Before queueing a note of ``source``: drop the queued one it replaces."""
    if source in REPLACED_SOURCES:
        bucket[:] = [(h, s) for h, s in bucket if s != source]


class AgentBackend(ABC):
    # What the person told or decided for each run, oldest first. Kept in memory only, so OPERON_SHORT_CONTEXT
    # (KAN-395) can repeat it after it condenses the turns that held it.
    _person_notes: dict[str, list[PersonNote]]

    def backend_for(self, run_id: str) -> AgentBackend:
        """The backend that serves this run: itself, except for the router (KAN-626)."""
        return self

    def prompt_texts(self) -> dict[str, str]:
        """The static instruction texts and tool declarations this backend sends under the current settings,
        by name, for the run's prompt fingerprint (KAN-578). Nothing about one run; empty when it sends none."""
        return {}

    def note_person_words(self, words: str, run_id: str, step: int | None = None) -> None:
        """The person said ``words`` to this run (a correction, a message): their words only, without the
        wording Operon wraps a hint in. Optional hook; blank words add nothing."""
        self._keep_person_note(run_id, PersonNote(words.strip(), step))

    def note_person_decision(self, decision: str, run_id: str, step: int | None = None) -> None:
        """The person decided something, told as ``decision``, a sentence of Operon's own that holds no page
        or model text. Optional hook."""
        self._keep_person_note(run_id, PersonNote(decision.strip(), step, decision=True))

    def _keep_person_note(self, run_id: str, note: PersonNote) -> None:
        if not note.text:
            return
        notes = getattr(self, "_person_notes", None)
        if notes is None:
            notes = self._person_notes = {}
        notes.setdefault(run_id, []).append(note)

    def person_notes_for(self, run_id: str) -> list[PersonNote]:
        return list(getattr(self, "_person_notes", {}).get(run_id, []))

    # Each run's finished short-context lines (KAN-395), so a request masks only the newly condensed turns.
    _summary_caches: dict[str, SummaryCache]

    def summary_cache_for(self, run_id: str) -> SummaryCache:
        caches = getattr(self, "_summary_caches", None)
        if caches is None:
            caches = self._summary_caches = {}
        return caches.setdefault(run_id, SummaryCache())

    # Each run's extra pictures (KAN-571, OPERON_SMART_CAPTURE) and the screenshot they were made for.
    _step_images: dict[str, tuple[str, list[ExtraImage]]]

    def add_step_images(self, images: list[ExtraImage], run_id: str, screenshot_path: str) -> None:
        """The pictures to send beside ``screenshot_path`` (empty: none). The loop calls this every step."""
        kept = getattr(self, "_step_images", None)
        if kept is None:
            kept = self._step_images = {}
        kept[run_id] = (screenshot_path, list(images))

    def step_images_for(self, run_id: str, screenshot_path: str) -> list[ExtraImage]:
        """The pictures for this request: none for any other screenshot than the one they were made for."""
        path, images = getattr(self, "_step_images", {}).get(run_id, ("", []))
        return images if path == screenshot_path else []

    @property
    def model_label(self) -> str | None:
        """The model this backend talks to, for the step log. None when it does not know."""
        return None

    @abstractmethod
    async def perceive(self, screenshot: CaptureFrame, state: AgentState) -> ScreenPerception:
        ...

    @abstractmethod
    async def choose_action(
        self,
        state: AgentState,
        perception: ScreenPerception,
    ) -> PolicyDecision:
        ...

    @abstractmethod
    def latest_debug_artifacts(self) -> ModelDebugArtifacts | None:
        ...

    def _reset_advisory_hints_for_test(self, hints: list[str]) -> None:
        """Reset hints to a known state. Optional hook — test use only."""
        return None

    def add_advisory_hints(self, hints: list[str], source: str = "", run_id: str = "") -> None:
        """Append advisory hints without discarding existing ones. Optional hook."""
        return None

    def clear_advisory_hints(self, run_id: str = "") -> None:
        """Drop any queued advisory hints. Optional hook."""
        return None

    def note_not_executed(
        self, run_id: str, reason: str, ran: int = 0, *, part_ran: bool = False, untyped: bool = False
    ) -> None:
        """The last decision was stopped by a gate before it ran. Optional hook for
        backends that answer the model's calls with their outcome. ``ran``: the first
        actions of a stopped batch that did run (a page dialog stopped it). ``part_ran``:
        the action after those ran at least in part, so it must not be reported as not run.
        ``untyped``: that action was a type that only clicked, with no text sent (KAN-470)."""
        return None

    def refuse_last_call(self, run_id: str, reason: str) -> None:
        """The loop did not accept the last reply's call (a give-up the planner model overruled, KAN-396):
        answer it as not run with ``reason``, and never hold it for a replay."""
        self.note_not_executed(run_id, reason)
        self.discard_held_actions(run_id, f"Not executed: {reason}")

    def use_stronger_model(self, run_id: str, on: bool) -> str | None:
        """Ask the stronger model for this run's next turn, or not (KAN-574, OPERON_STUCK_MODEL). The loop calls
        this every step. The model to be asked; None when this backend cannot change its model. Optional hook."""
        return None

    def take_stronger_call(self, run_id: str) -> dict[str, Any] | None:
        """``{"model": ..., "fell_back": ...}`` when this step asked the stronger model, once; else None."""
        return None

    # Per-run caches the backends keep, keyed by run_id.
    _PER_RUN_CACHES = ("_conversations", "_last_frames", "_advisory_hints", "_runs", "_hints", "_cached_decisions", "_person_notes", "_summary_caches", "_step_images", "_stronger", "_stronger_calls", "_failed_usage")

    def release_run(self, run_id: str) -> None:
        """The run finished: drop everything kept for it (conversation, last frame,
        queued hints). Backends with other per-run state extend this."""
        for name in self._PER_RUN_CACHES:
            cache = getattr(self, name, None)
            if isinstance(cache, dict):
                cache.pop(run_id, None)

    def has_held_actions(self, run_id: str) -> bool:
        """Whether the run is paused on calls the model asked the user to confirm."""
        return False

    def drop_held_calls_before(self, run_id: str, index: int, action_count: int) -> bool:
        """Drop the first ``index`` held calls: they already ran (a dialog stopped the turn
        part-way). ``action_count`` is how many actions the turn became. True when done;
        False when the held calls cannot be cut cleanly (the caller then drops them all)."""
        return False

    def held_action(self, run_id: str, index: int = 0, action_count: int | None = None) -> AgentAction | None:
        """What a yes would run from the calls held now, without changing anything; None when nothing
        is held. With ``action_count``, only from ``index`` on, and None when
        ``drop_held_calls_before`` would refuse the cut."""
        return None

    def ran_before_held_calls(self, run_id: str, actions_ran: int = 0) -> int:
        """How many calls of the open turn ran before the held or replayed ones, plus those
        the first ``actions_ran`` of the held actions stand for."""
        return actions_ran

    def held_call_untyped(self, run_id: str) -> bool:
        """Whether that first held call only clicked: no run of it has typed any text (KAN-470)."""
        return False

    def held_call_part_ran(self, run_id: str) -> bool:
        """Whether the first held call already ran at least in part (a page dialog stopped it)."""
        return False

    def discard_held_actions(self, run_id: str, reason: str) -> None:
        """The user resumed a confirmation pause with a correction instead of an
        approval. Optional hook for backends that hold the paused calls to run them
        on resume: drop them, unrun."""
        return None
