"""Local file-backed advisory memory for agent policy hints."""

from __future__ import annotations

import logging
import shutil
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from operon.agent.done_proof import ran_leaves
from operon.core.paths import runs_dir
from operon.models.common import FailureCategory, LoopStage
from operon.models.execution import ExecutedAction
from operon.models.memory import MemoryHint, MemoryOutcome, MemoryRecord
from operon.models.perception import PageHint, ScreenPerception, UIElementType
from operon.models.policy import ActionType, PolicyDecision
from operon.models.recovery import RecoveryDecision
from operon.models.state import AgentState
from operon.models.verification import VerificationResult, VerificationStatus
from operon.store.masked import masked_memory_record, masked_to_compare

logger = logging.getLogger(__name__)


@dataclass
class _HintBucket:
    key: str
    hint: str
    count: int
    score: int
    source: str
    weight_sum: float = 0.0
    weight_n: int = 0

GENERIC_TASK = "generic_task"


class MemoryStore(ABC):
    """Typed advisory memory interface."""

    @abstractmethod
    def get_hints(
        self,
        *,
        benchmark: str,
        page_hint: PageHint,
        subgoal: str | None,
        recent_failure_category: FailureCategory | None,
        limit: int = 4,
    ) -> list[MemoryHint]:
        """Return a small set of relevant advisory hints."""

    @abstractmethod
    def record_step(
        self,
        *,
        state: AgentState,
        perception: ScreenPerception,
        decision: PolicyDecision,
        executed_action: ExecutedAction,
        verification: VerificationResult,
        recovery: RecoveryDecision,
    ) -> list[MemoryRecord]:
        """Persist compact memory candidates from a completed step."""


class FileBackedMemoryStore(MemoryStore):
    """Append-only local advisory memory stored as compact JSONL records."""

    def __init__(self, root_dir: str | Path | None = None) -> None:
        self.root_dir = Path(root_dir) if root_dir is not None else runs_dir()
        self.memory_dir = self.root_dir / "memory"
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.memory_path = self.memory_dir / "memory.jsonl"
        if root_dir is None:
            # Only the default store: an explicitly rooted one (a test, an eval
            # scenario) stays isolated from the old working-directory memory.
            self._adopt_legacy_memory()
        self._cached_records: list[MemoryRecord] | None = None
        self._cached_mtime: float = 0.0
        self._seeded_guardrail_keys: set[str] = set()
        self._seed_default_guardrails()

    _WEIGHT_PRUNE_THRESHOLD = 0.1


    # Before KAN-152 the API loops kept memory under ./runs (the working directory),
    # not under runs_dir(). Carry that file over once so nothing learned is lost.
    _LEGACY_MEMORY_PATH = Path("runs") / "memory" / "memory.jsonl"

    def _adopt_legacy_memory(self) -> None:
        legacy = self._LEGACY_MEMORY_PATH
        try:
            if self.memory_path.exists() or not legacy.is_file():
                return
            if legacy.resolve() == self.memory_path.resolve():
                return
            shutil.copyfile(legacy, self.memory_path)
            logger.info("memory: copied legacy %s to %s", legacy, self.memory_path)
        except OSError as exc:
            logger.warning("memory: could not copy legacy %s: %s", legacy, exc)
    def get_hints(
        self,
        *,
        benchmark: str,
        page_hint: PageHint,
        subgoal: str | None,
        recent_failure_category: FailureCategory | None,
        limit: int = 4,
    ) -> list[MemoryHint]:
        records = self._load_records()
        # Rows are saved masked (KAN-440), so the live subgoal is masked the same way, and cut to the field cap.
        live_subgoal = masked_to_compare(subgoal)[:200] if subgoal else None
        ranked: dict[tuple[str, str], _HintBucket] = {}

        for record in records:
            if record.benchmark != benchmark:
                continue

            score = 0
            if record.outcome is MemoryOutcome.GUARDRAIL:
                score += 1
            if record.page_hint is not None and record.page_hint == page_hint:
                score += 4
            elif record.page_hint is None:
                score += 1
            else:
                continue

            if live_subgoal and record.subgoal and record.subgoal == live_subgoal:
                score += 4
            elif record.subgoal is None:
                score += 1

            if recent_failure_category and record.failure_category is recent_failure_category:
                score += 4
            elif record.failure_category is None:
                score += 1

            if score <= 0:
                continue

            bucket_key = (record.key, record.hint)
            bucket = ranked.setdefault(
                bucket_key,
                _HintBucket(key=record.key, hint=record.hint, count=0, score=score, source="memory"),
            )
            bucket.count += record.count
            bucket.score = max(bucket.score, score) + record.count
            bucket.weight_sum += record.weight
            bucket.weight_n += 1

        # Compute effective weight per bucket (mean of all contributing records) and prune
        pruned = {
            k: v for k, v in ranked.items()
            if (v.weight_sum / max(1, v.weight_n)) >= self._WEIGHT_PRUNE_THRESHOLD
        }
        ordered = sorted(
            pruned.values(),
            key=lambda item: (item.score, item.count, item.key),
            reverse=True,
        )
        return [
            MemoryHint(
                key=item.key,
                hint=item.hint,
                source=item.source,
                count=item.count,
            )
            for item in ordered[:limit]
        ]

    def record_step(
        self,
        *,
        state: AgentState,
        perception: ScreenPerception,
        decision: PolicyDecision,
        executed_action: ExecutedAction,
        verification: VerificationResult,
        recovery: RecoveryDecision,
    ) -> list[MemoryRecord]:
        benchmark = state.benchmark or GENERIC_TASK
        records = self._build_step_records(
            benchmark=benchmark,
            state=state,
            perception=perception,
            decision=decision,
            executed_action=executed_action,
            verification=verification,
            recovery=recovery,
        )
        records = [self._append_record(record) for record in records]

        # Memory decay: when verification failed, halve the weight of hints that were
        # active for this benchmark+page_hint+subgoal context (they were shown to the
        # agent and correlated with a failing step).
        if verification.status is VerificationStatus.FAILURE:
            # Defensive truncation: state.current_subgoal can grow past 200
            # chars if upstream code (recovery, stalled-state) wraps it in a
            # prefix without using the wrap_subgoal helper. The MemoryRecord
            # schema enforces 200 chars and ValidationError here would crash
            # the run mid-task. Truncate at this boundary as a safety net.
            from operon.agent.actions.subgoal_utils import truncate_subgoal
            self._decay_active_hints(
                benchmark=benchmark,
                page_hint=perception.page_hint,
                subgoal=truncate_subgoal(state.current_subgoal),
            )

        return records

    def _decay_active_hints(
        self,
        *,
        benchmark: str,
        page_hint: PageHint,
        subgoal: str | None,
    ) -> None:
        """Append decay records for hints active in this context after a verification failure."""
        existing = self._load_records()
        # Find the current effective weight per (key, hint) bucket for this context
        bucket_weights: dict[tuple[str, str], list[float]] = {}
        for record in existing:
            if record.benchmark != benchmark:
                continue
            if record.page_hint is not None and record.page_hint != page_hint:
                continue
            bk = (record.key, record.hint)
            bucket_weights.setdefault(bk, []).append(record.weight)

        for (key, hint), weights in bucket_weights.items():
            effective = sum(weights) / len(weights)
            if effective < self._WEIGHT_PRUNE_THRESHOLD:
                continue  # already pruned — no further decay needed
            decayed = max(0.0, effective * 0.5)
            self._append_record(
                MemoryRecord(
                    key=key,
                    benchmark=benchmark,
                    hint=hint,
                    outcome=MemoryOutcome.FAILURE,
                    page_hint=page_hint,
                    subgoal=subgoal,
                    success=False,
                    weight=decayed,
                )
            )
            logger.debug("Memory decay: key=%r effective_weight %.3f → %.3f", key, effective, decayed)

    def _seed_default_guardrails(self) -> None:
        existing = self._load_records()
        existing_keys = {(record.key, record.benchmark) for record in existing if record.outcome is MemoryOutcome.GUARDRAIL}
        self._seeded_guardrail_keys = {k for k, _ in existing_keys}
        seeds = [
            MemoryRecord(
                key="click_before_type",
                benchmark=GENERIC_TASK,
                hint="When input focus is uncertain, click the input before typing.",
                outcome=MemoryOutcome.GUARDRAIL,
                stage=LoopStage.CHOOSE_ACTION,
                success=False,
            ),
            MemoryRecord(
                key="avoid_identical_type_retry",
                benchmark=GENERIC_TASK,
                hint="Do not repeat the same type action after a focus or target failure; re-establish focus first.",
                outcome=MemoryOutcome.GUARDRAIL,
                stage=LoopStage.CHOOSE_ACTION,
                success=False,
            ),
        ]
        for record in seeds:
            if (record.key, record.benchmark) not in existing_keys:
                self._append_record(record)
                self._seeded_guardrail_keys.add(record.key)

    def _build_step_records(
        self,
        *,
        benchmark: str,
        state: AgentState,
        perception: ScreenPerception,
        decision: PolicyDecision,
        executed_action: ExecutedAction,
        verification: VerificationResult,
        recovery: RecoveryDecision,
    ) -> list[MemoryRecord]:
        from operon.agent.actions.subgoal_utils import truncate_subgoal
        records: list[MemoryRecord] = []
        action = decision.action
        recent_failure_category = verification.failure_category or executed_action.failure_category
        recent_failure_stage = verification.failure_stage or executed_action.failure_stage
        # Defensive: a recovery/stalled-state path that didn't go through
        # wrap_subgoal could have grown current_subgoal past the 200-char cap.
        safe_subgoal = truncate_subgoal(state.current_subgoal)
        # A step that ran only in part can still verify as SUCCESS; it is no pattern to learn from (KAN-455).
        finished = not ran_leaves(executed_action).cut_short

        if (
            action.action_type is ActionType.TYPE
            and recent_failure_category in {
                FailureCategory.EXECUTION_TARGET_NOT_FOUND,
                FailureCategory.EXECUTION_TARGET_NOT_EDITABLE,
            }
        ):
            records.append(
                MemoryRecord(
                    key="avoid_identical_type_retry",
                    benchmark=benchmark,
                    hint="Do not repeat the same type action after a focus or target failure; re-establish focus first.",
                    outcome=MemoryOutcome.FAILURE,
                    page_hint=perception.page_hint,
                    subgoal=safe_subgoal,
                    action_type=ActionType.TYPE,
                    target_element_id=action.target_element_id,
                    failure_category=recent_failure_category,
                    stage=recent_failure_stage or LoopStage.EXECUTE,
                    success=False,
                )
            )
            records.append(
                MemoryRecord(
                    key="input_target_failure_signal",
                    benchmark=benchmark,
                    hint="A type action recently failed on this input-like target; click to re-establish focus before typing again.",
                    outcome=MemoryOutcome.FAILURE,
                    page_hint=perception.page_hint,
                    subgoal=safe_subgoal,
                    action_type=ActionType.TYPE,
                    target_element_id=action.target_element_id,
                    failure_category=recent_failure_category,
                    stage=recent_failure_stage or LoopStage.EXECUTE,
                    success=False,
                )
            )

        if (
            finished
            and action.action_type is ActionType.CLICK
            and action.target_element_id is not None
            and verification.status is VerificationStatus.SUCCESS
            and self._target_is_input_like(perception, action.target_element_id)
        ):
            records.append(
                MemoryRecord(
                    key="click_before_type",
                    benchmark=benchmark,
                    hint="Click-before-type was successful for an input-like target.",
                    outcome=MemoryOutcome.SUCCESS,
                    page_hint=perception.page_hint,
                    subgoal=safe_subgoal,
                    action_type=ActionType.CLICK,
                    target_element_id=action.target_element_id,
                    stage=LoopStage.CHOOSE_ACTION,
                    success=True,
                )
            )

        if finished and verification.status is VerificationStatus.SUCCESS and action.action_type is not ActionType.STOP:
            records.append(
                MemoryRecord(
                    key="successful_action_pattern",
                    benchmark=benchmark,
                    hint=f"Successful {action.action_type.value} pattern on {perception.page_hint.value}.",
                    outcome=MemoryOutcome.SUCCESS,
                    page_hint=perception.page_hint,
                    subgoal=safe_subgoal,
                    action_type=action.action_type,
                    target_element_id=action.target_element_id,
                    stage=LoopStage.EXECUTE,
                    success=True,
                )
            )

        return records

    def _target_is_input_like(self, perception: ScreenPerception, target_element_id: str) -> bool:
        for element in perception.visible_elements:
            if element.element_id == target_element_id:
                return element.element_type is UIElementType.INPUT
        return False

    def _load_records(self) -> list[MemoryRecord]:
        if not self.memory_path.exists():
            return []
        try:
            mtime = self.memory_path.stat().st_mtime
        except OSError:
            return []
        if self._cached_records is not None and mtime == self._cached_mtime:
            return self._cached_records
        records: list[MemoryRecord] = []
        for lineno, line in enumerate(self.memory_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                records.append(MemoryRecord.model_validate_json(line))
            except Exception as exc:
                logger.warning("memory store: skipping corrupt line %d in %s: %s", lineno, self.memory_path, exc)
        self._cached_records = records
        self._cached_mtime = mtime
        return records

    def _append_record(self, record: MemoryRecord) -> MemoryRecord:
        """Save one row, masked; the cache holds what the file holds. Returns the row as written."""
        from operon.store.background_writer import bg_writer
        record = masked_memory_record(record)
        self.memory_path.parent.mkdir(parents=True, exist_ok=True)
        bg_writer.append(self.memory_path, record.model_dump_json() + "\n")
        # Update in-memory cache immediately so get_hints() sees the new record.
        if self._cached_records is not None:
            self._cached_records.append(record)
            try:
                self._cached_mtime = self.memory_path.stat().st_mtime
            except OSError:
                pass
        return record
