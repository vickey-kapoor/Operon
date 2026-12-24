"""Run state, run-log rows and memory rows as they may be written to disk (KAN-433, KAN-440).

A stored secret the model typed is masked in the saved copy only: memory, and what the model reads, stay raw.
The model is walked as ``model_dump()`` in Python mode, so enums, numbers, bools and datetimes are left as they
are and the file still loads; only free text is masked, or ``WITHHELD`` when the secrets cannot be read."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from enum import Enum
from typing import Any, TypeVar

from pydantic import BaseModel
from pydantic_core import to_json

from operon.core import vault
from operon.core.secret_text import WITHHELD, Needles, clean_text, default_masker
from operon.models.logs import StepLog
from operon.models.memory import MemoryRecord
from operon.models.state import AgentState

logger = logging.getLogger(__name__)

_T = TypeVar("_T")
# The length cap of MemoryRecord's free text fields.
_MEMORY_TEXT_MAX = 200

# Fields kept raw: readers open them or compare them, or (``provider``, the fixed-word counters) only fixed
# words load back. A field whose name ends in ``_path`` or ``_paths`` is kept too.
_STRUCTURAL = frozenset({
    "run_id", "step_id", "record_type", "outcome", "environment", "mode", "status", "tool", "decision_source",
    "modifiers", "provider", "action_channels", "structure_problems", "verdict",
})
# The parts of state.json that are masked. ``intent``, ``start_url`` and ``running_plan`` are not: a resumed run
# works from them (the planner model's current subtask is read back from the plan, so its own copy is masked).
# ``person_instructions`` and the pause fields are masked where they are set.
_STATE_FIELDS = (
    "action_history", "observation_history", "verification_history", "progress_state", "current_subgoal",
    "failure_detail", "subtask_planner",
)


class _Mask:
    """One file write's masking: the vault is read once, at the first text."""

    def __init__(self, *, withhold: bool = False) -> None:
        self._needles: Needles | None = None
        self._done: dict[str, str] = {}  # history repeats strings; lives for this write only
        self.withheld = withhold

    def _read(self) -> Needles | None:
        if self._needles is None and not self.withheld:
            try:
                self._needles = default_masker().needles()
            except (vault.SecretError, OSError):
                self.withheld = True
        return self._needles

    def text(self, value: str) -> str:
        if not value:
            return value
        done = self._done.get(value)
        if done is None:
            needles = self._read()
            if needles is None:
                done = " ".join([WITHHELD, *vault.placeholders(value)])
            else:
                done = vault.mask_outside_placeholders(value, lambda part: clean_text(part, needles))
            self._done[value] = done
        return done

    def tool_args(self, value: dict[str, Any]) -> object:
        """The free arguments of a tool call, numbers and ``password`` keys included."""
        if self._read() is None:
            return {"withheld": WITHHELD}
        return default_masker().mask_json(json.loads(to_json(value, inf_nan_mode="null")))

    def walk(self, obj: Any, data: Any) -> Any:
        """``data`` (the dump of ``obj``) masked. ``obj`` tells a model's field names from a dict's own keys."""
        if isinstance(obj, BaseModel):
            return {name: self.field(name, getattr(obj, name), item) for name, item in data.items()}
        if isinstance(data, Enum):
            return data
        if isinstance(data, str):
            return self.text(data)
        if isinstance(data, dict):
            return {self.text(k) if isinstance(k, str) else k: self.walk(obj[k], v) for k, v in data.items()}
        if isinstance(data, (list, tuple)):
            return [self.walk(item, dumped) for item, dumped in zip(obj, data, strict=True)]
        return data

    def field(self, name: str, obj: Any, data: Any) -> Any:
        if data is None or name in _STRUCTURAL or name.endswith(("_path", "_paths")):
            return data
        if name == "tool_args":
            return self.tool_args(data)
        if name == "action_outcomes":  # signature -> screenshot paths, which the revisit check opens
            return {self.text(key): paths for key, paths in data.items()}
        return self.walk(obj, data)


def _masked(build: Callable[[_Mask], _T]) -> _T:
    try:
        return build(_Mask())
    except Exception as exc:  # never raw text and never a failed step: withhold instead
        logger.warning("could not mask a saved file, its text is withheld: %s", type(exc).__name__)
        return build(_Mask(withhold=True))


def _dump(value: object, indent: int | None) -> str:
    return to_json(value, inf_nan_mode="null", indent=indent).decode("utf-8")


def run_row_json(entry: BaseModel) -> str:
    """A run.jsonl row or a step trace, as ``model_dump_json`` writes it, with its text masked."""
    return _dump(_masked(lambda mask: mask.walk(entry, entry.model_dump())), None)


def state_json(state: AgentState, *, indent: int | None = None) -> str:
    """``state`` for state.json: the histories and progress masked, the rest as it is (see ``_STATE_FIELDS``)."""

    def build(mask: _Mask) -> object:
        data = state.model_dump()
        for name in _STATE_FIELDS:
            data[name] = mask.field(name, getattr(state, name), data[name])
        return data

    return _dump(_masked(build), indent)


def masked_memory_record(record: MemoryRecord) -> MemoryRecord:
    """``record`` as memory.jsonl may hold it (KAN-440): its free text masked. Cut again to the field cap, since a
    mask can be longer than the value and an over-long row is skipped as corrupt on reload."""

    def build(mask: _Mask) -> dict[str, str]:
        values = {"subgoal": record.subgoal, "target_element_id": record.target_element_id}
        return {name: mask.text(value)[:_MEMORY_TEXT_MAX] for name, value in values.items() if value}

    return record.model_copy(update=_masked(build))


def _readable() -> bool:
    return _Mask()._read() is not None


def masked_row(row: dict[str, Any]) -> dict[str, Any]:
    """A step row held in memory as run.jsonl would hold it, to compare with rows read back from the file.
    Unchanged when the secrets cannot be read."""
    if not _readable():
        return row
    try:
        entry = StepLog.model_validate_json(json.dumps(row))
    except ValueError:
        return row
    return json.loads(run_row_json(entry))


def masked_to_compare(text: str) -> str:
    """``text`` masked the way the saved rows are; as it is when the secrets cannot be read."""
    return _Mask().text(text) if _readable() else text
