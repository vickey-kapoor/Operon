"""Run state, run-log rows and memory rows as they may be written to disk (KAN-433, KAN-440).

A stored secret the model typed is masked in the saved copy only: memory, and what the model reads, stay raw.
The model is walked as ``model_dump()`` in Python mode, so enums, numbers, bools and datetimes are left as they
are and the file still loads; only free text is masked, or ``WITHHELD`` when the secrets cannot be read."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from enum import Enum
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel
from pydantic_core import to_json

from operon.core import vault
from operon.core.secret_text import (
    REDACTED,
    WITHHELD,
    Needles,
    clean_text,
    default_masker,
    mask_typed,
    typed_needles,
)
from operon.models.common import RunStatus
from operon.models.logs import StepLog
from operon.models.memory import MemoryRecord
from operon.models.state import AgentState
from operon.store.background_writer import _write_file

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
# The parts left raw while a run can be resumed. Once it has ended, what was typed into a password or card field is
# masked in them too (KAN-553).
_RESUME_FIELDS = ("intent", "start_url", "running_plan", "person_instructions")
_ENDED = frozenset({RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELLED})
# Keys whose values a saved file is loaded by: a typed value that happens to be one of their words stays there.
_LOAD_KEYS = _STRUCTURAL | frozenset({
    "action_type", "failure_category", "failure_stage", "stop_reason", "failure_cause", "strategy",
    "recommended_strategy", "page_hint", "element_type", "source",
})
_FIELD_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_APPENDED = frozenset({".jsonl", ".log"})
_REWRITTEN = _APPENDED | {".json", ".txt", ".md"}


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
        if state.status in _ENDED and default_masker().typed_values():
            needles = typed_needles()
            for name in _RESUME_FIELDS:
                data[name] = _scrubbed(data.get(name), needles)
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


def _scrubbed(value: Any, needles: Needles) -> Any:
    """Parsed JSON with the typed values masked in its strings. Field names and the values a file is loaded by stay."""
    if isinstance(value, str):
        return mask_typed(value, needles)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return REDACTED if len(str(value)) > 4 and str(value) in needles else value
    if isinstance(value, list):
        return [_scrubbed(item, needles) for item in value]
    if isinstance(value, dict):
        return {
            (key if _FIELD_NAME.fullmatch(key) else mask_typed(key, needles)): (
                item if key in _LOAD_KEYS or key.endswith(("_path", "_paths")) else _scrubbed(item, needles)
            )
            for key, item in value.items()
        }
    return value


def _scrubbed_document(text: str, needles: Needles) -> str:
    """One JSON document (or one JSON line) scrubbed; as plain text when it is not JSON."""
    try:
        parsed = json.loads(text)
        cleaned = _scrubbed(parsed, needles)
        if cleaned == parsed:
            return text
        return json.dumps(cleaned, ensure_ascii=False, indent=2 if "\n" in text.strip() else None)
    except (ValueError, RecursionError):
        return mask_typed(text, needles)


def _scrub_file(path: Path, needles: Needles, *, keep_resume: bool) -> None:
    text = path.read_bytes().decode("utf-8", errors="surrogateescape")
    if path.suffix == ".jsonl":
        cleaned = "\n".join(_scrubbed_document(line, needles) if line.strip() else line for line in text.split("\n"))
    elif path.suffix == ".json":
        cleaned = _scrubbed_document(text, needles)
        if keep_resume and path.name == "state.json" and cleaned != text:
            raw, masked = json.loads(text), json.loads(cleaned)
            masked.update({name: raw[name] for name in _RESUME_FIELDS if name in raw})
            cleaned = text if masked == raw else json.dumps(masked, ensure_ascii=False, indent=2)
    else:
        cleaned = mask_typed(text, needles)
    if cleaned == text:
        return
    if path.suffix in _APPENDED:  # in place: a writer may hold the file open to append to it
        with path.open("r+b") as fh:
            fh.write(cleaned.encode("utf-8", errors="surrogateescape"))
            fh.truncate()
    else:  # written whole each time: swapped in, so a reader never sees half of it
        _write_file(path, cleaned.encode("utf-8", errors="replace").decode("utf-8"))


def scrub_typed_secrets(run_dir: Path | None, extra: tuple[Path, ...] = (), *, ended: bool) -> None:
    """Rewrite the text files of ``run_dir``, and ``extra``, with what was typed into password and card fields masked
    (KAN-553): a prompt, an answer or a log line is often written before the field is known. ``ended``: the run cannot
    be resumed, so state.json keeps nothing raw."""
    needles = typed_needles()
    if not needles and not needles.short:
        return
    found = [p for p in run_dir.rglob("*") if p.suffix in _REWRITTEN] if run_dir is not None else []
    for path in [*found, *extra]:
        try:
            if path.is_file() and not path.is_symlink():
                _scrub_file(path, needles, keep_resume=not ended)
        except OSError as exc:
            logger.warning("could not mask a saved file: %s (%s)", path.name, type(exc).__name__)
