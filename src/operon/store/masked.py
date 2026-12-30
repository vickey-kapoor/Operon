"""Run state, run-log rows and memory rows as they may be written to disk (KAN-433, KAN-440).

A stored secret the model typed is masked in the saved copy only: memory, and what the model reads, stay raw.
The model is walked as ``model_dump()`` in Python mode, so enums, numbers, bools and datetimes are left as they
are and the file still loads; only free text is masked, or ``WITHHELD`` when the secrets cannot be read."""

from __future__ import annotations

import importlib
import json
import logging
import pkgutil
import re
from collections.abc import Callable
from datetime import datetime
from enum import Enum
from functools import cache
from pathlib import Path
from typing import Any, Literal, NamedTuple, TypeVar, get_args, get_origin

from pydantic import BaseModel
from pydantic_core import to_json

import operon.models
from operon.core import vault
from operon.core.run_logging import append_lock
from operon.core.secret_text import (
    REDACTED,
    WITHHELD,
    Needles,
    clean_text,
    default_masker,
    mask_cards,
    mask_typed,
    typed_needles,
)
from operon.models.common import RunStatus, StrictModel
from operon.models.logs import StepLog
from operon.models.memory import MemoryRecord
from operon.models.state import AgentState
from operon.store.background_writer import _write_file
from operon.store.lessons import rewrite_lock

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
    "failure_detail", "subtask_planner", "earlier_task", "earlier_requests",
)
# The parts left raw while a run can be resumed. Once it has ended, what was typed into a password or card field is
# masked in them too (KAN-553).
_RESUME_FIELDS = ("intent", "start_url", "running_plan", "person_instructions")
_ENDED = frozenset({RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELLED})
# The other texts of a state that can quote the task; an ended run's are cleaned with the resume fields.
_PAUSE_FIELDS = ("pause_reason", "pause_action", "hitl_message", "pending_approval", "model_question", "model_choices")
# The keys of the loop's counters and records that are no model field. Every other dict key can be model or page text.
_COUNTER_KEYS = frozenset({
    "checked", "accepted", "rejected", "error", "proof_notes", "fits", "does_not_fit", "too_long", "request_id",
    "category", "count", "first_step", "last_step", "pattern",
})
# Keys whose value is what the model sent to a tool: nothing under them is structure.
_FREE = frozenset({"tool_args", "input", "args", "arguments"})
_APPENDED = frozenset({".jsonl", ".log"})
_REWRITTEN = _APPENDED | {".json", ".txt", ".md"}
# Operon's own notes about the machine and the process: nothing typed is in them, and replay reads them as they are.
_NOT_SCRUBBED = frozenset({"host.json", "settings.json", "displays.json", "owner.json"})
_STEP_DIR = re.compile(r"step_[0-9]+")
_SURROGATE = re.compile("[\ud800-\udfff]")
_PATTERN_WORDS = re.compile(r"\^\(([A-Za-z0-9_|]+)\)\$")


class _Fields(NamedTuple):
    """What the models say about their fields, by field name: what a file must keep to load again."""

    words: dict[str, frozenset[str]]  # the values of an enum, Literal or ``^(a|b)$`` field
    all_words: frozenset[str]
    fixed: frozenset[str]  # numbers and times
    names: frozenset[str]
    caps: dict[str, list[int]]  # every max_length the name has, smallest first


@cache
def _model_fields() -> _Fields:
    for module in pkgutil.iter_modules(operon.models.__path__):
        importlib.import_module(f"operon.models.{module.name}")
    words: dict[str, set[str]] = {}
    fixed: set[str] = set()
    names: set[str] = set()
    caps: dict[str, set[int]] = {}
    models: list[type[BaseModel]] = [StrictModel]
    while models:
        model = models.pop()
        models.extend(model.__subclasses__())
        if not model.__module__.startswith("operon.models."):
            continue  # the files hold these models; one defined elsewhere must not change the rules
        for name, info in model.model_fields.items():
            names.add(name)
            kinds: list[Any] = [info.annotation]
            while kinds:
                kind = kinds.pop()
                if get_origin(kind) is Literal:
                    words.setdefault(name, set()).update(v for v in get_args(kind) if isinstance(v, str))
                    continue
                kinds.extend(get_args(kind))
                if isinstance(kind, type) and issubclass(kind, Enum):
                    words.setdefault(name, set()).update(str(member.value) for member in kind)
                elif kind in (int, float, datetime):
                    fixed.add(name)
            for constraint in info.metadata:
                if match := _PATTERN_WORDS.fullmatch(getattr(constraint, "pattern", None) or ""):
                    words.setdefault(name, set()).update(match.group(1).split("|"))
                if (cap := getattr(constraint, "max_length", None)) is not None:
                    caps.setdefault(name, set()).add(cap)
    every = frozenset(word for found in words.values() for word in found)
    return _Fields(
        {name: frozenset(found) for name, found in words.items()},
        every,
        frozenset(fixed),
        frozenset(names),
        {name: sorted(found) for name, found in caps.items()},
    )


def _masked_key(key: str, mask: Callable[[str], str]) -> str:
    """A dict key masked: it can be text (``subgoal_completion_page_signatures``). A model's field name, a counter's
    key or an enum word stays, and so does the enum word a counter's key ends in (``retry_counts`` is looked up by
    it)."""
    if key in _COUNTER_KEYS or key in _model_fields().names or key in _model_fields().all_words:
        return key
    head, colon, tail = key.rpartition(":")
    if colon and tail in _model_fields().all_words:
        return mask(head) + colon + tail
    return mask(key)


class _Mask:
    """One file write's masking: the vault is read once, at the first text."""

    def __init__(self, *, withhold: bool = False, typed: bool = True) -> None:
        self._typed = typed
        self._needles: Needles | None = None
        self._done: dict[str, str] = {}  # history repeats strings; lives for this write only
        self.withheld = withhold

    def _read(self) -> Needles | None:
        if self._needles is None and not self.withheld:
            try:
                masker = default_masker()
                self._needles = (masker if self._typed else masker.model).needles()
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
            return {_masked_key(k, self.text) if isinstance(k, str) else k: self.walk(obj[k], v) for k, v in data.items()}
        if isinstance(data, (list, tuple)):
            return [self.walk(item, dumped) for item, dumped in zip(obj, data, strict=True)]
        return data

    def field(self, name: str, obj: Any, data: Any) -> Any:
        if data is None or name in _STRUCTURAL or name.endswith(("_path", "_paths")):
            return data
        if isinstance(data, str) and data in _model_fields().words.get(name, ()):
            return data  # a Literal field: the file would not load without its word
        if name == "tool_args":
            return self.tool_args(data)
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
        if state.status in _ENDED:  # card numbers go whether or not one was typed into a card field
            needles = typed_needles()
            for name in (*_RESUME_FIELDS, *_PAUSE_FIELDS):
                data[name] = _without_cards(_scrubbed(data.get(name), needles, name))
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


def masked_to_compare(text: str, *, typed: bool = True) -> str:
    """``text`` masked the way the saved rows are; as it is when the secrets cannot be read. ``typed=False``: without
    the typed values, for a choice the loop makes about the run."""
    return _Mask(typed=typed).text(text) if _readable() else text


def _without_cards(value: Any) -> Any:
    if isinstance(value, str):
        return mask_cards(value)
    if isinstance(value, list):
        return [_without_cards(item) for item in value]
    if isinstance(value, dict):
        return {key: _without_cards(item) for key, item in value.items()}
    return value


def _scrubbed_free(value: Any, needles: Needles) -> Any:
    """What the model sent to a tool, with the typed values masked in every key, string and number."""
    if isinstance(value, str):
        return mask_typed(value, needles)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return REDACTED if str(value) in needles.short or (len(str(value)) > 4 and str(value) in needles) else value
    if isinstance(value, list):
        return [_scrubbed_free(item, needles) for item in value]
    if isinstance(value, dict):
        return {
            (key if key in needles.short else mask_typed(key, needles)): _scrubbed_free(item, needles)
            for key, item in value.items()
        }
    return value


def _scrubbed_item(key: str, item: Any, needles: Needles) -> Any:
    if key in _FREE:
        return _scrubbed_free(item, needles)
    if key == "action_outcomes" and isinstance(item, dict):  # signature -> screenshot paths, in older saved runs
        return {mask_typed(signature, needles): paths for signature, paths in item.items()}
    if key in _STRUCTURAL or key.endswith(("_path", "_paths")):
        return item
    return _scrubbed(item, needles, key)


def _scrubbed(value: Any, needles: Needles, name: str = "") -> Any:
    """Parsed JSON with the typed values masked in the strings of the field ``name``. What the file is loaded by
    stays: enum words, numbers and times of model fields, paths, and the length caps."""
    fields = _model_fields()
    if isinstance(value, str):
        if value in fields.words.get(name, ()) or (name in fields.fixed and _is_time(value)):
            return value
        masked = mask_typed(value, needles)
        # The smallest cap of that name the value fitted: the file has no type to say which model it is.
        cap = next((cap for cap in fields.caps.get(name, ()) if len(value) <= cap), None)
        return masked if cap is None else masked[:cap]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        typed_number = name not in fields.fixed and len(str(value)) > 4 and str(value) in needles
        return REDACTED if typed_number else value
    if isinstance(value, list):
        return [_scrubbed(item, needles, name) for item in value]
    if isinstance(value, dict):
        return {
            _masked_key(key, lambda part: mask_typed(part, needles)): _scrubbed_item(key, item, needles)
            for key, item in value.items()
        }
    return value


def _is_time(value: str) -> bool:
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return False
    return True


def _json_text(value: Any, indent: int | None) -> str:
    text = json.dumps(value, ensure_ascii=False, indent=indent)
    # A lone surrogate cannot be written as UTF-8: keep it as an escape.
    return json.dumps(value, indent=indent) if _SURROGATE.search(text) else text


def _scrubbed_document(text: str, needles: Needles) -> str:
    """One JSON document (or one JSON line) scrubbed; as plain text when it is not JSON."""
    try:
        parsed = json.loads(text)
        cleaned = _scrubbed(parsed, needles)
        if cleaned == parsed:
            return text
        return _json_text(cleaned, 2 if "\n" in text.strip() else None)
    except (ValueError, RecursionError):
        return mask_typed(text, needles)


def _scrubbed_state(text: str, needles: Needles, *, keep_resume: bool) -> str:
    """A state.json. ``keep_resume``: the run can be resumed, so what the resume works from stays as it is. The
    file digests are kept either way: they hold no typed text, and a masked one would read as a changed file when
    the task is run again (KAN-640)."""
    cleaned = _scrubbed_document(text, needles)
    kept = ("task_file_digests", *((*_RESUME_FIELDS, "work_folder", "task_files") if keep_resume else ()))
    try:
        raw, masked = json.loads(text), json.loads(cleaned)
        masked.update({name: raw[name] for name in kept if name in raw})
        if keep_resume and isinstance(raw.get("pending_approval"), dict):
            masked["pending_approval"]["start_url"] = raw["pending_approval"].get("start_url")
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        return cleaned  # not a state the store can load: nothing to resume from
    return text if masked == raw else _json_text(masked, 2 if "\n" in text.strip() else None)


def _scrubbed_line(line: str, needles: Needles) -> str:
    body = line.rstrip("\r")
    if not body.strip():
        return line
    try:
        cleaned = _scrubbed_document(body, needles)
    except Exception as exc:  # never the value: this line is withheld
        logger.debug("a saved line could not be masked: %s", type(exc).__name__)
        cleaned = json.dumps({"withheld": WITHHELD})
    return cleaned + line[len(body):]


def _cleaned_bytes(path: Path, data: bytes, needles: Needles, *, keep_resume: bool) -> bytes:
    """``data`` scrubbed, its own newlines kept; ``data`` itself when nothing changed."""
    text = data.decode("utf-8", errors="surrogateescape")
    if path.suffix == ".jsonl":
        cleaned = "\n".join(_scrubbed_line(line, needles) for line in text.split("\n"))
    elif path.suffix == ".json":
        if path.name == "state.json":
            cleaned = _scrubbed_state(text, needles, keep_resume=keep_resume)
        else:
            cleaned = _scrubbed_document(text, needles)
        if cleaned != text:
            if "\r\n" in text:
                cleaned = cleaned.replace("\r\n", "\n").replace("\n", "\r\n")
            cleaned = cleaned.rstrip("\r\n") + text[len(text.rstrip("\r\n")) :]
    else:
        cleaned = mask_typed(text, needles)
    return data if cleaned == text else cleaned.encode("utf-8", errors="surrogateescape")


def _scrub_file(path: Path, needles: Needles, *, keep_resume: bool) -> None:
    def cleaned(data: bytes) -> bytes:
        try:
            return _cleaned_bytes(path, data, needles, keep_resume=keep_resume)
        except Exception as exc:  # withheld rather than left with the value in it
            logger.debug("a saved file could not be masked: %s", type(exc).__name__)
            held = {"withheld": WITHHELD}
            return (json.dumps(held) + "\n" if path.suffix in {".json", ".jsonl"} else WITHHELD + "\n").encode()

    if path.suffix in _APPENDED:  # in place: a writer may hold the file open to append to it
        # No logging while the lock is held: the run log's handler takes it too.
        with append_lock, path.open("r+b") as fh:
            data = fh.read()
            new = cleaned(data)
            if new != data:
                fh.seek(0)
                fh.write(new)
                fh.truncate()
        return
    data = path.read_bytes()
    new = cleaned(data)
    if new != data:  # written whole each time: swapped in, so a reader never sees half of it
        _write_file(path, new)


def _records(run_dir: Path) -> list[Path]:
    """The files Operon wrote for a run: those at the top of its folder and in its step folders. Never the person's
    task files (``files/``) or anything else kept there."""
    found = [p for p in run_dir.iterdir() if p.name not in _NOT_SCRUBBED]
    for folder in run_dir.iterdir():
        if _STEP_DIR.fullmatch(folder.name) and folder.is_dir() and not folder.is_symlink():
            found.extend(folder.rglob("*"))
    return [p for p in found if p.suffix in _REWRITTEN]


def scrub_typed_secrets(run_dir: Path | None, extra: tuple[Path, ...] = (), *, ended: bool) -> None:
    """Rewrite Operon's text records in ``run_dir``, and ``extra``, with what was typed into password and card fields
    masked (KAN-553): a prompt, an answer or a log line is often written before the field is known. ``ended``: the run
    cannot be resumed, so state.json keeps nothing raw."""
    needles = typed_needles()
    if not needles and not needles.short:
        return
    for path in [*(_records(run_dir) if run_dir is not None else []), *extra]:
        try:
            with rewrite_lock(path):  # a lesson's score must not change between the read and the write (KAN-572)
                if path.is_file() and not path.is_symlink():
                    _scrub_file(path, needles, keep_resume=not ended)
        except Exception as exc:  # one file must not stop the rest
            logger.warning("could not mask a saved file: %s (%s)", path.name, type(exc).__name__)
