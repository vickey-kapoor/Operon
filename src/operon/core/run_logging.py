"""Per-run log context and the per-run log file (KAN-257).

Every log line made while a run is being served carries the run id and, inside a step,
the step number. The run is named by context variables set around the run's work (a
step, the auto-run loop), so two runs stepping at the same time never mix: each asyncio
task has its own copy. A file handler on the ``operon`` loggers also appends each such
line to ``<run folder>/operon.log``, so a run's log travels with its other files and is
removed with them by the retention sweep.

Nothing here is process state of a run: the variables hold only what the current task is
working on, and are reset when its scope ends.
"""

from __future__ import annotations

import io
import logging
import os
import threading
from collections.abc import Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, TextIO

from operon.core.paths import (
    RUN_ID_RE,  # the one run id rule, shared with the API and the stores
)

LOG_FILE_NAME = "operon.log"
TRACE_LOGGER_NAME = "operon.trace"
_WITHHELD_LINE = "[log line withheld: the secret vault could not be read]"
# Held by every direct append to a run's files, and by the rewrite that masks typed values in them (KAN-553), so no
# line lands between its read and its truncate.
append_lock = threading.RLock()

_run_id: ContextVar[str | None] = ContextVar("operon_log_run_id", default=None)
_run_dir: ContextVar[Path | None] = ContextVar("operon_log_run_dir", default=None)
_step: ContextVar[int | None] = ContextVar("operon_log_step", default=None)

_FILE_FORMAT = "%(asctime)s %(levelname)s %(name)s [run=%(run_id)s step=%(step)s] %(message)s"


def current_run_id() -> str | None:
    return _run_id.get()


def current_run_dir() -> Path | None:
    return _run_dir.get()


def current_step() -> int | None:
    return _step.get()


@contextmanager
def run_log_scope(run_id: str, run_dir: str | Path | None = None) -> Iterator[None]:
    """Tag every log line made inside this block (in this task) with ``run_id``.

    ``run_dir`` is the run's folder, where ``operon.log`` is appended; None keeps the
    console tag only. The step number starts empty: see :func:`set_log_step`."""
    ensure_installed()
    id_token = _run_id.set(run_id)
    dir_token = _run_dir.set(Path(run_dir) if isinstance(run_dir, (str, Path)) else None)
    step_token = _step.set(None)
    try:
        yield
    finally:
        _step.reset(step_token)
        _run_dir.reset(dir_token)
        _run_id.reset(id_token)


def run_dir_in(root: object, run_id: str) -> Path | None:
    """``root/run_id`` when that folder exists, else None (never creates it).

    A run id that is not one plain name (a separator, ``..``, an absolute path, a drive) gets
    None, and so does a folder whose resolved parent is not the resolved root: the id can come
    from a URL, and a log line must never be appended outside the runs folder."""
    if not isinstance(root, (str, Path)) or not isinstance(run_id, str) or RUN_ID_RE.fullmatch(run_id) is None:
        return None
    base = os.path.realpath(root)
    # Normalise the joined path and check it stays inside the root before anything touches the
    # file system with it (the pattern CodeQL recognises as safe for a path built from a request).
    candidate = os.path.normpath(os.path.join(base, run_id))
    if os.path.dirname(candidate) != base or not candidate.startswith(base + os.sep):
        return None
    folder = Path(candidate)
    if not folder.is_dir() or folder.resolve().parent != Path(base):
        return None  # e.g. a symlinked run folder that points outside the root
    return folder


def run_scope_for_store(run_store: object, run_id: str) -> AbstractContextManager[None]:
    """:func:`run_log_scope` for code that holds a run store, not a loop (routes, callbacks).

    Lets a line that explains a run (a crash, a stop) land in that run's ``operon.log``."""
    return run_log_scope(run_id, run_dir_in(getattr(run_store, "root_dir", None), run_id))


def set_log_step(step_index: int | None) -> None:
    """Name the step being run; it lasts until the enclosing :func:`run_log_scope` ends."""
    _step.set(step_index)


def _tag(run_id: str | None, step: int | None) -> str:
    if run_id is None:
        return ""
    return f"[run={run_id[:8]}" + (f" step={step}" if step is not None else "") + "] "


def _install_record_factory() -> None:
    previous = logging.getLogRecordFactory()
    if getattr(previous, "_operon_run_context", False):
        return

    def factory(*args: Any, **kwargs: Any) -> logging.LogRecord:
        record = previous(*args, **kwargs)
        run_id, step = _run_id.get(), _step.get()
        record.run_id = run_id or "-"
        record.step = step if step is not None else "-"
        record.run_tag = _tag(run_id, step)
        record.run_log_dir = _run_dir.get()
        return record

    factory.__dict__["_operon_run_context"] = True  # marks the wrapper so it is installed once
    logging.setLogRecordFactory(factory)


class RunLogFileHandler(logging.Handler):
    """Appends a record to its run's ``operon.log``; records of no run are ignored."""

    def __init__(self) -> None:
        super().__init__()
        self.setFormatter(logging.Formatter(_FILE_FORMAT))

    def emit(self, record: logging.LogRecord) -> None:
        run_dir = getattr(record, "run_log_dir", None)
        if run_dir is None or not Path(run_dir).is_dir():  # never re-create a removed run folder
            return
        try:
            text = _redact_secrets(self.format(record))
            with append_lock, (Path(run_dir) / LOG_FILE_NAME).open("a", encoding="utf-8") as fh:
                fh.write(text + "\n")
        except Exception:  # a log line must never break the run
            return


def _redact_secrets(text: str) -> str:
    """Mask stored secret values (KAN-103) and common key shapes in a line, as a last line of defence.

    Whether or not ``OPERON_SECRETS`` is on: a value may have been stored earlier."""
    from operon.core import secret_text

    try:
        return secret_text.default_masker().mask(text)
    except Exception:  # if the vault cannot be read, write nothing it could leak
        return _WITHHELD_LINE


class _MaskedFormatter(logging.Formatter):
    """The handler's own formatter, with the whole line it makes (traceback included) masked (KAN-626)."""

    def __init__(self, inner: logging.Formatter | None) -> None:
        self._inner = inner or logging.Formatter()
        super().__init__(fmt=getattr(self._inner, "_fmt", None), validate=False)  # so the handler still says which format it has

    def format(self, record: logging.LogRecord) -> str:
        return _redact_secrets(self._inner.format(record))


def mask_console_handlers() -> None:
    """Give every console handler there is now (the root's, uvicorn's, a logger's own) the run files' masking.

    A console handler is a plain ``logging.StreamHandler``: a file, a test's capture or a library's own handler
    class is left alone. A handler added later needs another call. Safe to call again."""
    loggers = [logging.getLogger(), *logging.Logger.manager.loggerDict.values()]
    for logger in loggers:
        for handler in logger.handlers if isinstance(logger, logging.Logger) else ():
            if type(handler) is logging.StreamHandler and not isinstance(handler.formatter, _MaskedFormatter):
                handler.setFormatter(_MaskedFormatter(handler.formatter))


def _ends_inside(block: str, needles: Iterable[str]) -> bool:
    """Whether ``block`` ends with the first lines, not all blank, of a value that goes on after them."""
    return any(
        block.endswith(needle[: at + 1]) and not needle[:at].isspace()
        for needle in needles
        for at, char in enumerate(needle[:-1])
        if char == "\n" and at
    )


class MaskedLogStream(io.TextIOBase):
    """A log file that may stand in for stdout and stderr: nothing reaches it unmasked (KAN-441).

    Each thread's text is held until a write ends a line, so a secret split over several writes or lines of one
    ``print`` is masked whole. A finished line that may be the start of a stored value of several lines waits for the
    next write too, since a value can arrive one line per write. What still waits is written only by ``close``. No
    ``fileno``, so nothing writes around the mask."""

    encoding: str = "utf-8"  # the file's own, set below; TextIOBase's is read-only

    def __init__(self, file: TextIO) -> None:
        super().__init__()
        self._file = file
        self.encoding = file.encoding
        self._local = threading.local()

    def writable(self) -> bool:
        return True

    def write(self, text: str) -> int:
        buffered = getattr(self._local, "text", "") + text
        if text.endswith("\n"):
            self._local.text = ""
            self._write_masked(buffered, more=True)
        else:
            self._local.text = buffered
        return len(text)

    def _write_masked(self, block: str, more: bool = False) -> None:
        """Write ``block`` masked; with ``more`` text to come, hold it while it ends inside a stored value."""
        from operon.core import secret_text

        try:
            needles = secret_text.default_masker().needles()  # read once for both checks
            if more and _ends_inside(block, needles):
                self._local.text = block + self._local.text
                return
            masked = secret_text.clean_text(block, needles)
        except Exception:  # if the vault cannot be read, write nothing it could leak
            masked = _WITHHELD_LINE
        self._file.write(masked if masked.endswith("\n") else masked + "\n")

    def flush(self) -> None:
        if not self._file.closed:
            self._file.flush()

    def close(self) -> None:
        if self.closed:
            return
        try:
            tail = getattr(self._local, "text", "")
            if tail:
                self._local.text = ""
                self._write_masked(tail)
            super().close()
        finally:
            self._file.close()


class _TraceConsoleHandler(logging.Handler):
    """Prints a trace line to stdout, as the loop's ``print`` did (cyan, ASCII on a narrow console)."""

    def emit(self, record: logging.LogRecord) -> None:
        # The record factory's tag ("[run=abcdef12 step=3] ", empty outside a run) leads the line.
        msg = _redact_secrets(f"{getattr(record, 'run_tag', '')}{record.getMessage()}")
        try:
            print(f"\033[36m{msg}\033[0m", flush=True)
        except UnicodeEncodeError:
            print(msg.encode("ascii", "replace").decode("ascii"), flush=True)
        except Exception:
            return


def trace_logger() -> logging.Logger:
    """The loop's trace logger (OPERON_TRACE): console plus the run file, not the root handlers."""
    ensure_installed()
    return logging.getLogger(TRACE_LOGGER_NAME)


CONSOLE_FORMAT = "%(levelname)s:%(name)s:%(run_tag)s%(message)s"


def ensure_console_tag() -> None:
    """Make console lines carry the run tag however the app was started.

    ``operon serve`` sets the tagged format itself. Under plain ``uvicorn operon.api.server:app``
    the root logger has no handler, so operon lines went to Python's untagged last-resort
    printer: give the root one tagged handler then. A root that already has handlers (serve,
    uvicorn's own) gets no new one. Every console handler then masks secrets (KAN-626).
    Safe to call again: it adds one handler."""
    ensure_installed()
    root = logging.getLogger()
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setLevel(logging.WARNING)  # what the last-resort printer showed; ``operon serve`` sets its own level
        handler.setFormatter(logging.Formatter(CONSOLE_FORMAT))
        root.addHandler(handler)
    mask_console_handlers()


def ensure_installed() -> None:
    """Install the record factory and the run file handler once per process."""
    _install_record_factory()
    trace = logging.getLogger(TRACE_LOGGER_NAME)
    for name in ("operon", TRACE_LOGGER_NAME):
        target = logging.getLogger(name)
        if not any(isinstance(h, RunLogFileHandler) for h in target.handlers):
            target.addHandler(RunLogFileHandler())
    if not any(isinstance(h, _TraceConsoleHandler) for h in trace.handlers):
        trace.addHandler(_TraceConsoleHandler())
    trace.propagate = False  # its own console handler prints it; root handlers must not repeat it
    trace.setLevel(logging.INFO)


__all__ = [
    "LOG_FILE_NAME",
    "CONSOLE_FORMAT",
    "MaskedLogStream",
    "RunLogFileHandler",
    "current_run_dir",
    "current_run_id",
    "current_step",
    "ensure_console_tag",
    "ensure_installed",
    "mask_console_handlers",
    "run_dir_in",
    "run_log_scope",
    "run_scope_for_store",
    "set_log_step",
    "trace_logger",
]
