"""Scheduled tasks (KAN-556): "do this later" or "every Monday at 8", kept in one small file.

Times are this computer's wall-clock time, so a weekly 8:00 stays 8:00 across a daylight-saving change.
Every read and write holds a cross-process lock, so ``operon serve`` and ``operon app`` on one computer
cannot both start the same occurrence. A file that cannot be read is left as it is, and nothing runs.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
import time
import uuid
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path

from pydantic import Field, field_validator

from operon.core.file_lock import FileLock
from operon.core.paths import runtime_dir
from operon.core.secret_text import default_masker
from operon.core.vault import SecretError, mask_outside_placeholders
from operon.models.common import MAX_INTENT_CHARS, MAX_MODEL_CHARS, StrictModel

MAX_SCHEDULES = 50
_TIME_FORMAT = "%Y-%m-%dT%H:%M"
_LOCK_WAIT_S = 10.0
HOLDS_SECRET = (
    "The task or start page seems to hold a password or key. Save it with `operon secrets` and write "
    "{{secret:NAME}} in its place."
)


class ScheduleError(ValueError):
    """A schedule that cannot be saved as asked."""


class ScheduleFileError(RuntimeError):
    """The schedules file cannot be read or written. It is never overwritten when it cannot be read."""


def default_path() -> Path:
    return runtime_dir() / "schedules.json"


def holds_stored_value(text: str | None) -> bool:
    """Whether ``text`` holds something the masker would hide, so it must not be written to disk.
    ``{{secret:NAME}}`` placeholders are fine. Unreadable stored secrets count as yes."""
    if not text:
        return False
    try:
        return mask_outside_placeholders(text, default_masker().mask) != text
    except (SecretError, OSError):
        return True


def _wall(text: str) -> datetime:
    return datetime.strptime(text, _TIME_FORMAT)


def instant(wall: str, tz: tzinfo | None = None) -> datetime:
    """The moment (UTC) the local wall-clock time ``wall`` means; ``tz`` None is this computer's zone."""
    naive = _wall(wall)
    aware = naive.astimezone() if tz is None else naive.replace(tzinfo=tz)
    return aware.astimezone(timezone.utc)


def parse_at(text: str, tz: tzinfo | None = None) -> str:
    """``text`` (ISO date and time, with or without an offset) as the local wall-clock form."""
    text = text.strip()
    try:
        parsed = datetime.fromisoformat(text)
        if len(text) < 16 or not 2000 <= parsed.year <= 2999:
            raise ValueError
        if parsed.tzinfo is not None:
            parsed = parsed.astimezone(tz)
    except (ValueError, OverflowError, OSError):
        raise ScheduleError('Give the date and time like "2027-01-04 08:00".') from None
    return parsed.strftime(_TIME_FORMAT)


def _passed(wall: str, now: datetime, tz: tzinfo | None) -> bool:
    return instant(wall, tz) + timedelta(minutes=1) <= now


def _next_week(wall: str) -> str:
    return (_wall(wall) + timedelta(days=7)).strftime(_TIME_FORMAT)


class Schedule(StrictModel):
    id: str = Field(pattern=r"^[0-9a-f]{32}$")
    intent: str = Field(min_length=1, max_length=MAX_INTENT_CHARS)
    environment: str = Field(default="browser", pattern=r"^(browser|desktop)$")
    start_url: str | None = None
    permission_mode: str | None = Field(default=None, pattern=r"^(ask|risky|auto)$")
    max_steps: int = Field(default=25, ge=1, le=200)
    max_cost_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)  # None = the setting
    repeat: str = Field(default="once", pattern=r"^(once|weekly)$")
    model: str | None = Field(default=None, min_length=1, max_length=MAX_MODEL_CHARS)  # None = the default then
    abilities: dict[str, bool] | None = None  # KAN-639: what the task switched itself; the rest follow the server
    # KAN-639: the same; missing from an entry that holds every value instead (abilities.own_choice).
    abilities_changed: dict[str, bool] | None = None
    at: str
    next_at: str | None  # None: a once-only task that is done
    last_status: str | None = Field(default=None, pattern=r"^(started|missed|failed)$")
    last_error: str | None = None
    last_run_id: str | None = None
    last_at: str | None = None

    @field_validator("at", "next_at")
    @classmethod
    def _wall_form(cls, value: str | None) -> str | None:
        if value is not None:
            _wall(value)
        return value


class ScheduleStore:
    def __init__(self, path: Path | None = None, *, tz: tzinfo | None = None) -> None:
        self.path = path if path is not None else default_path()
        self.tz = tz

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        lock = FileLock(self.path.with_name(self.path.name + ".lock"))
        try:
            deadline = time.monotonic() + _LOCK_WAIT_S
            while not lock.try_acquire():
                if time.monotonic() >= deadline:
                    raise ScheduleFileError("The schedules file is in use by another Operon.")
                time.sleep(0.02)
        except OSError as exc:
            raise ScheduleFileError(f"The schedules file cannot be locked ({type(exc).__name__}).") from exc
        try:
            yield
        finally:
            lock.release()

    def _load(self) -> list[Schedule]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return [Schedule.model_validate(row) for row in raw["schedules"]]
        except FileNotFoundError:
            return []
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ScheduleFileError(
                f"The schedules file {self.path} cannot be read; it is left as it is and nothing is run "
                f"({type(exc).__name__}). Fix or move it."
            ) from exc

    def _save(self, entries: list[Schedule]) -> None:
        text = json.dumps({"schedules": [entry.model_dump() for entry in entries]}, indent=2)
        try:
            fd, temp = tempfile.mkstemp(dir=self.path.parent, prefix=".schedules-", suffix=".tmp")  # mode 0600
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(text)
                os.replace(temp, self.path)
            finally:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(temp)
        except OSError as exc:
            raise ScheduleFileError(f"The schedules file cannot be written ({type(exc).__name__}).") from exc

    def list(self) -> list[Schedule]:
        with self._locked():
            return self._load()

    def add(
        self,
        *,
        intent: str,
        at: str,
        now: datetime,
        repeat: str = "once",
        environment: str = "browser",
        start_url: str | None = None,
        permission_mode: str | None = None,
        max_steps: int = 25,
        max_cost_usd: float | None = None,
        model: str | None = None,
        abilities: dict[str, bool] | None = None,
    ) -> Schedule:
        intent = intent.strip()
        if not intent:
            raise ScheduleError("Type a task first.")
        if holds_stored_value(intent) or holds_stored_value(start_url):
            raise ScheduleError(HOLDS_SECRET)
        wall = parse_at(at, self.tz)
        next_at = wall
        if repeat == "weekly":
            while _passed(next_at, now, self.tz):
                next_at = _next_week(next_at)
        elif _passed(wall, now, self.tz):
            raise ScheduleError("That time has already passed.")
        entry = Schedule(
            id=uuid.uuid4().hex, intent=intent, environment=environment, start_url=start_url,
            permission_mode=permission_mode, max_steps=max_steps, max_cost_usd=max_cost_usd,
            repeat=repeat, at=wall, next_at=next_at, model=model, abilities=abilities or None,
            abilities_changed=abilities or None,
        )
        with self._locked():
            entries = self._load()
            # Finished one-off tasks make room, oldest first.
            done = sorted((old for old in entries if old.next_at is None), key=lambda old: old.last_at or "")
            for old in done[: max(0, len(entries) - MAX_SCHEDULES + 1)]:
                entries.remove(old)
            if len(entries) >= MAX_SCHEDULES:
                raise ScheduleError(f"There can be at most {MAX_SCHEDULES} scheduled tasks. Remove one first.")
            self._save([*entries, entry])
        return entry

    def remove(self, schedule_id: str) -> bool:
        with self._locked():
            entries = self._load()
            kept = [entry for entry in entries if entry.id != schedule_id]
            if len(kept) == len(entries):
                return False
            self._save(kept)
        return True

    def claim(
        self, schedule_id: str, due: str, now: datetime, *, status: str | None = None, error: str | None = None,
        keep_since: datetime | None = None,
    ) -> Schedule | None:
        """Take the occurrence ``due``: move on to the next one (or mark a once-only task done) and save,
        before anything starts, so it can never run twice. None when someone else already took it.
        ``keep_since`` is for skipping a stale occurrence: a later weekly one from that moment on stays due."""
        with self._locked():
            entries = self._load()
            for entry in entries:
                if entry.id != schedule_id or entry.next_at != due:
                    continue
                if entry.repeat == "weekly":
                    following = _next_week(due)
                    # One "missed", never a backlog.
                    while (
                        instant(following, self.tz) <= now if keep_since is None
                        else instant(following, self.tz) < keep_since
                    ):
                        following = _next_week(following)
                    entry.next_at = following
                else:
                    entry.next_at = None
                entry.last_status, entry.last_error, entry.last_run_id = status, error, None
                entry.last_at = now.astimezone(self.tz).strftime(_TIME_FORMAT)
                self._save(entries)
                return entry
        return None

    def release(self, before: Schedule, claimed: Schedule) -> None:
        """Give a claimed occurrence back (nothing was started), to be tried again."""
        with self._locked():
            entries = self._load()
            for index, entry in enumerate(entries):
                if entry == claimed:
                    entries[index] = before
                    self._save(entries)

    def record(self, schedule_id: str, status: str, *, error: str | None = None, run_id: str | None = None) -> None:
        """Note how the last start went. ``error`` must already be masked."""
        with self._locked():
            entries = self._load()
            for entry in entries:
                if entry.id == schedule_id:
                    entry.last_status, entry.last_error, entry.last_run_id = status, error, run_id
                    self._save(entries)
