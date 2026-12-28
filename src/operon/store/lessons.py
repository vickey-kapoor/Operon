"""Lessons from failed runs (KAN-572, ``OPERON_LESSONS``): one Markdown file each in ``<runs>/memory/lessons/``.

Every text is masked before it is written. ``agent/lessons.py`` writes a lesson when a run fails; the loop sends the
matching ones to a later run as notes. Run cleanup leaves ``memory/`` alone.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import uuid
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from operon.core.secret_text import WITHHELD, safe_end, saved_text

logger = logging.getLogger(__name__)

DESKTOP_SITE = "desktop"
UNKNOWN_SCREEN = "unknown"
MAX_LESSON_CHARS = 300
MAX_TASK_CHARS = 200
MAX_AGE_DAYS = 30
MAX_LESSONS = 100
DROP_SCORE = -2
MAX_SENT = 3
STALE_TMP = timedelta(days=1)
# The loop uses the store from worker threads: one of them at a time reads, changes and deletes the files, so two
# runs that end together cannot lose a score change. Reentrant: ``add`` and ``score`` call ``load``.
_LOCK = threading.RLock()
_ID_RE = re.compile(r"[0-9a-f]{12}")
_FIELDS = ("site", "screen", "task_type", "score", "created", "updated", "task")
# Words that say nothing about which desktop task is meant. English only, so the match is looser in other languages.
_COMMON_WORDS = frozenset(
    "the and for with from into onto then than that this these those your you our its all any new not "
    "please open click type press select enter use using make app application window file folder".split()
)


@dataclass
class Lesson:
    id: str
    site: str
    screen: str
    task_type: str
    score: int
    created: datetime
    updated: datetime
    task: str
    text: str


def rewrite_lock(path: Path) -> AbstractContextManager[object]:
    """What a rewrite of ``path`` from outside the store holds: the store's lock for a lesson file, else nothing.
    Take it before ``append_lock``, never while holding it: the store logs, and the log handler takes that one."""
    return _LOCK if path.parts[-3:-1] == ("memory", "lessons") else nullcontext()


def clean_line(text: str, limit: int) -> str | None:
    """``text`` masked, then put on one line, then cut; None when the stored secrets cannot be read. The mask comes
    first: a secret with a double space or a line break no longer matches once the whitespace is collapsed."""
    masked = saved_text(text or "")
    if masked == WITHHELD:
        return None
    masked = " ".join(masked.split())
    return masked[: safe_end(masked, limit)].strip()


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"\w{3,}", text.lower()) if w not in _COMMON_WORDS and not w.isdigit()}


def _parse(path: Path) -> Lesson:
    """The lesson in ``path``; raises ValueError (or OSError) when the file is not one."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if not _ID_RE.fullmatch(path.stem) or len(lines) < 3 or lines[0] != "---":
        raise ValueError("not a lesson file")
    end = lines.index("---", 1)
    fields = dict(line.split(": ", 1) for line in lines[1:end] if ": " in line)
    text = " ".join(" ".join(lines[end + 1 :]).split())
    if not text or any(name not in fields for name in _FIELDS):
        raise ValueError("a lesson field is missing")
    created, updated = (datetime.fromisoformat(fields[name]) for name in ("created", "updated"))
    if created.tzinfo is None or updated.tzinfo is None:
        raise ValueError("a lesson date has no time zone")
    return Lesson(
        path.stem, fields["site"], fields["screen"], fields["task_type"], int(fields["score"]), created, updated,
        fields["task"], text,
    )


class LessonStore:
    def __init__(self, root_dir: str | Path) -> None:
        self.root = Path(root_dir) / "memory" / "lessons"

    def _path(self, lesson_id: str) -> Path:
        return self.root / f"{lesson_id}.md"

    def _write(self, lesson: Lesson) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        values = {name: getattr(lesson, name) for name in _FIELDS}
        values.update(created=lesson.created.isoformat(), updated=lesson.updated.isoformat())
        front = "".join(f"{name}: {value}\n" for name, value in values.items())
        temp = self.root / f"{lesson.id}.{uuid.uuid4().hex}.tmp"
        try:
            temp.write_text(f"---\n{front}---\n{lesson.text}\n", encoding="utf-8")
            os.replace(temp, self._path(lesson.id))
        finally:
            temp.unlink(missing_ok=True)  # already gone unless the write or the swap failed

    def _drop_stale_tmp(self) -> None:
        """Delete what a process that died mid-write left. A newer one may still be in use."""
        oldest = (datetime.now(UTC) - STALE_TMP).timestamp()
        for path in self.root.glob("*.tmp"):
            try:
                if path.lstat().st_mtime < oldest:
                    path.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("old lesson temp file kept: %s (%s)", path.name, type(exc).__name__)

    def load(self) -> list[Lesson]:
        """Every readable lesson, highest score then newest; the old, the bad and those past the cap are deleted."""
        with _LOCK:
            self._drop_stale_tmp()
            found: list[Lesson] = []
            for path in self.root.glob("*.md"):
                if path.is_symlink():  # what it leads to may be a file a run can write; neither is touched
                    logger.warning("lesson file skipped: %s is a symlink", path.name)
                    continue
                try:
                    found.append(_parse(path))
                except (OSError, ValueError) as exc:
                    logger.warning("lesson file skipped: %s (%s)", path.name, type(exc).__name__)
            oldest = datetime.now(UTC) - timedelta(days=MAX_AGE_DAYS)
            found.sort(key=lambda item: item.updated, reverse=True)
            kept = [item for item in found if item.score > DROP_SCORE and item.updated >= oldest][:MAX_LESSONS]
            keep = {item.id for item in kept}
            for item in found:
                if item.id not in keep:
                    self._path(item.id).unlink(missing_ok=True)
            return sorted(kept, key=lambda item: (item.score, item.updated), reverse=True)

    def add(self, *, site: str, screen: str, task_type: str, task: str, text: str) -> str | None:
        """Save one lesson, or refresh the same one for this site and task type. None when nothing was saved."""
        lesson_text, short_task = clean_line(text, MAX_LESSON_CHARS), clean_line(task, MAX_TASK_CHARS)
        tags = [clean_line(value, MAX_TASK_CHARS) for value in (site, screen, task_type)]
        if not lesson_text or short_task is None or tags != [site, screen, task_type]:
            return None  # unreadable secrets, or a tag that holds one
        with _LOCK:
            now = datetime.now(UTC)
            same = next(
                (i for i in self.load() if (i.site, i.task_type, i.text) == (site, task_type, lesson_text)), None
            )
            lesson = Lesson(
                same.id if same else uuid.uuid4().hex[:12], site, screen or UNKNOWN_SCREEN, task_type,
                same.score if same else 0, same.created if same else now, now, short_task, lesson_text,
            )
            self._write(lesson)
            self.load()  # keeps the cap
            return lesson.id

    def match(self, *, site: str, screen: str, task_type: str, intent: str) -> list[Lesson]:
        """The lessons a run at this site, screen and task type gets: at most ``MAX_SENT``.

        Today no backend reports a page type, so every screen is "unknown" and the site and task type decide."""
        wanted = _words(intent)
        out = [
            item
            for item in self.load()
            if item.site == site
            and item.task_type == task_type
            and (item.screen == screen or UNKNOWN_SCREEN in (item.screen, screen))
            # Every desktop run has the same site, so the tasks must also share a word.
            and (site != DESKTOP_SITE or _words(item.task) & wanted)
        ]
        return out[:MAX_SENT]

    def score(self, ids: set[str], delta: int) -> None:
        with _LOCK:
            for item in self.load():
                if item.id in ids:
                    item.score += delta
                    item.updated = datetime.now(UTC)
                    self._write(item)
            self.load()  # drops a lesson that is now bad
