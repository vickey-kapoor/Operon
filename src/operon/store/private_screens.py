"""Which screenshots of a run show something private, and deleting them (KAN-103, KAN-552).

A step is private when its action typed a ``{{secret:NAME}}`` placeholder (the run log, or the
decision a crashed step saved) or when it left the ``private_screen`` marker: it typed into a
password or payment card field, or typed a card number. The export hides those images; when the run
has ended they are deleted, with the run's recordings.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator
from pathlib import Path

from operon.core import vault
from operon.core.secret_text import PRIVATE_MARKER, STEP_FRAMES, WITHHELD

IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"})
MEDIA_SUFFIXES = frozenset({".webm", ".mp4", ".mkv", ".mov", ".avi", ".wav", ".mp3", ".m4a"})
_STEP_DIR = re.compile(r"step_(\d+)")
# The screenshots Operon writes into its artifact folders. Nothing else there is Operon's to delete.
FRAME_NAME = re.compile(r"(?:desktop|region|browser|remote|osworld|osworld_after)_[0-9a-f]{8}\.png")
# Where a step's decided action is saved before it runs: the Gemini and Claude backends, then the model adapter and
# OpenAI backends. No backend writes the last name today; runs saved by older versions hold it.
_DECISION_FILES = ("computer_use_parsed.json", "model_parsed.json", "policy_decision.json")


def log_rows(run_dir: Path) -> list[dict]:
    log = run_dir / "run.jsonl"
    if not log.is_file():
        return []
    rows: list[dict] = []
    # not splitlines(): it also breaks a row at characters such as U+2028, which JSON keeps as they are
    for line in log.read_text(encoding="utf-8", errors="replace").split("\n"):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and isinstance(row.get("step_index"), int):
            rows.append(row)
    return rows


def step_folders(run_dir: Path) -> set[int]:
    return {int(m.group(1)) for p in run_dir.iterdir() if p.is_dir() and (m := _STEP_DIR.fullmatch(p.name))}


def secret_step_indexes(run_dir: Path) -> set[int]:
    """Indexes of steps whose action (or an earlier attempt of it) typed a secret placeholder, and of steps
    marked as private."""
    found: set[int] = set()
    if run_dir.is_dir():
        found = {number for number in step_folders(run_dir) if (run_dir / f"step_{number}" / PRIVATE_MARKER).exists()}
    for row in log_rows(run_dir):
        actions = [(row.get("policy_decision") or {}).get("action"), (row.get("executed_action") or {}).get("action")]
        actions += [(attempt or {}).get("action") for attempt in row.get("earlier_attempts") or [] if isinstance(attempt, dict)]
        if any(vault.action_uses_secret(action) for action in actions):
            found.add(row["step_index"])
    return found


def saved_decision_typed_secret(step_dir: Path, *, proven: bool = False) -> bool:
    """True when the step's saved decision types a ``{{secret:NAME}}`` placeholder, or when that cannot be ruled
    out: the file was withheld, or it holds a placeholder and its action cannot be read. A placeholder that is only
    in the model's words (its reason, its goal) does not count, since logged steps are read here too.

    ``proven`` asks for positive evidence, a readable action that types a placeholder: enough to hide is not
    enough to delete."""
    for name in _DECISION_FILES:
        try:
            text = (step_dir / name).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if not (vault.has_placeholder(text) or WITHHELD in text):
            continue
        try:
            saved = json.loads(text)
        except ValueError:
            saved = None
        if saved == {"withheld": WITHHELD}:
            if proven:
                continue
            return True
        if not vault.has_placeholder(text):
            continue
        decision = saved.get("decision", saved) if isinstance(saved, dict) else None
        action = decision.get("action") if isinstance(decision, dict) else None
        if isinstance(action, dict):
            if vault.action_uses_secret(action):
                return True
        elif not proven:
            return True
    return False


def screenshot_is_secret(step_index: int, is_before: bool, secret_steps: set[int]) -> bool:
    """True when an image of ``step_index`` may show a typed secret: any image of a secret step,
    and, in the step right after it, any image not proven to be an after-screen (the screen the
    typing left behind). ``is_before`` means "not an after-screen": ``before.png`` and every
    derivative of it, such as ``zoom_crop.png``, so a new derivative fails closed."""
    return step_index in secret_steps or (is_before and step_index - 1 in secret_steps)


def step_of(relative: Path) -> tuple[int, bool] | None:
    """(step index, is it NOT a proven after-screen) for a file directly inside ``step_N``.

    Only ``after.png`` is proven to be taken after the step's action. ``before.png`` and anything
    cut from it (``zoom_crop.png``) show the previous step's screen."""
    if len(relative.parts) < 2:
        return None
    match = _STEP_DIR.fullmatch(relative.parts[0])
    if match is None:
        return None
    # exactly step_N/after.png is proven; an after.jpg, or an after.png in a subfolder, is not
    return int(match.group(1)), not (len(relative.parts) == 2 and relative.name == "after.png")


def is_link(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def own_files(folder: Path) -> Iterator[Path]:
    """Every file under ``folder`` that a cleanup may delete: nothing through a symlink or junction, and
    nothing in ``files/``, which holds what the person gave the task."""
    from operon.agent.task_files import FILES_DIR

    if is_link(folder):
        return
    for base, dirs, names in os.walk(folder):
        here = Path(base)
        dirs[:] = [d for d in dirs if not is_link(here / d) and not (here == folder and d.casefold() == FILES_DIR)]
        yield from (here / name for name in names if not is_link(here / name))


def run_files(run_dir: Path) -> Iterator[Path]:
    """The files of a run that Operon may have written: its top level and its ``step_N`` folders. Anything else,
    such as what a shell command saved in the run folder, is not Operon's to delete."""
    for path in own_files(run_dir):
        parts = path.relative_to(run_dir).parts
        if len(parts) == 1 or _STEP_DIR.fullmatch(parts[0]):
            yield path


def _stray_frames(step_dir: Path, roots: tuple[Path, ...]) -> list[Path]:
    """The screenshots noted for a step that are still in an artifact folder. The list is read from a run file, so
    only Operon's own frame names inside ``roots`` count, and no link."""
    try:
        lines = (step_dir / STEP_FRAMES).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    allowed = [Path(os.path.realpath(root)) for root in roots]
    found: list[Path] = []
    for line in lines:
        path = Path(line)
        if FRAME_NAME.fullmatch(path.name) is None or is_link(path) or not path.is_file():
            continue
        if any(Path(os.path.realpath(path)).is_relative_to(root) for root in allowed):
            found.append(path)
    return found


def delete_private_screens(run_dir: Path, browser_root: Path, desktop_root: Path) -> int:
    """Delete an ended run's private screenshots, and its recordings when it has a private step. Returns how many
    files went. Every file is tried; the first failure is raised afterwards."""
    if is_link(run_dir) or not run_dir.is_dir():
        return 0
    private = secret_step_indexes(run_dir)
    private |= {n for n in step_folders(run_dir) if saved_decision_typed_secret(run_dir / f"step_{n}", proven=True)}
    if not private:
        return 0
    targets: list[Path] = []
    for number in private:
        targets += _stray_frames(run_dir / f"step_{number}", (browser_root, desktop_root))
    for path in run_files(run_dir):
        suffix = path.suffix.lower()
        step = step_of(path.relative_to(run_dir))
        if suffix in MEDIA_SUFFIXES or (
            suffix in IMAGE_SUFFIXES and step is not None and screenshot_is_secret(step[0], step[1], private)
        ):
            targets.append(path)
    videos = browser_root / run_dir.name
    if not is_link(videos):
        targets += [p for p in own_files(videos / "session_video") if p.suffix.lower() in MEDIA_SUFFIXES]
    removed = 0
    failed: OSError | None = None
    for path in targets:
        try:
            path.unlink(missing_ok=True)
            removed += 1
        except OSError as exc:
            failed = failed or exc
    if failed is not None:
        raise failed
    return removed
