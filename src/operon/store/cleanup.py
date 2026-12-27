"""Delete old run artifact directories (default: keep the last 7 days).

Usage:
    python -m operon.store.cleanup            # dry-run: show what would be deleted
    python -m operon.store.cleanup --delete   # actually delete (keeps last 7 days)
    python -m operon.store.cleanup --days 3   # keep runs from the last 3 days
    python -m operon.store.cleanup --days 0   # keep ONLY today's runs
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
from datetime import date, timedelta
from pathlib import Path
from uuid import UUID

from operon.core.paths import browser_artifacts_dir, desktop_artifacts_dir, runs_dir
from operon.core.settings import Settings, get_settings
from operon.models.common import RunStatus
from operon.store import owner
from operon.store.private_screens import (
    FRAME_NAME,
    IMAGE_SUFFIXES,
    MEDIA_SUFFIXES,
    delete_private_screens,
    is_link,
    own_files,
    run_files,
)

logger = logging.getLogger(__name__)

ENDED_STATUSES = frozenset({RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELLED})

def _is_run_id(name: str) -> bool:
    try:
        return str(UUID(name)) == name
    except ValueError:
        return False


def _saved_state(run_dir: Path) -> dict:
    try:
        state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def _is_live(run_dir: Path) -> bool:
    """A run that has not ended and whose owner process is running."""
    claim = owner.read(run_dir)
    return claim is not None and owner.owner_alive(claim) and _saved_state(run_dir).get("status") not in ENDED_STATUSES


def _can_delete_private(run_dir: Path, *, startup: bool, ended_runs_only: bool) -> bool:
    """Whether the run has ended, or died in a way nothing resumes. A paused or interrupted run can be resumed,
    and with OPERON_CHECKPOINTS on a crashed one is flagged interrupted, before or after this looks."""
    status = _saved_state(run_dir).get("status")
    if status in ENDED_STATUSES:
        return True
    if ended_runs_only or get_settings().checkpoints or status not in {RunStatus.PENDING, RunStatus.RUNNING}:
        return False
    claim = owner.read(run_dir)
    if claim is not None:
        return not owner.owner_alive(claim)
    # No owner file: at startup, a step left unfinished since before today is a crash.
    return startup and _older(run_dir / "state.json", 0)


def _older(path: Path, keep_days: int) -> bool:
    return date.fromtimestamp(path.stat().st_mtime) < date.today() - timedelta(days=keep_days)


def _remove_old(paths: list[Path], keep_days: int) -> int:
    removed = 0
    for path in paths:
        try:
            if _older(path, keep_days):
                path.unlink()
                removed += 1
        except OSError as exc:
            logger.warning("could not remove an old screenshot or recording: %s", exc)
    return removed


def cleanup_screenshots(
    run_root: Path,
    browser_root: Path,
    desktop_root: Path,
    keep_days: int,
    *,
    startup: bool = True,
    ended_runs_only: bool = False,
) -> int:
    """Delete the private screens of ended runs and of dead ones nothing resumes, and, unless ``keep_days`` is negative, every screenshot
    and recording older than that (KAN-552). Text logs stay. Returns how many files went.

    ``ended_runs_only`` deletes private screens only of runs that ended: nothing is guessed about a crash."""
    media = IMAGE_SUFFIXES | MEDIA_SUFFIXES
    removed = 0
    live: set[str] = set()
    for run_dir in sorted(run_root.iterdir()) if run_root.is_dir() else []:
        if not _is_run_id(run_dir.name) or is_link(run_dir) or not (run_dir / "state.json").is_file():
            continue
        try:
            if _is_live(run_dir):
                live.add(run_dir.name)
                continue
            if _can_delete_private(run_dir, startup=startup, ended_runs_only=ended_runs_only):
                removed += delete_private_screens(run_dir, browser_root, desktop_root)
        except Exception as exc:  # one broken run must not stop the sweep
            logger.warning("could not remove the private screens of run %s: %s", run_dir.name[:8], exc)
        if keep_days >= 0:
            removed += _remove_old([p for p in run_files(run_dir) if p.suffix.lower() in media], keep_days)
    if keep_days < 0:
        return removed
    for root in (desktop_root, browser_root):
        real = Path(os.path.realpath(root))  # the root itself may be a link; nothing under it is followed
        frames = [p for p in own_files(real) if FRAME_NAME.fullmatch(p.name)] if real.is_dir() else []
        removed += _remove_old(frames, keep_days)
    for folder in browser_root.iterdir() if browser_root.is_dir() else []:
        if not _is_run_id(folder.name) or folder.name in live or is_link(folder):
            continue
        videos = folder / "session_video"
        removed += _remove_old([p for p in own_files(videos) if p.suffix.lower() in MEDIA_SUFFIXES], keep_days)
    return removed


def retention_sweep(settings: Settings, *, ended_only: bool = False, keep_run_folders: bool = False) -> None:
    """The server's whole cleanup, at startup and once a day. Never raises.

    ``ended_only`` (the daily one) leaves every unfinished run's folder: the server may still hold it.
    ``keep_run_folders`` (``operon run``) removes no run folder, only expired screenshots and recordings and the
    private screens of ended runs: another process may be driving a run, and a follow-up or resume needs its folder."""
    days = settings.runs_retain_days
    if days >= 0:
        try:
            removed = cleanup_browser_recordings(browser_artifacts_dir(), runs_dir(), days)
            if removed:
                logger.info("retention_sweep: removed %d old browser recording(s)", removed)
        except OSError as exc:
            logger.warning("browser recording retention sweep skipped: %s", exc)
    if days >= 0 and not keep_run_folders:
        try:
            deleted, freed = cleanup_old_runs(root_dir=runs_dir(), keep_days=days, delete=True, ended_only=ended_only)
            if deleted:
                logger.info(
                    "retention_sweep: removed %d old run dir(s) (%.1f MB) older than %d days",
                    len(deleted), freed / (1024 * 1024), days,
                )
        except Exception as exc:
            # Cleanup failure must never block server startup.
            logger.warning("retention_sweep skipped: %s", exc)
    try:
        removed = cleanup_screenshots(
            runs_dir(), browser_artifacts_dir(), desktop_artifacts_dir(), settings.screenshots_retain_days,
            startup=not (ended_only or keep_run_folders), ended_runs_only=keep_run_folders,
        )
        if removed:
            logger.info("retention_sweep: removed %d screenshot(s) and recording(s)", removed)
    except Exception as exc:
        logger.warning("screenshot retention sweep skipped: %s", exc)


def cleanup_browser_recordings(root: Path, run_root: Path, keep_days: int) -> int:
    """Remove expired browser video files from recognized run folders."""
    if keep_days < 0 or not root.is_dir():
        return 0
    cutoff = date.today() - timedelta(days=keep_days)
    removed = 0
    for run in root.iterdir():
        try:
            if str(UUID(run.name)) != run.name:
                continue
        except ValueError:
            continue
        videos = run / "session_video"
        if any(p.is_symlink() or p.is_junction() for p in (run, videos)) or not videos.is_dir():
            continue
        state_dir = run_root / run.name
        claim = owner.read(state_dir)
        state = state_dir / "state.json"
        if (claim is not None and owner.owner_alive(claim)) or (
            state.is_file() and date.fromtimestamp(state.stat().st_mtime) >= cutoff
        ):
            continue
        for video in videos.iterdir():
            if video.suffix.lower() not in {".webm", ".mp4"} or video.is_symlink() or not video.is_file():
                continue
            if date.fromtimestamp(video.stat().st_mtime) < cutoff:
                video.unlink(missing_ok=True)
                removed += 1
    return removed


def cleanup_old_runs(
    root_dir: str | Path | None = None,
    keep_days: int = 0,
    delete: bool = False,
    *,
    ended_only: bool = False,
) -> tuple[list[Path], int]:
    """Return (dirs_to_delete, bytes_freed) and optionally remove them.

    Args:
        root_dir: Path to the runs directory.
        keep_days: Keep runs modified within this many days (0 = today only).
        delete: If False, dry-run only.
        ended_only: Also keep every run that has not ended.
    """
    root = Path(root_dir) if root_dir is not None else runs_dir()
    if not root.exists():
        return [], 0

    cutoff = date.today() - timedelta(days=keep_days)
    to_delete: list[Path] = []

    for run_dir in sorted(root.iterdir()):
        if not run_dir.is_dir():
            continue
        # Only run directories (they all have a state.json): never memory/ or any
        # other store kept beside the runs.
        state_json = run_dir / "state.json"
        if not state_json.exists():
            continue
        if ended_only and _saved_state(run_dir).get("status") not in ENDED_STATUSES:
            continue
        run_date = date.fromtimestamp(state_json.stat().st_mtime)
        if run_date < cutoff:
            to_delete.append(run_dir)

    total_bytes = 0
    for path in to_delete:
        total_bytes += sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        if delete:
            shutil.rmtree(path)

    return to_delete, total_bytes


def _fmt_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean up old run artifact directories.")
    parser.add_argument(
        "--delete",
        action="store_true",
        help="Actually delete (default is dry-run).",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=7,
        metavar="N",
        help="Keep runs from the last N days inclusive (default: 7). Use --days 0 to delete all but today's runs.",
    )
    parser.add_argument(
        "--runs-dir",
        default=None,
        metavar="PATH",
        help="Root runs directory (default: the one Operon writes to, see operon.core.paths.runs_dir).",
    )
    args = parser.parse_args()

    dirs, freed = cleanup_old_runs(
        root_dir=args.runs_dir or runs_dir(),
        keep_days=args.days,
        delete=args.delete,
    )

    if not dirs:
        print("Nothing to clean up.")
        return

    action = "Deleted" if args.delete else "Would delete"
    print(f"{action} {len(dirs)} run director{'y' if len(dirs) == 1 else 'ies'} ({_fmt_bytes(freed)})")
    if not args.delete:
        print("Run with --delete to remove them.")


if __name__ == "__main__":
    main()
