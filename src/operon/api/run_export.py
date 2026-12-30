"""A run download that is safe to share (KAN-103).

The raw run folder can hold secrets: a stored vault value shown on screen or echoed by an
app, a model key in a log, a ``Bearer`` header, a ``user:pass@host`` URL. The cleaned bundle
masks those in every text file, drops the screenshots a secret step could have put on screen
and every recording, and lists each dropped file in ``export_manifest.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from operon.agent.task_files import FILES_DIR
from operon.core import vault
from operon.core.secret_text import (
    clean_json_text,
    clean_jsonl_text,
    clean_text,
    default_masker,
)
from operon.store.owner import OWNER_FILE
from operon.store.private_screens import (
    IMAGE_SUFFIXES as _IMAGE_SUFFIXES,
)
from operon.store.private_screens import (
    MEDIA_SUFFIXES as _MEDIA_SUFFIXES,
)
from operon.store.private_screens import (
    log_rows,
    screenshot_is_secret,
    secret_step_indexes,
    step_folders,
)
from operon.store.private_screens import (
    saved_decision_typed_secret as _saved_decision_typed_secret,
)
from operon.store.private_screens import (
    step_of as _step_of,
)

MANIFEST_NAME = "export_manifest.json"
# What a download answers (409) when a stored secret cannot be read, so nothing can be cleaned (KAN-414).
EXPORT_WITHHELD = "Export withheld: a stored secret could not be read, so the run cannot be cleaned. Fix or remove it and try again."


def effective_secret_steps(run_dir: Path, folders: set[int] | None = None, stored: list[str] | None = None) -> set[int]:
    """The steps whose images must not leave the machine: the logged secret steps and the steps marked as private
    (a password or card field, a card number), plus, when the run holds any
    secret (a secret step or a stored vault value), every step folder with no ``run.jsonl`` row (a crash mid-step,
    a live run), which cannot be shown to be secret-free. ``folders`` defaults to the ``step_N`` folders on disk.
    Every export path (zip, GIF, video, dashboard) uses this one rule. A stored secret that cannot be read raises
    ``vault.SecretError`` (KAN-414): the caller fails closed and shows or ships no image."""
    secret = secret_step_indexes(run_dir)
    if folders is None:
        folders = step_folders(run_dir)
    # A crashed step has no row, but the decision its backend saved may still show the placeholder it typed (this
    # holds even when the vault entry was deleted since).
    secret = secret | {number for number in folders if _saved_decision_typed_secret(run_dir / f"step_{number}")}
    if not (secret or (vault.stored_secret_values(strict=True) if stored is None else stored)):
        return secret
    # Only a step log row (one that carries the executed action) logs a step. A ``run_end`` row written after a
    # crash has the step count too, but says nothing about what that step did.
    logged = {row["step_index"] for row in log_rows(run_dir) if isinstance(row.get("executed_action"), dict)}
    return secret | (folders - logged)


def image_is_secret(step: tuple[int, bool] | None, run_has_secret: bool, secret_steps: set[int]) -> bool:
    """The export's rule for one image: one outside every step folder cannot be checked, so it is withheld when
    the run holds a secret; one inside a step folder follows ``screenshot_is_secret``."""
    return run_has_secret if step is None else screenshot_is_secret(step[0], step[1], secret_steps)


def run_holds_secret(run_dir: Path) -> bool:
    """True when the export would treat this run as holding a secret (a secret step or any stored secret).
    Fails closed: a run that cannot be judged counts as holding one (KAN-409)."""
    try:
        stored = vault.stored_secret_values(strict=True)
        return bool(effective_secret_steps(run_dir, None, stored)) or bool(stored)
    except (OSError, vault.SecretError):
        return True


def stays_on_this_computer(relative: Path | None) -> bool:
    """A run file no export carries, raw or cleaned (KAN-558): owner.json names this computer and a process."""
    return relative is not None and len(relative.parts) == 1 and relative.name.casefold() == OWNER_FILE


def _is_task_file(relative: Path | None) -> bool:
    """A file the person gave the task (KAN-397): anything under the run's ``files/`` folder."""
    return relative is not None and bool(relative.parts) and relative.parts[0].casefold() == FILES_DIR


def artifact_is_withheld(run_dir: Path, relative: Path) -> bool:
    """True when the cleaned export would drop this run file as a possible secret (KAN-409): an image
    ``image_is_secret`` refuses, or a recording in a run that holds a secret. Reads the same rules as
    ``clean_entries`` and fails closed: a file that cannot be judged is withheld. A file the person gave the
    task is always withheld (KAN-397)."""
    if _is_task_file(relative):
        return True
    suffix = relative.suffix.lower()
    if suffix not in _IMAGE_SUFFIXES and suffix not in _MEDIA_SUFFIXES:
        return False
    try:
        stored = vault.stored_secret_values(strict=True)
        secret_steps = effective_secret_steps(run_dir, None, stored)
    except (OSError, vault.SecretError):
        return True
    run_has_secret = bool(secret_steps) or bool(stored)
    if suffix in _MEDIA_SUFFIXES:
        return run_has_secret
    return image_is_secret(_step_of(relative), run_has_secret, secret_steps)


def without_file_digests(source: Path, data: bytes) -> bytes:
    """``data`` of a state.json as it is handed out: without the size and SHA-256 of each file the person gave
    (KAN-640). The files are withheld, and a digest would let a reader confirm a guessed one. The saved run keeps
    them."""
    if source.name.casefold() != "state.json":
        return data
    try:
        state = json.loads(data)
    except ValueError:
        return b"" if b"task_file_digests" in data else data
    if not isinstance(state, dict) or not state.pop("task_file_digests", None):
        return data
    return json.dumps(state, indent=2).encode("utf-8")


def needs_cleaning(source: Path) -> bool:
    """True for a run file that is neither an image nor a recording: `clean_artifact_bytes` decides what is served."""
    return source.suffix.lower() not in _IMAGE_SUFFIXES | _MEDIA_SUFFIXES


def clean_artifact_bytes(run_dir: Path | None, source: Path) -> bytes | None:
    """The bytes the observer may serve for one non-image, non-media run file (KAN-422), by the export's rules.

    Text and JSON are masked as ``clean_entries`` masks them. A binary file the export drops is served as it is
    only when the run holds no secret. ``None`` means refuse (404): the run holds a secret, or the secrets or the
    file cannot be read (fail closed, so never raw text). ``run_dir`` is None for a file with no run to judge by."""
    try:
        stored = vault.stored_secret_values(strict=True)
        needles = default_masker().needles(stored)
        run_has_secret = bool(stored) or (run_dir is not None and bool(effective_secret_steps(run_dir, None, stored)))
        data = without_file_digests(source, source.read_bytes())
    except (OSError, vault.SecretError):
        return None
    try:
        text = data.decode("utf-8") if b"\0" not in data else None
    except UnicodeDecodeError:
        text = None
    if text is None:
        return None if run_has_secret else data
    suffix = source.suffix.lower()
    if suffix == ".json":
        cleaned = clean_json_text(text, needles)
    elif suffix == ".jsonl":
        cleaned = clean_jsonl_text(text, needles)
    else:
        cleaned = clean_text(text, needles)
    return cleaned.encode("utf-8")


def clean_entries(run_dir: Path, entries: list[tuple[str, Path, Path | None]]) -> tuple[list[tuple[str, bytes]], list[dict[str, str]]]:
    """Clean ``(arcname, source, path inside the run dir or None)`` entries.

    Returns the files to write and the dropped files with the reason for each. A stored secret that cannot be
    read raises ``vault.SecretError`` and nothing is returned: a cleaned export never ships in clear (KAN-414).
    """
    stored = vault.stored_secret_values(strict=True)  # read the vault once for this export
    needles = default_masker().needles(stored)
    folders = {step[0] for _arc, _src, rel in entries if rel is not None and (step := _step_of(rel)) is not None}
    secret_steps = effective_secret_steps(run_dir, folders, stored)
    run_has_secret = bool(secret_steps) or bool(stored)
    kept: list[tuple[str, bytes]] = []
    dropped: list[dict[str, str]] = []
    for arcname, source, relative in entries:
        if stays_on_this_computer(relative):
            dropped.append({"file": arcname, "reason": "it names this computer and the process that ran the run"})
            continue
        if _is_task_file(relative):
            dropped.append({"file": arcname, "reason": "a file you gave this task; it may hold private data"})
            continue
        suffix = source.suffix.lower()
        step = _step_of(relative) if relative is not None else None
        if suffix in _MEDIA_SUFFIXES or relative is None:
            dropped.append({"file": arcname, "reason": "recording: it may show typed secrets and cannot be checked"})
            continue
        try:
            data = without_file_digests(source, source.read_bytes())
        except FileNotFoundError:
            continue  # deleted since it was listed: a run that just ended removes its private screens
        try:
            text = data.decode("utf-8") if b"\0" not in data else None
        except UnicodeDecodeError:
            text = None
        if text is not None and suffix not in _IMAGE_SUFFIXES:
            if suffix == ".json":
                cleaned = clean_json_text(text, needles)
            elif suffix == ".jsonl":
                cleaned = clean_jsonl_text(text, needles)
            else:
                cleaned = clean_text(text, needles)
            kept.append((arcname, cleaned.encode("utf-8")))
        elif suffix in _IMAGE_SUFFIXES:
            # an image outside every step folder cannot be checked: drop it when the run holds a secret
            if image_is_secret(step, run_has_secret, secret_steps):
                dropped.append({"file": arcname, "reason": "screenshot of a step that typed a secret, or the one right after it"})
            else:
                kept.append((arcname, data))
        else:
            dropped.append({"file": arcname, "reason": "binary file that cannot be checked for secrets"})
    # The manifest leaves the machine too, and a file's name can hold a secret (KAN-397).
    return kept, [{**row, "file": clean_text(row["file"], needles)} for row in dropped]


def _was_given_files(run_dir: Path) -> bool:
    """True when the run's saved state names attached files or a work folder (KAN-397), or an earlier run it
    follows up on had them: its record of that run may quote them (KAN-554)."""
    try:
        state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(state, dict) and any(state.get(k) for k in ("task_files", "work_folder", "earlier_given_files"))


def manifest_bytes(dropped: list[dict[str, str]], run_dir: Path) -> bytes:
    manifest = {
        "cleaned": True,
        "note": (
            "Saved secrets, API keys, Bearer and Authorization values and user:pass@host URLs are replaced by "
            f"{vault.REDACTED} in text files. Screenshots can still show what was on screen, such as a secret typed "
            "into a plain text field or an app that echoes it; look before you share. The after-screen of the step "
            "following a secret step is kept, so it can still show what the typing left behind. A step that typed into a "
            "password or card field, or typed a card number, counts as a secret step. When a run ends, Operon deletes "
            "the screenshots of secret steps and that run's recordings from its own disk. Recordings are left out."
        ),
        "dropped": dropped,
    }
    if _was_given_files(run_dir):
        manifest["note"] = (
            f"{manifest['note']} You gave this run files or a folder: text the model read from it stays in the log, "
            "so look before you share."
        )
    return (json.dumps(manifest, indent=2) + "\n").encode("utf-8")


def write_clean_zip(run_dir: Path, out: Path) -> list[dict[str, str]]:
    """Write ``run_dir`` as a cleaned zip at ``out`` (files at the zip root, plus the manifest).

    The same cleaning as the run download; a symlink is not followed. Returns the dropped files.
    """
    entries: list[tuple[str, Path, Path | None]] = []
    for path in sorted(run_dir.rglob("*")):
        if path.is_file() and not path.is_symlink():
            relative = path.relative_to(run_dir)
            entries.append((relative.as_posix(), path, relative))
    kept, dropped = clean_entries(run_dir, entries)
    with ZipFile(out, "w", compression=ZIP_DEFLATED) as bundle:
        for arcname, data in kept:
            bundle.writestr(arcname, data)
        bundle.writestr(MANIFEST_NAME, manifest_bytes(dropped, run_dir))
    return dropped
