"""File-path guard for actions that read or write local files.

``read_text`` writes page text to ``action.text``, the ``upload_file*``
actions hand ``action.text`` to the page's file chooser, and the file tools
(RFC 0002: ``read_file``, ``list_dir``, ``write_file``) read or write
``tool_args["path"]``. That path comes from
model output, which a page can steer, so without a check a run could overwrite
or upload any file the operator can reach.

Always on (a security boundary, not an experiment). A path is allowed when it:

- appears verbatim in the run's intent — the user asked for that file;
- resolves inside the run's own artifact directory;
- is used by a file tool or ``read_text`` and resolves inside the run's work folder
  (KAN-397, ``OPERON_TASK_FILES``); ``upload_file*`` never counts the work folder, so a file
  from it goes to a web page only when the task names its path; or
- resolves under a root listed in ``OPERON_ALLOWED_FILE_ROOTS``.

Anything else pauses the run for a human instead of executing.

With ``OPERON_WORK_FOLDER`` set (KAN-563; not on a benchmark task VM) the list above is replaced. A file
action may use only the run's own folder and the run's work folder. The setting is a ceiling: the work folder
is the one saved for the run, else (none saved) the setting's. A saved folder that is no longer the setting's
folder or inside it (say a link was retargeted) opens nothing, leaving only the run folder. Naming a path
and ``OPERON_ALLOWED_FILE_ROOTS`` open nothing outside them. ``upload_file*`` from the work folder must also
be named in the task, and may not be a folder (it could carry links that lead outside). A setting that cannot
be used leaves only the run folder.
It does not limit clicking on screen, ``run_shell`` or ``http_get``.

One thing nothing above allows (KAN-481): ``write_file`` and ``read_text`` may not write over Operon's own
record of the run. Inside the run folder that is anything directly in it, under a folder with a "." in its
name, or under a ``step_*`` folder.

Another (KAN-573): no file action reaches into Operon's browser profile, which holds the person's saved
sign-ins, and ``upload_file*`` may not take a folder that holds it (a folder chooser sends everything inside).
Naming the path or allowing its folder does not lift that either.

And (KAN-556): ``write_file`` and ``read_text`` may not write Operon's scheduled-task file or its lock, so text on
a page cannot plant a task that later runs with nobody watching. Naming the path does not lift it.

The same for the paired phones' file and its lock (KAN-557): a write there could add a device or clear the daily count.

And (KAN-500): ``write_file`` and ``read_text`` may not write in Operon's own folders (the same list no work folder
may touch: other runs, memory, settings, artifacts), or over its settings files wherever their links lead, or
make a ``.env`` in the working folder or above it, which the next start would load. The
current run's folder stays open apart from its record. Naming the path or allowing its folder does not lift that.
Reads are judged as before.

Files a person attaches to a task (KAN-397) are saved in the run folder, so ``upload_file*`` may send
them to a page without their path being named: attaching a file is naming it. Other gates still apply.

Config:
    OPERON_ALLOWED_FILE_ROOTS   comma-separated directories file actions may
                                use without the path being named in the intent
    OPERON_WORK_FOLDER          the one folder file actions are kept to
"""

from __future__ import annotations

import os
from pathlib import Path

from operon.agent.task_files import (
    TaskFilesError,
    inside,
    limit_folder,
    operon_folders,
    same_path,
)
from operon.agent.tools import FILE_TOOLS, WRITE_FILE, tool_path
from operon.core import paths
from operon.core.paths import browser_profile_dir, remote_access_file
from operon.core.settings import get_settings
from operon.models.policy import ActionType
from operon.store import schedules

FILE_PATH_ACTIONS: frozenset[ActionType] = frozenset({
    ActionType.READ_TEXT,
    ActionType.UPLOAD_FILE,
    ActionType.UPLOAD_FILE_NATIVE,
    ActionType.TOOL,
})

# Characters that continue a path; a match in the intent must not be followed
# or preceded by one, so "C:\out" does not authorize "C:\out\secret".
_PATH_CHARS = frozenset("_-/\\")


def _canon(value: str) -> str:
    value = value.replace("\\", "/")
    return value.casefold() if os.name == "nt" else value


def _named_in_intent(path: str, intent: str) -> bool:
    needle, haystack = _canon(path.strip()), _canon(intent)
    if not needle:
        return False
    start = haystack.find(needle)
    while start != -1:
        before = haystack[start - 1] if start > 0 else " "
        end = start + len(needle)
        after = haystack[end] if end < len(haystack) else " "
        if not (before.isalnum() or before in _PATH_CHARS) and not (after.isalnum() or after in _PATH_CHARS):
            return True
        start = haystack.find(needle, start + 1)
    return False


def _under(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def allowed_file_roots() -> list[Path]:
    return [Path(p).expanduser().resolve() for p in get_settings().allowed_file_roots]


def _is_record(target: Path, run_dir: Path) -> bool:
    """True when ``target`` is where Operon keeps its record of the run in ``run_dir``."""
    chain = (target, *target.parents)
    for depth, part in enumerate(chain):
        if same_path(part, run_dir):
            if depth <= 1:
                return True  # the run folder itself, or directly in it
            first = chain[depth - 1].name
            return "." in first or first.casefold().startswith("step_")
    return False


def _written(action: object) -> tuple[str, list[Path]] | None:
    """The path ``action`` would write and every place that could mean, else None."""
    action_type = getattr(action, "action_type", None)
    if action_type is ActionType.TOOL:
        if getattr(action, "tool", None) != WRITE_FILE:
            return None
        path = (getattr(action, "tool_args", None) or {}).get("path")
        if not isinstance(path, str) or not path.strip():
            return None
        targets = [tool_path(path)]
    elif action_type is ActionType.READ_TEXT:
        path = getattr(action, "text", None)
        if not path:
            return None
        # The executor opens the path as written, without expanding "~": judge both readings.
        targets = [Path(path).expanduser().resolve(), Path(path).resolve()]
    else:
        return None
    return path, targets


def writes_run_record(action: object, *, run_dir: Path) -> str | None:
    """Return the path if ``action`` would write over Operon's own record of the run, else None."""
    written = _written(action)
    if written is None:
        return None
    path, targets = written
    root = run_dir.resolve()
    return path if any(_is_record(target, root) for target in targets) else None


def _writes_one_of(action: object, own: tuple[Path, ...]) -> str | None:
    """Return the path if ``action`` would write one of the files ``own``, else None."""
    written = _written(action)
    if written is None:
        return None
    path, targets = written
    # The folder and the name apart, so the file is matched before it exists, also on a case-insensitive disk.
    reached = any(
        same_path(target, one) or (same_path(target.parent, one.parent) and target.name.casefold() == one.name.casefold())
        for target in targets for one in own
    )
    return path if reached else None


def writes_schedules(action: object) -> str | None:
    """Return the path if ``action`` would write the scheduled-task file or its lock (KAN-556), else None."""
    file = schedules.default_path()
    # Each resolved on its own, from the paths the store opens: either one may be a symlink.
    return _writes_one_of(action, (file.resolve(), file.with_name(file.name + ".lock").resolve()))


def writes_remote_access(action: object) -> str | None:
    """Return the path if ``action`` would write the paired phones' file or its lock (KAN-557), else None."""
    file = remote_access_file()
    return _writes_one_of(action, (file.resolve(), file.with_suffix(".lock").resolve()))


def writes_lessons(action: object, *, run_dir: Path) -> str | None:
    """Return the path if ``action`` would write in the lessons folder beside ``run_dir`` (KAN-572), else None:
    what is there reaches later runs."""
    written = _written(action)
    if written is None:
        return None
    path, targets = written
    root = run_dir.resolve().parent
    # Where the folder really is: it, or ``memory``, may be a symlink, and ``targets`` are resolved.
    folder = (root / "memory" / "lessons").resolve()
    # By name too, so a folder not made yet is matched, also on a case-insensitive disk.
    reached = any(
        same_path(part, folder)
        or (part.name.casefold() == folder.name.casefold() and same_path(part.parent, folder.parent))
        or (part.name.casefold() == "lessons" and part.parent.name.casefold() == "memory"
            and same_path(part.parent.parent, root))
        for target in targets for part in (target, *target.parents)
    )
    return path if reached else None


def writes_own_folders(action: object, *, run_dir: Path) -> str | None:
    """Return the path if ``action`` would write in one of Operon's own folders or over its settings files
    (KAN-500), else None. The run's own folder stays open, apart from its record."""
    written = _written(action)
    if written is None:
        return None
    path, targets = written
    settings_files = [paths.user_env_file().resolve()]
    # A new one here or above would be loaded at the next start, over the environment.
    cwd = Path.cwd()
    settings_files += [(folder / ".env").resolve() for folder in (cwd, *cwd.parents)]
    env = paths.dotenv_file()
    if env:
        settings_files.append(Path(env).resolve())  # a target is resolved, so this also covers a linked .env
    if _writes_one_of(action, tuple(settings_files)) is not None:
        return path
    folders = [
        *operon_folders(),
        # Where these really are: either may be a symlink out of the folders above.
        (paths.runs_dir() / "memory").resolve(),
        (paths.user_config_dir() / "secrets").resolve(),
    ]
    root = run_dir.resolve()
    # By name too, so a folder not made yet is matched, also on a case-insensitive disk.
    reached = any(
        same_path(part, folder)
        or (part.name.casefold() == folder.name.casefold() and same_path(part.parent, folder.parent))
        for target in targets if not inside(target, root) or _is_record(target, root)
        for part in (target, *target.parents) for folder in folders
    )
    return path if reached else None


def reaches_browser_profile(action: object) -> str | None:
    """Return the path if ``action`` reads, writes or uploads inside Operon's browser profile, or uploads a
    folder that holds it, else None."""
    action_type = getattr(action, "action_type", None)
    if action_type not in FILE_PATH_ACTIONS:
        return None
    if action_type is ActionType.TOOL:
        if getattr(action, "tool", None) not in FILE_TOOLS:
            return None
        path = (getattr(action, "tool_args", None) or {}).get("path")
        if not isinstance(path, str) or not path.strip():
            return None
        targets = [tool_path(path)]
    else:
        path = getattr(action, "text", None)
        if not path:
            return None
        targets = [Path(path).expanduser().resolve(), Path(path).resolve()]  # the executor may not expand "~"
    profile = browser_profile_dir().resolve()
    reached = any(same_path(part, profile) for target in targets for part in (target, *target.parents))
    if action_type in (ActionType.UPLOAD_FILE, ActionType.UPLOAD_FILE_NATIVE):
        # A folder upload sends every file inside it, so a folder above the profile reaches it too.
        reached = reached or any(same_path(part, target) for target in targets for part in profile.parents)
    return path if reached else None


def _limit_root(work_folder: Path | None) -> Path | None:
    """The work folder of a limited run: the one saved for it, else the setting's. None when the setting cannot
    be used, or no longer holds the saved folder (falling back would open a folder the run never had)."""
    try:
        limit = limit_folder()
    except TaskFilesError:
        return None
    if limit is None or work_folder is None:
        return limit
    return work_folder if inside(work_folder, limit) else None  # saved resolved, and not resolved again (as below)


def _readings(action_type: ActionType, path: str) -> list[Path]:
    """Every place a limited run's action could reach with ``path``."""
    if action_type is ActionType.TOOL:
        return [tool_path(path)]
    # The executor uses the path as written, without expanding "~": judge both readings.
    return [Path(path).expanduser().resolve(), Path(path).resolve()]


def _inside_limit(
    action_type: ActionType, path: str, *, intent: str, run_dir: Path, work_folder: Path | None
) -> bool:
    """Whether a run limited to its work folder may use ``path``."""
    upload = action_type in (ActionType.UPLOAD_FILE, ActionType.UPLOAD_FILE_NATIVE)
    # A file picker is typed into: it reads a relative path from its own folder, and quotes can name two files.
    if action_type is ActionType.UPLOAD_FILE_NATIVE and (not Path(path).is_absolute() or '"' in path):
        return False
    targets = _readings(action_type, path)
    if upload and any(os.path.isdir(target) for target in targets):
        return False
    run_root = run_dir.resolve()
    if all(_under(target, run_root) for target in targets):
        return True
    folder = _limit_root(work_folder)
    if folder is None or not all(_under(target, run_root) or _under(target, folder) for target in targets):
        return False
    return not upload or _named_in_intent(path, intent)


def limit_message(action: object, path: str, *, shown: str, work_folder: Path | None) -> str | None:
    """Why a run limited to its work folder pauses on ``path``, naming it as ``shown``; None with no limit."""
    if not get_settings().file_limit_folder:
        return None
    action_type: ActionType = getattr(action, "action_type")
    name = getattr(action, "tool", None) or action_type.value
    lead = f"Blocked {name}: the path {shown!r} is"
    upload = action_type in (ActionType.UPLOAD_FILE, ActionType.UPLOAD_FILE_NATIVE)
    if upload and any(os.path.isdir(t) for t in _readings(action_type, path)):
        return f"{lead} a folder, and only single files can be uploaded. Name one file in the task, or stop the run."
    folder = _limit_root(work_folder)
    if upload and folder is not None and all(_under(t, folder) for t in _readings(action_type, path)):
        return (
            f"{lead} inside the work folder but not named in the task, or not written as a full path. "
            "Restart with the file's full path in the task, or stop the run."
        )
    if folder is None and work_folder is not None:
        return (
            f"{lead} outside the run's own folder, and the run's saved work folder is no longer inside "
            "OPERON_WORK_FOLDER or that setting cannot be used, so no work folder is open. "
            "Stop the run and start a new one."
        )
    return (
        f"{lead} outside the work folder and the run's own folder. "
        "Put the file in the work folder and correct the run to use it there, or stop the run."
    )


def blocked_file_path(
    action: object, *, intent: str, run_dir: Path, work_folder: Path | None = None
) -> str | None:
    """Return the offending path if ``action`` uses a file path it may not, else None."""
    refused = (
        writes_run_record(action, run_dir=run_dir)
        or writes_schedules(action)
        or writes_remote_access(action)
        or writes_lessons(action, run_dir=run_dir)
        or reaches_browser_profile(action)
        or writes_own_folders(action, run_dir=run_dir)
    )
    if refused is not None:
        return refused  # before the intent and the allowed folders: neither lifts it
    action_type = getattr(action, "action_type", None)
    if action_type not in FILE_PATH_ACTIONS:
        return None
    if action_type is ActionType.TOOL:
        if getattr(action, "tool", None) not in FILE_TOOLS:
            return None
        path = (getattr(action, "tool_args", None) or {}).get("path")
        if not isinstance(path, str) or not path.strip():
            return None  # the tool rejects a missing path itself
        resolved = tool_path(path)  # relative to the home folder, as the tool reads it
    else:
        path = getattr(action, "text", None)
        if not path:
            return None  # the executor rejects a missing path itself
        resolved = Path(path).expanduser().resolve()
    if get_settings().file_limit_folder:
        inside = _inside_limit(action_type, path, intent=intent, run_dir=run_dir, work_folder=work_folder)
        return None if inside else path
    if _named_in_intent(path, intent):
        return None
    roots = [run_dir.resolve(), *allowed_file_roots()]
    if (
        work_folder is not None
        and action_type in (ActionType.TOOL, ActionType.READ_TEXT)  # TOOL here is a file tool
        and get_settings().task_files
    ):
        roots.append(work_folder)  # saved resolved; not resolved again, so a swapped link does not move it
    if any(_under(resolved, root) for root in roots):
        return None
    return path
