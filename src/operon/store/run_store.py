"""Typed run-store interface and file-backed implementation."""

from __future__ import annotations

import json
import logging
import os
from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Dict
from uuid import uuid4

from operon.core.code_version import code_version
from operon.core.paths import runs_dir, safe_run_dir
from operon.core.runtime import current_runtime
from operon.core.settings import get_settings
from operon.models.common import RunStatus
from operon.models.perception import ScreenPerception
from operon.models.state import AgentState
from operon.store import owner as run_owner
from operon.store.background_writer import bg_writer
from operon.store.masked import state_json
from operon.store.run_lifecycle import outcome_of, record_run_end, write_run_start

logger = logging.getLogger(__name__)


class RunStore(ABC):
    """Typed interface for local run state persistence."""

    root_dir: Path
    # Called once when a run goes from not ended to succeeded or failed (not on a cancel).
    on_ended: Callable[[AgentState], None] | None = None

    @abstractmethod
    def create_run(
        self,
        intent: str,
        *,
        start_url: str | None = None,
        headless: bool | None = None,
        benchmark: str | None = None,
        mode: str = "batch",
        max_steps: int = 25,
        from_phone: bool = False,
        model: str | None = None,
        abilities: dict[str, bool] | None = None,
        abilities_changed: dict[str, bool] | None = None,
    ) -> AgentState:
        """Create and store a new run."""

    @abstractmethod
    async def get_run(self, run_id: str) -> AgentState | None:
        """Return a stored run if present."""

    @abstractmethod
    async def update_state(self, run_id: str, perception: ScreenPerception) -> AgentState:
        """Persist the latest perception and return the updated state."""

    @abstractmethod
    async def set_status(self, run_id: str, status: RunStatus) -> AgentState:
        """Update run status and return the updated state."""

    @abstractmethod
    async def save_state(self, state: AgentState) -> None:
        """Persist the current state snapshot to disk."""


class FileBackedRunStore(RunStore):
    """Local file-backed run store using one directory per run."""

    def __init__(self, root_dir: str | Path | None = None, *, environment: str | None = None) -> None:
        self.root_dir = Path(root_dir) if root_dir is not None else runs_dir()
        # The loop this store serves ("browser" / "desktop"): new runs are stamped
        # with it, and a run saved by the other loop is never loaded here.
        self.environment = environment
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._runs: Dict[str, AgentState] = {}
        code_version()  # KAN-566: read at startup, before the checkout can be updated under this process

    def create_run(
        self,
        intent: str,
        *,
        start_url: str | None = None,
        headless: bool | None = None,
        benchmark: str | None = None,
        mode: str = "batch",
        max_steps: int = 25,
        from_phone: bool = False,
        model: str | None = None,
        abilities: dict[str, bool] | None = None,
        abilities_changed: dict[str, bool] | None = None,
    ) -> AgentState:
        """Create and store a new run record."""
        run_id = str(uuid4())
        record = AgentState(
            run_id=run_id,
            intent=intent,
            start_url=start_url,
            headless=headless,
            benchmark=benchmark,
            mode=mode,
            max_steps=max_steps,
            from_phone=from_phone,  # KAN-557: in the first write, so no restart loses it
            model=model,  # KAN-625: likewise
            abilities=abilities,  # KAN-639: likewise
            abilities_changed=abilities_changed,
            status=RunStatus.PENDING,
            environment=self.environment,
            started_at=datetime.now(UTC),
        )
        self._runs[run_id] = record
        self._ensure_run_dir(run_id)
        # Fresh runs must be observable immediately after the API returns.
        # Writing the initial state synchronously avoids a race where
        # /observer/api/run/{run_id} reads before bg_writer flushes state.json.
        self._write_state_sync(record)
        self._write_settings(run_id)
        self.claim_run(run_id)
        write_run_start(self.run_log_path(run_id), record)  # KAN-257: once; a resume never comes here
        return record

    def holds_run(self, run_id: str) -> bool:
        """Whether this store has the run loaded, i.e. its loop created or stepped it
        since the server started."""
        return run_id in self._runs

    def model_of(self, run_id: str) -> str | None:
        """The model a loaded run was started on (KAN-626); None for a run this store has not loaded."""
        record = self._runs.get(run_id)
        return record.model if record is not None else None

    def held_runs(self) -> list[AgentState]:
        """Every run this store has loaded (see ``holds_run``)."""
        return list(self._runs.values())

    async def get_run(self, run_id: str) -> AgentState | None:
        """Return a stored run record, if present."""
        cached = self._runs.get(run_id)
        if cached is not None:
            return cached

        try:
            state_path = self._state_path(run_id)
        except FileNotFoundError:
            return None  # a refused run folder (RunFolderRefused) is no run, as a missing one is
        if not state_path.exists():
            return None

        # KAN-696: for a run stopped here from its saved state, the file may still show it live.
        record = current_runtime().stopped_saved_runs.get(run_id)
        if record is None:
            record = AgentState.model_validate_json(state_path.read_text(encoding="utf-8"))
        if record.run_id != run_id:
            return None  # a state copied or hand-edited under another folder name is no such run
        if self.environment is not None and record.environment not in (None, self.environment):
            # The other loop's run: loading it here would let this loop step it.
            return None
        self._runs[run_id] = record
        return record

    # How many history entries to retain in the on-disk state snapshot.
    # The full history is always in run.jsonl; state.json is the live cursor.
    _MAX_HISTORY = 20

    async def update_state(self, run_id: str, perception: ScreenPerception) -> AgentState:
        """Persist a new perception snapshot and return the updated state."""
        record = self._runs[run_id]
        if record.status is not RunStatus.CANCELLED:
            # A stop that landed while the step captured stays a stop.
            record.status = RunStatus.RUNNING
        record.observation_history.append(perception)
        record.step_count += 1
        self._write_state(record)
        return record

    async def set_status(self, run_id: str, status: RunStatus) -> AgentState:
        """Update run status in place and write the snapshot.

        Writes on every status change, not just terminal ones: set_status ends each
        step, so skipping RUNNING left state.json a step behind for the observer. The
        write goes through the background writer and never blocks the step."""
        record = self._runs[run_id]
        if record.status is RunStatus.CANCELLED:
            # A stop is final: a step that was in flight when it landed (a recovery
            # reset, a perception failure) must not write RUNNING or FAILED over it.
            return record
        just_ended = record.status not in (RunStatus.SUCCEEDED, RunStatus.FAILED) and status in (
            RunStatus.SUCCEEDED, RunStatus.FAILED,
        )
        record.status = status
        outcome = outcome_of(status)
        if outcome is not None:
            # KAN-257: a path that wrote its own end row first has set ended_at; else write one.
            if record.interrupted_from is not None:
                # The restart's "interrupted" row ended an earlier stretch; a stop of the still
                # interrupted run is a new ending and writes its own row (a resume clears both).
                record.reopen(end_marker_only=True)
            record_run_end(self.run_log_path(run_id), record, outcome)
        self._write_state(record)
        if get_settings().checkpoints and status in (RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELLED):
            run_owner.release(self._ensure_run_dir(run_id))
        if just_ended and self.on_ended is not None:
            try:
                self.on_ended(record)
            except Exception as exc:  # a listener must never break the run's ending
                logger.warning("run-ended callback failed for %s: %s", run_id, type(exc).__name__)
        return record

    def claim_run(self, run_id: str) -> None:
        """Make this process the run's owner, so no scan calls it interrupted. Only with
        OPERON_CHECKPOINTS on: with it off no owner.json is written."""
        if not get_settings().checkpoints:
            return
        run_owner.claim(self._ensure_run_dir(run_id))

    def acquire_run(self, run_id: str) -> None:
        """Exclusively claim a run being resumed; raises ``RunOwnedError`` if another live
        process owns it. Only with OPERON_CHECKPOINTS on."""
        if not get_settings().checkpoints:
            return
        run_owner.acquire(self._ensure_run_dir(run_id))

    async def save_state(self, state: AgentState) -> None:
        """Persist the current state snapshot to disk."""
        self._runs[state.run_id] = state
        self._write_state(state)

    def run_log_path(self, run_id: str) -> Path:
        """Return the JSONL path for the run log."""
        return self._ensure_run_dir(run_id) / "run.jsonl"

    def before_artifact_path(self, run_id: str, step_index: int) -> str:
        """Return the planned before-image artifact path for a step."""
        return str(self._step_dir(run_id, step_index) / "before.png")

    def after_artifact_path(self, run_id: str, step_index: int) -> str:
        """Return the planned after-image artifact path for a step."""
        return str(self._step_dir(run_id, step_index) / "after.png")

    def _ensure_run_dir(self, run_id: str) -> Path:
        path = safe_run_dir(self.root_dir, run_id)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _step_dir(self, run_id: str, step_index: int) -> Path:
        path = self._ensure_run_dir(run_id) / f"step_{step_index}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def record_harness_profile(self, run_id: str, profile: str) -> None:
        """Add the harness profile the run resolved to ("thin" or "full") to its
        settings.json, apart from the raw env snapshot: an unset OPERON_HARNESS_PROFILE
        means full in runs saved before the thin default and thin after, so replay
        (evals/replay.py) needs the resolved value."""
        path = self._ensure_run_dir(run_id) / "settings.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        data["harness_profile_resolved"] = profile
        path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def record_prompt_fingerprint(self, run_id: str, fingerprint: str | None) -> None:
        """Add the fingerprint of the run's prompts (KAN-578) to its settings.json; null when unknown."""
        path = self._ensure_run_dir(run_id) / "settings.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        data["prompt_fingerprint"] = fingerprint
        path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def _write_settings(self, run_id: str) -> None:
        """Record the settings this run started with (KAN-157), secrets left out."""
        path = self._ensure_run_dir(run_id) / "settings.json"
        # KAN-259: the Operon version, as the commit is recorded elsewhere; read from package metadata.
        from operon import __version__

        commit, modified = code_version()  # KAN-566
        data = {**get_settings().effective(), "operon_version": __version__,
                "code_commit": commit, "code_modified": modified}
        path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        # The machine's path rules, so a replay elsewhere judges file paths as this
        # run did (evals/replay.py, KAN-167).
        host = {"os": os.name, "home": str(Path.home()), "cwd": os.getcwd()}
        if os.name == "nt":  # DPI awareness and per-monitor scale, for coordinate-drift triage (KAN-90)
            try:
                from operon.executor.dpi import display_report

                # Separate file: host.json is the replay contract and stays three keys.
                (path.parent / "displays.json").write_text(json.dumps(display_report(), indent=2) + "\n", encoding="utf-8")
            except Exception:
                pass
        (path.parent / "host.json").write_text(json.dumps(host) + "\n", encoding="utf-8")

    def _state_path(self, run_id: str) -> Path:
        return self._ensure_run_dir(run_id) / "state.json"

    def _write_state(self, state: AgentState) -> None:
        # Trim history lists for the on-disk snapshot to keep serialization O(1).
        # The full history lives in run.jsonl; only the last N entries are needed
        # here for recovery context.
        n = self._MAX_HISTORY
        if (
            len(state.observation_history) > n
            or len(state.action_history) > n
            or len(state.verification_history) > n
        ):
            trimmed = state.model_copy(update={
                "observation_history": state.observation_history[-n:],
                "action_history": state.action_history[-n:],
                "verification_history": state.verification_history[-n:],
            })
            bg_writer.enqueue(self._state_path(state.run_id), state_json(trimmed))
        else:
            bg_writer.enqueue(self._state_path(state.run_id), state_json(state))

    def _write_state_sync(self, state: AgentState) -> None:
        path = self._state_path(state.run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(state_json(state), encoding="utf-8")


def stored_environment(run_id: str, root_dir: str | Path | None = None) -> str | None:
    """The environment saved in a run's state.json, or None (unknown run, or a run
    saved before the field existed). Reads the file only; loads no loop."""
    try:
        path = safe_run_dir(root_dir if root_dir is not None else runs_dir(), run_id) / "state.json"
        value = json.loads(path.read_text(encoding="utf-8")).get("environment")
    except (OSError, ValueError, AttributeError):
        return None
    return value if value in {"browser", "desktop"} else None
