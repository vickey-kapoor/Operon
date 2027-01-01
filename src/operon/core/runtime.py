"""The process's runtime state in one place, with a context per run (KAN-156).

Before KAN-156 this state was module globals spread over six modules: the browser
and desktop agent loops (``api/runtime/loops.py``), the live-view references
(``api/ws_stream.py``), the CDP browser manager (``browser/manager.py``), the
operator's control settings and override hints (``agent/control.py``), the auto-run
tasks (``api/runtime/tasks.py``) and the run timers (``api/frontdoor.py``).

Now it lives on one :class:`OperonRuntime`:

* process-wide parts (the loops, the desktop environment provider, the live-view
  references, the operator's session settings) are its fields;
* everything that belongs to one run (its override hint, auto-run task, start and
  finish times) is a :class:`RunContext` in :attr:`OperonRuntime.runs`, so a run's
  state is found, and dropped, together.

``current_runtime()`` returns the process's runtime; the modules above keep their
functions (``get_agent_loop()``, ``set_override_hint()`` ...) and read and write it.
``reset_runtime()`` gives a test a clean one. The layer is ``core`` so the agent,
browser and API layers can all use it without importing each other.
"""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from operon.api.stream_tokens import StreamToken
    from operon.models.state import AgentState

# How many finished runs keep their context (for the report's duration) before the
# oldest is dropped. Runs that are still going are never dropped.
MAX_FINISHED_RUNS = 500


@dataclass
class RunContext:
    """State that belongs to one run while this process serves it."""

    run_id: str
    # Wall-clock bounds of a run started through the front door (the report's duration).
    started_at: float | None = None
    finished_at: float | None = None
    # A correction typed during a pause, consumed once by the run's next step.
    override_hint: str | None = None
    # When the hint arrived, on the same count as ``person_notes``, so the two keep their order (KAN-407).
    override_hint_seq: int = 0
    # A correction still unread when a give-up began to wait (KAN-634): the next step reads it, but it is no
    # reply to that wait. (arrival number, text)
    earlier_hint: tuple[int, str] | None = None
    arrivals: int = 0
    # What the person decided that the next step has not read yet (KAN-395): (arrival number, sentence).
    decisions: list[tuple[int, str]] = field(default_factory=list)
    # What the person typed to steer the run without answering a pause (KAN-391): read on the next
    # step as a message, never as a correction, so it cannot turn an approval into a decline.
    # One (arrival number, text) pair per message, oldest first.
    person_notes: list[tuple[int, str]] = field(default_factory=list)
    # The person's later instructions in their own words, for the intent check (KAN-407). Memory only:
    # ``state.json`` gets the masked copy. (entry id, words) pairs, oldest first.
    person_instructions: list[tuple[str, str]] = field(default_factory=list)
    # The background task stepping the run (``api/runtime/tasks.py``).
    auto_run_task: asyncio.Task | None = None
    # KAN-634: ends a give-up nobody helped with, after the wait.
    give_up_timer: asyncio.Task | None = None
    # This process started the run, so resume skips the environment check (KAN-194).
    created_here: bool = False
    # A saved desktop run that was brought back here (takeover, step, resume) has the desktop (KAN-645).
    holds_desktop: bool = False
    # A person approved the trust gate for the action about to run.
    trust_approved: bool = False
    # The last step reused perception, so the next one must look again.
    perception_skipped: bool = False

    @property
    def finished(self) -> bool:
        return self.finished_at is not None and (self.auto_run_task is None or self.auto_run_task.done())


@dataclass
class ControlSettings:
    """Operator settings for the session, set from the live view (``/ws/stream``)."""

    # Pause for approval when a decision's confidence is below this (0.0 = off).
    confidence_threshold: float = 0.0


@dataclass
class StreamState:
    """What the live view (``/ws/stream``) streams from and sends control messages to."""

    # One queue per connected client: dict -> JSON text frame, bytes -> JPEG frame.
    subscribers: list[asyncio.Queue[dict | bytes]] = field(default_factory=list)
    # The browser loop's executor, for live frames when no CDP screencast runs.
    browser_executor: Any = None
    # The desktop loop's executor; streams only if it has ``live_frame_png``.
    desktop_executor: Any = None
    # The run on screen now, and the loop (browser or desktop) that owns it.
    active_run_id: str | None = None
    active_loop: Any = None
    # Each run that has been on screen and has not ended, with its loop (KAN-490).
    loops: dict[str, Any] = field(default_factory=dict)
    # The CDP-attached browser manager (command-center path), if one is connected.
    browser_manager: Any = None


@dataclass
class OperonRuntime:
    """Everything this process holds between requests."""

    # When this process started serving: a run saved before then was not saved by it (KAN-580).
    started_at: float = field(default_factory=time.time)

    # The port the main API will serve on, set by the launchers that know it (``operon serve``, ``operon app``),
    # so the phone's port (KAN-557) never takes it first. None under plain uvicorn.
    api_port: int | None = None
    # The agent loops, built on first use (``api/runtime/loops.py``).
    browser_loop: Any = None
    desktop_loop: Any = None
    # Phone notices still being sent (KAN-555): held so they are not collected, and awaited at shutdown.
    notice_tasks: set[asyncio.Task] = field(default_factory=set)
    # OPERON_PARALLEL_RUNS > 1 (KAN-81): each batch browser run's own loop (own executor),
    # by run id, and the semaphore capping how many hold a slot.
    run_loops: dict[str, Any] = field(default_factory=dict)
    run_slots: asyncio.Semaphore | None = None
    # The desktop run environment (KAN-80), started once.
    desktop_provider: Any = None
    # The provider whose start() is running (set before it begins, kept if it fails) and the task
    # running that start in a worker thread, so a shutdown can wait for it and then stop it.
    desktop_starting: Any = None
    desktop_start_task: Any = None
    # Desktop runs being started now (``frontdoor.begin_run``); a scheduled desktop task waits (KAN-556).
    desktop_starts: int = 0
    # KAN-640: "Run again with changes" is starting a run; no other run of this kind starts beside it.
    again_starting: bool = False
    # Set first at shutdown: from then on nothing may build or start a (billed) desktop provider.
    shutting_down: bool = False
    # The connected CDP browser manager the browser executor attaches to.
    active_browser_manager: Any = None
    control: ControlSettings = field(default_factory=ControlSettings)
    stream: StreamState = field(default_factory=StreamState)
    runs: OrderedDict[str, RunContext] = field(default_factory=OrderedDict)
    # KAN-676: saved desktop runs (left by an earlier process) that this one stopped, by run id. Their save is only
    # queued and can be lost, so the file may still show them live: ``FileBackedRunStore.get_run`` returns the record
    # kept here instead of reading it (KAN-696), and a second stop saves that record again without announcing it.
    stopped_saved_runs: dict[str, AgentState] = field(default_factory=dict)
    # Warnings logged once per process (DPI awareness, KAN-90), by key.
    warned_once: set[str] = field(default_factory=set)
    # DXGI screen capture (KAN-91, ``executor/screen_grab``): set once DXGI proved unusable, and the cached cameras
    # as (desktop rect, camera) per output.
    capture_disabled: bool = False
    capture_outputs: list[tuple[tuple[int, int, int, int], Any]] | None = None
    # Live-view stream tokens (``api/stream_tokens``) and the generated API key cache
    # (``api/auth``). They used to be module globals, so a reset left them behind (KAN-194).
    stream_tokens: dict[str, StreamToken] = field(default_factory=dict)
    local_api_keys: dict[Path, str] = field(default_factory=dict)

    def run(self, run_id: str) -> RunContext:
        """The context of ``run_id``, created on first use."""
        context = self.runs.get(run_id)
        if context is None:
            context = RunContext(run_id)
            self.runs[run_id] = context
            self._prune()
        return context

    def peek_run(self, run_id: str) -> RunContext | None:
        """The context of ``run_id`` if it has one; never creates it."""
        return self.runs.get(run_id)

    def finish_run(self, run_id: str) -> None:
        """Note that ``run_id`` ended (succeeded, failed, cancelled or crashed), so its
        context can be pruned once its task is done. Keeps the first time noted; never
        creates a context for a run that has none."""
        context = self.runs.get(run_id)
        if context is not None and context.finished_at is None:
            context.finished_at = time.time()

    def forget_run(self, run_id: str) -> None:
        self.runs.pop(run_id, None)

    def _prune(self) -> None:
        finished = [run_id for run_id, context in self.runs.items() if context.finished]
        for run_id in finished[: max(0, len(finished) - MAX_FINISHED_RUNS)]:
            del self.runs[run_id]


_runtime = OperonRuntime()


def current_runtime() -> OperonRuntime:
    """The runtime state of this process."""
    return _runtime


def reset_runtime() -> OperonRuntime:
    """Start over with an empty runtime (tests); returns it."""
    global _runtime
    _runtime = OperonRuntime()
    return _runtime
