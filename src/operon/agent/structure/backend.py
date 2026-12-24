"""The contract between Operon and a structure backend (KAN-270).

A backend reads the labelled controls of the current window or page and acts on one by its
handle. Operon assigns the short ids the model sees; backends only supply stable handles.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

OPS = ("click", "type", "select")

# The note of an act that was sent and not confirmed (KAN-435). Fixed words, so it can hold nothing typed.
# agent/channels.py and agent/done_proof.py must not read it as "did not run".
UNCERTAIN_ACT_NOTE = (
    "the control did not confirm the action and may have been acted on. "
    "Read the controls again and check the screenshot before trying again"
)
# How the note of an act ends when the control WAS acted on and then the page asked a question, so the call stops
# (ok False). It follows "clicked", "typed" or "selected"; the runner and its readers know the case by it (KAN-453).
ASKED_AFTER_ACT = "then the page asked a question; the person is asked before anything else runs"


@dataclass(frozen=True)
class RawControl:
    """One control as a backend reports it from ``read()``.

    A backend must not return the content of a password or other protected field in ``value``
    (leave it ``None``) and should mark such a field with the ``"password"`` or ``"protected"``
    state or a role containing "password"; Operon also hides the value of any control so marked,
    but it cannot know a protected field the backend did not mark. A backend's notes and exceptions
    must not echo a typed value (Operon also scrubs it, but only by text match).
    """

    handle: str  # opaque, STABLE across reads for the same control (role+name+tree path, backend's choice)
    role: str  # "button", "textbox", "link", "checkbox", "combobox", "menuitem", ...
    name: str  # visible label ('' if none)
    value: str | None = None  # current text/selection
    states: tuple[str, ...] = ()  # e.g. "focused", "checked", "disabled", "expanded"
    bounds: tuple[int, int, int, int] | None = None  # x, y, w, h in screenshot pixels
    options: tuple[str, ...] = ()  # choices for a list/combobox


@dataclass(frozen=True)
class StructureSnapshot:
    window: str  # fingerprint of the window/page the controls belong to (url+title, window id...)
    controls: tuple[RawControl, ...]
    truncated: bool = False


@dataclass(frozen=True)
class ActResult:
    ok: bool
    note: str = ""  # short plain note on what changed or why it failed
    uncertain: bool = False  # sent and not confirmed: a failed result is shown as UNCERTAIN_ACT_NOTE


class StructureBackend(Protocol):
    """Each call is bounded by Operon (``READ_TIMEOUT_S`` and ``ACT_TIMEOUT_S`` in ``runner.py``)
    and cancelled when it runs out. A backend must not rely on that cancellation for cleanup:
    the call may stop at any await, and an ``act`` that timed out may or may not have happened.

    What every backend must do (KAN-342; ``tests/structure/test_backend_contract.py`` runs these rules
    against each backend):

    - ``type`` on a control that is not a text field sends nothing and fails (never click it first).
    - A control hidden by the page or covered by the active window is not listed.
    - A handle that no longer names the same control is refused by ``act``, or the snapshot's
      ``window`` changes so that Operon refuses it.
    - Text too long to type inside ``ACT_TIMEOUT_S`` is refused before anything is sent (a backend that
      types by a slow remote command; one whose type is a single instant call is exempt).
    - A page dialog raised by an action stops the sequence (``ActResult.ok`` False), where a backend
      sees dialogs.

    ``last_artifact_path`` is the newest after-screenshot of the current tool call, or ``None``. The
    tool executor clears it before a call and reads it after. A backend that takes none leaves it ``None``.
    """

    last_artifact_path: str | None

    async def read(self) -> StructureSnapshot: ...

    async def act(self, control: RawControl, op: str, value: str | None) -> ActResult:
        """``op`` is one of ``OPS``."""
        ...
