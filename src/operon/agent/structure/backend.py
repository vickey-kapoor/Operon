"""The contract between Operon and a structure backend (KAN-270).

A backend reads the labelled controls of the current window or page and acts on one by its
handle. Operon assigns the short ids the model sees; backends only supply stable handles.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

OPS = ("click", "type", "select")


@dataclass(frozen=True)
class RawControl:
    """One control as a backend reports it from ``read()``."""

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


class StructureBackend(Protocol):
    async def read(self) -> StructureSnapshot: ...

    async def act(self, control: RawControl, op: str, value: str | None) -> ActResult:
        """``op`` is one of ``OPS``."""
        ...
