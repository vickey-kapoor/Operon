"""Find an executor's structure backend.

To plug a backend in, give your executor a `structure_backend` attribute (property or plain attribute) that returns a StructureBackend or None. Controls get ids a1, a2, ... assigned by Operon per read_controls call; backends never make ids.
"""

from __future__ import annotations

from typing import Any

from operon.agent.structure.backend import StructureBackend


def backend_of(executor: Any) -> StructureBackend | None:
    return getattr(executor, "structure_backend", None)
