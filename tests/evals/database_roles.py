"""Make a Postgres role in a test. A role belongs to the whole server, so test files that run side by side share it."""
from __future__ import annotations

from typing import Any


def make_role(conn: Any, name: str) -> None:
    """Make the role unless it exists. Looking first and then making it fails when another connection makes it in
    between, so this makes it and accepts only "it already exists" as an answer. The caller commits."""
    conn.execute(
        f'DO $$ BEGIN CREATE ROLE "{name}"; '
        "EXCEPTION WHEN duplicate_object OR unique_violation THEN NULL; END $$"
    )
