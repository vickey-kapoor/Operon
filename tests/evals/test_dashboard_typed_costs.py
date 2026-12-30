"""dashboard/schema/typed_costs.sql applied to a real Postgres (KAN-648). All figures are made up."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

SCHEMA_SQL = Path(__file__).resolve().parents[2] / "dashboard" / "schema" / "typed_costs.sql"


@pytest.mark.skipif(not os.getenv("OPERON_TEST_DATABASE_URL"), reason="no test database")
def test_the_typed_costs_schema_applies_twice_and_only_the_site_tables_are_granted() -> None:
    psycopg = pytest.importorskip("psycopg")
    base = os.environ["OPERON_TEST_DATABASE_URL"]
    sql = SCHEMA_SQL.read_text(encoding="utf-8")
    # A role belongs to the whole server and other test files grant to it when it exists, so it is left in place.
    with psycopg.connect(base) as conn:
        conn.execute(
            "DO $$ BEGIN IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'dashboard_ro') "
            "THEN CREATE ROLE dashboard_ro; END IF; END $$"
        )
        conn.execute("DROP SCHEMA IF EXISTS typed_costs_test CASCADE")
        conn.execute("CREATE SCHEMA typed_costs_test")
    try:
        url = f"{base}{'&' if '?' in base else '?'}options=-csearch_path%3Dtyped_costs_test"
        with psycopg.connect(url) as conn:
            conn.execute(sql)
            conn.execute("INSERT INTO typed_bill (month, value) VALUES ('2026-12', '{\"month\": \"2026-12\"}')")
            conn.commit()
            conn.execute(sql)  # applying it again keeps what was written
            assert conn.execute("SELECT month, saved_at IS NOT NULL FROM typed_bill").fetchall() == [("2026-12", True)]
            granted = {
                table: conn.execute(
                    "SELECT has_table_privilege('dashboard_ro', %s, 'SELECT'), "
                    "has_table_privilege('dashboard_ro', %s, 'INSERT')",
                    (table, table),
                ).fetchone()
                for table in ("typed_bill", "lost_calls", "cost_log")
            }
        assert granted == {"typed_bill": (True, False), "lost_calls": (True, False), "cost_log": (False, False)}
    finally:
        with psycopg.connect(base) as conn:
            conn.execute("DROP SCHEMA typed_costs_test CASCADE")
