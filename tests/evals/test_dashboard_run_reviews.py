"""dashboard/schema/run_reviews.sql applied to a real Postgres (KAN-681). The review is made up."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

SCHEMA_SQL = Path(__file__).resolve().parents[2] / "dashboard" / "schema" / "run_reviews.sql"


@pytest.mark.skipif(not os.getenv("OPERON_TEST_DATABASE_URL"), reason="no test database")
def test_the_run_reviews_schema_applies_twice_and_the_site_may_only_read() -> None:
    psycopg = pytest.importorskip("psycopg")
    base = os.environ["OPERON_TEST_DATABASE_URL"]
    sql = SCHEMA_SQL.read_text(encoding="utf-8")
    # A role belongs to the whole server and other test files grant to it when it exists, so it is left in place.
    with psycopg.connect(base) as conn:
        conn.execute(
            "DO $$ BEGIN IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'dashboard_ro') "
            "THEN CREATE ROLE dashboard_ro; END IF; END $$"
        )
        conn.execute("DROP SCHEMA IF EXISTS run_reviews_test CASCADE")
        conn.execute("CREATE SCHEMA run_reviews_test")
    try:
        url = f"{base}{'&' if '?' in base else '?'}options=-csearch_path%3Drun_reviews_test"
        with psycopg.connect(url) as conn:
            conn.execute(sql)
            conn.execute("INSERT INTO run_reviews (run_ids, entry) VALUES ('77,78', '{\"tasks\": []}')")
            conn.commit()
            conn.execute(sql)  # applying it again keeps what was written
            assert conn.execute("SELECT run_ids, entry FROM run_reviews").fetchall() == [("77,78", {"tasks": []})]
            granted = conn.execute(
                "SELECT has_table_privilege('dashboard_ro', 'run_reviews', 'SELECT'), "
                "has_table_privilege('dashboard_ro', 'run_reviews', 'INSERT')"
            ).fetchone()
        assert granted == (True, False)
    finally:
        with psycopg.connect(base) as conn:
            conn.execute("DROP SCHEMA run_reviews_test CASCADE")
