"""Two test files may make the same Postgres role at the same moment (KAN-681)."""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from tests.evals.database_roles import make_role

ROLE = "make_role_test"


@pytest.mark.skipif(not os.getenv("OPERON_TEST_DATABASE_URL"), reason="no test database")
def test_two_connections_may_make_the_same_role_at_once() -> None:
    psycopg = pytest.importorskip("psycopg")
    base = os.environ["OPERON_TEST_DATABASE_URL"]
    with psycopg.connect(base, autocommit=True) as watcher:
        watcher.execute(f"DROP ROLE IF EXISTS {ROLE}")
        try:
            with ThreadPoolExecutor(1) as pool, psycopg.connect(base) as second, psycopg.connect(base) as first:
                make_role(first, ROLE)  # not committed, so the second connection cannot see it yet
                made = pool.submit(make_role, second, ROLE)
                deadline = time.monotonic() + 30
                while not watcher.execute(
                    "SELECT 1 FROM pg_stat_activity WHERE pid = %s AND wait_event_type = 'Lock'",
                    (second.info.backend_pid,),
                ).fetchone():
                    assert not made.done() and time.monotonic() < deadline, "the second connection never waited"
                    time.sleep(0.01)
                first.commit()
                made.result(timeout=30)
                second.commit()
                make_role(second, ROLE)  # and once more when it is plainly there
            assert watcher.execute("SELECT count(*) FROM pg_roles WHERE rolname = %s", (ROLE,)).fetchone() == (1,)
        finally:
            watcher.execute(f"DROP ROLE IF EXISTS {ROLE}")
