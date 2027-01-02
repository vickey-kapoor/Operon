"""Does a paid run fit in the month's $100 (evals/month_budget.py, KAN-713)? Every id and amount is made up."""
from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from collections.abc import Iterator
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from random import Random
from typing import Any

import pytest

from evals import cloud_bill
from evals import month_budget as mb
from evals.dashboard import RUN_COSTS_SCHEMA, SCHEMA, import_run_cost
from evals.run_costs import VM_START_JOB, VM_STOP_JOB, VM_USD_PER_HOUR

ROOT = Path(__file__).resolve().parents[2]
CASES = json.loads((ROOT / "dashboard" / "tests" / "fixtures" / "month-total.json").read_text(encoding="utf-8"))["cases"]
NOW = datetime(2026, 12, 26, 18, 0, tzinfo=timezone.utc)
DB = os.getenv("OPERON_TEST_DATABASE_URL")


def answer(capsys, argv: list[str], **kwargs: Any) -> bool:
    """Run the command and hold it to its one line."""
    code = mb.main(argv, **kwargs)
    said = capsys.readouterr()
    assert (said.out + said.err, code) in {("fits\n", 0), ("does not fit\n", 1)}
    return code == 0


def days(first: str, last: str) -> list[date]:
    start, end = date.fromisoformat(first), date.fromisoformat(last)
    return [start + timedelta(n) for n in range((end - start).days + 1)]


# ---------- without a database ----------

def unused(url: str) -> Any:
    raise AssertionError("the database must not be opened")


@pytest.mark.parametrize("limit", ["0", "0.0", "-1", "nan", "inf", "1e3", "", "ten", "10000", "1,5", "$5", "5 ", "\u0665"])
def test_a_bad_limit_does_not_fit(capsys, limit: str) -> None:
    assert not answer(capsys, ["--try", "--limit-usd", limit], env={"DATABASE_URL": "x"}, connect=unused)


@pytest.mark.parametrize("argv", [
    [], ["--try"], ["--limit-usd", "5"], ["--try", "--run-id", "7", "--limit-usd", "5"],
    ["--run-id", "0", "--limit-usd", "5"], ["--run-id", "-7", "--limit-usd", "5"], ["--run-id", "7x", "--limit-usd", "5"],
    ["--run-id", str(2**63), "--limit-usd", "5"], ["--try", "--limit", "5"], ["--try", "--limit-usd", "5", "--secret=abc"],
    ["--help", "--limit-usd", "nan"], ["--try", "--limit-usd", "5", "-h"],
])
def test_bad_arguments_do_not_fit(capsys, argv: list[str]) -> None:
    assert not answer(capsys, argv, env={"DATABASE_URL": "x"}, connect=unused)


def test_without_a_database_url_it_does_not_fit(capsys) -> None:
    assert not answer(capsys, ["--try", "--limit-usd", "5"], env={}, connect=unused)


def test_help_alone_works(capsys) -> None:
    assert mb.main(["--help"]) == 0
    assert "--limit-usd" in capsys.readouterr().out


def test_an_unreachable_database_is_tried_three_times_and_says_one_line(capsys) -> None:
    tries, waits = [], []

    def down(url: str) -> Any:
        tries.append(url)
        print("connecting to", url)
        raise OSError(f"cannot reach {url}")

    assert not answer(capsys, ["--run-id", "7", "--limit-usd", "5"], env={"DATABASE_URL": "postgres://u:pw@host/db"},
                      connect=down, sleep=waits.append)
    assert len(tries) == 3 and waits == [5, 15]


def test_an_error_that_cannot_pass_is_not_tried_again(capsys) -> None:
    waits: list[float] = []

    def broken(url: str) -> Any:
        raise KeyError(url)

    assert not answer(capsys, ["--try", "--limit-usd", "5"], env={"DATABASE_URL": "x"}, connect=broken,
                      sleep=waits.append)
    assert waits == []


def test_a_failure_then_success_on_the_third_try_fits(capsys, monkeypatch) -> None:
    tries, waits, closed = [], [], []

    class Conn:
        def close(self) -> None:
            closed.append(True)

    def connect(url: str) -> Conn:
        tries.append(url)
        if len(tries) < 3:
            raise OSError("down")
        return Conn()

    monkeypatch.setattr(mb, "check", lambda *args: True)
    assert answer(capsys, ["--try", "--limit-usd", "5"], env={"DATABASE_URL": "x"}, connect=connect, sleep=waits.append)
    assert waits == [5, 15] and closed == [True]


def test_the_gemini_services_and_the_lag_are_the_cost_tabs() -> None:
    bill_js = (ROOT / "dashboard" / "server" / "bill.js").read_text(encoding="utf-8")
    listed = re.search(r"const GEMINI = new Set\(\[(.*?)\]\);", bill_js)
    assert listed and set(json.loads(f"[{listed[1]}]")) == mb.GEMINI
    assert f"const LAG_DAYS = {mb.LAG_DAYS};" in bill_js


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_the_month_total_is_never_below_the_cost_tabs(case: dict) -> None:
    now = datetime.fromisoformat(case["today"].replace("Z", "+00:00"))
    rows = [{"provider": r["provider"], "service": r["service"], "day": day,
             "usd": Decimal(str(r["usd"])) if n == 0 else Decimal(0)}
            for r in case["rows"] if r.get("month", "2026-12") == "2026-12"
            for n, day in enumerate(days(r["from"], r["to"]))]
    if case.get("python_refuses"):
        with pytest.raises(mb.Unknown, match="a cost that is not known"):
            mb.tab_part(case["items"], rows, "2026-12", now)
        return
    found = mb.tab_part(case["items"] or [], rows, "2026-12", now)
    assert found >= Decimal(str(case["tab_usd"]))
    assert found == Decimal(str(case.get("python_usd", case["tab_usd"])))


def run_row(run_id: int = 1, **more: Any) -> dict:
    """A finished run whose cost is known in full, as the RUNS query gives it."""
    return {"run_id": run_id, "recorded": True, "conclusion": "success", "created_at": NOW - timedelta(days=5),
            "first_job_at": None, "finished_at": NOW - timedelta(days=5), "vm": None, "vm_usd_per_hour": None,
            "vm_cost_usd": Decimal(0), "model_cost_usd": Decimal(4), "model_cost_gaps": [], "has_lost": False,
            "lost": None, "in_cloud": False, "set_aside": False, "month": None, "limit_usd": None, "google_vm": None,
            "set_at": None, "real_usd": None, **more}


def aside(limit: int = 30, month: str = "2026-12", **more: Any) -> dict:
    return {"set_aside": True, "month": month, "limit_usd": Decimal(limit), "google_vm": False,
            "set_at": NOW - timedelta(days=1), **more}


def model_items(gemini: float = 1000, claude: float = 0, gpt: float = 0) -> list[dict]:
    return [{"group": "Model APIs", "item": name, "usd": usd, "counted": True}
            for name, usd in (("Gemini", gemini), ("Claude", claude), ("GPT", gpt))]


def sums(*runs: dict) -> tuple[Decimal, Decimal]:
    settled, _, others = mb.run_sums(list(runs), "2026-12", ([], None), NOW)
    return settled, others


def test_a_runs_model_cost_is_its_full_cost_or_its_limit() -> None:
    gap = {"model_cost_gaps": ["cells_without_report"]}
    assert sums(run_row()) == (4, 0)
    assert sums(run_row(**aside())) == (4, 0)  # the real cost replaces the limit
    assert sums(run_row(**aside(), **gap)) == (0, 30)
    assert sums(run_row(**aside(limit=2), **gap)) == (0, 4)  # the known part is already over the limit
    assert sums(run_row(**aside(), **gap, real_usd=Decimal(6))) == (6, 0)
    assert sums(run_row(**aside(), model_cost_gaps=None)) == (0, 30)
    assert sums(run_row(**aside(), model_cost_usd=None)) == (0, 30)
    assert sums(run_row(**aside(), conclusion=None)) == (0, 30)  # the import had not seen it finish
    assert sums(run_row(**aside(), model_cost_usd=None, model_cost_gaps=["no_paid_task_ran"])) == (0, 0)


def test_a_lost_calls_entry_settles_that_gap_only() -> None:
    entry = {"has_lost": True, "lost": {"usd": 1.5, "count": 2}}
    assert sums(run_row(model_cost_gaps=["lost_calls"], **entry)) == (Decimal("5.5"), 0)
    assert sums(run_row(**aside(), model_cost_gaps=["lost_calls", "from_notes"], **entry)) == (0, 30)
    for bad in ({"usd": 1, "count": 0}, {"usd": -1, "count": 1}, {"usd": "1", "count": 1}, {"usd": 1, "count": 1.5},
                {"usd": 1, "count": True}, {"usd": 1, "count": 1, "note": 3}, [1], None):
        with pytest.raises(mb.Unknown):
            sums(run_row(has_lost=True, lost=bad))


def test_an_unknown_cost_with_no_limit_on_record_refuses() -> None:
    for run in (run_row(model_cost_gaps=["no_report"]), run_row(conclusion=None),
                run_row(model_cost_usd=Decimal("nan")), run_row(created_at=None)):
        with pytest.raises(mb.Unknown):
            sums(run)


def test_the_machine_counts_until_the_clouds_records_give_its_share() -> None:
    vm = {"vm": "operon-osworld (n2-standard-4)", "vm_cost_usd": Decimal("0.75")}
    assert mb.unbilled_machine_cost(run_row(**vm), NOW) == Decimal("0.75")
    assert mb.unbilled_machine_cost(run_row(**vm, in_cloud=True), NOW) == 0
    unseen = {"vm": vm["vm"], "vm_cost_usd": None, "vm_usd_per_hour": Decimal("0.5")}  # no span here: just the allowance
    assert mb.unbilled_machine_cost(run_row(**unseen), NOW) == mb.GOOGLE_VM_USD
    with pytest.raises(mb.Unknown, match="price is not known"):
        mb.machine_cost(run_row(vm="self-hosted runner", vm_cost_usd=None), NOW)
    assert mb.unbilled_machine_cost(run_row(), NOW) == 0
    assert mb.unbilled_machine_cost(run_row(recorded=False, google_vm=True), NOW) == mb.GOOGLE_VM_USD
    assert mb.unbilled_machine_cost(run_row(recorded=False, google_vm=False), NOW) == 0
    # In full, whatever the records hold.
    assert mb.machine_cost(run_row(**vm, in_cloud=True), NOW) == Decimal("0.75")
    assert mb.machine_cost(run_row(**unseen, in_cloud=True), NOW) == mb.GOOGLE_VM_USD
    assert mb.machine_cost(run_row(in_cloud=True), NOW) == 0


def test_what_is_added_to_the_cost_tab_takes_a_machine_the_records_hold() -> None:
    vm = {"vm": "operon-osworld (n2-standard-4)", "vm_cost_usd": Decimal(2)}
    gap = {"model_cost_gaps": ["cells_without_report"]}
    before = NOW - timedelta(days=10)  # the bill was typed before the run ended
    after = NOW - timedelta(days=1)  # LAG_DAYS or more after it ended: the typed bill holds its models

    def all_three(run: dict, typed_at: datetime | None = before) -> tuple[Decimal, Decimal, Decimal]:
        return mb.run_sums([run], "2026-12", (model_items(), typed_at), NOW)

    # (the records' side, added to the Cost tab, set aside)
    assert all_three(run_row(**vm, in_cloud=True)) == (4, 6, 0)
    assert all_three(run_row(**vm, in_cloud=True), None) == (4, 6, 0)
    assert all_three(run_row(**vm)) == (6, 6, 0)
    assert all_three(run_row(**aside(), **vm, **gap, in_cloud=True)) == (0, 2, 30)
    assert all_three(run_row(**aside(), **vm, **gap, in_cloud=True), None) == (0, 2, 30)
    assert all_three(run_row(**aside(), **vm, **gap)) == (0, 0, 32)
    assert all_three(run_row(**aside(), **vm, **gap, in_cloud=True), after) == (0, 0, 30)  # over before it was typed
    # Over before the bill was typed: a machine the records have not given may be missing from it.
    assert all_three(run_row(**vm), after) == (6, 2, 0)
    assert all_three(run_row(**vm, in_cloud=True), after) == (4, 0, 0)
    # Over on a day the records did not surely cover when the bill was typed: beside the bill.
    recent = run_row(**vm, in_cloud=True, finished_at=datetime(2026, 12, 23, 0, 0, tzinfo=timezone.utc))
    assert all_three(recent, NOW) == (4, 6, 0)
    sure = run_row(**vm, in_cloud=True, finished_at=datetime(2026, 12, 22, 23, 59, tzinfo=timezone.utc))
    assert all_three(sure, NOW) == (4, 0, 0)
    # An earlier month's run that may still be going.
    assert all_three(run_row(**aside(month="2026-11"), **vm, conclusion=None, finished_at=None, in_cloud=True)) == (0, 2, 30)


def test_a_run_not_finished_on_record_may_have_spent_up_to_35_days_after_it_started() -> None:
    open_run = {"recorded": False, "conclusion": None, "created_at": None, "finished_at": None}
    old = aside(month="2026-11")
    assert sums(run_row(**open_run, **old)) == (0, 30)
    assert sums(run_row(**open_run, **{**old, "set_at": datetime(2026, 10, 20, tzinfo=timezone.utc)})) == (0, 0)
    over = run_row(model_cost_gaps=["no_report"], finished_at=datetime(2026, 11, 30, tzinfo=timezone.utc), **old)
    assert sums(over) == (0, 0)
    assert sums(run_row(**open_run, **old, real_usd=Decimal(3))) == (3, 0)  # typed, with no record: both months
    assert sums(run_row(**open_run, **aside(month="2027-01"))) == (0, 0)
    # One of the month before with no limit on record refuses too.
    started = datetime(2026, 11, 30, tzinfo=timezone.utc)
    with pytest.raises(mb.Unknown, match="no limit on record"):
        sums(run_row(conclusion=None, created_at=started, finished_at=None))
    assert sums(run_row(created_at=started, finished_at=started)) == (0, 0)
    assert sums(run_row(created_at=started, finished_at=None)) == (4, 0)  # finished, with no end on record


def test_a_month_ends_at_midnight_in_chicago() -> None:
    assert sums(run_row(created_at=datetime(2027, 1, 1, 5, 59, tzinfo=timezone.utc))) == (4, 0)
    assert sums(run_row(created_at=datetime(2027, 1, 1, 6, 0, tzinfo=timezone.utc))) == (0, 0)
    november = datetime(2026, 12, 1, 5, 59, tzinfo=timezone.utc)
    assert sums(run_row(created_at=november, finished_at=november)) == (0, 0)


def test_a_run_counts_in_full_in_every_month_it_touched() -> None:
    ends = {"created_at": datetime(2027, 1, 1, 5, 0, tzinfo=timezone.utc),  # December in Chicago
            "finished_at": datetime(2027, 1, 1, 7, 0, tzinfo=timezone.utc)}
    for month in ("2026-12", "2027-01"):
        assert mb.run_sums([run_row(**ends)], month, ([], None), NOW)[0] == 4
        assert mb.run_sums([run_row(**ends, **aside())], month, ([], None), NOW)[0] == 4
        assert mb.run_sums([run_row(**ends, **aside(), model_cost_gaps=["no_report"])], month, ([], None), NOW)[2] == 30
        with pytest.raises(mb.Unknown, match="no limit on record"):
            mb.run_sums([run_row(**ends, model_cost_gaps=["no_report"])], month, ([], None), NOW)
    assert mb.run_sums([run_row(**ends)], "2027-02", ([], None), NOW) == (0, 0, 0)


def test_a_run_added_or_an_amount_raised_never_lowers_what_counts() -> None:
    random = Random(713)

    def ago() -> datetime:
        return NOW - timedelta(days=random.randrange(40))

    amounts = ("limit_usd", "model_cost_usd", "vm_cost_usd", "real_usd")

    def one() -> dict:
        over = random.random() < 0.7
        return run_row(**aside(random.randrange(50), random.choice(["2026-11", "2026-12"]), set_at=ago()),
                       conclusion="success" if over else None, created_at=ago(), vm="operon-osworld", vm_usd_per_hour=Decimal("0.2"),
                       finished_at=ago() if over else None, model_cost_usd=Decimal(random.randrange(40)),
                       vm_cost_usd=random.choice([None, Decimal(random.randrange(5))]), in_cloud=random.random() < 0.5,
                       model_cost_gaps=random.choice([[], ["no_report"]]),
                       real_usd=random.choice([None, None, Decimal(random.randrange(40))]))

    for _ in range(300):
        runs, typed_at = [one() for _ in range(random.randrange(4))], random.choice([None, ago()])
        tab, records = Decimal(random.randrange(90)), Decimal(random.randrange(90))
        items = random.choice([[], model_items(random.randrange(60))])

        def counts(picked: list[dict]) -> Decimal:
            settled, since_bill, others = mb.run_sums(picked, "2026-12", (items, typed_at), NOW)
            return max(tab + since_bill, records + settled) + others

        assert counts([*runs, one()]) >= counts(runs)
        for run in runs:
            raised = {k: run[k] + 1 for k in amounts if run[k] is not None}
            assert counts([{**r, **raised} if r is run else r for r in runs]) >= counts(runs)


@pytest.mark.parametrize("change", [{"item": "Other model"}, {"usd": None}, {"counted": False}, {"group": "Other"}])
def test_a_run_is_left_out_of_the_month_only_when_every_model_item_is_typed(change: dict) -> None:
    run = run_row(finished_at=NOW - timedelta(days=11))
    typed_at = NOW - timedelta(days=1)
    assert mb.run_sums([run], "2026-12", (model_items(), typed_at), NOW)[1] == 0
    for n in range(3):
        items = model_items()
        items[n].update(change)
        assert mb.run_sums([run], "2026-12", (items, typed_at), NOW)[1] == 4


def test_only_runs_over_after_the_bill_was_typed_are_added_to_it() -> None:
    runs = [run_row(1), run_row(2, finished_at=NOW - timedelta(days=2)), run_row(3, finished_at=None, real_usd=Decimal(2))]
    assert mb.run_sums(runs, "2026-12", (model_items(), NOW), NOW)[:2] == (10, 6)
    assert mb.run_sums(runs, "2026-12", ([], None), NOW)[:2] == (10, 10)


def disk(day: date, usd: str, **more: Any) -> dict:
    return {"provider": "google", "month": f"{day:%Y-%m}", "day": day, "grain": "day", "service": "Compute Engine",
            "sku": "SSD backed PD Capacity", "usd": Decimal(usd), **more}


def test_cloud_ahead_is_the_median_fixed_day_for_every_day_not_billed() -> None:
    rows = [disk(day, "1") for day in days("2026-12-01", "2026-12-22") if day.day != 5]
    # Left out: VM hours, Gemini, the newest days (not all in yet) and one odd day.
    rows += [disk(date(2026, 12, 22), "40", grain="hour", sku="N2 Instance Core"),
             disk(date(2026, 12, 21), "40", service="Gemini API"), disk(date(2026, 12, 23), "0.25"),
             disk(date(2026, 12, 20), "9")]
    # Dec 5 is a hole and Dec 24 to 31 are not billed: 9 days of 1. Dec 23 is partial: 0.75 more.
    assert mb.cloud_ahead(rows, "2026-12", NOW) == Decimal("9.75")
    # A new month: the whole of it.
    assert mb.cloud_ahead(rows, "2027-01", datetime(2027, 1, 1, 12, tzinfo=timezone.utc)) == 31
    azure = [disk(day, "2", provider="azure", service="Storage") for day in days("2026-12-01", "2026-12-22")]
    azure += [disk(day, "50", provider="azure", service="Virtual Machines") for day in days("2026-12-01", "2026-12-22")]
    assert mb.cloud_ahead(rows + azure, "2026-12", NOW) == Decimal("9.75") + 18
    for stale in ([], [disk(date(2026, 11, 11), "1")], [disk(date(2026, 12, 24), "1")], azure):
        with pytest.raises(mb.Unknown, match="no recent Google bill"):
            mb.cloud_ahead(stale, "2026-12", NOW)


def test_an_azure_bill_that_stopped_coming_refuses_and_none_at_all_counts_nothing() -> None:
    google = [disk(day, "0") for day in days("2026-12-01", "2026-12-22")]
    old = [disk(date(2026, 11, 11), "2", provider="azure", service="Storage")]
    with pytest.raises(mb.Unknown, match="no recent Azure bill"):
        mb.cloud_ahead(google + old, "2026-12", NOW)
    assert mb.cloud_ahead(google, "2026-12", NOW) == 0
    machines = [disk(date(2026, 11, 11), "2", provider="azure", service="Virtual Machines")]  # not a fixed cost
    assert mb.cloud_ahead(google + machines, "2026-12", NOW) == 0


# ---------- with a real Postgres ----------

class Db:
    def __init__(self, url: str, psycopg: Any) -> None:
        self.url, self.psycopg = url, psycopg

    def __call__(self, sql: str, params: Any = None) -> list:
        with self.psycopg.connect(self.url) as conn:
            cursor = conn.execute(sql, params)
            return cursor.fetchall() if cursor.description else []

    def run(self, run_id: int, **more: Any) -> None:
        row = {"run_id": run_id, "conclusion": "success", "created_at": NOW - timedelta(days=5),
               "finished_at": NOW - timedelta(days=5), "vm_cost_usd": 0, "model_cost_usd": 4, "model_cost_gaps": [],
               **more}
        row["model_cost_gaps"] = json.dumps(row["model_cost_gaps"])
        self(f"INSERT INTO run_costs ({', '.join(row)}) VALUES ({', '.join('%s' for _ in row)}) "
             f"ON CONFLICT (run_id) DO UPDATE SET {', '.join(f'{c} = EXCLUDED.{c}' for c in row if c != 'run_id')}",
             list(row.values()))

    def cloud(self, day: date, usd: float, sku: str = "SSD backed PD Capacity", grain: str = "day",
              service: str = "Compute Engine") -> None:
        self("INSERT INTO cloud_costs (provider, usage_month, usage_day, usage_start, grain, project, service, sku, "
             "resource, usd, credit_usd, fetched_at) VALUES ('google', %s, %s, %s, %s, 'p', %s, %s, 'r', %s, 0, now())",
             (f"{day:%Y-%m}", day, datetime(*day.timetuple()[:3], tzinfo=timezone.utc), grain, service, sku, usd))

    def typed(self, usd: float, month: str = "2026-12", **more: Any) -> None:
        value = {"month": month, "updated_at": "2026-12-25T00:00:00Z", "cap_usd": 100,
                 "items": [{"group": "Other", "item": "Example tool", "usd": usd, "counted": True}], **more}
        self("INSERT INTO typed_bill (month, value) VALUES (%s, %s::jsonb) "
             "ON CONFLICT (month) DO UPDATE SET value = EXCLUDED.value", (month, json.dumps(value)))

    def held(self) -> list:
        return self("SELECT run_id, month, limit_usd, google_vm FROM paid_run_budget ORDER BY run_id")

    def last(self) -> tuple:
        return self("SELECT run_id, fits, reason, sums FROM month_budget_checks ORDER BY id DESC LIMIT 1")[0]

    def ask(self, capsys, limit: str, run_id: int | None = None, *more: str, now: datetime = NOW) -> bool:
        which = ["--try"] if run_id is None else ["--run-id", str(run_id)]
        return answer(capsys, [*which, "--limit-usd", limit, *more], env={"DATABASE_URL": self.url}, now=now,
                      sleep=lambda seconds: None)


@pytest.fixture
def db() -> Iterator[Db]:
    if not DB:
        pytest.skip("no test database")
    psycopg = pytest.importorskip("psycopg")
    schema = f"month_budget_{uuid.uuid4().hex}"
    with psycopg.connect(DB) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
    try:
        found = Db(f"{DB}{'&' if '?' in DB else '?'}options=-csearch_path%3D{schema}", psycopg)
        found(RUN_COSTS_SCHEMA)
        found(cloud_bill.SCHEMA)
        found((ROOT / "dashboard" / "schema" / "typed_costs.sql").read_text(encoding="utf-8"))
        found.cloud(date(2026, 12, 20), 0)  # a recent Google bill with nothing fixed to come
        yield found
    finally:
        with psycopg.connect(DB) as conn:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")


def test_exactly_100_fits_and_a_cent_more_does_not(capsys, db: Db) -> None:
    db.typed(60)
    assert db.ask(capsys, "40", 7)
    assert db.held() == [(7, "2026-12", 40, False)]
    assert not db.ask(capsys, "40.01", 8)
    assert not db.ask(capsys, "0.01", 8)
    assert len(db.held()) == 1
    run_id, fits, reason, found = db.last()
    assert (run_id, fits, reason) == (8, False, "over the cap")
    assert {name: Decimal(usd) for name, usd in found.items()} == {
        "cap": 100, "this_run": Decimal("0.01"), "others": 40, "used": 60, "cloud_ahead": 0}


def test_the_schema_file_applies_again_over_the_programs_tables(capsys, db: Db) -> None:
    assert db.ask(capsys, "5", 7)
    db(mb.SCHEMA_SQL.read_text(encoding="utf-8"))
    assert db.held() == [(7, "2026-12", 5, False)]


def test_the_same_run_asked_twice_is_held_once(capsys, db: Db) -> None:
    assert db.ask(capsys, "60", 7)
    assert db.ask(capsys, "60", 7)
    assert db.ask(capsys, "10", 7)  # the larger limit stays
    assert db.held() == [(7, "2026-12", 60, False)]
    assert db.ask(capsys, "40", 8)  # run 7 counts once
    assert not db.ask(capsys, "60.01", 7)  # a refusal leaves the row as it was
    assert db.held()[0] == (7, "2026-12", 60, False)


def test_the_google_vm_adds_its_cost_and_stays_on_the_run(capsys, db: Db) -> None:
    db.typed(60)
    assert not db.ask(capsys, "36.51", 7, "--google-vm")
    assert db.ask(capsys, "36.5", 7, "--google-vm")
    assert db.ask(capsys, "1", 7)
    assert db.held() == [(7, "2026-12", Decimal("36.5"), True)]
    assert db.last()[3]["this_run"] == "40.00"


def test_a_try_sets_nothing_aside(capsys, db: Db) -> None:
    assert db.ask(capsys, "100")
    assert db.held() == []
    assert db.last()[:3] == (None, True, None)


def test_two_checks_at_once_cannot_both_take_the_room(db: Db) -> None:
    class Slow:
        """Waits after reading the runs, so both would read the same room without the lock."""

        def __init__(self, conn: Any) -> None:
            self.conn = conn

        def execute(self, sql: str, params: Any = None) -> Any:
            cursor = self.conn.execute(sql, params)
            if sql == mb.RUNS:
                time.sleep(0.2)
            return cursor

        def commit(self) -> None:
            self.conn.commit()

    def ask(run_id: int) -> None:
        conn = mb.connect(db.url)
        try:
            both.wait()
            found.append(mb.check(Slow(conn), run_id, Decimal(60), False, NOW))
        finally:
            conn.close()

    db(mb.SCHEMA_SQL.read_text(encoding="utf-8"))
    for round_ in range(3):
        db("DELETE FROM paid_run_budget")
        both, found = threading.Barrier(2), []
        threads = [threading.Thread(target=ask, args=(10 * round_ + n,)) for n in (1, 2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        assert sorted(found) == [False, True]
        assert len(db.held()) == 1


def test_an_unknown_cost_keeps_the_limit_until_the_real_cost_is_typed(capsys, db: Db) -> None:
    assert db.ask(capsys, "60", 7)
    db.run(7, model_cost_gaps=["cells_without_report"])
    assert not db.ask(capsys, "41", 8)
    assert not db.ask(capsys, "1", 7)  # the run is over
    assert db.last()[2] == "the run is over"
    db("UPDATE paid_run_budget SET real_usd = 5 WHERE run_id = 7")
    assert db.ask(capsys, "95", 8)
    assert not db.ask(capsys, "1", 7)


def test_the_real_cost_replaces_the_limit(capsys, db: Db) -> None:
    for run_id in (7, 8, 9):
        assert db.ask(capsys, "30", run_id)
    db.run(7)  # finished, with its cost in full
    db.run(8, model_cost_gaps=["lost_calls"])
    db("INSERT INTO lost_calls (run_id, entry) VALUES ('8', '{\"usd\": 1, \"count\": 1}')")
    db.run(9, model_cost_usd=None, model_cost_gaps=["no_paid_task_ran"])  # refused before any paid task
    assert db.ask(capsys, "91", 10)
    assert db.last()[3]["others"] == "0"
    assert not db.ask(capsys, "91.01", 11)


def test_a_run_with_no_limit_and_no_full_cost_refuses_until_it_is_typed(capsys, db: Db) -> None:
    db.run(7, model_cost_gaps=["no_report"])
    assert not db.ask(capsys, "1", 8)
    assert db.last()[2] == "run 7 has no full cost and no limit on record"
    db("INSERT INTO paid_run_budget (run_id, month, limit_usd, real_usd) VALUES (7, '2026-12', 3, 3)")
    assert db.ask(capsys, "97", 8)


def test_a_new_month_starts_fresh_but_owes_the_whole_months_fixed_cost(capsys, db: Db) -> None:
    for day in days("2026-12-15", "2026-12-22"):
        db.cloud(day, 1)
    db.typed(90)
    db.run(7, model_cost_usd=50)
    january = datetime(2027, 1, 1, 12, tzinfo=timezone.utc)
    assert db.ask(capsys, "69", now=january)
    assert not db.ask(capsys, "69.01", now=january)
    assert not db.ask(capsys, "69", now=datetime(2027, 1, 1, 5, 59, tzinfo=timezone.utc))  # still December


def test_one_months_own_cap_and_not_the_typed_one(capsys, db: Db, monkeypatch) -> None:
    db.typed(0, cap_usd=1000)
    assert not db.ask(capsys, "101")
    monkeypatch.setattr(mb, "MONTH_CAPS_USD", {"2026-12": Decimal(150)})
    assert db.ask(capsys, "150")
    assert not db.ask(capsys, "101", now=datetime(2027, 1, 2, tzinfo=timezone.utc))


def test_the_larger_of_the_cost_tab_and_the_records_counts(capsys, db: Db) -> None:
    db.typed(70)  # the tab: 70 typed and the cloud's records
    db.run(7, model_cost_usd=20, finished_at=datetime(2026, 12, 25, 12, tzinfo=timezone.utc))  # after the bill
    assert db.ask(capsys, "10")
    assert db.last()[3]["used"] == "90.00"
    db.typed(0, items=model_items(55))
    db.cloud(date(2026, 12, 21), 50, sku="Tokens", service="Gemini API")
    db.run(8, model_cost_usd=55, finished_at=NOW - timedelta(days=11))  # the typed bill holds it
    assert not db.ask(capsys, "1")
    assert Decimal(db.last()[3]["used"]) == 125  # the records' side has both runs and the records


def test_cloud_cost_and_a_runs_vm(capsys, db: Db) -> None:
    db.run(7, model_cost_usd=0, vm="operon-osworld (n2-standard-4)", vm_cost_usd=2)
    assert db.ask(capsys, "98")
    assert not db.ask(capsys, "98.01")
    db("INSERT INTO cloud_run_costs (run_id, vm_usd, billed_through) VALUES (7, 1.5, '2026-12-27T00:00:00Z')")
    db.cloud(date(2026, 12, 21), 1.5, sku="N2 Instance Core", grain="hour")
    # The records' side has 1.5, once. The Cost tab's side has it and the run's machine in full: twice, on purpose.
    assert db.ask(capsys, "96.5")
    assert not db.ask(capsys, "96.51")
    assert db.last()[3]["used"] == "3.50"


def test_a_hole_in_the_records_does_not_lose_a_later_runs_machine(capsys, db: Db) -> None:
    db.typed(0, items=[{"group": "Cloud", "item": "Google Cloud", "usd": 70, "counted": True}])
    db.cloud(date(2026, 12, 21), 2, sku="N2 Instance Core", grain="hour")  # most days are missing: 70 stays
    db.run(7, model_cost_usd=5, vm="operon-osworld (n2-standard-4)", vm_cost_usd=2,
           finished_at=datetime(2026, 12, 25, 12, tzinfo=timezone.utc))  # after the bill was typed
    db("INSERT INTO cloud_run_costs (run_id, vm_usd, billed_through) VALUES (7, 2, '2026-12-27T00:00:00Z')")
    assert db.ask(capsys, "23")
    assert Decimal(db.last()[3]["used"]) == 77
    assert not db.ask(capsys, "23.01")


def test_disk_rows_are_no_proof_that_a_runs_machine_was_billed(capsys, db: Db) -> None:
    for day in days("2026-12-01", "2026-12-25"):
        db.cloud(day, 0)
    db.typed(99)
    over = datetime(2026, 12, 21, 12, tzinfo=timezone.utc)  # before the bill was typed
    db.run(7, model_cost_usd=0, vm="operon-osworld (n2-standard-4)", vm_cost_usd=2, created_at=over, first_job_at=over,
           finished_at=over)
    assert not db.ask(capsys, "1")


def test_a_run_asked_again_counts_at_least_what_it_has_spent(capsys, db: Db) -> None:
    db.typed(80)
    assert db.ask(capsys, "10", 7)
    db.run(7, conclusion=None, finished_at=None, model_cost_usd=25)
    db("INSERT INTO lost_calls (run_id, entry) VALUES ('7', '{\"usd\": 5, \"count\": 1}')")
    assert not db.ask(capsys, "10", 7)
    assert Decimal(db.last()[3]["this_run"]) == 30


@pytest.mark.parametrize(("group", "item"), [("Other", "Example tool"), ("Cloud", "Azure"), ("Model APIs", "Gemini")])
def test_a_counted_cost_that_is_not_known_refuses(capsys, db: Db, group: str, item: str) -> None:
    db.typed(0, items=[{"group": group, "item": item, "usd": None, "counted": True}])
    assert not db.ask(capsys, "1")
    assert db.last()[2] == "the typed bill of 2026-12 has a cost that is not known"
    db.typed(0, items=[{"group": group, "item": item, "usd": None, "counted": False}])
    assert db.ask(capsys, "1")


def test_a_run_that_ended_in_the_new_month_counts_in_it(capsys, db: Db) -> None:
    january = datetime(2027, 1, 5, 12, tzinfo=timezone.utc)
    assert db.ask(capsys, "50", 7, now=datetime(2026, 12, 31, 12, tzinfo=timezone.utc))
    db.run(7, model_cost_usd=50, created_at=datetime(2027, 1, 1, 5, tzinfo=timezone.utc),
           finished_at=datetime(2027, 1, 1, 7, tzinfo=timezone.utc))
    assert not db.ask(capsys, "50.01", now=january)
    assert db.ask(capsys, "50", now=january)


TYPED_TODAY = "2026-12-26T12:00:00Z"


def test_a_run_of_the_last_days_counts_beside_a_bill_typed_after_it(capsys, db: Db) -> None:
    for day in days("2026-12-01", "2026-12-23"):  # complete, as far as the Cost tab asks
        db.cloud(day, 58 if day.day == 1 else 0, sku="Tokens", service="Gemini API")
    db.typed(0, updated_at=TYPED_TODAY,
             items=[*model_items(58), {"group": "Other", "item": "Example tool", "usd": 10, "counted": True}])
    db.run(7, model_cost_usd=18, finished_at=NOW - timedelta(days=1))
    assert db.ask(capsys, "14")
    assert Decimal(db.last()[3]["used"]) == 86
    assert not db.ask(capsys, "14.01")


def test_the_machine_of_a_run_of_the_last_days_counts_the_same_way(capsys, db: Db) -> None:
    for day in days("2026-12-01", "2026-12-23"):
        db.cloud(day, 0)
    db.typed(87, updated_at=TYPED_TODAY)
    db.run(7, model_cost_usd=0, vm="operon-osworld (n2-standard-4)", vm_cost_usd=3, finished_at=NOW - timedelta(days=1))
    assert db.ask(capsys, "10")
    assert Decimal(db.last()[3]["used"]) == 90
    assert not db.ask(capsys, "10.01")


def test_a_typed_cost_not_known_refuses_while_its_records_have_days_missing(capsys, db: Db) -> None:
    db.typed(0, items=[{"group": "Cloud", "item": "Google Cloud", "usd": None, "counted": True}])
    assert not db.ask(capsys, "1")  # only Dec 20 is billed: the typed item stays on the Cost tab
    assert db.last()[2] == "the typed bill of 2026-12 has a cost that is not known"
    for day in days("2026-12-01", "2026-12-23"):
        db.cloud(day, 0)
    assert db.ask(capsys, "1")  # complete records replace it


def test_a_bill_dated_later_than_now_refuses(capsys, db: Db) -> None:
    db.typed(1, updated_at="2027-12-25T00:00:00Z")
    assert not db.ask(capsys, "1")
    assert db.last()[2] == "the typed bill of 2026-12 says it was typed later than now"


def test_the_checked_runs_own_machine_counts_when_it_is_above_the_usual(capsys, db: Db) -> None:
    db.run(7, conclusion=None, finished_at=None, model_cost_usd=0, vm="operon-osworld (n2-standard-4)", vm_cost_usd=9)
    assert not db.ask(capsys, "91.01", 7, "--google-vm")
    assert db.ask(capsys, "91", 7)
    assert Decimal(db.last()[3]["this_run"]) == 100


def test_a_paid_job_that_lost_its_runner_keeps_the_runs_limit(capsys, db: Db, tmp_path) -> None:
    assert db.ask(capsys, "60", 7)
    db(SCHEMA)  # the importer's report tables
    at = {"started_at": "2026-12-21T10:00:00Z", "completed_at": "2026-12-21T10:30:00Z", "run_attempt": 1}
    run = {"id": 7, "status": "completed", "conclusion": "failure", "run_attempt": 1, "name": "Web tasks",
           "created_at": "2026-12-21T09:59:00Z", "html_url": "https://example.invalid/runs/7"}
    job = {"name": "Run the web tasks", "conclusion": "failure", "steps": [], "runner_name": "GitHub Actions 2",
           "labels": ["ubuntu-latest"], **at}
    (tmp_path / "run.json").write_text(json.dumps(run), encoding="utf-8")
    (tmp_path / "jobs.json").write_text(json.dumps(job), encoding="utf-8")
    with db.psycopg.connect(db.url) as conn:
        assert import_run_cost(tmp_path / "run.json", tmp_path / "jobs.json", conn) == 7
    assert db("SELECT model_cost_gaps FROM run_costs") == [(["no_report"],)]
    assert not db.ask(capsys, "40.01", 8)
    assert db.last()[3]["others"] == "60"
    assert db.ask(capsys, "40", 8)


def run_of_50_on_the_15th(db: Db, **more: Any) -> None:
    ended = datetime(2026, 12, 15, 12, tzinfo=timezone.utc)
    db.run(7, **{"model_cost_usd": 50, "created_at": ended, "finished_at": ended, **more})


@pytest.mark.parametrize("disk_days", [[], days("2026-12-01", "2026-12-23")], ids=["days missing", "disks every day"])
def test_a_bill_without_the_runs_models_does_not_hold_it(capsys, db: Db, disk_days: list[date]) -> None:
    for day in disk_days:
        db.cloud(day, 0)
    for day in days("2026-12-01", "2026-12-10"):
        db.cloud(day, 0.5, sku="Tokens", service="Gemini API")
    db.typed(40)
    run_of_50_on_the_15th(db)
    assert not db.ask(capsys, "45")
    assert Decimal(db.last()[3]["used"]) == 95


def test_a_small_older_run_counts_beside_a_bill_without_it(capsys, db: Db) -> None:
    db.typed(99)
    run_of_50_on_the_15th(db, model_cost_usd=2)
    assert not db.ask(capsys, "1")


def test_a_run_the_typed_bill_holds_counts_once(capsys, db: Db) -> None:
    db.typed(0, items=model_items(50))
    run_of_50_on_the_15th(db)
    assert db.ask(capsys, "50")
    assert Decimal(db.last()[3]["used"]) == 50


def test_typed_models_below_the_runs_left_out_are_topped_up(capsys, db: Db) -> None:
    db.typed(0, items=[*model_items(0, claude=5), {"group": "Other", "item": "Example tool", "usd": 20, "counted": True}])
    run_of_50_on_the_15th(db)
    assert db.ask(capsys, "30")
    assert Decimal(db.last()[3]["used"]) == 70  # 20, the 5 typed for models and the 45 missing from them


def test_a_bill_typed_a_day_after_a_run_never_holds_it(capsys, db: Db) -> None:
    db.typed(0, updated_at="2026-12-16T12:00:00Z",
             items=[*model_items(0), {"group": "Other", "item": "Example tool", "usd": 20, "counted": True},
                    {"group": "Model APIs", "item": "Example model", "usd": 10, "counted": True}])
    run_of_50_on_the_15th(db)
    assert db.ask(capsys, "1")  # ten days later
    assert Decimal(db.last()[3]["used"]) == 80


def test_two_finished_sessions_and_one_never_seen_to_stop_count_their_whole_span(capsys, db: Db, tmp_path) -> None:
    def job(name: str, day: int, start: str, end: str, conclusion: str = "success") -> dict:
        return {"name": name, "conclusion": conclusion, "run_attempt": 1, "labels": ["ubuntu-latest"],
                "started_at": f"2026-12-{day}T{start}:00Z", "completed_at": f"2026-12-{day}T{end}:00Z",
                "steps": [{"name": "x", "conclusion": "success"}]}

    jobs = [job(f"a / {VM_START_JOB}", 20, "00:00", "00:05"), job(f"a / {VM_STOP_JOB}", 20, "17:00", "17:05"),
            job(f"b / {VM_START_JOB}", 21, "00:00", "00:05"), job(f"b / {VM_STOP_JOB}", 21, "17:00", "17:05"),
            job(f"c / {VM_START_JOB}", 22, "00:00", "00:05")]
    run = {"id": 7, "status": "completed", "conclusion": "failure", "run_attempt": 1,
           "created_at": "2026-12-20T00:00:00Z", "html_url": "https://example.invalid/runs/7"}
    (tmp_path / "run.json").write_text(json.dumps(run), encoding="utf-8")
    (tmp_path / "jobs.json").write_text(json.dumps(jobs), encoding="utf-8")
    db(SCHEMA)
    with db.psycopg.connect(db.url) as conn:
        assert import_run_cost(tmp_path / "run.json", tmp_path / "jobs.json", conn) == 7
    assert db("SELECT vm_cost_usd, model_cost_gaps FROM run_costs") == [(None, ["no_paid_task_ran"])]
    assert not db.ask(capsys, "96.50")
    assert Decimal(db.last()[3]["used"]) >= Decimal(str(34 * VM_USD_PER_HOUR))


def imported(db: Db, tmp_path: Path, jobs: list[dict]) -> None:
    run = {"id": 7, "status": "completed", "conclusion": "failure", "run_attempt": 1,
           "created_at": "2026-12-20T00:00:00Z", "html_url": "https://example.invalid/runs/7"}
    (tmp_path / "run.json").write_text(json.dumps(run), encoding="utf-8")
    (tmp_path / "jobs.json").write_text(json.dumps(jobs), encoding="utf-8")
    db(SCHEMA)
    with db.psycopg.connect(db.url) as conn:
        assert import_run_cost(tmp_path / "run.json", tmp_path / "jobs.json", conn) == 7


def test_a_machine_with_no_known_price_refuses_until_its_cost_is_typed(capsys, db: Db, tmp_path) -> None:
    imported(db, tmp_path, [{"name": "Do the work", "conclusion": "success", "run_attempt": 1, "labels": ["self-hosted"],
                             "started_at": "2026-12-20T00:00:00Z", "completed_at": "2026-12-20T10:00:00Z",
                             "steps": [{"name": "x", "conclusion": "success"}]}])
    assert db("SELECT vm_usd_per_hour, vm_cost_usd FROM run_costs") == [(None, None)]
    assert not db.ask(capsys, "1")
    assert db.last()[2] == "run 7 ran on a machine whose price is not known"
    db("UPDATE run_costs SET vm_cost_usd = 12 WHERE run_id = 7")
    assert db.ask(capsys, "88")
    assert not db.ask(capsys, "88.01")


def test_the_checked_runs_own_machine_with_no_known_price_refuses(capsys, db: Db) -> None:
    db.run(7, conclusion=None, finished_at=None, model_cost_usd=0, vm="self-hosted runner", vm_cost_usd=None)
    assert not db.ask(capsys, "1", 7)
    assert db.last()[2] == "run 7 ran on a machine whose price is not known"


@pytest.mark.parametrize(("share", "counts"), [
    ({}, False),
    ({"computed_at": "2026-12-19T00:00:00Z"}, True),  # worked out before the record was imported again
    ({"billed_through": "2026-12-20T00:00:00Z"}, True),  # the export did not reach the run's end
], ids=["covers the record", "older than the record", "not billed to the end"])
def test_a_cloud_share_counts_only_for_the_record_it_covers(capsys, db: Db, share: dict, counts: bool) -> None:
    db.typed(10, items=[*model_items(0), {"group": "Other", "item": "Example tool", "usd": 10, "counted": True}])
    ended = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)  # long before the bill was typed
    # A later attempt's record, imported on the 22nd, with a dearer machine.
    db.run(7, model_cost_usd=0, vm="operon-osworld (n2-standard-4)", vm_cost_usd=8, created_at=ended,
           finished_at=ended, imported_at="2026-12-22T00:00:00Z")
    row = {"computed_at": "2026-12-23T00:00:00Z", "billed_through": "2026-12-23T00:00:00Z", **share}
    db("INSERT INTO cloud_run_costs (run_id, vm_usd, computed_at, billed_through) VALUES (7, 1, %s, %s)",
       (row["computed_at"], row["billed_through"]))
    assert db.ask(capsys, "1")
    # The records' side has the machine only while no share covers it: 8, beside the bill's 10 or the runs' own.
    assert Decimal(db.last()[3]["used"]) == (18 if counts else 10)


def test_the_checked_runs_own_machine_counts_by_its_span_when_its_cost_is_not_known(capsys, db: Db) -> None:
    db.run(7, conclusion=None, finished_at=None, model_cost_usd=0, vm="operon-osworld (n2-standard-4)", vm_cost_usd=None,
           vm_usd_per_hour=0.5, first_job_at=NOW - timedelta(hours=34))
    assert not db.ask(capsys, "80", 7)
    assert Decimal(db.last()[3]["this_run"]) == Decimal("100.50")


def test_december_26_has_room_for_10_and_not_for_29(capsys, db: Db) -> None:
    for day in days("2026-12-01", "2026-12-25"):
        db.cloud(day, 1)
    db.typed(56)
    assert not db.ask(capsys, "29", 7)
    found = db.last()[3]
    assert (Decimal(found["used"]), Decimal(found["cloud_ahead"])) == (81, 6)
    assert db.ask(capsys, "10", 7)


@pytest.mark.parametrize("value", [
    "3", '{"month": "2026-11"}', '{"month": "2026-12", "updated_at": "2026-12-25", "items": []}',
    '{"month": "2026-12", "updated_at": "2026-12-25T00:00:00Z", "items": []}',
    '{"month": "2026-12", "updated_at": "2026-12-25T00:00:00Z", "items": [{"group": "Other", "item": "x", '
    '"usd": "9", "counted": true}]}',
    '{"month": "2026-12", "updated_at": "2026-12-25T00:00:00Z", "items": [{"group": "Other", "item": "x", "usd": 9}]}',
])
def test_a_typed_bill_that_cannot_be_read_refuses(capsys, db: Db, value: str) -> None:
    db("INSERT INTO typed_bill (month, value) VALUES ('2026-12', %s::jsonb)", (value,))
    assert not db.ask(capsys, "1")
    assert db.last()[2] == "the typed bill of 2026-12 cannot be read"


def test_no_recent_google_bill_refuses(capsys, db: Db) -> None:
    db("DELETE FROM cloud_costs")
    assert not db.ask(capsys, "1", 7)
    assert db.last()[2] == "no recent Google bill" and db.held() == []


@pytest.mark.parametrize("table", ["run_costs", "typed_bill", "lost_calls", "cloud_costs", "cloud_run_costs"])
def test_a_missing_table_does_not_fit(capsys, db: Db, table: str) -> None:
    db(f"DROP TABLE {table}")
    assert not db.ask(capsys, "1", 7)
