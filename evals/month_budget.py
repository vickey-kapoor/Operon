"""Does a paid run fit in the month's $100? (KAN-713)

    python -m evals.month_budget --run-id N --limit-usd X [--google-vm]
    python -m evals.month_budget --try --limit-usd X [--google-vm]

Reads ``DATABASE_URL``. A run that fits has its limit set aside in ``paid_run_budget``; every check and its sums go to
``month_budget_checks``. The sum is in dashboard/README.md, "Month budget".

The repository and its logs are public: this prints only ``fits`` (exit 0) or ``does not fit`` (exit 1). Whatever
cannot be read or worked out does not fit.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import sys
import time
from calendar import monthrange
from collections.abc import Callable, Mapping
from datetime import date, datetime, timedelta, timezone
from decimal import ROUND_CEILING, Decimal
from pathlib import Path
from statistics import median
from typing import Any
from zoneinfo import ZoneInfo

from evals.cloud_bill import DISK_SKU

# Only a PR that Vickey merges changes these two. The typed bill's cap_usd is never read.
MONTH_CAP_USD = Decimal("100")
MONTH_CAPS_USD: dict[str, Decimal] = {}  # one month's own number, such as {"2030-01": Decimal("120")}
GOOGLE_VM_USD = Decimal("3.50")  # set aside for a run's VM while its real cost is not known
CHICAGO = "America/Chicago"  # a month is a Chicago month (dashboard/README.md)
GEMINI = frozenset({"Gemini API", "Generative Language API"})  # as in dashboard/server/bill.js
LAG_DAYS = 3  # as in dashboard/server/bill.js
MODEL_ITEMS = ("Gemini", "Claude", "GPT")  # the typed bill's "Model APIs" items a run's model cost can be in
LONGEST_RUN = timedelta(days=35)  # GitHub ends a workflow run by then
LOOK_BACK = timedelta(days=75)
WAITS = (5.0, 15.0)  # between the three tries
DATE_TIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:\d{2})")
SCHEMA_SQL = Path(__file__).resolve().parents[1] / "dashboard" / "schema" / "month_budget.sql"

RUNS = """
SELECT k.run_id, r.run_id IS NOT NULL AS recorded, r.conclusion, r.created_at, r.first_job_at, r.finished_at, r.vm,
       r.vm_usd_per_hour::numeric AS vm_usd_per_hour, r.vm_cost_usd::numeric AS vm_cost_usd,
       r.model_cost_usd::numeric AS model_cost_usd, r.model_cost_gaps,
       l.run_id IS NOT NULL AS has_lost, l.entry AS lost,
       COALESCE(c.computed_at >= r.imported_at AND c.billed_through >= r.finished_at, false) AS in_cloud,
       b.run_id IS NOT NULL AS set_aside, b.month, b.limit_usd, b.google_vm, b.checked_at AS set_at, b.real_usd
  FROM (SELECT run_id FROM run_costs UNION SELECT run_id FROM paid_run_budget) k
  LEFT JOIN run_costs r ON r.run_id = k.run_id
  LEFT JOIN paid_run_budget b ON b.run_id = k.run_id
  LEFT JOIN lost_calls l ON l.run_id = k.run_id::text
  LEFT JOIN cloud_run_costs c ON c.run_id = k.run_id
 WHERE r.created_at >= %(since)s OR b.checked_at >= %(since)s OR b.month = %(month)s OR k.run_id = %(run_id)s
    OR (r.run_id IS NOT NULL AND r.created_at IS NULL)
 ORDER BY k.run_id
"""
CLOUD = """
SELECT provider, usage_month AS month, (usage_start AT TIME ZONE 'UTC')::date AS day, grain, service, sku,
       sum(usd::numeric) AS usd
  FROM cloud_costs
 WHERE usage_start >= %(since)s OR usage_month = %(month)s
 GROUP BY 1, 2, 3, 4, 5, 6
"""


class Unknown(Exception):
    """The data was read but does not say enough. The message is saved in the database and never printed."""


def money(value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, int | float | Decimal) or not Decimal(str(value)).is_finite():
        raise Unknown("a stored amount is not a number")
    return Decimal(str(value))


def cost(value: object) -> Decimal:
    """An amount that cannot be below 0."""
    amount = money(value)
    if amount < 0:
        raise Unknown("a stored cost is below 0")
    return amount


def cents_up(usd: Decimal) -> Decimal:
    """Never below what the Cost tab rounds the same amounts to."""
    return usd.quantize(Decimal("0.000001")).quantize(Decimal("0.01"), rounding=ROUND_CEILING)


def chicago_month(when: datetime) -> str:
    return when.astimezone(ZoneInfo(CHICAGO)).strftime("%Y-%m")


def unsure_from(now: datetime) -> date:
    """The first UTC day the clouds' records do not surely cover."""
    return (now.astimezone(timezone.utc) - timedelta(LAG_DAYS)).date()


# ---------- the runs ----------

def lost_cost(run: Mapping[str, Any]) -> Decimal | None:
    """The run's lost_calls entry, by the rules of dashboard/server/lostcalls.js, or None without one."""
    if not run["has_lost"]:
        return None
    entry = run["lost"]
    if isinstance(entry, dict):
        usd, count, note = entry.get("usd"), entry.get("count"), entry.get("note", "")
        if (isinstance(count, int | float) and not isinstance(count, bool) and count >= 0 and count == int(count)
                and isinstance(note, str) and (cost(usd) == 0) == (count == 0)):
            return cost(usd)
    raise Unknown(f"run {run['run_id']} has a lost_calls entry that cannot be read")


def finished(run: Mapping[str, Any]) -> bool:
    return run["recorded"] and run["conclusion"] is not None


def model_cost(run: Mapping[str, Any], lost: Decimal | None) -> Decimal | None:
    """What the run's models cost in full, or None while that is not known."""
    if run["real_usd"] is not None:
        return cost(run["real_usd"])
    if not finished(run):
        return None
    listed = run["model_cost_gaps"]
    gaps = set(map(str, listed)) if isinstance(listed, list) else {"no gaps recorded"}
    if lost is not None:
        gaps.discard("lost_calls")
    if not gaps and run["model_cost_usd"] is not None:
        return cost(run["model_cost_usd"]) + (lost or 0)
    if gaps == {"no_paid_task_ran"}:
        return lost or Decimal(0)
    return None


def machine_cost(run: Mapping[str, Any], now: datetime) -> Decimal:
    """What the run's machine cost in full."""
    if not run["recorded"]:
        return GOOGLE_VM_USD if run["google_vm"] else Decimal(0)
    usd = None if run["vm_cost_usd"] is None else cost(run["vm_cost_usd"])
    if usd is not None:
        return usd
    if run["vm"] is None:
        return GOOGLE_VM_USD
    # Its sessions are on one VM, so those seen to stop cost at most the whole span at its rate; GOOGLE_VM_USD is for
    # the one never seen to stop.
    start = run["first_job_at"] or run["created_at"]
    if not start:
        raise Unknown(f"run {run['run_id']} has no time on record")
    end = run["finished_at"] or min(now, start + LONGEST_RUN)
    if run["vm_usd_per_hour"] is None:
        raise Unknown(f"run {run['run_id']} ran on a machine whose price is not known")
    rate = cost(run["vm_usd_per_hour"])
    hours = Decimal(str(max(0.0, (end - start).total_seconds()))) / 3600
    return cents_up(GOOGLE_VM_USD + rate * hours)


def unbilled_machine_cost(run: Mapping[str, Any], now: datetime) -> Decimal:
    """What to add next to the clouds' records: 0 once they have given this run's own share (cloud_run_costs), worked
    out from its present record. Days of records are no proof of it: disks are billed on days whose machine hours are
    missing."""
    return Decimal(0) if run["recorded"] and run["in_cloud"] else machine_cost(run, now)


def known_spend(run: Mapping[str, Any], lost: Decimal | None) -> Decimal:
    """What the run's models are known to have spent so far."""
    return cost(run["model_cost_usd"] or 0) + (lost or 0)


def run_sums(runs: list[dict], month: str, bill: tuple[list[dict], datetime | None],
             now: datetime) -> tuple[Decimal, Decimal, Decimal]:
    """(the month's settled runs, what to add to the Cost tab's total, the limits set aside for the other runs).

    A run counts in full in every month it touched; one with no end on record may have run up to now, for 35 days at
    most. A run adds its models and its whole machine to the Cost tab's total unless the typed ``bill`` is shown to hold
    it: typed more than LAG_DAYS days after the run, with every one of MODEL_ITEMS. The record does not say which provider a
    run used, so when the runs left out cost more than all the typed "Model APIs" items, the shortfall is added. A bill
    typed sooner counts a run twice: on purpose. A run left out still adds a machine the records have not given."""
    items, typed_at = bill
    apis = [i for i in items if i["group"] == "Model APIs" and i["counted"] and i["usd"] is not None]
    every_model = all(any(i["item"].startswith(name) for i in apis) for name in MODEL_ITEMS)
    settled = since_bill = others = left_out = Decimal(0)
    for run in runs:
        lost = lost_cost(run)
        model = model_cost(run, lost)
        if run["set_aside"]:
            of_month = run["month"]
        elif run["created_at"]:
            of_month = chicago_month(run["created_at"])
        else:
            raise Unknown(f"run {run['run_id']} has no time on record")
        end = run["finished_at"]
        if not finished(run) or end is None:
            end = min(now, (run["set_at"] if run["set_aside"] else run["created_at"]) + LONGEST_RUN)
        if not of_month <= month <= max(of_month, chicago_month(end)):
            continue
        if model is None and not run["set_aside"]:
            raise Unknown(f"run {run['run_id']} has no full cost and no limit on record")
        unbilled = unbilled_machine_cost(run, now)
        ended = run["finished_at"]
        beside_bill = not (every_model and typed_at and ended
                           and ended.astimezone(timezone.utc).date() < unsure_from(typed_at))
        if model is None:
            others += max(cost(run["limit_usd"]), known_spend(run, lost)) + unbilled
            if beside_bill:
                since_bill += machine_cost(run, now) - unbilled  # what ``others`` leaves out
        else:
            settled += model + unbilled
            since_bill += model + machine_cost(run, now) if beside_bill else unbilled
            left_out += Decimal(0) if beside_bill else model
    shortfall = max(Decimal(0), left_out - sum((money(i["usd"]) for i in apis), Decimal(0)))
    return settled, since_bill + shortfall, others


# ---------- the bill ----------

def typed_items(value: object, month: str, now: datetime) -> tuple[list[dict], datetime]:
    """The typed bill's items and when it was typed."""
    broken = Unknown(f"the typed bill of {month} cannot be read")
    if not isinstance(value, dict) or value.get("month") != month:
        raise broken
    at, items = value.get("updated_at"), value.get("items")
    if not isinstance(at, str) or not DATE_TIME.fullmatch(at) or not isinstance(items, list) or not items:
        raise broken
    for item in items:
        if not (isinstance(item, dict) and all(isinstance(item.get(k), str) and item[k].strip() for k in ("group", "item"))
                and "usd" in item and type(item["usd"]) in (int, float, type(None))
                and isinstance(item.get("counted"), bool)):
            raise broken
    try:
        typed_at = datetime.fromisoformat(at.replace("Z", "+00:00"))
    except ValueError:
        raise broken from None
    if typed_at > now:
        raise Unknown(f"the typed bill of {month} says it was typed later than now")
    return items, typed_at


def tab_part(items: list[dict], rows: list[dict], month: str, now: datetime) -> Decimal:
    """The Cost tab's total of the month (withCloud and billTotals in the dashboard), except that Google Cloud, Azure
    and Gemini each count the larger of what the tab shows and what the records say, and a typed Gemini amount counts
    even where complete records replace it (a run may be left out because of it). ``rows``: the month's records."""
    def total(picked: list[dict]) -> Decimal:
        return sum((money(i["usd"]) for i in picked if i["counted"] and i["usd"] is not None), Decimal(0))

    def all_known(picked: list[dict]) -> list[dict]:
        """``picked``, for a total no record replaces: a cost not known could be any amount."""
        if any(i["counted"] and i["usd"] is None for i in picked):
            raise Unknown(f"the typed bill of {month} has a cost that is not known")
        return picked

    year, number = map(int, month.split("-"))
    first = date(year, number, 1)
    last = min(date(year, number, monthrange(year, number)[1]), unsure_from(now))
    rest, found = list(items), Decimal(0)
    for provider, gemini, group, name in (("google", False, "Cloud", "Google Cloud"), ("azure", False, "Cloud", "Azure"),
                                          ("google", True, "Model APIs", "Gemini")):
        typed = [i for i in rest if i["group"] == group and i["item"].startswith(name)]
        rest = [i for i in rest if i not in typed]
        of_provider = [r for r in rows if r["provider"] == provider]
        mine = [r for r in of_provider if (provider == "google" and r["service"] in GEMINI) == gemini]
        if not mine:
            found += total(all_known(typed))
            continue
        records = cents_up(sum((money(r["usd"]) for r in mine), Decimal(0)))
        days = {r["day"] for r in of_provider}
        complete = first <= last and all(first + timedelta(n) in days for n in range((last - first).days + 1))
        replaced = complete or not typed
        amount = total(typed if replaced else all_known(typed))
        found += records if replaced and not gemini else max(records, amount)
    return cents_up(found + total(all_known(rest)))


# ---------- the cloud cost still to come ----------

def cloud_ahead(rows: list[dict], month: str, now: datetime) -> Decimal:
    """The clouds' fixed daily costs (disks, images and the like) that the month's records do not hold yet."""
    old = unsure_from(now)
    recent = (now.astimezone(timezone.utc) - timedelta(45)).date()
    year, number = map(int, month.split("-"))
    ahead = Decimal(0)
    for provider in ("google", "azure"):
        daily: dict[date, Decimal] = {}
        of_month: dict[date, Decimal] = {}
        for row in rows:
            if row["provider"] != provider:
                continue
            if provider == "google":  # its VM hours and Gemini are the runs' own cost
                if row["service"] in GEMINI or (row["grain"] == "hour" and not DISK_SKU.search(row["sku"])):
                    continue
            elif row["service"].startswith("Virtual Machines"):
                continue
            usd = money(row["usd"])
            daily[row["day"]] = daily.get(row["day"], Decimal(0)) + usd
            if row["month"] == month:
                of_month[row["day"]] = of_month.get(row["day"], Decimal(0)) + usd
        newest = sorted((d for d in daily if recent < d < old), reverse=True)[:7]
        if not newest:
            # No Azure row at all in the days read counts as a closed account.
            if provider == "google" or daily:
                raise Unknown(f"no recent {provider.title()} bill")
            continue
        rate = median(daily[d] for d in newest)  # one odd day or a removed disk must not set it
        for number_of_day in range(1, monthrange(year, number)[1] + 1):
            day = date(year, number, number_of_day)
            if not (day in of_month and day < old):
                ahead += max(Decimal(0), rate - of_month.get(day, Decimal(0)))
    return ahead


# ---------- the check ----------

def _rows(conn: Any, sql: str, params: dict) -> list[dict]:
    cursor = conn.execute(sql, params)
    names = [column.name for column in cursor.description]
    return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]


def _decide(conn: Any, month: str, run_id: int | None, limit: Decimal, google_vm: bool, now: datetime,
            sums: dict[str, Decimal]) -> str | None:
    """Why the run does not fit, or None when it does. ``sums`` is filled as far as the check gets."""
    params = {"since": now - LOOK_BACK, "month": month, "run_id": run_id}
    runs = _rows(conn, RUNS, params)
    own = next((r for r in runs if r["run_id"] == run_id), None)
    if own and (finished(own) or own["real_usd"] is not None):
        return "the run is over"
    if own and own["set_aside"]:
        limit, google_vm = max(limit, own["limit_usd"]), google_vm or own["google_vm"]
    if own:
        limit = max(limit, known_spend(own, lost_cost(own)))
    sums["cap"] = cap = MONTH_CAPS_USD.get(month, MONTH_CAP_USD)
    machine = GOOGLE_VM_USD if google_vm else Decimal(0)
    if own and (own["vm"] or own["vm_cost_usd"] is not None):
        machine = max(machine, machine_cost(own, now))
    sums["this_run"] = this_run = limit + machine

    rows = _rows(conn, CLOUD, params)
    of_month = [r for r in rows if r["month"] == month]
    stored = conn.execute("SELECT value FROM typed_bill WHERE month = %s", (month,)).fetchone()
    items, typed_at = typed_items(stored[0], month, now) if stored else ([], None)
    settled, since_bill, others = run_sums([r for r in runs if r is not own], month, (items, typed_at), now)
    sums["others"] = others
    records = sum((money(r["usd"]) for r in of_month), Decimal(0))
    sums["used"] = used = max(tab_part(items, of_month, month, now) + since_bill, records + settled)
    sums["cloud_ahead"] = ahead = cloud_ahead(rows, month, now)
    return None if used + ahead + others + this_run <= cap else "over the cap"


def check(conn: Any, run_id: int | None, limit: Decimal, google_vm: bool, now: datetime) -> bool:
    """One check in one transaction. ``conn`` is REPEATABLE READ; ``run_id`` is None for a try."""
    if conn.execute("SELECT to_regclass('paid_run_budget') IS NULL "
                    "OR to_regclass('month_budget_checks') IS NULL").fetchone()[0]:
        conn.execute(SCHEMA_SQL.read_text(encoding="utf-8"))
    conn.commit()
    conn.execute("SET LOCAL lock_timeout = '30s'")
    conn.execute("SET LOCAL statement_timeout = '30s'")
    # Before any query: the transaction's snapshot is taken by its first query, so a check that waited here sees what
    # the other one set aside. A table lock ends with the transaction; Neon's pooled connection keeps no session.
    conn.execute("LOCK TABLE paid_run_budget IN SHARE ROW EXCLUSIVE MODE")
    month = chicago_month(now)
    sums: dict[str, Decimal] = {}
    try:
        reason = _decide(conn, month, run_id, limit, google_vm, now, sums)
    except Unknown as unknown:
        reason = str(unknown)
    fits = reason is None
    if fits and run_id is not None:
        conn.execute(
            "INSERT INTO paid_run_budget AS b (run_id, month, limit_usd, google_vm, checked_at) "
            "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (run_id) DO UPDATE SET month = EXCLUDED.month, "
            "limit_usd = GREATEST(b.limit_usd, EXCLUDED.limit_usd), google_vm = b.google_vm OR EXCLUDED.google_vm, "
            "checked_at = EXCLUDED.checked_at", (run_id, month, limit, google_vm, now))
    conn.execute(
        "INSERT INTO month_budget_checks (checked_at, run_id, month, fits, reason, sums) "
        "VALUES (%s, %s, %s, %s, %s, %s::jsonb)",
        (now, run_id, month, fits, reason, json.dumps({name: str(usd) for name, usd in sums.items()})))
    conn.commit()
    return fits


# ---------- the command ----------

def connect(database_url: str) -> Any:
    import psycopg

    # No prepared statements: Neon's pooled connection may give the next one to another server.
    conn = psycopg.connect(database_url, connect_timeout=15, prepare_threshold=None)
    conn.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
    return conn


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Any:  # argparse's own would print the arguments
        raise ValueError("bad arguments")


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="python -m evals.month_budget", description="Does a paid run fit in the month's budget?",
                     add_help=False, allow_abbrev=False)
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--run-id", help="the workflow run's id")
    which.add_argument("--try", dest="try_", action="store_true", help="only ask; set nothing aside")
    parser.add_argument("--limit-usd", required=True, help="the most the run's models may cost, above 0")
    parser.add_argument("--google-vm", action="store_true", help="the run uses the Google VM")
    return parser


def _amount(text: str) -> Decimal:
    if not re.fullmatch(r"[0-9]+(\.[0-9]+)?|\.[0-9]+", text) or not 0 < Decimal(text) < 10000:
        raise ValueError("bad limit")
    return Decimal(text)


def _run_id(text: str) -> int:
    if not re.fullmatch(r"[0-9]+", text) or not 0 < int(text) < 2**63:
        raise ValueError("bad run id")
    return int(text)


def _fits(argv: list[str], env: Mapping[str, str], connect: Callable[[str], Any], now: datetime,
          sleep: Callable[[float], None]) -> bool:
    args = _parser().parse_args(argv)
    limit = _amount(args.limit_usd)
    run_id = None if args.try_ else _run_id(args.run_id)
    url = env.get("DATABASE_URL")
    if not url:
        return False
    for wait in (*WAITS, None):
        try:
            conn = connect(url)
            try:
                return check(conn, run_id, limit, args.google_vm, now)
            finally:
                conn.close()
        except Exception as error:
            # The database's and the network's errors may pass; anything else would only happen again.
            passing = isinstance(error, OSError) or type(error).__module__.startswith("psycopg")
            if wait is None or not passing:
                raise
            sleep(wait)
    return False


def main(argv: list[str] | None = None, *, env: Mapping[str, str] | None = None,
         connect: Callable[[str], Any] = connect, now: datetime | None = None,
         sleep: Callable[[float], None] = time.sleep) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv in (["--help"], ["-h"]):  # only alone: exit 0 must never come from a check that did not run
        _parser().print_help()
        return 0
    fits = False
    # A traceback or a library's warning could name the database or an amount, so nothing but the answer gets out.
    with contextlib.suppress(BaseException):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            fits = _fits(argv, os.environ if env is None else env, connect, now or datetime.now(timezone.utc), sleep)
    print("fits" if fits else "does not fit")
    return 0 if fits else 1


if __name__ == "__main__":
    sys.exit(main())
