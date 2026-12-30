"""Once a day, save what Google Cloud and Azure billed in the eval site's Postgres database (KAN-545).

    python -m evals.cloud_bill [--dry-run]

Google: the BigQuery "Detailed usage cost" export (``GCP_BILLING_TABLE``, ``GCP_ACCESS_TOKEN``), for the projects in
``GCP_BILLING_PROJECTS``. Azure: the Cost Management Query API, signed in with the GitHub job's OIDC token
(``AZURE_COST_CLIENT_ID``, ``AZURE_COST_TENANT_ID``, ``AZURE_COST_SUBSCRIPTION_ID``). A cloud that is not set up is
skipped. ``usd`` is the cost before credits; Google's credits are stored beside it and never taken off.

The repository and its logs are public: nothing printed here may hold a billing table, account, subscription, tenant
or token, another project's name, or an amount. An error is printed as its status and the API's error code only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from evals.run_costs import VM_NAME, VM_START_JOB, VM_STOP_JOB, _caller, _leaf

DEFAULT_PROJECTS = "propane-cubist-479515-c5"
VM_RESOURCE = VM_NAME.split()[0]
# A disk or a stored image is paid whether or not a run is on, so its cost belongs to no run.
DISK_SKU = re.compile(r"PD Capacity|Hyperdisk|Snapshot|Storage Image", re.I)
# A VM hour's bill is complete only with both of the machine's own charges.
MACHINE_SKUS = (re.compile(r"\bCore\b", re.I), re.compile(r"\bRam\b", re.I))
MAX_VM_ON = timedelta(seconds=61200)  # infra/gcp/main.tf max_run_duration: Google stops the VM then, whatever happened
STORED_JOBS = 500  # evals.run_costs.MAX_JOBS: a list this long may have been cut
TABLE_NAME = re.compile(r"[a-z0-9-]+\.[A-Za-z0-9_]+\.[A-Za-z0-9_-]+")
ID = re.compile(r"[A-Za-z0-9.-]+")
AZURE_API = "https://management.azure.com/"
MAX_PAGES = 200
MAX_WAITS = 5  # minutes, about: each asks BigQuery to wait up to 60 s
# BigQuery charges for bytes read past 1 TiB a month. A query over 1 GiB fails and costs nothing.
MAX_BYTES_BILLED = 2**30
TOO_BIG = "bytesBilledLimitExceeded"
SETTLED = timedelta(hours=24)  # a run's cost is saved once the export reaches this far past its end

SCHEMA = """
CREATE TABLE IF NOT EXISTS cloud_costs (
    provider    text NOT NULL,
    usage_month text NOT NULL,
    usage_day   date NOT NULL,
    usage_start timestamptz NOT NULL,
    grain       text NOT NULL,
    project     text NOT NULL,
    service     text NOT NULL,
    sku         text NOT NULL,
    resource    text NOT NULL,
    usd         double precision NOT NULL,
    credit_usd  double precision NOT NULL,
    exported_at timestamptz,
    fetched_at  timestamptz NOT NULL
);
CREATE INDEX IF NOT EXISTS cloud_costs_day ON cloud_costs (provider, usage_month, usage_day);
CREATE TABLE IF NOT EXISTS cloud_other_projects (
    provider    text NOT NULL,
    usage_month text NOT NULL,
    projects    integer NOT NULL,
    usd         double precision NOT NULL,
    PRIMARY KEY (provider, usage_month)
);
CREATE TABLE IF NOT EXISTS cloud_run_costs (
    run_id         bigint PRIMARY KEY,
    vm_usd         double precision NOT NULL,
    billed_through timestamptz NOT NULL,
    computed_at    timestamptz NOT NULL DEFAULT now()
);
DO $$ BEGIN
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'dashboard_ro') THEN
    GRANT SELECT ON cloud_costs TO dashboard_ro;
    GRANT SELECT ON cloud_other_projects TO dashboard_ro;
    GRANT SELECT ON cloud_run_costs TO dashboard_ro;
  END IF;
END $$;
"""
COLUMNS = ("provider", "usage_month", "usage_day", "usage_start", "grain", "project", "service", "sku", "resource",
           "usd", "credit_usd", "exported_at", "fetched_at")
INSERT = f"INSERT INTO cloud_costs ({', '.join(COLUMNS)}) VALUES ({', '.join(f'%({c})s' for c in COLUMNS)})"

Http = Callable[..., "tuple[int, Mapping[str, str], bytes]"]


class CloudError(Exception):
    """A failure whose message is safe to print."""


@dataclass
class Fetched:
    rows: list[dict] = field(default_factory=list)
    other: dict[str, tuple[int, float]] = field(default_factory=dict)  # month: (other projects, their cost)
    first: datetime | None = None  # the first and last usage time the export holds
    last: datetime | None = None


def http_request(method: str, url: str, headers: dict, body: bytes | None = None) -> tuple[int, Mapping[str, str], bytes]:
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.status, response.headers, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.headers, error.read()


def _code(payload: Any) -> str:
    """The API's own error code, and nothing of its message."""
    error = payload.get("error") if isinstance(payload, dict) else None
    if isinstance(error, dict):
        reasons = error.get("errors")
        if isinstance(reasons, list) and any(isinstance(r, dict) and r.get("reason") == TOO_BIG for r in reasons):
            return f"{TOO_BIG}: the query is over the 1 GiB limit, so it was not run and cost nothing"
        error = error.get("status") or error.get("code")
    return error if isinstance(error, str) and re.fullmatch(r"[A-Za-z0-9_.]{1,60}", error) else "no error code"


def _answer(status: int, raw: bytes, what: str) -> dict:
    try:
        payload = json.loads(raw)
    except ValueError:
        payload = None
    if status != 200 or not isinstance(payload, dict):
        raise CloudError(f"{what} answered HTTP {status} ({_code(payload)})")
    return payload


def usage_months(now: datetime) -> list[str]:
    """This usage month and the two before it, oldest first."""
    count = now.year * 12 + now.month - 1
    return [f"{n // 12}-{n % 12 + 1:02d}" for n in range(count - 2, count + 1)]


def _when(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def _usd_only(currency: object) -> None:
    if currency != "USD":
        raise CloudError("a cost is not in USD, so nothing of it is saved")


# ---------- Google ----------

def google_query(table: str, months: list[str]) -> str:
    listed = ", ".join(f"'{m.replace('-', '')}'" for m in months)
    return f"""
SELECT
  FORMAT_TIMESTAMP('%Y-%m-%dT%H:00:00Z',
    IF(is_vm, TIMESTAMP_TRUNC(usage_start_time, HOUR), TIMESTAMP_TRUNC(usage_start_time, DAY))) AS usage_start,
  IF(is_vm, 'hour', 'day') AS grain, invoice_month, project, service, sku, resource, currency,
  SUM(cost) AS cost, SUM(credit) AS credit,
  FORMAT_TIMESTAMP('%Y-%m-%dT%H:%M:%SZ', MIN(usage_start_time)) AS first_usage,
  FORMAT_TIMESTAMP('%Y-%m-%dT%H:%M:%SZ', MAX(usage_start_time)) AS last_usage,
  FORMAT_TIMESTAMP('%Y-%m-%dT%H:%M:%SZ', MAX(export_time)) AS export_time
FROM (
  SELECT usage_start_time, invoice.month AS invoice_month, project.id AS project, service.description AS service,
    sku.description AS sku, resource.name AS resource, cost, currency,
    IFNULL((SELECT SUM(c.amount) FROM UNNEST(credits) AS c), 0) AS credit, export_time,
    REGEXP_CONTAINS(IFNULL(resource.name, ''), r'(^|/){VM_RESOURCE}$') AS is_vm
  FROM `{table}`
  WHERE invoice.month IN ({listed})
)
GROUP BY usage_start, grain, invoice_month, project, service, sku, resource, currency
"""


def _google_rows(env: Mapping[str, str], months: list[str], http: Http) -> list[dict]:
    table = env["GCP_BILLING_TABLE"]
    if not TABLE_NAME.fullmatch(table):
        raise CloudError("GCP_BILLING_TABLE is not a project.dataset.table name")
    base = f"https://bigquery.googleapis.com/bigquery/v2/projects/{table.split('.')[0]}/queries"
    headers = {"Authorization": f"Bearer {env['GCP_ACCESS_TOKEN']}", "Content-Type": "application/json"}
    body = {"query": google_query(table, months), "useLegacySql": False, "timeoutMs": 60000, "maxResults": 5000,
            "maximumBytesBilled": str(MAX_BYTES_BILLED)}
    status, _, raw = http("POST", base, headers, json.dumps(body).encode())
    page = _answer(status, raw, "BigQuery")
    rows: list[dict] = []
    names: list[str] = []
    token = None
    waits = 0
    for _ in range(MAX_PAGES):
        done = page.get("jobComplete") is True
        waits += not done
        if waits > MAX_WAITS:  # a query that hangs must not use up the job, and leave Azure unread
            break
        if done:
            names = names or [f["name"] for f in page.get("schema", {}).get("fields", [])]
            rows += [dict(zip(names, (cell.get("v") for cell in row["f"]), strict=True)) for row in page.get("rows", [])]
            token = page.get("pageToken")
            if not token:
                return rows
        job = page["jobReference"]
        query = {"location": job.get("location", "US"), "timeoutMs": 60000, "maxResults": 5000}
        if done:
            query["pageToken"] = token
        status, _, raw = http("GET", f"{base}/{urllib.parse.quote(job['jobId'])}?{urllib.parse.urlencode(query)}", headers)
        page = _answer(status, raw, "BigQuery")
    raise CloudError("BigQuery did not finish its answer")


def google_fetch(env: Mapping[str, str], months: list[str], http: Http) -> Fetched:
    counted = set(re.split(r"[\s,]+", env.get("GCP_BILLING_PROJECTS") or DEFAULT_PROJECTS)) - {""}
    found = Fetched()
    others: dict[str, dict[str, float]] = {}
    no_project = 0
    for row in _google_rows(env, months, http):
        _usd_only(row["currency"])
        month = f"{row['invoice_month'][:4]}-{row['invoice_month'][4:]}"
        first, last = _when(row["first_usage"]), _when(row["last_usage"])
        found.first = min(found.first or first, first)
        found.last = max(found.last or last, last)
        if row["project"] not in counted:
            if row["project"] is None:
                no_project += 1
            else:
                of_month = others.setdefault(month, {})
                of_month[row["project"]] = of_month.get(row["project"], 0.0) + float(row["cost"])
            continue
        found.rows.append({
            "provider": "google", "usage_month": month, "usage_day": row["usage_start"][:10],
            "usage_start": row["usage_start"], "grain": row["grain"], "project": row["project"],
            "service": row["service"] or "", "sku": row["sku"] or "", "resource": row["resource"] or "",
            "usd": float(row["cost"]), "credit_usd": 0.0 - float(row["credit"] or 0), "exported_at": row["export_time"],
        })
    found.other = {m: (len(p), round(sum(p.values()), 6)) for m, p in others.items()}
    left_out = len({name for of_month in others.values() for name in of_month})
    if left_out:
        print(f"Google: {left_out} other projects left out")
    if no_project:
        print(f"Google: {no_project} rows with no project left out")
    return found


# ---------- Azure ----------

def azure_token(env: Mapping[str, str], http: Http) -> str:
    """GitHub's OIDC token, exchanged at Entra for one that may read costs. No key is stored anywhere."""
    tenant, client = env["AZURE_COST_TENANT_ID"], env["AZURE_COST_CLIENT_ID"]
    url, ask = env.get("ACTIONS_ID_TOKEN_REQUEST_URL"), env.get("ACTIONS_ID_TOKEN_REQUEST_TOKEN")
    if not url or not ask:
        raise CloudError("GitHub gave this job no OIDC token (permission id-token: write)")
    if not ID.fullmatch(tenant):
        raise CloudError("AZURE_COST_TENANT_ID is not a tenant id")
    joined = f"{url}&{urllib.parse.urlencode({'audience': 'api://AzureADTokenExchange'})}"
    status, _, raw = http("GET", joined, {"Authorization": f"Bearer {ask}"})
    assertion = _answer(status, raw, "GitHub's token service")["value"]
    form = urllib.parse.urlencode({
        "grant_type": "client_credentials", "client_id": client, "scope": f"{AZURE_API}.default",
        "client_assertion_type": "urn:ietf:params:oauth:client-assertion-type:jwt-bearer",
        "client_assertion": assertion,
    }).encode()
    status, _, raw = http("POST", f"https://login.microsoftonline.com/{tenant}/oauth2/v2.0/token",
                          {"Content-Type": "application/x-www-form-urlencoded"}, form)
    return _answer(status, raw, "Azure sign-in")["access_token"]


def _retry_after(headers: Mapping[str, str]) -> float:
    for name, value in headers.items():
        if name.lower().endswith("retry-after") and str(value).isdigit():
            return min(float(value), 120.0)
    return 30.0


def azure_fetch(env: Mapping[str, str], months: list[str], now: datetime, http: Http,
                sleep: Callable[[float], None]) -> Fetched:
    subscription = env["AZURE_COST_SUBSCRIPTION_ID"]
    if not ID.fullmatch(subscription):
        raise CloudError("AZURE_COST_SUBSCRIPTION_ID is not a subscription id")
    headers = {"Authorization": f"Bearer {azure_token(env, http)}", "Content-Type": "application/json"}
    body = json.dumps({
        "type": "ActualCost", "timeframe": "Custom",
        "timePeriod": {"from": f"{months[0]}-01T00:00:00Z", "to": f"{now:%Y-%m-%d}T23:59:59Z"},
        "dataset": {
            "granularity": "Daily",
            "aggregation": {"totalCost": {"name": "Cost", "function": "Sum"}},
            "grouping": [{"type": "Dimension", "name": "ServiceName"}, {"type": "Dimension", "name": "ResourceGroupName"}],
        },
    }).encode()
    url = (f"{AZURE_API}subscriptions/{subscription}/providers/Microsoft.CostManagement/query"
           "?api-version=2025-03-01")
    found = Fetched()
    for _ in range(MAX_PAGES):
        for attempt in range(4):
            status, answered, raw = http("POST", url, headers, body)
            if status != 429 or attempt == 3:
                break
            sleep(_retry_after(answered))
        if status == 204:  # the API's answer for "no costs"
            return found
        properties = _answer(status, raw, "Azure Cost Management")["properties"]
        names = [c["name"].lower() for c in properties["columns"]]
        cost = next((names.index(n) for n in ("cost", "pretaxcost") if n in names), None)
        if cost is None or not {"usagedate", "servicename", "resourcegroupname", "currency"} <= set(names):
            raise CloudError("Azure Cost Management answered with columns this script does not know")
        for values in properties["rows"]:
            row = dict(zip(names, values, strict=True))
            _usd_only(row["currency"])
            date = str(row["usagedate"])
            day = f"{date[:4]}-{date[4:6]}-{date[6:8]}"
            found.rows.append({
                "provider": "azure", "usage_month": day[:7], "usage_day": day, "usage_start": f"{day}T00:00:00Z",
                "grain": "day", "project": "", "service": row["servicename"] or "", "sku": "",
                "resource": row["resourcegroupname"] or "", "usd": float(values[cost]), "credit_usd": 0.0,
                "exported_at": None,
            })
        url = properties.get("nextLink")
        if not url:
            return found
        if not url.startswith(AZURE_API):
            raise CloudError("Azure Cost Management's next page is not on Azure")
    raise CloudError("Azure Cost Management did not finish its answer")


# ---------- the database ----------

def save(conn: Any, provider: str, found: Fetched, now: datetime) -> None:
    """Replace, in one transaction, each day the answer has. A stored day the answer lacks is kept: an export that
    starts part-way through a month, or a short answer, never wipes what was saved before. An empty answer changes
    nothing."""
    months = sorted({row["usage_month"] for row in found.rows} | set(found.other))
    with conn.transaction():
        for month in months:
            days = sorted({row["usage_day"] for row in found.rows if row["usage_month"] == month})
            if days:
                stored = {str(d) for (d,) in conn.execute(
                    "SELECT DISTINCT usage_day FROM cloud_costs WHERE provider = %s AND usage_month = %s",
                    (provider, month)).fetchall()}
                kept = len(stored - set(days))
                if kept:
                    print(f"::warning::{provider}: {kept} stored day(s) of {month} are not in the answer and are kept")
                conn.execute("DELETE FROM cloud_costs WHERE provider = %s AND usage_month = %s "
                             "AND usage_day = ANY(%s::date[])", (provider, month, days))
            conn.execute("DELETE FROM cloud_other_projects WHERE provider = %s AND usage_month = %s", (provider, month))
            if month in found.other:
                conn.execute("INSERT INTO cloud_other_projects (provider, usage_month, projects, usd) "
                             "VALUES (%s, %s, %s, %s)", (provider, month, *found.other[month]))
        if found.rows:
            with conn.cursor() as cursor:
                cursor.executemany(INSERT, [{**row, "fetched_at": now} for row in found.rows])


# ---------- what each run's VM cost ----------

def vm_spans(jobs: list[dict]) -> list[tuple[datetime, datetime]] | None:
    """When the Google VM was on for a stored ``run_costs`` row, or None when a start has no completed stop."""
    def named(prefix: str) -> list[dict]:
        return [j for j in jobs if _leaf(j).startswith(prefix) and j.get("completed_at") and j.get("conclusion") != "skipped"]

    stops = [(j, _when(j["completed_at"])) for j in named(VM_STOP_JOB) if j.get("conclusion") == "success"]
    # KAN-471: a start job that did not finish stops the VM itself, long before its stop job may run.
    stops += [(j, _when(j["stopped_vm_at"])) for j in named(VM_START_JOB) if j.get("stopped_vm_at")]
    spans = []
    for start in named(VM_START_JOB):
        if not start.get("seconds"):
            continue
        begin = _when(start["completed_at"]) - timedelta(seconds=start["seconds"])
        ends = [end for j, end in stops if _caller(j) == _caller(start) and end >= begin]
        if not ends:
            return None
        spans.append((begin, min(ends)))
    merged: list[tuple[datetime, datetime]] = []
    for begin, end in sorted(spans):  # batch cells on the one VM count once
        if merged and begin <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((begin, end))
    return merged


def _hours(spans: list):
    """The start of each hour that ``spans`` were on in."""
    for begin, end in spans:
        hour = begin.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
        while hour < end:
            yield hour
            hour += timedelta(hours=1)


def _on(spans: list, hour: datetime) -> float:
    """The seconds of ``spans`` inside the hour that starts at ``hour``."""
    end = hour + timedelta(hours=1)
    return sum(max(0.0, (min(e, end) - max(b, hour)).total_seconds()) for b, e in spans)


def run_shares(spans: dict[int, list], rows: list[dict], first: datetime, last: datetime,
               unknown: list | tuple = ()) -> dict[int, tuple[float, str]]:
    """{run id: (USD, how far the export reaches)} for runs' ``vm_spans``. Each billed VM hour is split among the runs on
    in that hour, by their time in it. Disk rows and hours with no run belong to no run. The whole of an hour's VM bill
    goes to its runs, so VM time in it outside any recorded run is charged to them: the story's design (KAN-545).

    A figure is given only when all of it is known: the run started after the export did and ended a day before its end,
    every hour it was on has the machine's core and RAM rows from one project, and no hour of it may have been shared with
    a run of unknown VM time (``unknown``, the widest each could have held the VM)."""
    hours: dict[datetime, list[dict]] = {}
    for row in rows:
        if row["grain"] == "hour" and not DISK_SKU.search(row["sku"]):
            hours.setdefault(_when(row["usage_start"]).astimezone(timezone.utc), []).append(row)
    complete = {hour for hour, found in hours.items()
                if len({r["project"] for r in found}) == 1
                and all(any(sku.search(r["sku"]) for r in found) for sku in MACHINE_SKUS)}
    blocked = set(_hours(list(unknown)))
    shares: dict[int, float] = {}
    for run_id, mine in spans.items():
        on_in = set(_hours(mine))
        if (not on_in or mine[0][0] < first or mine[-1][1] + SETTLED > last or on_in - complete or on_in & blocked):
            continue
        shares[run_id] = sum(sum(r["usd"] for r in hours[hour]) * _on(mine, hour)
                             / sum(_on(other, hour) for other in spans.values()) for hour in on_in)
    through = f"{last.astimezone(timezone.utc):%Y-%m-%dT%H:%M:%SZ}"
    return {run_id: (round(usd, 4), through) for run_id, usd in shares.items()}


def _vm_jobs(jobs: list[dict], prefix: str) -> list[dict]:
    """The VM start or stop jobs that ran (a skipped one, or one refused at Approve, has 0 seconds)."""
    return [j for j in jobs if _leaf(j).startswith(prefix) and j.get("conclusion") != "skipped" and j.get("seconds") != 0]


def _began(job: dict) -> datetime | None:
    if job.get("completed_at") and job.get("seconds") is not None:
        return _when(job["completed_at"]) - timedelta(seconds=job["seconds"])
    return _when(job["started_at"]) if job.get("started_at") else None


def widest_spans(jobs: list[dict], created: datetime | None) -> list:
    """The longest a run whose VM time is unknown could have held the VM: from its first start to its last job (or to
    the last start's own stop, when every start stopped itself), and to Google's own limit when a start has no
    successful stop."""
    starts = _vm_jobs(jobs, VM_START_JOB)
    begins = [b for j in starts if (b := _began(j))] or ([created] if created else [])
    if not begins:
        return []
    stops = [j for j in _vm_jobs(jobs, VM_STOP_JOB) if j.get("conclusion") == "success" and j.get("completed_at")]
    stopped = len(jobs) < STORED_JOBS and bool(starts) and all(
        s.get("stopped_vm_at")
        or (b := _began(s)) and any(_caller(j) == _caller(s) and _when(j["completed_at"]) >= b for j in stops)
        for s in starts)
    end = max([_when(j["completed_at"]) for j in jobs if j.get("completed_at")] or [min(begins)])
    if stopped:  # a start that stopped itself held the VM no longer, however late the run's other jobs ended
        end = max(_when(s["stopped_vm_at"]) if s.get("stopped_vm_at") else end for s in starts)
    return [(min(begins), end if stopped else max(end, max(begins) + MAX_VM_ON))]


def recorded_spans(jobs: list[dict], vm: str | None, vm_seconds: int | None) -> list | None:
    """``vm_spans`` of a ``run_costs`` row, only when they agree with the VM time it recorded. The record was made with
    the jobs' steps and attempts, which are not stored: unknown there (such as a start whose only stop is a later
    attempt's), or a different total here, means the spans cannot be trusted."""
    if vm_seconds is None or not (vm or "").startswith(VM_RESOURCE) or len(jobs) >= STORED_JOBS:
        return None
    spans = vm_spans(jobs)
    if not spans or abs(sum((e - b).total_seconds() for b, e in spans) - vm_seconds) > 5:
        return None
    return spans


def save_run_costs(conn: Any, found: Fetched) -> int:
    """Each run's share, from the stored rows, not the answer alone: a day the answer lacks is kept, and a run on that
    day must not lose its hours. The table then holds these figures only: one saved before that cannot be worked out
    now, for whatever reason, is removed."""
    if not conn.execute("SELECT to_regclass('run_costs') IS NOT NULL").fetchone()[0]:
        return 0
    known: dict[int, list] = {}
    unknown: list = []
    for run_id, jobs, seconds, vm, created in conn.execute(
            "SELECT run_id, jobs, vm_seconds, vm, created_at FROM run_costs").fetchall():
        jobs = jobs or []
        if vm is None and seconds == 0:  # the steps, seen when the record was made, say no VM was started
            continue
        if not (vm or "").startswith(VM_RESOURCE) and not _vm_jobs(jobs, VM_START_JOB):
            continue
        spans = recorded_spans(jobs, vm, seconds)
        if spans:
            known[run_id] = spans
        else:
            unknown += widest_spans(jobs, created)
    oldest, newest = conn.execute(
        "SELECT min(usage_start), max(usage_start) FROM cloud_costs WHERE provider = 'google'").fetchone()
    # A stored row's time is cut to its hour or day, so the answer's own time is kept for a day both have.
    first, last = found.first or oldest, max(filter(None, (found.last, newest)), default=None)
    if oldest and first and oldest.astimezone(timezone.utc).date() < first.date():
        first = oldest
    if not (first and last):  # nothing was ever billed, so no figure can have been saved
        return 0
    stored = conn.execute(
        "SELECT to_char(usage_start AT TIME ZONE 'UTC', 'YYYY-MM-DD\"T\"HH24:MI:SS\"Z\"'), sku, usd, project "
        "FROM cloud_costs WHERE provider = 'google' AND grain = 'hour'").fetchall()
    rows = [{"usage_start": start, "grain": "hour", "sku": sku, "usd": usd, "project": project}
            for start, sku, usd, project in stored]
    shares = run_shares(known, rows, first, last, unknown)
    with conn.transaction():
        conn.execute("DELETE FROM cloud_run_costs WHERE run_id <> ALL(%s::bigint[])", (sorted(shares),))
        for run_id, (usd, through) in sorted(shares.items()):
            conn.execute(
                "INSERT INTO cloud_run_costs (run_id, vm_usd, billed_through) VALUES (%s, %s, %s) "
                "ON CONFLICT (run_id) DO UPDATE SET vm_usd = EXCLUDED.vm_usd, "
                "billed_through = EXCLUDED.billed_through, computed_at = now()", (run_id, usd, through))
    return len(shares)


# ---------- the command ----------

def connect(database_url: str) -> Any:
    try:
        import psycopg
    except ImportError:  # pragma: no cover
        sys.exit('This needs psycopg: pip install "psycopg[binary]"')
    return psycopg.connect(database_url)


def _failed(name: str, error: Exception) -> None:
    # Any other exception's message may hold a URL with the table or subscription in it: print its type only.
    why = str(error) if isinstance(error, CloudError) else type(error).__name__
    print(f"::error::{name} costs were not saved: {why}")


def main(argv: list[str] | None = None, *, env: Mapping[str, str] | None = None, http: Http = http_request,
         connect: Callable[[str], Any] = connect, now: datetime | None = None,
         sleep: Callable[[float], None] = time.sleep) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.cloud_bill", description="Save the billed cloud costs.")
    parser.add_argument("--dry-run", action="store_true", help="read and count only; write nothing")
    args = parser.parse_args(argv)
    env = os.environ if env is None else env
    now = now or datetime.now(timezone.utc)
    months = usage_months(now)
    clouds: list[tuple[str, tuple[str, ...], Callable[[], Fetched]]] = [
        ("Google", ("GCP_ACCESS_TOKEN", "GCP_BILLING_TABLE"), lambda: google_fetch(env, months, http)),
        ("Azure", ("AZURE_COST_CLIENT_ID", "AZURE_COST_TENANT_ID", "AZURE_COST_SUBSCRIPTION_ID"),
         lambda: azure_fetch(env, months, now, http, sleep)),
    ]
    failed = False
    for name, needed, fetch in clouds:
        if not all(env.get(key) for key in needed):
            print(f"::notice::{name} is not set up, so it is skipped.")
            continue
        try:
            found = fetch()
            if args.dry_run:
                print(f"{name}: {len(found.rows)} rows (dry run, nothing written)")
                continue
            if not env.get("DATABASE_URL"):
                raise CloudError("DATABASE_URL is not set")
            conn = connect(env["DATABASE_URL"])
            try:
                conn.execute(SCHEMA)
                conn.commit()
                save(conn, name.lower(), found, now)
                conn.commit()
                print(f"{name}: {len(found.rows)} rows saved")
                if name == "Google":
                    name = "Google per-run"  # the rows are saved: a failure from here on is the runs' only
                    print(f"Google: the VM cost of {save_run_costs(conn, found)} runs saved")
                    conn.commit()
            finally:
                conn.close()
        except Exception as error:  # one cloud failing must not stop the other
            failed = True
            _failed(name, error)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
