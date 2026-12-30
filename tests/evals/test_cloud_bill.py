"""The daily record of what Google and Azure billed (evals/cloud_bill.py, KAN-545). No network: every HTTP answer is
made up, and so is every id and amount."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from evals import cloud_bill as cb

NOW = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)
MINE = "propane-cubist-479515-c5"
TABLE = "made-up-proj.billing_export.gcp_billing_export_resource_v1_AAAAAA_BBBBBB"
AZURE_ENV = {
    "AZURE_COST_CLIENT_ID": "client-made-up",
    "AZURE_COST_TENANT_ID": "tenant-made-up",
    "AZURE_COST_SUBSCRIPTION_ID": "sub-made-up",
    "ACTIONS_ID_TOKEN_REQUEST_URL": "https://actions.example.invalid/token?v=1",
    "ACTIONS_ID_TOKEN_REQUEST_TOKEN": "request-token-made-up",
}
GOOGLE_ENV = {"GCP_ACCESS_TOKEN": "google-token-made-up", "GCP_BILLING_TABLE": TABLE}
SECRETS = [TABLE, "AAAAAA", "google-token-made-up", "tenant-made-up", "sub-made-up", "client-made-up",
           "request-token-made-up", "oidc-made-up", "azure-token-made-up"]
GOOGLE_FIELDS = ("usage_start", "grain", "invoice_month", "project", "service", "sku", "resource", "currency", "cost",
                 "credit", "first_usage", "last_usage", "export_time")


def g(start="2026-12-20T00:00:00Z", grain="day", project=MINE, service="Compute Engine", sku="N2 Instance Core Ram",
      resource="disk-x", cost=1.0, credit=0.0, currency="USD", month="202612"):
    return [start, grain, month, project, service, sku, resource, currency, str(cost), str(credit), start, start,
            "2026-12-21T00:00:00Z"]


def bq(rows, **more):
    return {"jobComplete": True, "jobReference": {"jobId": "job1", "location": "US"},
            "schema": {"fields": [{"name": n} for n in GOOGLE_FIELDS]},
            "rows": [{"f": [{"v": v} for v in row]} for row in rows], **more}


def azure(rows, next_link=None):
    return {"properties": {"nextLink": next_link, "columns": [
        {"name": n} for n in ("Cost", "UsageDate", "ServiceName", "ResourceGroupName", "Currency")], "rows": rows}}


class Http:
    """Answers each request from ``google`` or ``azure`` (lists of (status, body) or bodies, in order)."""

    def __init__(self, google=(), azure_answers=()):
        self.google, self.azure, self.calls = list(google), list(azure_answers), []

    def __call__(self, method, url, headers, body=None):
        self.calls.append((method, url, headers, body))
        host = urlsplit(url).hostname
        if host == "actions.example.invalid":
            return 200, {}, json.dumps({"value": "oidc-made-up"}).encode()
        if host == "login.microsoftonline.com":
            return 200, {}, json.dumps({"access_token": "azure-token-made-up"}).encode()
        answers = self.google if host == "bigquery.googleapis.com" else self.azure
        answer = answers.pop(0)
        status, headers_out, payload = answer if isinstance(answer, tuple) else (200, {}, answer)
        return status, headers_out, json.dumps(payload).encode()


class Conn:
    """Enough of psycopg's connection to see what is written."""

    def __init__(self, stored_days=(), runs=(), kept=()):
        self.calls, self.stored_days, self.runs, self.open = [], list(stored_days), list(runs), False
        self.kept = list(kept)  # (usage_start, sku, usd) VM hours stored by an earlier run
        self.saved = {}  # cloud_run_costs

    def _hours(self):
        new = [(r["usage_start"], r["sku"], r["usd"], r["project"]) for r in self.inserted("cloud_costs") if r["grain"] == "hour"]
        return [(*row, MINE) for row in self.kept] + new

    def execute(self, sql, params=None):
        self.calls.append((sql, params, self.open))
        rows = []
        if "SELECT DISTINCT usage_day" in sql:
            rows = [(d,) for d in self.stored_days]
        elif "to_regclass" in sql:
            rows = [(True,)]
        elif "FROM run_costs" in sql:  # (run_id, jobs) or (run_id, jobs, vm_seconds)
            rows = [(r[0], r[1], r[2] if len(r) > 2 else _seconds(r[1]),
                     r[3] if len(r) > 3 else "operon-osworld (n2-standard-4)", None) for r in self.runs]
        elif "DELETE FROM cloud_run_costs" in sql:
            self.saved = {run_id: usd for run_id, usd in self.saved.items() if run_id in params[0]}
        elif "INSERT INTO cloud_run_costs" in sql:
            self.saved[params[0]] = params[1]
        elif "min(usage_start)" in sql:
            starts = [start for start, *_ in self.kept] + [r["usage_start"] for r in self.inserted("cloud_costs")]
            times = [datetime.fromisoformat(s) for s in starts]
            rows = [(min(times, default=None), max(times, default=None))]
        elif "grain = 'hour'" in sql:
            rows = self._hours()
        return type("Cursor", (), {"fetchall": lambda _: rows, "fetchone": lambda _: rows[0] if rows else None})()

    def cursor(self):
        conn = self

        class Cursor:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def executemany(self, sql, rows):
                conn.calls.extend((sql, row, conn.open) for row in rows)

        return Cursor()

    def transaction(self):
        conn = self

        class Transaction:
            def __enter__(self):
                conn.open = True

            def __exit__(self, *_):
                conn.open = False
                return False

        return Transaction()

    def commit(self):
        pass

    def close(self):
        pass

    def inserted(self, table):
        return [p for sql, p, _ in self.calls if f"INSERT INTO {table} " in sql]


def run(env, http, conn=None, argv=(), sleep=lambda s: None):
    conn = conn or Conn()
    env = {"DATABASE_URL": "postgres://made-up", **env}
    return cb.main(list(argv), env=env, http=http, connect=lambda url: conn, now=NOW, sleep=sleep), conn


def test_nothing_set_up_is_a_notice_and_green_without_a_database(capsys) -> None:
    def fail(*_):
        raise AssertionError("nothing may be asked or opened")

    assert cb.main([], env={}, http=fail, connect=fail, now=NOW) == 0
    out = capsys.readouterr().out
    assert out.count("::notice") == 2 and "Google" in out and "Azure" in out


def test_three_usage_months_are_read() -> None:
    assert cb.usage_months(datetime(2027, 1, 3, tzinfo=timezone.utc)) == ["2026-11", "2026-12", "2027-01"]


def test_google_rows_follow_job_and_pages_and_keep_credit_beside_the_full_cost() -> None:
    http = Http(google=[{"jobComplete": False, "jobReference": {"jobId": "job1", "location": "US"}},
                        bq([g(cost=2.5, credit=-2.5)], pageToken="next one"), bq([g(sku="Other", cost=1)])])
    code, conn = run(GOOGLE_ENV, http)
    assert code == 0
    methods = [(c[0], c[1]) for c in http.calls]
    assert methods[0] == ("POST", "https://bigquery.googleapis.com/bigquery/v2/projects/made-up-proj/queries")
    assert "queries/job1?" in methods[1][1] and "location=US" in methods[1][1]
    assert "pageToken=next+one" in methods[2][1]
    query = json.loads(http.calls[0][3])
    assert query["useLegacySql"] is False and f"`{TABLE}`" in query["query"]
    assert "'202610', '202611', '202612'" in query["query"] and "operon-osworld" in query["query"]
    first, second = conn.inserted("cloud_costs")
    assert (first["usd"], first["credit_usd"], first["usage_month"], first["usage_day"]) == (2.5, 2.5, "2026-12", "2026-12-20")
    assert second["usd"] == 1
    assert all(inside for sql, _, inside in conn.calls if "DELETE FROM cloud_costs" in sql or "INSERT INTO" in sql)


@pytest.mark.parametrize("table", ["a.b", "p.d.t`; DROP TABLE x", "p.d.t WHERE 1=1", "p.d.t\n", "p..t"])
def test_a_table_name_with_other_characters_is_refused_before_any_request(table, capsys) -> None:
    http = Http()
    code, conn = run({**GOOGLE_ENV, "GCP_BILLING_TABLE": table}, http)
    assert code == 1 and not http.calls and not conn.calls
    assert table not in capsys.readouterr().out


def test_other_projects_are_not_stored_named_or_priced_in_the_log(capsys) -> None:
    http = Http(google=[bq([g(cost=1), g(project="secret-other", cost=40.5), g(project="secret-two", cost=2.25),
                            g(project=None, cost=3.75)])])
    code, conn = run(GOOGLE_ENV, http)
    out = capsys.readouterr().out
    assert code == 0 and "2 other projects left out" in out
    assert not any(word in out for word in ("secret", "40.5", "2.25", "42.75", "3.75"))
    assert [r["project"] for r in conn.inserted("cloud_costs")] == [MINE]
    assert conn.inserted("cloud_other_projects") == [("google", "2026-12", 2, 42.75)]


def test_the_projects_that_count_come_from_the_variable() -> None:
    http = Http(google=[bq([g(project="one"), g(project="two"), g(project="three")])])
    _, conn = run({**GOOGLE_ENV, "GCP_BILLING_PROJECTS": "one, two"}, http)
    assert sorted(r["project"] for r in conn.inserted("cloud_costs")) == ["one", "two"]


def test_an_empty_answer_deletes_nothing() -> None:
    code, conn = run(GOOGLE_ENV, Http(google=[bq([])]))
    assert code == 0 and not any("DELETE" in sql for sql, *_ in conn.calls)


def test_a_shorter_answer_keeps_the_days_it_does_not_have(capsys) -> None:
    conn = Conn(stored_days=["2026-12-01", "2026-12-20"])
    run(GOOGLE_ENV, Http(google=[bq([g()])]), conn)
    deletes = [(sql, p) for sql, p, _ in conn.calls if "DELETE FROM cloud_costs" in sql]
    assert len(deletes) == 1 and "usage_day = ANY" in deletes[0][0]
    assert deletes[0][1] == ("google", "2026-12", ["2026-12-20"])
    assert "1 stored day" in capsys.readouterr().out


def test_azure_signs_in_with_the_github_token_and_reads_every_page(capsys) -> None:
    link = "https://management.azure.com/next?page=2"
    http = Http(azure_answers=[(429, {"Retry-After": "7"}, {}), azure([[1.5, 20261201, "Storage", "rg-a", "USD"]], link),
                               azure([[2.0, 20261130, "Virtual Machines", "rg-b", "USD"]])])
    slept: list[float] = []
    code, conn = run(AZURE_ENV, http, sleep=slept.append)
    assert code == 0 and slept == [7]
    oidc, login, first = http.calls[:3]
    assert oidc[1] == "https://actions.example.invalid/token?v=1&audience=api%3A%2F%2FAzureADTokenExchange"
    assert oidc[2]["Authorization"] == "Bearer request-token-made-up"
    assert login[1] == "https://login.microsoftonline.com/tenant-made-up/oauth2/v2.0/token"
    form = dict(__import__("urllib.parse").parse.parse_qsl(login[3].decode()))
    assert form["client_assertion"] == "oidc-made-up" and form["grant_type"] == "client_credentials"
    assert form["client_assertion_type"] == "urn:ietf:params:oauth:client-assertion-type:jwt-bearer"
    assert form["scope"] == "https://management.azure.com/.default"
    assert first[1] == ("https://management.azure.com/subscriptions/sub-made-up/providers/Microsoft.CostManagement/query"
                        "?api-version=2025-03-01")
    body = json.loads(first[3])
    assert body["type"] == "ActualCost" and body["timeframe"] == "Custom"
    assert body["timePeriod"] == {"from": "2026-10-01T00:00:00Z", "to": "2026-12-27T23:59:59Z"}
    assert body["dataset"]["granularity"] == "Daily"
    assert [x["name"] for x in body["dataset"]["grouping"]] == ["ServiceName", "ResourceGroupName"]
    assert http.calls[-1][1] == link
    rows = conn.inserted("cloud_costs")
    assert [(r["usage_month"], r["service"], r["resource"], r["usd"]) for r in rows] == [
        ("2026-12", "Storage", "rg-a", 1.5), ("2026-11", "Virtual Machines", "rg-b", 2.0)]


def test_a_next_link_off_azure_never_gets_the_token() -> None:
    http = Http(azure_answers=[azure([], "https://elsewhere.example.invalid/x")])
    code, _ = run(AZURE_ENV, http)
    assert code == 1 and all(urlsplit(c[1]).hostname != "elsewhere.example.invalid" for c in http.calls)


@pytest.mark.parametrize(("env", "http"), [
    (GOOGLE_ENV, Http(google=[bq([g(currency="EUR")])])),
    (AZURE_ENV, Http(azure_answers=[azure([[1, 20261201, "S", "r", "EUR"]])])),
])
def test_another_currency_is_refused(env, http, capsys) -> None:
    code, conn = run(env, http)
    assert code == 1 and not conn.inserted("cloud_costs")
    assert "USD" in capsys.readouterr().out


def test_one_cloud_failing_still_stores_the_other_and_says_no_value(capsys) -> None:
    error = {"error": {"code": 403, "status": "PERMISSION_DENIED", "message": f"no access to {TABLE} sub-made-up"}}
    http = Http(google=[(403, {}, error)], azure_answers=[azure([[1, 20261201, "S", "r", "USD"]])])
    code, conn = run({**GOOGLE_ENV, **AZURE_ENV}, http)
    out = capsys.readouterr()
    assert code == 1 and len(conn.inserted("cloud_costs")) == 1
    assert "403" in out.out and "PERMISSION_DENIED" in out.out
    assert not any(secret in out.out + out.err for secret in SECRETS)


def test_an_unexpected_error_prints_only_its_type(capsys) -> None:
    def broken(*_):
        raise OSError(f"could not reach {TABLE} with google-token-made-up")

    code, _ = run(GOOGLE_ENV, broken)
    out = capsys.readouterr()
    assert code == 1 and "OSError" in out.out
    assert not any(secret in out.out + out.err for secret in SECRETS)


def test_a_dry_run_prints_counts_only_and_opens_no_database(capsys) -> None:
    def no_database(_):
        raise AssertionError("a dry run writes nothing")

    code = cb.main(["--dry-run"], env=GOOGLE_ENV, http=Http(google=[bq([g(cost=8.25)])]), connect=no_database, now=NOW)
    out = capsys.readouterr().out
    assert code == 0 and "Google: 1 rows" in out and "8.25" not in out


def test_the_tables_grant_select_only_when_the_role_exists() -> None:
    for table in ("cloud_costs", "cloud_other_projects", "cloud_run_costs"):
        guard = cb.SCHEMA.index("IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'dashboard_ro')")
        assert cb.SCHEMA.index(f"GRANT SELECT ON {table}") > guard


# ---------- per run ----------

def _jobs(begin: str, end: str, caller: str = "", stop: str = "success") -> list[dict]:
    b, e = datetime.fromisoformat(begin), datetime.fromisoformat(end)
    return [
        {"name": f"{caller}Start the Google Cloud VM", "conclusion": "success",
         "completed_at": (b + timedelta(minutes=2)).isoformat(), "seconds": 120},
        {"name": f"{caller}Stop the Google Cloud VM", "conclusion": stop, "completed_at": e.isoformat(), "seconds": 60},
    ]


def _self_stopped(stop_job_end: str | None) -> list[dict]:
    """A batch cell whose failed start stopped the VM at 10:01:30, and whose stop job came at ``stop_job_end``."""
    start, stop = _jobs("2026-12-20T10:00:00+00:00", stop_job_end or "2026-12-20T10:00:00+00:00", "cell A / ")
    start |= {"conclusion": "failure", "stopped_vm_at": "2026-12-20T10:01:30Z"}
    return [start, stop] if stop_job_end else [start]


@pytest.mark.parametrize("late", [None, "2026-12-21T10:00:00+00:00"])
def test_a_start_that_stopped_the_vm_itself_ends_its_span_there(late: str | None) -> None:
    # KAN-471: the stop job may come a day later; the VM was already off.
    jobs = _self_stopped(late)
    assert _seconds(jobs) == 90
    assert cb.recorded_spans(jobs, "operon-osworld (n2-standard-4)", 90)
    [(begin, end)] = cb.widest_spans(jobs, None)
    assert (end - begin).total_seconds() == 90


def _seconds(jobs: list[dict]) -> int:
    """What ``run_costs.vm_seconds`` holds for these jobs when every start has its stop."""
    return round(sum((b - a).total_seconds() for a, b in cb.vm_spans(jobs) or []))


def _hour(hour: str, usd: float, sku: str = "N2 Instance Core Ram", project: str = MINE) -> dict:
    return {"usage_start": hour, "grain": "hour", "sku": sku, "usd": usd, "project": project}


def _spans(runs: list[tuple]) -> dict:
    return {run_id: spans for run_id, jobs in runs if (spans := cb.vm_spans(jobs))}


FIRST, LAST = datetime(2026, 12, 1, tzinfo=timezone.utc), datetime(2026, 12, 27, tzinfo=timezone.utc)


def test_an_hour_is_split_between_runs_by_the_minutes_they_overlap_it() -> None:
    runs = [(1, _jobs("2026-12-20T10:00:00+00:00", "2026-12-20T10:30:00+00:00")),
            (2, _jobs("2026-12-20T10:50:00+00:00", "2026-12-20T11:30:00+00:00"))]
    hours = [_hour("2026-12-20T10:00:00Z", 4.0), _hour("2026-12-20T11:00:00Z", 1.0),
             _hour("2026-12-20T10:00:00Z", 9.0, "Balanced PD Capacity"), _hour("2026-12-20T15:00:00Z", 7.0)]
    assert cb.run_shares(_spans(runs), hours, FIRST, LAST) == {1: (3.0, "2026-12-27T00:00:00Z"), 2: (2.0, "2026-12-27T00:00:00Z")}


def test_an_hours_whole_bill_goes_to_the_recorded_runs_however_short() -> None:
    """The story's design: VM time in an hour outside every recorded run is charged to the runs in that hour."""
    runs = [(1, _jobs("2026-12-20T10:00:00+00:00", "2026-12-20T10:05:00+00:00"))]
    assert cb.run_shares(_spans(runs), [_hour("2026-12-20T10:00:00Z", 4.0)], FIRST, LAST)[1][0] == 4.0


def test_a_run_waits_until_the_export_is_a_day_past_its_end() -> None:
    runs = [(1, _jobs("2026-12-26T00:10:00+00:00", "2026-12-26T01:00:00+00:00"))]
    hours = [_hour("2026-12-26T00:00:00Z", 1.0)]
    assert cb.run_shares(_spans(runs), hours, FIRST, LAST) == {}
    assert cb.run_shares(_spans(runs), hours, FIRST, LAST + timedelta(hours=1)) != {}


def test_a_run_with_no_stop_no_hours_or_from_before_the_export_is_left_alone() -> None:
    hours = [_hour("2026-12-20T10:00:00Z", 1.0)]
    failed = [(1, _jobs("2026-12-20T10:00:00+00:00", "2026-12-20T10:30:00+00:00", stop="failure"))]
    early = [(2, _jobs("2026-11-20T10:00:00+00:00", "2026-11-20T10:30:00+00:00"))]
    idle = [(3, _jobs("2026-12-21T10:00:00+00:00", "2026-12-21T10:30:00+00:00"))]
    assert cb.run_shares(_spans(failed + early + idle), hours, FIRST, LAST) == {}


def test_batch_cells_of_one_run_are_counted_once_where_they_overlap() -> None:
    one = _jobs("2026-12-20T10:00:00+00:00", "2026-12-20T10:30:00+00:00", "cell A / ")
    two = _jobs("2026-12-20T10:00:00+00:00", "2026-12-20T10:30:00+00:00", "cell B / ")
    other = _jobs("2026-12-20T10:30:00+00:00", "2026-12-20T11:00:00+00:00")
    shares = cb.run_shares(_spans([(1, one + two), (2, other)]), [_hour("2026-12-20T10:00:00Z", 2.0)], FIRST, LAST)
    assert (shares[1][0], shares[2][0]) == (1.0, 1.0)


def test_the_run_shares_are_saved_from_the_google_answer() -> None:
    jobs = _jobs("2026-12-20T10:00:00+00:00", "2026-12-20T10:30:00+00:00")
    conn = Conn(runs=[(77, jobs)])
    rows = [g("2026-12-01T00:00:00Z"), g("2026-12-20T10:00:00Z", "hour", resource="operon-osworld", cost=0.5),
            g("2026-12-25T00:00:00Z")]
    code, _ = run(GOOGLE_ENV, Http(google=[bq(rows)]), conn)
    assert code == 0
    assert conn.inserted("cloud_run_costs") == [(77, 0.5, "2026-12-25T00:00:00Z")]


def test_a_run_keeps_the_hours_of_a_stored_day_the_answer_lacks() -> None:
    jobs = _jobs("2026-12-20T23:30:00+00:00", "2026-12-21T00:30:00+00:00")
    conn = Conn(stored_days=["2026-12-20"], runs=[(77, jobs)], kept=[("2026-12-20T23:00:00Z", "N2 Instance Core Ram", 2.0)])
    rows = [g("2026-12-21T00:00:00Z", "hour", resource="operon-osworld", cost=0.5), g("2026-12-25T00:00:00Z")]
    code, _ = run(GOOGLE_ENV, Http(google=[bq(rows)]), conn)
    assert code == 0
    assert conn.inserted("cloud_run_costs") == [(77, 2.5, "2026-12-25T00:00:00Z")]


def test_the_query_may_bill_at_most_one_gib_and_says_when_it_is_over(capsys) -> None:
    error = {"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": f"limit on {TABLE}",
                       "errors": [{"reason": "bytesBilledLimitExceeded", "message": TABLE}]}}
    http = Http(google=[(400, {}, error)])
    code, _ = run(GOOGLE_ENV, http)
    out = capsys.readouterr()
    assert json.loads(http.calls[0][3])["maximumBytesBilled"] == "1073741824"
    assert code == 1 and "bytesBilledLimitExceeded" in out.out and "cost nothing" in out.out
    assert not any(secret in out.out + out.err for secret in SECRETS)


def _billed(runs: list[tuple], *hours: str, rows: list | None = None) -> Conn:
    """One day's run against a table that already holds a figure for every run, and for one run that is gone."""
    conn = Conn(runs=runs)
    conn.saved = {r[0]: 9.9 for r in runs} | {999: 9.9}
    given = [g("2026-12-01T00:00:00Z"), g("2026-12-25T00:00:00Z")]
    given += rows or [g(hour, "hour", resource="operon-osworld", cost=0.5) for hour in hours]
    assert run(GOOGLE_ENV, Http(google=[bq(given)]), conn)[0] == 0
    return conn


def test_a_run_whose_vm_time_is_unknown_is_not_billed_and_loses_its_old_figure() -> None:
    # A first attempt's start with only a later attempt's stop: run_costs leaves vm_seconds NULL.
    conn = _billed([(77, _jobs("2026-12-20T10:00:00+00:00", "2026-12-20T10:30:00+00:00"), None)], "2026-12-20T10:00:00Z")
    assert conn.saved == {}


def test_a_span_that_disagrees_with_the_recorded_vm_time_is_not_billed() -> None:
    # Attempt 1 failed before it started the VM; only the steps (not stored) say so. Its job would pair with
    # attempt 2's stop and stretch over hours the VM was off.
    failed = _jobs("2026-12-20T08:00:00+00:00", "2026-12-20T08:05:00+00:00")[:1]
    failed[0]["conclusion"] = "failure"
    again = _jobs("2026-12-20T10:00:00+00:00", "2026-12-20T10:30:00+00:00")
    conn = _billed([(77, failed + again, 1800)], "2026-12-20T08:00:00Z", "2026-12-20T09:00:00Z", "2026-12-20T10:00:00Z")
    assert conn.saved == {}


def test_a_run_extended_by_a_new_attempt_loses_the_old_figure_until_it_settles() -> None:
    conn = _billed([(77, _jobs("2026-12-24T23:00:00+00:00", "2026-12-24T23:30:00+00:00"))], "2026-12-24T23:00:00Z")
    assert conn.saved == {}


def test_a_run_with_an_hour_missing_from_the_records_loses_its_old_figure() -> None:
    jobs = _jobs("2026-12-20T10:00:00+00:00", "2026-12-20T12:30:00+00:00")
    assert _billed([(77, jobs)], "2026-12-20T10:00:00Z", "2026-12-20T12:00:00Z").saved == {}


def test_even_a_few_minutes_in_a_missing_hour_keep_the_estimate() -> None:
    jobs = _jobs("2026-12-20T10:30:00+00:00", "2026-12-20T11:02:00+00:00")
    assert _billed([(77, jobs)], "2026-12-20T10:00:00Z").saved == {}


@pytest.mark.parametrize("sku", ["N2 Instance Core running in Americas", "N2 Instance Ram running in Americas",
                                 "External IP Charge on a Standard VM", "Balanced PD Capacity"])
def test_an_hour_without_both_the_core_and_the_ram_cost_is_not_complete(sku) -> None:
    rows = [g("2026-12-20T10:00:00Z", "hour", resource="operon-osworld", sku=sku)]
    assert _billed([(77, _jobs("2026-12-20T10:00:00+00:00", "2026-12-20T10:30:00+00:00"))], rows=rows).saved == {}


def test_core_ram_and_ip_rows_of_an_hour_add_up() -> None:
    skus = ["N2 Instance Core running in Americas", "N2 Instance Ram running in Americas", "External IP Charge"]
    rows = [g("2026-12-20T10:00:00Z", "hour", resource="operon-osworld", sku=sku, cost=0.25) for sku in skus]
    assert _billed([(77, _jobs("2026-12-20T10:00:00+00:00", "2026-12-20T10:30:00+00:00"))], rows=rows).saved == {77: 0.75}


def test_two_machines_of_that_name_cannot_be_told_apart() -> None:
    rows = [g("2026-12-20T10:00:00Z", "hour", resource="operon-osworld", project=p) for p in ("one", "two")]
    conn = Conn(runs=[(77, _jobs("2026-12-20T10:00:00+00:00", "2026-12-20T10:30:00+00:00"))])
    env = {**GOOGLE_ENV, "GCP_BILLING_PROJECTS": "one two"}
    given = [g("2026-12-01T00:00:00Z", project="one"), g("2026-12-25T00:00:00Z", project="one"), *rows]
    assert run(env, Http(google=[bq(given)]), conn)[0] == 0
    assert conn.saved == {}


KNOWN = _jobs("2026-12-20T10:00:00+00:00", "2026-12-20T10:30:00+00:00")
HOURS = ("2026-12-20T10:00:00Z", "2026-12-20T13:00:00Z")


def _no_stop(begin: str) -> list[dict]:
    return _jobs(begin, begin)[:1]


@pytest.mark.parametrize("other", [
    (78, _no_stop("2026-12-20T10:40:00+00:00"), None),  # never stopped
    (78, _no_stop("2026-12-19T20:00:00+00:00"), None),  # may still have been on 14 hours later
    (78, _jobs("2026-12-20T10:40:00+00:00", "2026-12-20T10:50:00+00:00", stop="failure"), None),
    (78, _jobs("2026-12-20T10:40:00+00:00", "2026-12-20T10:50:00+00:00"), None),  # not known to run_costs
    (78, _jobs("2026-12-20T10:40:00+00:00", "2026-12-20T10:50:00+00:00"), 60),  # its jobs disagree
    (78, _jobs("2026-12-20T10:40:00+00:00", "2026-12-20T10:50:00+00:00"), None, "Azure VM"),  # two machines
    (78, _jobs("2026-12-20T10:40:00+00:00", "2026-12-20T10:50:00+00:00") * 250, 600),  # the job list was cut
], ids=["no stop", "earlier day", "failed stop", "unrecorded", "disagrees", "two machines", "cut list"])
def test_nobody_is_billed_an_hour_shared_with_a_run_whose_vm_time_is_unknown(other) -> None:
    assert _billed([(77, KNOWN), other], *HOURS).saved == {}


@pytest.mark.parametrize("other", [
    (78, _no_stop("2026-12-19T10:00:00+00:00"), None),  # off by itself after 17 hours
    (78, _jobs("2026-12-20T13:00:00+00:00", "2026-12-20T13:30:00+00:00"), None),
    (78, _no_stop("2026-12-20T10:40:00+00:00"), 0, None),  # a dry run: its steps started no VM
    (78, [{**_no_stop("2026-12-20T10:40:00+00:00")[0], "conclusion": "cancelled", "seconds": 0}], None),
    (78, [{"name": "Start the Azure VM", "conclusion": "success", "seconds": 60,
           "completed_at": "2026-12-20T10:40:00+00:00"}], None, "Azure VM"),
], ids=["timed out before", "later hour", "dry run", "never ran", "azure only"])
def test_a_run_that_could_not_have_held_the_vm_then_blocks_nobody(other) -> None:
    assert _billed([(77, KNOWN), other], *HOURS).saved[77] == 0.5


def test_the_longest_a_vm_can_stay_on_is_terraforms_limit() -> None:
    main_tf = (Path(__file__).resolve().parents[2] / "infra" / "gcp" / "main.tf").read_text(encoding="utf-8")
    assert f"seconds = {int(cb.MAX_VM_ON.total_seconds())}" in main_tf


@pytest.mark.skipif(not os.getenv("OPERON_TEST_DATABASE_URL"), reason="no test database")
def test_storing_twice_stores_nothing_twice_in_a_real_database() -> None:
    psycopg = pytest.importorskip("psycopg")
    base = os.environ["OPERON_TEST_DATABASE_URL"]
    # A schema of its own: other test files use a run_costs table in this database, and CI runs files side by side.
    url = f"{base}{'&' if '?' in base else '?'}options=-csearch_path%3Dcloud_bill_test"
    with psycopg.connect(base) as conn:
        conn.execute("DROP SCHEMA IF EXISTS cloud_bill_test CASCADE")
        conn.execute("CREATE SCHEMA cloud_bill_test")
    try:
        _store_twice(psycopg, url)
    finally:
        with psycopg.connect(base) as conn:
            conn.execute("DROP SCHEMA cloud_bill_test CASCADE")


def _store_twice(psycopg, url: str) -> None:
    with psycopg.connect(url) as conn:
        conn.execute("CREATE TABLE run_costs (run_id bigint PRIMARY KEY, vm text, jobs jsonb, vm_seconds integer, created_at timestamptz)")
        jobs = json.dumps(_jobs("2026-12-20T10:00:00+00:00", "2026-12-20T10:30:00+00:00"))
        conn.execute("INSERT INTO run_costs VALUES (77, 'operon-osworld (n2-standard-4)', %s::jsonb, 1800, now())", (jobs,))
        conn.commit()
    rows = [g("2026-12-01T00:00:00Z"), g("2026-12-20T10:00:00Z", "hour", resource="operon-osworld", cost=0.5),
            g("2026-12-25T00:00:00Z", project="other", cost=2)]
    env = {**GOOGLE_ENV, "DATABASE_URL": url}
    for _ in range(2):
        assert cb.main([], env=env, http=Http(google=[bq(rows)]), now=NOW) == 0
    with psycopg.connect(url) as conn:
        assert conn.execute("SELECT count(*), sum(usd) FROM cloud_costs").fetchone() == (2, 1.5)
        assert conn.execute("SELECT usage_month, projects, usd FROM cloud_other_projects").fetchall() == [("2026-12", 1, 2.0)]
        assert conn.execute("SELECT run_id, vm_usd FROM cloud_run_costs").fetchall() == [(77, 0.5)]
        conn.execute("UPDATE run_costs SET vm_seconds = NULL")
        conn.commit()
    assert cb.main([], env=env, http=Http(google=[bq(rows)]), now=NOW) == 0
    with psycopg.connect(url) as conn:
        assert conn.execute("SELECT count(*) FROM cloud_run_costs").fetchone() == (0,)
        conn.execute("UPDATE run_costs SET vm_seconds = 1800")
        conn.commit()
    assert cb.main([], env=env, http=Http(google=[bq(rows)]), now=NOW) == 0
    # A later answer without the run's day keeps the day, and the run's share with it.
    assert cb.main([], env=env, http=Http(google=[bq([rows[0], rows[2]])]), now=NOW) == 0
    with psycopg.connect(url) as conn:
        assert conn.execute("SELECT run_id, vm_usd FROM cloud_run_costs").fetchall() == [(77, 0.5)]
