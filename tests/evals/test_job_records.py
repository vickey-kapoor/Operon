"""One record per merged job (KAN-656). No network: GitHub and the database are fakes."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import urllib.parse
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml

from evals import job_records as jr

ROOT = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 1, 20, tzinfo=timezone.utc)
CODEX = jr.gate_common.CODEX_BOT
ENV = {"GH_TOKEN": "t", "GITHUB_REPOSITORY": "o/r", "DATABASE_URL": "postgres://secret@host/db"}


def _pull(number: int = 7, **over) -> dict:
    return {"number": number, "title": "Fix: a thing (KAN-2) (KAN-1, KAN-2)", "body": "", "labels": [],
            "user": {"login": "owner"}, "commits": 1, "created_at": "2026-01-10T00:00:00Z",
            "merged_at": f"2026-01-11T00:00:{number:02d}Z", "updated_at": "2026-01-12T00:00:00Z",
            "base": {"ref": "main"}, "head": {"ref": "claude/a b", "repo": {"full_name": "o/r"}}, **over}


def _commit(sha: str, *parents: str, message: str = "m") -> dict:
    return {"sha": sha, "parents": [{"sha": p} for p in parents], "commit": {"message": message}}


def _runs(conclusion: str = "success", **by_name) -> list[dict]:
    names = {name: conclusion for name in jr.pr_gate.REQUIRED_CHECKS}
    return [{"name": name, "conclusion": by_name.get(name, value), "app": {"slug": "github-actions"}}
            for name, value in names.items()]


def _said(body: str, login: str = CODEX) -> dict:
    return {"user": {"login": login}, "body": body}


# ---------- the rules ----------

def test_checks_cancelled_by_a_newer_push_leave_the_next_head_to_decide() -> None:
    assert jr.checks_passed_first_time([_runs("cancelled"), _runs()]) is True
    assert jr.checks_passed_first_time([_runs()[1:], _runs(Lint="skipped")]) is True


def test_a_failed_attempt_that_a_rerun_fixed_is_not_first_time() -> None:
    lint = {"name": "Lint", "conclusion": "failure", "app": {"slug": "github-actions"}}
    assert jr.checks_passed_first_time([[lint, *_runs()]]) is False
    for bad in jr.FAILED:
        assert jr.checks_passed_first_time([_runs("cancelled"), _runs(Lint=bad)]) is False


def test_other_checks_and_apps_are_not_judged() -> None:
    other = [{"name": "Vercel", "conclusion": "failure", "app": {"slug": "github-actions"}},
             {"name": "Lint", "conclusion": "failure", "app": {"slug": "some-app"}}]
    assert jr.checks_passed_first_time([other + _runs()]) is True


def test_no_deciding_head_is_unknown_and_heads_are_read_only_until_one_decides() -> None:
    assert jr.checks_passed_first_time([]) is None
    assert jr.checks_passed_first_time([_runs("cancelled"), []]) is None

    def heads():
        yield _runs()
        raise AssertionError("read past the head that decided")

    assert jr.checks_passed_first_time(heads()) is True


def test_a_merge_of_a_coders_branch_is_not_a_merge_from_main() -> None:
    commits = [_commit("a", "base"), _commit("coder", "a"), _commit("b", "a", "coder"), _commit("c", "b", "main1")]
    assert jr.merges_from_main({"commits": 4}, commits) == 1
    assert jr.merges_from_main({"commits": 251}, commits) is None


def test_codex_rounds_count_each_commit_once_across_the_three_places() -> None:
    a, b, c = "a" * 40, "b" * 40, "c" * 40
    state = {"code_review": {"commit_sha": a, "status": "completed"}}
    comments = [_said(f"<!-- codex-review-receipt:v1 -->\n**Reviewed commit:** `{a[:10]}`"),
                _said(f"<!-- codex-review-receipt:v1 -->\n**Reviewed commit:** `{b[:10]}`"),
                _said(f"<!-- codex-review-state:v1 {json.dumps(state)} -->"),
                _said(f"<!-- codex-review-receipt:v1 -->\n**Reviewed commit:** `{'d' * 10}`", "someone")]
    reviews = [{"user": {"login": CODEX}, "commit_id": c}, {"user": {"login": CODEX}, "commit_id": a},
               {"user": {"login": "someone"}, "commit_id": "e" * 40}]
    assert jr.review_rounds(reviews, comments) == 3
    assert jr.review_rounds([], []) == 0
    state["code_review"] = {"commit_sha": a, "status": "in_progress"}
    assert jr.review_rounds([], [_said(f"<!-- codex-review-state:v1 {json.dumps(state)} -->")]) == 0


def test_sessions_come_from_trailers_and_the_authors_links_and_are_unknown_when_none() -> None:
    commits = [_commit("a", message="x\n\nClaude-Session: https://claude.ai/code/session_01A"),
               _commit("b", message="x\n\nClaude-Session: https://claude.ai/code/session_01A")]
    pull = _pull(body="https://claude.ai/code/session_01B")
    comments = [_said("checked: https://claude.ai/code/session_01C", "owner"),
                _said("https://claude.ai/code/session_01D", "stranger")]
    assert jr.sessions(pull, commits, comments) == 3
    assert jr.sessions(_pull(body=None), [_commit("a")], []) is None


def test_caused_by() -> None:
    body = "text\r\ncaused BY: #12, #13 #12 and more\r\nCaused by: #7\nnot Caused by: #99\n<!-- Caused by: #5 -->\n"
    assert jr.caused_by(body, 7) == [12, 13]
    assert jr.caused_by("Caused by:\n#4\nCaused by: #99999999999", 7) == []
    assert jr.caused_by(None, 7) == []


def test_the_empty_template_names_no_cause() -> None:
    template = (ROOT / ".github" / "pull_request_template.md").read_text(encoding="utf-8")
    assert "\nCaused by:" in template
    assert jr.caused_by(template, 0) == []


def test_the_record() -> None:
    pull = _pull(labels=[{"name": "risky"}, {"name": "other"}])
    record = jr.build_record(pull, [_commit("a", "base")], [], [], [])
    assert record["stories"] == ["KAN-2", "KAN-1"]
    assert (record["risk"], record["checks_passed_first_time"], record["review_rounds"], record["sessions"]) == (
        "risky", None, 0, None)
    assert jr.risk_of([]) is None
    assert jr.risk_of([{"name": "risky"}, {"name": "low-risk"}]) is None
    assert set(jr.FACTS) | {"pr", "caused_by"} == set(record)


def test_the_table_grants_select_only_when_the_role_exists() -> None:
    guard = jr.SCHEMA.index("IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'dashboard_ro')")
    assert jr.SCHEMA.index("GRANT SELECT ON job_records TO dashboard_ro") > guard


# ---------- the cost ----------

def _save_statement(session: str, pr: int, amount: float | str) -> str:
    """The docs' own statement, so the docs cannot drift from the table."""
    docs = (ROOT / "docs" / "benchmarks-reference.md").read_text(encoding="utf-8")
    part = docs.split("### Saving a session's cost (KAN-661)")[1].split("\n## ")[0]
    (sql,) = re.findall(r"```sql\n(.*?)```", part, re.DOTALL)
    return sql.replace("('session_...', 123, 0.00)", f"('{session}', {pr}, {amount})")


def test_session_costs_add_up_once_each_on_the_pr_last_named() -> None:
    db = sqlite3.connect(":memory:")
    (table,) = re.findall(r"CREATE TABLE IF NOT EXISTS job_session_costs .*?\n\);", jr.SCHEMA, re.DOTALL)
    db.execute(table)
    db.execute("CREATE TABLE job_records (pr integer PRIMARY KEY, est_cost_usd double precision)")

    def save(session: str, pr: int, amount: float | str) -> None:
        db.execute(_save_statement(session, pr, amount))

    def fill() -> tuple[int, dict]:
        changed = db.execute(jr.FILL_COSTS).rowcount
        return changed, dict(db.execute("SELECT pr, est_cost_usd FROM job_records"))

    save("session_a", 1, 1.5)  # before the job has its row
    db.execute("INSERT INTO job_records (pr) VALUES (1), (2), (3)")
    save("session_b", 1, 2.0)
    assert fill() == (1, {1: 3.5, 2: None, 3: None})
    assert fill()[0] == 0
    save("session_a", 1, 1.5)
    save("session_b", 1, 0.5)  # an older reading
    assert fill() == (0, {1: 3.5, 2: None, 3: None})
    save("session_b", 1, 2.5)
    assert fill() == (1, {1: 4.0, 2: None, 3: None})
    save("session_a", 2, 1.5)
    save("session_b", 2, 2.5)
    assert fill() == (2, {1: None, 2: 4.0, 3: None})
    for session, amount in (("cse_a", 1.0), ("session_c", -1.0), ("session_c", 1000), ("session_c", "9e999")):  # 9e999 is Infinity
        with pytest.raises(sqlite3.IntegrityError):
            save(session, 3, amount)


# ---------- the run ----------

class FakeGitHub:
    def __init__(self, *pulls: dict, broken: int = 0) -> None:
        self.pulls = {p["number"]: p for p in pulls}
        self.broken = broken
        self.paths: list[str] = []

    def __call__(self, method: str, url: str, headers: dict):
        assert method == "GET"
        split = urllib.parse.urlsplit(url)
        path = split.path.removeprefix("/repos/o/r/")
        query = dict(urllib.parse.parse_qsl(split.query))
        self.paths.append(path)
        if f"/{self.broken}/" in f"/{path}/":
            return 404, {}, b'{"message": "secret text"}'
        if path == "pulls":
            answer: object = list(self.pulls.values())
        elif match := re.fullmatch(r"pulls/(\d+)", path):
            answer = self.pulls[int(match[1])]
        elif path.endswith("/commits"):
            answer = [_commit("a", "base")]
        elif path == "actions/runs":
            assert query["branch"] == "claude/a b" and query["created"].startswith("2026-01-10T00:00:00Z..")
            run = {"head_repository": {"full_name": "o/r"}}
            answer = {"workflow_runs": [{**run, "head_sha": "new", "created_at": "2"},
                                        {**run, "head_sha": "old", "created_at": "1"},
                                        {"head_repository": None, "head_sha": "fork", "created_at": "0"}]}
        elif path.endswith("/check-runs"):
            assert query["filter"] == "all"
            answer = {"check_runs": _runs("cancelled") if "/old/" in f"/{path}" else _runs()}
        else:
            answer = []
        return 200, {}, json.dumps(answer).encode()


class FakeConn:
    """Keeps job_records rows as a dict; a transaction that raises keeps nothing."""

    def __init__(self, rows: dict | None = None) -> None:
        self.rows = rows or {}
        self.sql: list[str] = []

    def execute(self, sql: str, params=None):
        self.sql.append(sql)
        found: list = []
        if sql == jr.UPSERT:
            row = self.rows.setdefault(params["pr"], {"bug_prs": [], "est_cost_usd": None})
            row.update({name: params[name] for name in jr.FACTS})
        elif sql == jr.MARK_BUG and params["cause"] in self.rows:
            marks = self.rows[params["cause"]]["bug_prs"]
            marks += [] if params["bug"] in marks else [params["bug"]]
            found = [(params["cause"],)]
        elif sql.startswith("SELECT pr "):
            found = [(number,) for number in params[0] if number in self.rows]
        return type("Cursor", (), {"rowcount": 0, "fetchall": lambda _: found,
                                   "fetchone": lambda _: found[0] if found else None})()

    @contextmanager
    def transaction(self):
        yield

    def close(self) -> None:
        pass


def _main(github: FakeGitHub, conn: FakeConn | None, *args: str, env: dict = ENV) -> int:
    def connect(url: str):
        assert conn is not None, "connected to a database"
        return conn

    return jr.main(list(args), env=env, http=github, connect=connect, now=NOW, sleep=lambda _: None)


def test_new_merged_prs_are_saved_oldest_first_and_marked_as_causes(capsys) -> None:
    github = FakeGitHub(_pull(9, body="Caused by: #8, #3"), _pull(8), _pull(5),
                        _pull(4, merged_at=None), _pull(2, base={"ref": "other"}),
                        _pull(1, merged_at="2025-12-01T00:00:00Z"))
    conn = FakeConn({5: {"bug_prs": [], "title": "kept"}})
    assert _main(github, conn) == 0
    assert sorted(conn.rows) == [5, 8, 9] and conn.rows[5]["title"] == "kept"
    assert conn.rows[8]["bug_prs"] == [9]
    assert conn.rows[8]["checks_passed_first_time"] is True
    assert [p for p in github.paths if re.fullmatch(r"pulls/\d+", p)] == ["pulls/8", "pulls/9"]
    assert "commits/old/check-runs" in github.paths and "commits/fork/check-runs" not in github.paths
    out = capsys.readouterr().out
    assert "::warning::PR 9 names 3 as its cause" in out and "2 PRs recorded" in out


def test_a_pr_that_cannot_be_read_saves_nothing_and_the_others_are_saved(capsys) -> None:
    conn = FakeConn()
    assert _main(FakeGitHub(_pull(8), _pull(9), broken=8), conn) == 1
    assert sorted(conn.rows) == [9]
    out = capsys.readouterr().out
    assert "::warning::PR 8 was not recorded: GitHub answered HTTP 404" in out
    assert "secret" not in out


def test_only_so_many_are_read_in_one_run(monkeypatch, capsys) -> None:
    monkeypatch.setattr(jr, "MAX_PER_RUN", 1)
    conn = FakeConn()
    assert _main(FakeGitHub(_pull(9), _pull(8)), conn) == 0
    assert sorted(conn.rows) == [8]
    assert "1 merged PRs are left for the next run" in capsys.readouterr().out


def test_recording_again_keeps_the_cost_and_the_bug_marks_and_cost_is_never_written() -> None:
    conn = FakeConn({8: {"bug_prs": [11], "est_cost_usd": 1.5, "title": "old"}})
    assert _main(FakeGitHub(_pull(8)), conn, "--pr", "8") == 0
    assert (conn.rows[8]["bug_prs"], conn.rows[8]["est_cost_usd"]) == ([11], 1.5)
    assert conn.rows[8]["title"] != "old"
    for sql in (jr.UPSERT, jr.MARK_BUG):
        assert "est_cost_usd" not in sql
    assert "bug_prs" not in jr.UPSERT


@pytest.mark.parametrize(("args", "broken", "code"), [((), 0, 0), ((), 8, 1), (("--pr", "9"), 0, 0)])
def test_a_run_fills_the_costs_and_prints_no_amount(capsys, args: tuple, broken: int, code: int) -> None:
    conn = FakeConn()
    assert _main(FakeGitHub(_pull(8), _pull(9), broken=broken), conn, *args) == code
    assert conn.sql.count(jr.FILL_COSTS) == 1 and conn.sql[-1] == jr.FILL_COSTS
    assert "estimated cost changed on 0 PRs" in capsys.readouterr().out


def test_a_failed_fill_prints_its_type_only_and_keeps_the_rows(capsys) -> None:
    class BrokenFill(FakeConn):
        def execute(self, sql: str, params=None):
            if sql == jr.FILL_COSTS:
                raise ValueError("bad amount 12.34")
            return super().execute(sql, params)

    conn = BrokenFill()
    assert _main(FakeGitHub(_pull(8), _pull(9)), conn) == 1
    assert sorted(conn.rows) == [8, 9]
    out = capsys.readouterr().out
    assert "::warning::costs were not filled: ValueError" in out and "12.34" not in out and "2 PRs recorded" in out


def test_an_unmerged_pr_is_refused(capsys) -> None:
    conn = FakeConn()
    assert _main(FakeGitHub(_pull(8, merged_at=None)), conn, "--pr", "8") == 1
    assert conn.rows == {} and "PR 8 is not merged" in capsys.readouterr().out


def test_a_dry_run_needs_no_database_and_prints_no_title_or_body(capsys) -> None:
    env = {k: v for k, v in ENV.items() if k != "DATABASE_URL"}
    assert _main(FakeGitHub(_pull(8, title="::error::hello KAN-3", body="::stop")), None, "--dry-run", env=env) == 0
    out = capsys.readouterr().out
    assert 'PR 8: stories=["KAN-3"]' in out and "hello" not in out and "stop" not in out
    assert "cost" not in out  # a dry run connects to nothing, so it fills nothing


def test_a_server_error_is_tried_again_and_other_errors_are_not() -> None:
    answers = [OSError("x"), (502, {}, b""), (200, {}, b"[1]")]

    def http(method, url, headers):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    assert jr.GitHub("o/r", "t", http, lambda _: None).get("x") == [1]
    answers[:] = [(403, {}, b""), (200, {}, b"[]")]
    with pytest.raises(jr.GitHubError, match="HTTP 403"):
        jr.GitHub("o/r", "t", http, lambda _: None).get("x")
    assert len(answers) == 1


def test_an_error_that_may_hold_the_database_address_prints_its_type_only(capsys) -> None:
    def connect(url: str):
        raise RuntimeError(url)

    assert jr.main([], env=ENV, http=FakeGitHub(), connect=connect, now=NOW) == 1
    assert "secret" not in capsys.readouterr().out


def test_the_workflow_runs_only_on_main_with_no_model_key_and_no_environment() -> None:
    text = (ROOT / ".github" / "workflows" / "job-records.yml").read_text(encoding="utf-8")
    (job,) = yaml.safe_load(text)["jobs"].values()
    assert job["if"] == "github.ref == 'refs/heads/main'" and "environment" not in job
    assert not re.search(r"(GEMINI|ANTHROPIC|OPENAI)_API_KEY", text)
    assert re.findall(r"secrets\.(\w+)", text) == ["DATABASE_URL"]
    assert set(yaml.safe_load(text)["permissions"].values()) == {"read"}
    assert all("${{" not in step.get("run", "") for step in job["steps"])


# ---------- a real database ----------

@pytest.mark.skipif(not os.getenv("OPERON_TEST_DATABASE_URL"), reason="no test database")
def test_a_row_is_saved_and_recorded_again_in_a_real_database() -> None:
    psycopg = pytest.importorskip("psycopg")
    base = os.environ["OPERON_TEST_DATABASE_URL"]
    url = f"{base}{'&' if '?' in base else '?'}options=-csearch_path%3Djob_records_test"
    with psycopg.connect(base) as conn:
        conn.execute("DROP SCHEMA IF EXISTS job_records_test CASCADE")
        conn.execute("CREATE SCHEMA job_records_test")
    try:
        github = FakeGitHub(_pull(8, title="t"), _pull(9, body="Caused by: #8, #3"))
        env = {**ENV, "DATABASE_URL": url}
        assert jr.main([], env=env, http=github, now=NOW) == 0
        with psycopg.connect(url, autocommit=True) as conn:
            for session, amount in (("session_a", 0.1), ("session_b", 0.2), ("session_c", 0.3), ("session_c", 0.05)):
                conn.execute(_save_statement(session, 8, amount))
            for session, amount in (("cse_a", "1"), ("session_d", "1000"), ("session_d", "'NaN'"),
                                    ("session_d", "'Infinity'"), ("session_d", "-1")):
                with pytest.raises(psycopg.errors.CheckViolation):
                    conn.execute(_save_statement(session, 8, amount))
            assert jr.main(["--pr", "9", "8"], env=env, http=github, now=NOW) == 0
            assert jr.main([], env=env, http=github, now=NOW) == 0
            rows = conn.execute("SELECT pr, stories, risk, sessions, review_rounds, est_cost_usd, bug_prs "
                                "FROM job_records ORDER BY pr").fetchall()
            assert conn.execute(jr.FILL_COSTS).rowcount == 0  # the exact sum equals the stored double
            conn.execute(_save_statement("session_c", 8, 0.3))
            assert conn.execute(jr.FILL_COSTS).rowcount == 0
        assert rows == [(8, [], None, None, 0, 0.6, [9]),
                        (9, ["KAN-2", "KAN-1"], None, None, 0, None, [])]
    finally:
        with psycopg.connect(base) as conn:
            conn.execute("DROP SCHEMA job_records_test CASCADE")
