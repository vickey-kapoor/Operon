"""Save one row per merged pull request ("job") in the eval site's Postgres database, from GitHub's facts (KAN-656).

    python -m evals.job_records [--dry-run] [--pr N ...]

Needs ``GH_TOKEN`` and ``GITHUB_REPOSITORY``, and ``DATABASE_URL`` unless ``--dry-run``. A column is NULL when GitHub
cannot tell, never 0 or false. ``est_cost_usd`` does not come from GitHub: no script can read what a Claude session
cost, so each session saves its own estimate in ``job_session_costs`` (KAN-661, ``docs/benchmarks-reference.md``), and
a run adds those rows up per PR after recording (not a dry run, nor a run that cannot list the merged PRs). A PR with no
saved estimate is NULL. Amounts never go in this repository, a log or the monthly bill.

The repository, its logs and PR text are public and untrusted: only counts, PR numbers and facts built from fixed
patterns are printed, never a title, a body, a URL or an error's message.
"""

from __future__ import annotations

import argparse
import http.client
import importlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Iterator, Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

# The gate's scripts import each other by file name, so their folder goes on the path, as when one is run as a file.
sys.path.append(str(Path(__file__).resolve().parent.parent / "scripts"))
pr_gate = importlib.import_module("pr_gate")
gate_common = pr_gate.gate_common

API = "https://api.github.com"
WINDOW = timedelta(days=14)
MAX_PER_RUN = 40  # the token's hourly limit is shared with the merge gate
MAX_PAGES = 50
TRIES = 3
RISKS = ("low-risk", "risky", "needs-vickey")
FAILED = {"failure", "timed_out", "startup_failure", "action_required"}
PASSED = {"success", "skipped", "neutral"}

STORY = re.compile(r"\bKAN-\d+\b")
RECEIPT_COMMIT = re.compile(r"\*\*Reviewed commit:\*\*\s*`([0-9a-fA-F]{10})")
SESSION_TRAILER = re.compile(r"^Claude-Session:.*?\b(session_[A-Za-z0-9]+)", re.MULTILINE)
SESSION_LINK = re.compile(r"claude\.ai/code/(session_[A-Za-z0-9]+)")
HTML_COMMENT = re.compile(r"<!--.*?(?:-->|\Z)", re.DOTALL)
CAUSED_BY = re.compile(r"^Caused by:[ \t]*(#\d+(?:[ \t,]+#\d+)*)", re.MULTILINE | re.IGNORECASE)

SCHEMA = """
CREATE TABLE IF NOT EXISTS job_records (
    pr                       integer PRIMARY KEY,
    stories                  text[] NOT NULL,
    title                    text,
    risk                     text,
    opened_at                timestamptz NOT NULL,
    merged_at                timestamptz NOT NULL,
    checks_passed_first_time boolean,
    review_rounds            integer,
    merges_from_main         integer,
    sessions                 integer,
    est_cost_usd             double precision,
    bug_prs                  integer[] NOT NULL DEFAULT '{}',
    recorded_at              timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS job_records_merged ON job_records (merged_at);
CREATE TABLE IF NOT EXISTS job_session_costs (
    session      text PRIMARY KEY CHECK (session LIKE 'session_%'),
    pr           integer NOT NULL,
    est_cost_usd numeric NOT NULL CHECK (est_cost_usd >= 0 AND est_cost_usd < 1000),  -- one session's; no NaN or Infinity
    saved_at     timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP
);
DO $$ BEGIN
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'dashboard_ro') THEN
    GRANT SELECT ON job_records TO dashboard_ro;
  END IF;
END $$;
"""
# The facts read from GitHub: recording a PR again replaces these and leaves the other columns alone.
FACTS = ("stories", "title", "risk", "opened_at", "merged_at", "checks_passed_first_time", "review_rounds",
         "merges_from_main", "sessions")
UPSERT = (f"INSERT INTO job_records (pr, {', '.join(FACTS)}) "
          f"VALUES (%(pr)s, {', '.join(f'%({c})s' for c in FACTS)}) "
          f"ON CONFLICT (pr) DO UPDATE SET {', '.join(f'{c} = EXCLUDED.{c}' for c in FACTS)}")
MARK_BUG = ("UPDATE job_records SET bug_prs = CASE WHEN %(bug)s::integer = ANY(bug_prs) THEN bug_prs "
            "ELSE array_append(bug_prs, %(bug)s::integer) END WHERE pr = %(cause)s RETURNING pr")

# Every row, each time: a session may save before its PR has a row, or again after. A PR with no session rows is NULL,
# also one that a session named by mistake before it saved again.
_COST = "(SELECT sum(c.est_cost_usd) FROM job_session_costs c WHERE c.pr = job_records.pr)"
FILL_COSTS = f"UPDATE job_records SET est_cost_usd = {_COST} WHERE est_cost_usd IS DISTINCT FROM {_COST}"

Http = Callable[..., "tuple[int, Any, bytes]"]


class GitHubError(Exception):
    """A failure whose message is safe to print."""


# ---------- the facts ----------

def risk_of(labels: Iterable[dict]) -> str | None:
    found = {label.get("name") for label in labels} & set(RISKS)
    return found.pop() if len(found) == 1 else None


def checks_passed_first_time(heads: Iterable[list[dict]]) -> bool | None:
    """``heads``: each head commit's check runs, oldest head first. The first head that decides answers; a head whose
    required checks were cancelled or never ran says nothing. Every attempt counts, so a re-run hides no failure."""
    for runs in heads:
        found: dict[str, set] = {name: set() for name in pr_gate.REQUIRED_CHECKS}
        for run in runs:
            if (run.get("app") or {}).get("slug") == "github-actions" and run.get("name") in found:
                found[run["name"]].add(run.get("conclusion"))
        if any(results & FAILED for results in found.values()):
            return False
        if all(results & PASSED for results in found.values()):
            return True
    return None


def review_rounds(reviews: list[dict], comments: list[dict]) -> int:
    """How many commits Codex finished a review of, however many times it said so."""
    shas = [r.get("commit_id") for r in reviews
            if gate_common.login(r) == gate_common.CODEX_BOT and r.get("state") != "PENDING"]
    for comment in comments:
        body = comment.get("body") or ""
        if gate_common.login(comment) == gate_common.CODEX_BOT and "codex-review-receipt:v1" in body:
            shas += RECEIPT_COMMIT.findall(body)
    shas += [r.get("commit_sha") for r in gate_common.iter_codex_reviews(comments) if r.get("status") == "completed"]
    return len({sha[:10].lower() for sha in shas if isinstance(sha, str) and sha})


def merges_from_main(pull: dict, commits: list[dict]) -> int | None:
    """Merges that brought in a commit from outside the PR. A merge of a coder's branch has both sides inside it."""
    if len(commits) < pull["commits"]:  # GitHub lists at most 250
        return None
    own = {commit["sha"] for commit in commits}
    return sum(any(parent["sha"] not in own for parent in commit["parents"][1:]) for commit in commits)


def sessions(pull: dict, commits: list[dict], comments: list[dict]) -> int | None:
    """The Claude sessions that left a commit trailer, or their link on the PR."""
    found = {s for c in commits for s in SESSION_TRAILER.findall(c["commit"]["message"] or "")}
    author = pull["user"]["login"]
    for text in [pull.get("body")] + [c.get("body") for c in comments if gate_common.login(c) == author]:
        found |= set(SESSION_LINK.findall(text or ""))
    return len(found) or None


def caused_by(body: str | None, own_number: int) -> list[int]:
    """The PRs that a ``Caused by: #n`` line names as the cause of the bug this PR fixes."""
    found: dict[int, None] = {}
    for line in CAUSED_BY.findall(HTML_COMMENT.sub("", body or "")):
        for digits in re.findall(r"\d+", line):
            if len(digits) < 10 and int(digits) not in (0, own_number):  # a longer one does not fit the column
                found[int(digits)] = None
    return list(found)


def build_record(pull: dict, commits: list[dict], heads: Iterable[list[dict]], reviews: list[dict],
                 comments: list[dict]) -> dict:
    return {
        "pr": pull["number"],
        "stories": list(dict.fromkeys(STORY.findall(pull.get("title") or ""))),
        "title": pull.get("title"),
        "risk": risk_of(pull.get("labels") or []),
        "opened_at": pull["created_at"],
        "merged_at": pull["merged_at"],
        "checks_passed_first_time": checks_passed_first_time(heads),
        "review_rounds": review_rounds(reviews, comments),
        "merges_from_main": merges_from_main(pull, commits),
        "sessions": sessions(pull, commits, comments),
        "caused_by": caused_by(pull.get("body"), pull["number"]),
    }


# ---------- GitHub ----------

def http_request(method: str, url: str, headers: dict) -> tuple[int, Any, bytes]:
    request = urllib.request.Request(url, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, response.headers, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.headers, error.read()


class GitHub:
    def __init__(self, repo: str, token: str, http: Http, sleep: Callable[[float], None]) -> None:
        self.base = f"{API}/repos/{repo}"
        self.headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                        "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "operon-job-records"}
        self.http, self.sleep = http, sleep

    def get(self, path: str, **query: Any) -> Any:
        url = f"{self.base}/{path}" + (f"?{urllib.parse.urlencode(query)}" if query else "")
        for attempt in range(1, TRIES + 1):
            try:
                status, _, raw = self.http("GET", url, self.headers)
            except (OSError, http.client.HTTPException) as error:
                if attempt == TRIES:
                    raise GitHubError(f"GitHub did not answer ({type(error).__name__})") from None
            else:
                if status == 200:
                    return json.loads(raw)
                if status < 500 or attempt == TRIES:
                    raise GitHubError(f"GitHub answered HTTP {status}")
            self.sleep(2.0 * attempt)

    def pages(self, path: str, key: str | None = None, **query: Any) -> Iterator[dict]:
        for page in range(1, MAX_PAGES + 1):
            answer = self.get(path, **query, per_page=100, page=page)
            items = answer[key] if key else answer
            yield from items
            if len(items) < 100:
                return
        raise GitHubError("GitHub's list did not end")

    def merged_since(self, since: datetime) -> list[tuple[str, int]]:
        """(merged_at, number) of the PRs merged into main since then, oldest first."""
        found = set()
        for pull in self.pages("pulls", state="closed", sort="updated", direction="desc"):
            if _when(pull["updated_at"]) < since:
                break
            if pull.get("merged_at") and _when(pull["merged_at"]) >= since and pull["base"]["ref"] == "main":
                found.add((pull["merged_at"], pull["number"]))
        return sorted(found)

    def heads(self, pull: dict) -> Iterator[list[dict]]:
        """Each head commit's check runs, oldest first, read only as far as they are asked for. The heads come from
        the workflow runs, which also keep a head that a force-push dropped."""
        repo = (pull["head"].get("repo") or {}).get("full_name")
        if not repo:  # the fork is gone, so its runs cannot be told from another's
            return
        runs = self.pages("actions/runs", "workflow_runs", branch=pull["head"]["ref"], event="pull_request",
                          created=f"{pull['created_at']}..{pull['merged_at']}")
        mine = [r for r in runs if (r.get("head_repository") or {}).get("full_name") == repo]
        for sha in dict.fromkeys(r["head_sha"] for r in sorted(mine, key=lambda r: r["created_at"])):
            yield list(self.pages(f"commits/{sha}/check-runs", "check_runs", filter="all"))

    def record(self, number: int, pull: dict | None = None) -> dict:
        pull = pull or self.get(f"pulls/{number}")
        return build_record(pull, list(self.pages(f"pulls/{number}/commits")), self.heads(pull),
                            list(self.pages(f"pulls/{number}/reviews")),
                            list(self.pages(f"issues/{number}/comments")))


def _when(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


# ---------- the database ----------

def connect(database_url: str) -> Any:
    try:
        import psycopg
    except ImportError:  # pragma: no cover
        sys.exit('This needs psycopg: pip install "psycopg[binary]"')
    # No transaction is left open between PRs, and no prepared statement on the pooled connection.
    return psycopg.connect(database_url, autocommit=True, prepare_threshold=None)


def save(conn: Any, record: dict) -> list[int]:
    """The row and its bug marks, in one transaction. Returns the named causes that have no row to mark."""
    missing = []
    with conn.transaction():
        conn.execute(UPSERT, record)
        for cause in record["caused_by"]:
            if not conn.execute(MARK_BUG, {"bug": record["pr"], "cause": cause}).fetchone():
                missing.append(cause)
    return missing


# ---------- the command ----------

def _why(error: Exception) -> str:
    # Any other exception's message may hold PR text or the database's address: print its type only.
    return str(error) if isinstance(error, GitHubError) else type(error).__name__


def _line(record: dict) -> str:
    keys = ("stories", "risk", "opened_at", "merged_at", "checks_passed_first_time", "review_rounds",
            "merges_from_main", "sessions", "caused_by")
    return f"PR {record['pr']}: " + " ".join(f"{k}={json.dumps(record[k], separators=(',', ':'))}" for k in keys)


def main(argv: list[str] | None = None, *, env: Mapping[str, str] | None = None, http: Http = http_request,
         connect: Callable[[str], Any] = connect, now: datetime | None = None,
         sleep: Callable[[float], None] = time.sleep) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.job_records", description="Save one record per merged PR.")
    parser.add_argument("--dry-run", action="store_true", help="read and print only; needs no database")
    parser.add_argument("--pr", type=int, nargs="+", metavar="N", help="record these merged PRs again")
    args = parser.parse_args(argv)
    env = os.environ if env is None else env
    now = now or datetime.now(timezone.utc)
    needed = ["GH_TOKEN", "GITHUB_REPOSITORY"] + ([] if args.dry_run else ["DATABASE_URL"])
    unset = [name for name in needed if not env.get(name)]
    if unset:
        print(f"::error::not set: {', '.join(unset)}")
        return 1
    github = GitHub(env["GITHUB_REPOSITORY"], env["GH_TOKEN"], http, sleep)
    conn = None
    failed = False
    saved = 0

    def not_recorded(number: int, error: Exception) -> None:
        print(f"::warning::PR {number} was not recorded: {_why(error)}")

    try:
        if not args.dry_run:
            conn = connect(env["DATABASE_URL"])
            conn.execute(SCHEMA)
        jobs: list[tuple[str, int, dict | None]] = []
        if args.pr:
            for number in dict.fromkeys(args.pr):
                try:
                    pull = github.get(f"pulls/{number}")
                except Exception as error:
                    failed = True
                    not_recorded(number, error)
                    continue
                if not pull.get("merged_at"):
                    failed = True
                    print(f"::error::PR {number} is not merged, so it has no record.")
                    continue
                jobs.append((pull["merged_at"], number, pull))
            jobs.sort(key=lambda job: job[:2])
        else:
            merged = github.merged_since(now - WINDOW)
            if conn is not None:
                rows = conn.execute("SELECT pr FROM job_records WHERE pr = ANY(%s::integer[])",
                                    ([number for _, number in merged],)).fetchall()
                have = {row[0] for row in rows}
                merged = [(at, number) for at, number in merged if number not in have]
            jobs = [(at, number, None) for at, number in merged[:MAX_PER_RUN]]
            if len(merged) > MAX_PER_RUN:
                print(f"{len(merged) - MAX_PER_RUN} merged PRs are left for the next run")
        for _, number, pull in jobs:  # oldest first, so a cause has its row before its fix marks it
            try:
                record = github.record(number, pull)
                if conn is None:
                    print(_line(record))
                else:
                    missing = save(conn, record)
                    if missing:
                        print(f"::warning::PR {number} names {', '.join(map(str, missing))} as its cause: "
                              "no record to mark")
                saved += 1
            except Exception as error:  # one PR failing must not stop the others
                failed = True
                not_recorded(number, error)
        if conn is not None:
            try:  # the log is public: a count, never an amount
                print(f"estimated cost changed on {conn.execute(FILL_COSTS).rowcount} PRs")
            except Exception as error:
                failed = True
                print(f"::warning::costs were not filled: {_why(error)}")
    except Exception as error:
        print(f"::error::job records were not saved: {_why(error)}")
        return 1
    finally:
        if conn is not None:
            conn.close()
    print(f"{saved} PRs {'read (dry run, nothing written)' if args.dry_run else 'recorded'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
