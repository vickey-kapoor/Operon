"""Codex review trigger: one comment on a same-repo, non-draft pull request.

Offline. The workflow is parsed with PyYAML inside each test, and the script runs
under bash against a fake curl. No network.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("pr_gate", ROOT / "scripts" / "pr_gate.py")
assert _spec and _spec.loader
gate = importlib.util.module_from_spec(_spec)
sys.modules["pr_gate"] = gate
_spec.loader.exec_module(gate)

WORKFLOW = ROOT / ".github" / "workflows" / "codex-review-trigger.yml"
DOCS = ROOT / "docs" / "CLAUDE-CODE-REFERENCE.md"
TOKEN = "codex-test-token"
HEAD = "a" * 40
OTHER = "b" * 40
REPO = "acme/widgets"
PR = "42"
PUSHED = "2026-06-01T12:00:00Z"
COMMITTED = "2026-05-01T00:00:00Z"
BEFORE = "2026-06-01T11:00:00Z"
AFTER = "2026-06-01T13:00:00Z"
COMMENT_URL = f"https://api.github.com/repos/{REPO}/issues/{PR}/comments"
_UNSET = object()
DOCS_ROW = (
    "| Codex review | `codex-review-trigger.yml` posts `@codex review` on each non-draft "
    "pull request whose head is this repo, using the repo secret `CODEX_TRIGGER_TOKEN`. Not a required check. |"
)

needs_bash = pytest.mark.skipif(
    # Windows: "bash" can resolve to WSL's launcher with no distro installed.
    os.name == "nt" or shutil.which("bash") is None or shutil.which("jq") is None,
    reason="needs a Linux bash and jq",
)

_FAKE_CURL = """
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
record = Path(os.environ["CURL_RECORD"])
with record.open("a", encoding="utf-8") as handle:
    handle.write(json.dumps(args) + "\\n")


def flag_value(flag: str) -> str | None:
    if flag not in args:
        return None
    index = args.index(flag)
    if index + 1 >= len(args):
        sys.stderr.write(f"missing value for {flag}\\n")
        sys.exit(2)
    return args[index + 1]


url = next((arg for arg in args if arg.startswith("https://")), "")
output = flag_value("--output")
data = flag_value("--data-binary")
method = flag_value("--request") or ("POST" if data is not None else "GET")
if not url or output is None:
    sys.stderr.write("curl invocation is missing a url or --output\\n")
    sys.exit(2)

fixtures = json.loads(Path(os.environ["CURL_FIXTURES"]).read_text(encoding="utf-8"))
path = url.split("?", 1)[0]
kind = ""
if path == "https://api.github.com/graphql":
    kind = "graphql"
elif "/issues/" in path and path.endswith("/comments") and method == "POST":
    kind = "post_comment"
elif "/issues/" in path and path.endswith("/comments"):
    kind = "issue_comments"
elif "/pulls/" in path and path.endswith("/reviews"):
    kind = "reviews"
elif "/pulls/" in path and path.endswith("/comments"):
    kind = "review_comments"
elif "/pulls/" in path and path.endswith("/commits"):
    kind = "commits"

spec = fixtures.get(kind)
if not spec:
    sys.stderr.write(f"no fixture for {method} {url}\\n")
    Path(output).write_text("{}", encoding="utf-8")
    sys.stdout.write("599\\n")
    sys.exit(0)

body = spec["body"]
text = body if isinstance(body, str) else json.dumps(body)
Path(output).write_text(text, encoding="utf-8")
sys.stdout.write(f"{spec['status']}\\n")
"""


def _walk(node: object) -> None:
    if isinstance(node, dict):
        assert "uses" not in node
        for value in node.values():
            _walk(value)
    elif isinstance(node, list):
        for value in node:
            _walk(value)


def _workflow() -> tuple[str, dict[str, Any]]:
    text = WORKFLOW.read_text(encoding="utf-8")
    loaded = yaml.safe_load(text)
    assert isinstance(loaded, dict)
    return text, loaded


def _script() -> str:
    _text, loaded = _workflow()
    jobs = loaded["jobs"]
    assert len(jobs) == 1
    job = next(iter(jobs.values()))
    steps = job["steps"]
    assert len(steps) == 1
    script = steps[0]["run"]
    assert isinstance(script, str)
    assert "${{" not in script
    return script


def _graphql(
    head: str = HEAD,
    head_ref: str | None = None,
    pushed: str | None = PUSHED,
    committed: str | None = COMMITTED,
) -> dict[str, Any]:
    return {
        "data": {
            "repository": {
                "pullRequest": {
                    "headRefOid": head if head_ref is None else head_ref,
                    "commits": {
                        "nodes": [
                            {"commit": {"oid": head, "pushedDate": pushed, "committedDate": committed}}
                        ]
                    },
                }
            }
        }
    }


def _fixtures(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "graphql": {"status": 200, "body": _graphql()},
        "commits": {"status": 200, "body": []},
        "issue_comments": {"status": 200, "body": []},
        "reviews": {"status": 200, "body": []},
        "review_comments": {"status": 200, "body": []},
        "post_comment": {
            "status": 201,
            "body": {"html_url": f"https://github.com/{REPO}/pull/{PR}#issuecomment-1"},
        },
    }
    base.update(overrides)
    return base


def _calls(record: Path) -> list[dict[str, Any]]:
    if not record.exists() or record.read_text(encoding="utf-8") == "":
        return []
    parsed: list[dict[str, Any]] = []
    for line in record.read_text(encoding="utf-8").splitlines():
        args = json.loads(line)
        url = next(arg for arg in args if isinstance(arg, str) and arg.startswith("https://"))
        method = args[args.index("--request") + 1] if "--request" in args else "GET"
        data = args[args.index("--data-binary") + 1] if "--data-binary" in args else None
        parsed.append({"args": args, "url": url, "method": method, "data": data})
    return parsed


def _comment_posts(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        call
        for call in calls
        if call["method"] == "POST" and call["url"].split("?", 1)[0] == COMMENT_URL
    ]


def _run(
    tmp_path: Path,
    *,
    token: str | object = TOKEN,
    head_sha: str = HEAD,
    fixtures: dict[str, Any] | None = None,
) -> tuple[subprocess.CompletedProcess[str], list[dict[str, Any]]]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "curl"
    fake.write_text(f"#!{sys.executable}\n{_FAKE_CURL}", encoding="utf-8")
    fake.chmod(0o755)
    record = tmp_path / "curl-calls.jsonl"
    fixture_path = tmp_path / "fixtures.json"
    fixture_path.write_text(json.dumps(fixtures if fixtures is not None else _fixtures()), encoding="utf-8")
    script_path = tmp_path / "run.sh"
    script_path.write_text(_script(), encoding="utf-8")
    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    env["CURL_RECORD"] = str(record)
    env["CURL_FIXTURES"] = str(fixture_path)
    env.pop("GREP_OPTIONS", None)
    env.pop("BASH_ENV", None)
    env.pop("ENV", None)
    if "SHELLOPTS" in env:
        kept = [opt for opt in env["SHELLOPTS"].split(":") if opt != "xtrace"]
        if kept:
            env["SHELLOPTS"] = ":".join(kept)
        else:
            env.pop("SHELLOPTS")
    if token is _UNSET:
        env.pop("CODEX_TRIGGER_TOKEN", None)
    else:
        env["CODEX_TRIGGER_TOKEN"] = str(token)
    env["REPO"] = REPO
    env["PR_NUMBER"] = PR
    env["HEAD_SHA"] = head_sha
    proc = subprocess.run(
        ["bash", str(script_path)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    combined = proc.stdout + proc.stderr
    assert TOKEN not in combined
    calls = _calls(record)
    for call in calls:
        assert call["url"].startswith("https://api.github.com/"), call["url"]
        assert TOKEN not in call["url"]
        args = call["args"]
        assert "-L" not in args and "--location" not in args
        assert "-v" not in args and "--verbose" not in args
        assert args[args.index("--proto") + 1] == "=https"
        if token == TOKEN:
            assert f"Authorization: Bearer {TOKEN}" in args
            assert "Accept: application/vnd.github+json" in args
            assert "X-GitHub-Api-Version: 2022-11-28" in args
    return proc, calls


def _review_body() -> str:
    return f"@codex review\n<!-- operon-codex-head: {HEAD} -->"


def _assert_one_review_post(calls: list[dict[str, Any]]) -> None:
    posts = _comment_posts(calls)
    assert len(posts) == 1
    assert posts[0]["data"] is not None
    assert json.loads(posts[0]["data"]) == {"body": _review_body()}
    assert "--retry" not in posts[0]["args"]


def test_workflow_contract() -> None:
    assert WORKFLOW.is_file()
    text, loaded = _workflow()
    for banned in (
        "pull_request_target",
        "github.token",
        "GITHUB_TOKEN",
        "actions/checkout",
        "pytest",
        "evals.",
        "evals/",
    ):
        assert banned not in text, banned
    _walk(loaded)
    trigger = loaded[True]
    assert list(trigger) == ["pull_request"]
    pull_request = trigger["pull_request"]
    assert pull_request["types"] == ["opened", "synchronize", "reopened", "ready_for_review"]
    assert pull_request["branches"] == ["main"]
    assert loaded["permissions"] == {}
    assert "github.event.pull_request.number" in loaded["concurrency"]["group"]
    assert loaded["concurrency"]["cancel-in-progress"] is True
    assert len(loaded["jobs"]) == 1
    job = next(iter(loaded["jobs"].values()))
    assert "permissions" not in job
    assert job["name"] == "Request Codex review"
    assert job["name"] not in gate.REQUIRED_CHECKS
    assert job["runs-on"] == "ubuntu-latest"
    assert job["timeout-minutes"] == 5
    condition = job["if"]
    assert "head.repo.full_name == github.repository" in condition
    assert "draft == false" in condition
    step = job["steps"][0]
    assert step["env"] == {
        "CODEX_TRIGGER_TOKEN": "${{ secrets.CODEX_TRIGGER_TOKEN }}",
        "REPO": "${{ github.repository }}",
        "PR_NUMBER": "${{ github.event.pull_request.number }}",
        "HEAD_SHA": "${{ github.event.pull_request.head.sha }}",
    }
    assert "${{" not in step["run"]
    assert "committedDate" not in text
    assert ".commit.committer" not in text
    docs = DOCS.read_text(encoding="utf-8").splitlines()
    paid = [index for index, line in enumerate(docs) if line.startswith("| Paid workflow |")]
    assert len(paid) == 1
    assert docs[paid[0] + 1] == DOCS_ROW


@needs_bash
def test_unset_token_posts_nothing(tmp_path: Path) -> None:
    proc, calls = _run(tmp_path, token=_UNSET)
    assert proc.returncode == 0
    assert "::notice::" in proc.stdout
    assert calls == []


@needs_bash
def test_empty_token_posts_nothing(tmp_path: Path) -> None:
    proc, calls = _run(tmp_path, token="")
    assert proc.returncode == 0
    assert "::notice::" in proc.stdout
    assert calls == []


@needs_bash
def test_an_existing_review_request_after_the_push_is_not_repeated(tmp_path: Path) -> None:
    fixtures = _fixtures(
        issue_comments={
            "status": 200,
            "body": [{"body": "@codex review", "created_at": AFTER}],
        }
    )
    proc, calls = _run(tmp_path, fixtures=fixtures)
    assert proc.returncode == 0
    assert _comment_posts(calls) == []
    assert any(
        call["method"] == "GET" and call["url"].split("?", 1)[0] == COMMENT_URL for call in calls
    )


@needs_bash
def test_a_review_request_from_before_the_push_posts_again(tmp_path: Path) -> None:
    fixtures = _fixtures(
        issue_comments={
            "status": 200,
            "body": [{"body": "@codex review", "created_at": BEFORE}],
        }
    )
    proc, calls = _run(tmp_path, fixtures=fixtures)
    assert proc.returncode == 0
    _assert_one_review_post(calls)
    assert "https://github.com/acme/widgets/pull/42#issuecomment-1" in proc.stdout


@needs_bash
def test_no_comments_and_empty_reviews_posts_once(tmp_path: Path) -> None:
    proc, calls = _run(tmp_path, fixtures=_fixtures())
    assert proc.returncode == 0
    _assert_one_review_post(calls)
    gets = [call for call in calls if call["method"] == "GET"]
    assert gets
    assert all("--retry" in call["args"] and call["args"][call["args"].index("--retry-delay") + 1] == "2" for call in gets)
    graphql = [call for call in calls if call["url"].split("?", 1)[0] == "https://api.github.com/graphql"]
    assert len(graphql) == 1 and graphql[0]["method"] == "POST" and "--retry" not in graphql[0]["args"]
    assert "https://github.com/acme/widgets/pull/42#issuecomment-1" in proc.stdout


@needs_bash
def test_a_long_review_request_after_the_push_suppresses_the_post(tmp_path: Path) -> None:
    """grep -q used to SIGPIPE on a long match, and pipefail treated that as no match."""
    fixtures = _fixtures(
        issue_comments={
            "status": 200,
            "body": [{"body": "@codex review\n" + ("y" * 65000), "created_at": AFTER}],
        }
    )
    proc, calls = _run(tmp_path, fixtures=fixtures)
    assert proc.returncode == 0
    assert _comment_posts(calls) == []


@needs_bash
def test_a_codex_reviewer_mention_does_not_suppress_the_post(tmp_path: Path) -> None:
    fixtures = _fixtures(
        issue_comments={
            "status": 200,
            "body": [{"body": "@codex reviewer", "created_at": AFTER}],
        }
    )
    proc, calls = _run(tmp_path, fixtures=fixtures)
    assert proc.returncode == 0
    _assert_one_review_post(calls)


@needs_bash
def test_a_pull_request_review_after_the_push_suppresses_the_post(tmp_path: Path) -> None:
    fixtures = _fixtures(
        reviews={
            "status": 200,
            "body": [{"body": "@codex review", "submitted_at": AFTER}],
        }
    )
    proc, calls = _run(tmp_path, fixtures=fixtures)
    assert proc.returncode == 0
    assert _comment_posts(calls) == []
    assert any("/pulls/" in call["url"] and call["url"].split("?", 1)[0].endswith("/reviews") for call in calls)


@needs_bash
def test_a_review_comment_after_the_push_suppresses_the_post(tmp_path: Path) -> None:
    fixtures = _fixtures(
        review_comments={
            "status": 200,
            "body": [{"body": "@codex review", "created_at": AFTER}],
        }
    )
    proc, calls = _run(tmp_path, fixtures=fixtures)
    assert proc.returncode == 0
    assert _comment_posts(calls) == []
    assert any(
        call["method"] == "GET" and call["url"].split("?", 1)[0] == f"https://api.github.com/repos/{REPO}/pulls/{PR}/comments"
        for call in calls
    )


@needs_bash
def test_a_head_sha_that_is_not_40_hex_posts_nothing(tmp_path: Path) -> None:
    proc, calls = _run(tmp_path, head_sha="not-a-sha")
    assert proc.returncode != 0
    assert _comment_posts(calls) == []
    assert calls == []


@needs_bash
def test_a_missing_push_time_does_not_treat_an_older_request_as_this_head(tmp_path: Path) -> None:
    """Codex on #461: a commit at 10:00 and a review request at 11:00 for an older head must not cover a later push of this head."""
    fixtures = _fixtures(
        graphql={"status": 200, "body": _graphql(pushed=None, committed="2026-06-01T10:00:00Z")},
        issue_comments={
            "status": 200,
            "body": [{"body": "@codex review", "created_at": "2026-06-01T11:00:00Z"}],
        },
    )
    proc, calls = _run(tmp_path, fixtures=fixtures)
    assert proc.returncode == 0
    _assert_one_review_post(calls)
    combined = (proc.stdout + proc.stderr).lower()
    assert "committer" not in combined
    assert not any(call["url"].split("?", 1)[0].endswith("/commits") for call in calls)


@needs_bash
def test_a_request_that_names_this_head_is_not_repeated(tmp_path: Path) -> None:
    fixtures = _fixtures(
        graphql={"status": 200, "body": _graphql(pushed=None)},
        issue_comments={
            "status": 200,
            "body": [{"body": _review_body(), "created_at": BEFORE}],
        },
    )
    proc, calls = _run(tmp_path, fixtures=fixtures)
    assert proc.returncode == 0
    assert _comment_posts(calls) == []


@needs_bash
def test_a_request_for_another_head_does_not_cover_this_one(tmp_path: Path) -> None:
    fixtures = _fixtures(
        graphql={"status": 200, "body": _graphql(pushed=None)},
        issue_comments={
            "status": 200,
            "body": [{"body": f"@codex review\n<!-- operon-codex-head: {OTHER} -->", "created_at": AFTER}],
        },
    )
    proc, calls = _run(tmp_path, fixtures=fixtures)
    assert proc.returncode == 0
    _assert_one_review_post(calls)


@needs_bash
def test_a_moved_head_posts_nothing(tmp_path: Path) -> None:
    fixtures = _fixtures(
        graphql={"status": 200, "body": _graphql(head=HEAD, head_ref=OTHER)},
        commits={
            "status": 200,
            "body": [{"sha": HEAD, "commit": {"committer": {"date": "2020-01-01T00:00:00Z"}}}],
        },
    )
    proc, calls = _run(tmp_path, fixtures=fixtures)
    assert proc.returncode == 0
    assert _comment_posts(calls) == []
    assert not any("/commits" in call["url"] for call in calls)
    assert "moved" in proc.stdout


@needs_bash
def test_a_comment_in_the_same_second_as_the_push_still_posts(tmp_path: Path) -> None:
    fixtures = _fixtures(
        issue_comments={
            "status": 200,
            "body": [{"body": "@codex review", "created_at": PUSHED}],
        }
    )
    proc, calls = _run(tmp_path, fixtures=fixtures)
    assert proc.returncode == 0
    _assert_one_review_post(calls)
